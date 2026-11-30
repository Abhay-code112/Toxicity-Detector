"""DeBERTa-v3 -> scalar layer mix -> residual BiGRU -> label-wise attention -> 6-label head.

  * layer mix            learns how much each of the top encoder layers should contribute
  * residual BiGRU       adds sequence modelling on top of the encoder without losing its signal
  * label-wise attention every label gets its own attention over the tokens ("threat" and "obscene"
                         look at different words)
  * pooled features      label attention + max pooling + [CLS]
  * multi-sample dropout several dropout masks per step: more stable training of the head
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from transformers import AutoConfig, AutoModel


# ------------------------------------------------------------------ losses
def multilabel_loss(logits, targets, kind="bce", pos_weight=None):
    targets = targets.float()
    if kind == "bce":
        return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight)
    if kind == "focal":                      # down-weights easy examples (gamma = 1.5)
        bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight, reduction="none")
        p = torch.sigmoid(logits)
        pt = p * targets + (1 - p) * (1 - targets)
        return ((1 - pt).clamp(min=1e-6) ** 1.5 * bce).mean()
    if kind == "asl":                        # asymmetric loss (Ridnik et al., 2021)
        p = torch.sigmoid(logits)
        pm = (p - 0.05).clamp(min=0)         # probability shifting for negatives
        pos = targets * F.logsigmoid(logits)
        neg = (1 - targets) * torch.log((1 - pm).clamp(min=1e-6)) * pm.clamp(min=1e-6) ** 4
        if pos_weight is not None:
            pos = pos * pos_weight
        return -(pos + neg).mean()
    raise ValueError(f"unknown loss: {kind}")


class LabelAttention(nn.Module):
    """One additive-attention query per label. Padding is masked out."""

    def __init__(self, d: int, n_labels: int):
        super().__init__()
        self.proj = nn.Linear(d, d)
        self.queries = nn.Linear(d, n_labels, bias=False)

    def forward(self, x, mask):
        scores = self.queries(torch.tanh(self.proj(x)))                    # [B, T, L]
        scores = scores.masked_fill(mask.unsqueeze(-1) == 0, -1e9)
        weights = torch.softmax(scores, dim=1)
        return torch.einsum("btl,btd->bld", weights, x)                    # [B, L, d]


class ToxicModel(nn.Module):
    def __init__(self, name: str, n_labels: int = 6, d: int = 256, n_mix: int = 4, drop: float = 0.2,
                 pretrained: bool = True, n_drop_samples: int = 4):
        super().__init__()
        # The deberta-v3 hub checkpoint is stored in fp16 and newer transformers keeps that dtype.
        # Training fp16 weights with AdamW produces NaN, so the master weights are always fp32.
        if pretrained:
            self.enc = AutoModel.from_pretrained(name).float()
        else:   # architecture only (weights come from our own checkpoint, or unit tests)
            self.enc = AutoModel.from_config(AutoConfig.from_pretrained(name)).float()
        cfg = self.enc.config
        hidden = cfg.hidden_size
        self.n_mix = min(n_mix, cfg.num_hidden_layers)
        self.mix_weights = nn.Parameter(torch.zeros(self.n_mix))
        self.gru = nn.GRU(hidden, d // 2, batch_first=True, bidirectional=True)
        self.residual = nn.Linear(hidden, d)
        self.norm = nn.LayerNorm(d)
        self.attn = LabelAttention(d, n_labels)
        self.cls_proj = nn.Linear(hidden, d)
        self.drop = nn.Dropout(drop)
        self.n_drop_samples = n_drop_samples
        self.head_weight = nn.Parameter(torch.empty(n_labels, 3 * d))
        self.head_bias = nn.Parameter(torch.zeros(n_labels))
        nn.init.normal_(self.head_weight, std=0.02)

    # -------------------------------------------------------------- setup helpers
    @torch.no_grad()
    def init_bias_from_prior(self, positive_rates):
        """Start every label at its base rate, which avoids a huge initial loss on rare labels."""
        p = torch.as_tensor(positive_rates, dtype=torch.float32).clamp(1e-4, 1 - 1e-4)
        self.head_bias.copy_(torch.log(p / (1 - p)))

    def freeze_embeddings(self):
        """Freezes the 128k-token embedding matrix: saves a lot of VRAM, tiny accuracy cost."""
        for p in self.enc.embeddings.word_embeddings.parameters():
            p.requires_grad = False

    def enable_grad_checkpointing(self):
        # non-reentrant works even when the embeddings are frozen
        kw = {"use_reentrant": False}
        if hasattr(self.enc, "activation_checkpointing_enable"):
            self.enc.activation_checkpointing_enable(activation_checkpointing_kwargs=kw)
        else:
            self.enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kw)

    def param_groups(self, lr, head_lr, layer_decay=0.9, weight_decay=0.01):
        """Layer-wise LR decay: lower encoder layers move more slowly. Heads use `head_lr`."""
        n_layers = self.enc.config.num_hidden_layers
        groups = {}
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if not name.startswith("enc."):
                rate = head_lr
            else:
                if ".embeddings." in name or name.startswith("enc.embeddings"):
                    depth = 0
                elif ".layer." in name:
                    depth = int(name.split(".layer.")[1].split(".")[0]) + 1
                else:                       # shared relative embeddings / final norm
                    depth = n_layers + 1
                rate = lr * layer_decay ** (n_layers + 1 - depth)
            wd = 0.0 if p.ndim <= 1 else weight_decay
            groups.setdefault((rate, wd), []).append(p)
        return [{"params": ps, "lr": rate, "weight_decay": wd} for (rate, wd), ps in groups.items()]

    # -------------------------------------------------------------- forward
    def forward(self, input_ids, attention_mask, labels=None, loss_kind="bce", pos_weight=None):
        enc_out = self.enc(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        layers = enc_out.hidden_states[-self.n_mix:]
        # everything after the encoder runs in fp32 (cheap, and avoids low-precision RNN issues)
        with torch.autocast(device_type=input_ids.device.type, enabled=False):
            weights = torch.softmax(self.mix_weights.float(), dim=0)
            h = sum(w * layer.float() for w, layer in zip(weights, layers))
            lengths = attention_mask.sum(dim=1).cpu()
            packed = pack_padded_sequence(h, lengths, batch_first=True, enforce_sorted=False)
            seq, _ = self.gru(packed)
            seq, _ = pad_packed_sequence(seq, batch_first=True, total_length=h.size(1))
            seq = self.norm(seq + self.residual(h))
            per_label = self.attn(seq, attention_mask)                                  # [B, L, d]
            maxed = seq.masked_fill(attention_mask.unsqueeze(-1) == 0, -1e4).max(dim=1).values
            shared = torch.cat([maxed, torch.tanh(self.cls_proj(h[:, 0]))], dim=-1)     # [B, 2d]
            feats = torch.cat([per_label, shared.unsqueeze(1).expand(-1, per_label.size(1), -1)], dim=-1)

            def head(x):
                return (x * self.head_weight).sum(dim=-1) + self.head_bias

            samples = self.n_drop_samples if self.training else 1
            all_logits = [head(self.drop(feats)) for _ in range(samples)]
            out = {"logits": torch.stack(all_logits).mean(dim=0)}
            if labels is not None:
                out["loss"] = torch.stack(
                    [multilabel_loss(lg, labels, loss_kind, pos_weight) for lg in all_logits]).mean()
        return out


class EMA:
    """Exponential moving average of the trainable weights. The averaged weights are evaluated and saved."""

    def __init__(self, model, decay=0.999):
        self.decay, self.n = decay, 0
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.shadow = [p.detach().clone() for p in self.params]

    @torch.no_grad()
    def update(self):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))    # warm-up: follow closely at the start
        for s, p in zip(self.shadow, self.params):
            s.lerp_(p.detach(), 1 - d)

    @torch.no_grad()
    def swap(self):
        """Exchange live and averaged weights. Call twice to restore."""
        for s, p in zip(self.shadow, self.params):
            tmp = p.detach().clone()
            p.copy_(s)
            s.copy_(tmp)

    def state_dict(self):
        return {"n": self.n, "shadow": [s.cpu() for s in self.shadow]}

    @torch.no_grad()
    def load_state_dict(self, state):
        self.n = state["n"]
        for s, v in zip(self.shadow, state["shadow"]):
            s.copy_(v.to(s.device))
