"""Train the toxicity model.

    python train.py --smoke                 # 5-minute pipeline check (run "smoke", safe to delete)
    python train.py                         # full run "main" (defaults tuned for a 6 GB GPU)
    python train.py --resume                # continue run "main" after any interruption
    python train.py --run_name no_aug --no-augment                    # a second run for comparison
    python train.py --run_name civil --extra_data data/civil_train.csv

Every run lives in runs/<run_name>/ (best/ model, last.pt resume file, history, report), so runs
never overwrite each other.
"""
import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

import config as C
import engine
import metrics as M
from data import (BucketBatchSampler, TokenizedDataset, drop_overlap, load_extra, load_frame,
                  make_collate, split_frame)
from model import EMA, ToxicModel
from textnorm import normalize_text


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train DeBERTa-v3 toxicity model")
    p.add_argument("--run_name", default=None, help="folder under runs/ (default: main, or smoke with --smoke)")
    p.add_argument("--smoke", action="store_true", help="quick 3000-row, 1-epoch check")
    p.add_argument("--resume", action="store_true", help="continue this run (its saved settings are reused)")
    p.add_argument("--overwrite", action="store_true", help="delete an existing run with the same name")
    # data
    p.add_argument("--data", default=None, help="path to Jigsaw train.csv (default: data/train.csv)")
    p.add_argument("--max_train_samples", type=int, default=None)
    p.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True,
                   help="counterfactual augmentation of the TRAIN split (default: on; --no-augment)")
    p.add_argument("--aug_ratio", type=float, default=0.05, help="synthetic rows as a share of train rows")
    p.add_argument("--extra_data", default=None, help="optional second CSV (Civil Comments etc.), train only")
    p.add_argument("--extra_max_rows", type=int, default=150_000)
    # model / optimisation
    p.add_argument("--model_name", default=C.MODEL_NAME)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--patience", type=int, default=2, help="stop after this many epochs without improvement")
    p.add_argument("--batch_size", type=int, default=None, help="micro-batch (auto: 16)")
    p.add_argument("--effective_batch", type=int, default=32)
    p.add_argument("--max_len", type=int, default=C.MAX_LEN)
    p.add_argument("--lr", type=float, default=2e-5, help="top encoder layer LR")
    p.add_argument("--head_lr", type=float, default=5e-4)
    p.add_argument("--llrd", type=float, default=0.9, help="layer-wise LR decay")
    p.add_argument("--loss", choices=["bce", "focal", "asl"], default="bce")
    p.add_argument("--pos_weight_cap", type=float, default=0.0,
                   help=">1 enables sqrt(neg/pos) positive weighting, capped at this value")
    p.add_argument("--ema", type=float, default=0.999, help="weight averaging decay, 0 = off")
    p.add_argument("--grad_ckpt", choices=["auto", "on", "off"], default="auto")
    p.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    p.add_argument("--unfreeze_embeddings", action="store_true")
    p.add_argument("--save_every", type=int, default=500, help="save resume file every N optimizer steps")
    p.add_argument("--seed", type=int, default=42)
    # internal (tests)
    p.add_argument("--runs_dir", default=str(C.RUNS_DIR), help=argparse.SUPPRESS)
    p.add_argument("--no_pretrained", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--stop_after_steps", type=int, default=None, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.run_name is None:
        args.run_name = "smoke" if args.smoke else "main"
    if args.smoke:
        args.max_train_samples = args.max_train_samples or 3000
        args.epochs = 1
    return args


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_save(obj, path: Path):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)          # a crash while saving never leaves a half-written file


def write_json(path: Path, obj):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def save_best(model, tok, out: Path, meta):
    out.mkdir(parents=True, exist_ok=True)
    atomic_save(model.state_dict(), out / "model.pt")
    model.enc.config.save_pretrained(str(out))
    tok.save_pretrained(str(out))
    write_json(out / "meta.json", meta)


def prepare_run(args):
    """Creates the run folder, or loads the resume state. Returns (args, run_dir, state_or_None)."""
    run_dir = Path(args.runs_dir) / args.run_name
    last = run_dir / "last.pt"
    if args.resume:
        if not last.exists():
            raise SystemExit(f"--resume: no {last}. Start the run without --resume.")
        state = torch.load(last, map_location="cpu", weights_only=False)
        saved = dict(state["args"])
        for keep in ("resume", "overwrite", "runs_dir", "run_name", "save_every", "stop_after_steps"):
            saved[keep] = getattr(args, keep)
        print(f"resuming run '{args.run_name}' with its original settings "
              f"(augment={saved['augment']}, epochs={saved['epochs']}, batch={saved['batch_size']})")
        return argparse.Namespace(**saved), run_dir, state
    if last.exists() or (run_dir / "best" / "model.pt").exists():
        if not (args.overwrite or args.run_name == "smoke"):
            raise SystemExit(f"Run '{args.run_name}' already exists in {run_dir}.\n"
                             f"  continue it:        python train.py --run_name {args.run_name} --resume\n"
                             f"  keep it, new run:   python train.py --run_name something_else\n"
                             f"  delete and restart: python train.py --run_name {args.run_name} --overwrite")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    return args, run_dir, None


def build_data(args):
    n_total = int(args.max_train_samples / 0.8) if args.max_train_samples else None
    df = load_frame(args.data, n_total, args.seed)
    train_df, val_df, test_df = split_frame(df, args.seed)     # split FIRST: val/test never change
    priors = train_df[C.LABELS].mean().values.astype(np.float32)
    n_original = len(train_df)
    if args.augment:
        import augment
        train_df = augment.augment_train(train_df, args.seed, ratio=args.aug_ratio)
    if args.extra_data:
        extra = load_extra(args.extra_data, args.extra_max_rows, seed=args.seed)
        extra = drop_overlap(extra, pd.concat([val_df, test_df]))
        train_df = pd.concat([train_df, extra], ignore_index=True)
        print(f"[extra] +{len(extra)} rows from {Path(args.extra_data).name} "
              f"({int((extra[C.LABELS].max(axis=1) == 1).sum())} with at least one positive label)")
    return train_df, val_df, test_df, priors, n_original


def main(argv=None):
    args, run_dir, state = prepare_run(parse_args(argv))
    seed_all(args.seed)
    cuda = torch.cuda.is_available()
    device = torch.device("cuda" if cuda else "cpu")
    if cuda:
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU: {torch.cuda.get_device_name(0)} ({vram:.1f} GB)")
    else:
        vram = 0
        print("WARNING: no CUDA GPU found - training on CPU will be extremely slow. "
              "Install the CUDA build of PyTorch (see README).")

    use_ckpt = args.grad_ckpt == "on" or (args.grad_ckpt == "auto" and cuda and vram <= 8.5)
    micro = args.batch_size or (32 if vram >= 20 else 16 if cuda else 8)
    args.batch_size = micro                      # saved, so that --resume uses the same batches
    accum = max(1, args.effective_batch // micro)
    amp_dtype = None
    if cuda and args.precision != "fp32":
        bf16_ok = torch.cuda.is_bf16_supported()
        amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16,
                     "auto": torch.bfloat16 if bf16_ok else torch.float16}[args.precision]
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    print(f"run '{args.run_name}' | micro-batch {micro} x accumulation {accum} | grad-checkpointing: {use_ckpt} | "
          f"precision: {str(amp_dtype).replace('torch.', '') if amp_dtype else 'fp32'} | loss: {args.loss}")

    # ---------------- data ----------------
    train_df, val_df, test_df, priors, n_original = build_data(args)
    print(f"rows: train {len(train_df)} | val {len(val_df)} | test {len(test_df)}")
    tok = AutoTokenizer.from_pretrained(args.model_name)
    pad_id = engine.special_ids(tok)[2]
    t0 = time.time()
    train_ds = TokenizedDataset(train_df["comment_text"].tolist(), train_df[C.LABELS].values, tok, args.max_len)

    def eval_set(frame):   # same windowing as the app
        texts = [normalize_text(t) for t in frame["comment_text"]]
        windows, owner = engine.encode_windows(tok, texts, args.max_len)
        return windows, owner, frame[C.LABELS].values.astype(np.float32)

    val_set, test_set = eval_set(val_df), eval_set(test_df)
    print(f"tokenised in {time.time() - t0:.0f}s | mean train length {train_ds.lengths.mean():.0f} tokens")
    sampler = BucketBatchSampler(train_ds.lengths, micro, shuffle=True, seed=args.seed)
    collate = make_collate(pad_id)

    def evaluate_logits(model, split, desc):
        windows, owner, y = split
        logits = engine.score_windows(model, windows, owner, len(y), pad_id, device, amp_dtype,
                                      batch_size=micro * 2, desc=desc)
        return logits, y

    # ---------------- model ----------------
    model = ToxicModel(args.model_name, n_labels=len(C.LABELS), d=C.HEAD_DIM, n_mix=C.N_MIX_LAYERS,
                       pretrained=not args.no_pretrained)
    model.init_bias_from_prior(priors)
    if not args.unfreeze_embeddings:
        model.freeze_embeddings()
    if use_ckpt:
        model.enable_grad_checkpointing()
    model.to(device)

    pos_weight = None
    if args.pos_weight_cap > 1:
        freq = np.clip(train_df[C.LABELS].mean().values.astype(np.float64), 1e-5, 1)
        pos_weight = torch.tensor(np.clip(np.sqrt((1 - freq) / freq), 1, args.pos_weight_cap),
                                  dtype=torch.float32, device=device)

    groups = model.param_groups(args.lr, args.head_lr, args.llrd)
    opt = torch.optim.AdamW(groups)
    all_params = [p for g in groups for p in g["params"]]
    n_batches = len(sampler)
    steps_per_epoch = math.ceil(n_batches / accum)
    total_steps = steps_per_epoch * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total_steps), total_steps)
    ema = EMA(model, args.ema) if args.ema > 0 else None
    print(f"trainable params: {sum(p.numel() for p in all_params) / 1e6:.1f}M | optimizer steps: {total_steps}")

    best_dir, last = run_dir / "best", run_dir / "last.pt"
    meta = {"arch": "ToxicModel-v3", "labels": C.LABELS, "head_dim": C.HEAD_DIM, "n_mix": C.N_MIX_LAYERS,
            "max_len": args.max_len, "model_name": args.model_name,
            "thresholds": {l: 0.5 for l in C.LABELS}, "calibration": {l: [1.0, 0.0] for l in C.LABELS}}
    start = {"epoch": 0, "batch": 0, "best": -1.0, "bad": 0, "loss": 0.0, "n": 0, "done": False}
    history = []
    if state:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"]); sched.load_state_dict(state["sched"])
        if state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        if ema and state.get("ema"):
            ema.load_state_dict(state["ema"])
        start.update(state["progress"])
        history = state["history"]
        print(f"resumed at epoch {start['epoch'] + 1}, batch {start['batch']}")

    def checkpoint(progress):
        atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                     "ema": ema.state_dict() if ema else None, "progress": progress,
                     "history": history, "args": vars(args)}, last)

    # ---------------- train ----------------
    best, bad_epochs, opt_steps = start["best"], start["bad"], 0
    try:
        for epoch in range(start["epoch"], args.epochs):
            if start["done"]:
                break
            model.train()
            sampler.set_epoch(epoch)
            batches = list(sampler)
            first = start["batch"] if epoch == start["epoch"] else 0
            run_loss = start["loss"] if first else 0.0
            run_n = start["n"] if first else 0
            loader = DataLoader(train_ds, batch_sampler=batches[first:], collate_fn=collate,
                                pin_memory=cuda)
            skipped, bad_streak = 0, 0
            opt.zero_grad(set_to_none=True)
            bar = tqdm(loader, desc=f"epoch {epoch + 1}/{args.epochs}", dynamic_ncols=True,
                       initial=first, total=n_batches)
            for i, batch in enumerate(bar, start=first):
                group_size = min(accum, n_batches - (i // accum) * accum)    # last group may be short
                with engine.autocast_ctx(device, amp_dtype):
                    out = model(batch["input_ids"].to(device), batch["attention_mask"].to(device),
                                labels=batch["labels"].to(device), loss_kind=args.loss, pos_weight=pos_weight)
                loss_val = out["loss"].item()
                if np.isfinite(loss_val):
                    bad_streak = 0
                    scaler.scale(out["loss"] / group_size).backward()
                    run_loss += loss_val; run_n += 1
                else:                       # never backpropagate NaN/inf: it would corrupt the weights
                    skipped += 1; bad_streak += 1
                    if skipped <= 3:
                        print(f"\n[warn] non-finite loss at batch {i}; skipped")
                    if bad_streak >= 20:
                        raise SystemExit("Too many non-finite batches in a row. Try --precision fp32 "
                                         "(then --grad_ckpt off, or --lr 1e-5).")
                boundary = (i + 1) % accum == 0 or i + 1 == n_batches
                if not boundary:
                    continue
                if any(p.grad is not None for p in all_params):
                    scaler.unscale_(opt)
                    gnorm = torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                    if scaler.is_enabled() or bool(torch.isfinite(gnorm)):
                        scaler.step(opt); scaler.update()
                        if ema:
                            ema.update()
                    else:
                        print(f"\n[warn] non-finite gradient at batch {i}; step skipped")
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_steps += 1
                if opt_steps % 10 == 0:
                    post = {"loss": f"{run_loss / max(run_n, 1):.4f}"}
                    if cuda:
                        post["vram"] = f"{torch.cuda.max_memory_allocated() / 1e9:.1f}GB"
                    bar.set_postfix(post)
                interrupt = args.stop_after_steps is not None and opt_steps >= args.stop_after_steps
                if i + 1 < n_batches and (opt_steps % args.save_every == 0 or interrupt):
                    checkpoint({"epoch": epoch, "batch": i + 1, "best": best, "bad": bad_epochs,
                                "loss": run_loss, "n": run_n, "done": False})
                if interrupt:
                    raise KeyboardInterrupt

            if skipped:
                print(f"[warn] {skipped} batch(es) skipped because of NaN/inf in epoch {epoch + 1}")
            if ema:
                ema.swap()                  # evaluate and save the averaged weights
            val_logits, val_y = evaluate_logits(model, val_set, "validate")
            if not np.isfinite(val_logits).all():
                raise SystemExit("Validation produced NaN: the weights are broken. Try --precision fp32.")
            raw_p = M.sigmoid(val_logits)
            aucs, aps = M.per_label_auc(val_y, raw_p), M.per_label_ap(val_y, raw_p)
            auc, ap = M.macro(aucs), M.macro(aps)
            score = float(np.nanmean([auc, ap]))
            train_loss = run_loss / max(run_n, 1)
            print(f"epoch {epoch + 1}: train loss {train_loss:.4f} | val macro AUC {auc:.4f} | "
                  f"macro PR-AUC {ap:.4f} | " + " ".join(f"{k}={v:.3f}" for k, v in aps.items()))
            history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_macro_auc": auc,
                            "val_macro_ap": ap, **{f"auc_{k}": v for k, v in aucs.items()}})
            write_json(run_dir / "history.json", history)
            if score > best:
                best, bad_epochs = score, 0
                calibration = M.fit_calibration(val_logits, val_y)
                meta["calibration"] = calibration
                meta["thresholds"] = M.tune_all(val_y, M.apply_calibration(val_logits, calibration))
                save_best(model, tok, best_dir, meta)
                print(f"  saved best model -> {best_dir}")
            else:
                bad_epochs += 1
            if ema:
                ema.swap()                  # back to the live weights
            stop = bad_epochs >= args.patience
            checkpoint({"epoch": epoch + 1, "batch": 0, "best": best, "bad": bad_epochs,
                        "loss": 0.0, "n": 0, "done": stop})
            if stop:
                print(f"early stop: no improvement for {args.patience} epochs")
                break
    except KeyboardInterrupt:
        print(f"\nInterrupted. Continue with:  python train.py --run_name {args.run_name} --resume")
        return None
    except torch.cuda.OutOfMemoryError:
        print("\nOUT OF GPU MEMORY. Close other GPU apps (browsers/games/VS Code) and either resume, or\n"
              f"restart smaller:  python train.py --run_name {args.run_name} --overwrite --batch_size 8")
        raise SystemExit(1)

    # ---------------- final: test report ----------------
    print("\nLoading best model for final evaluation ...")
    model.load_state_dict(torch.load(best_dir / "model.pt", map_location="cpu", weights_only=True))
    model.to(device)
    meta = json.loads((best_dir / "meta.json").read_text(encoding="utf-8"))
    val_logits, val_y = evaluate_logits(model, val_set, "val")
    test_logits, test_y = evaluate_logits(model, test_set, "test")
    val_p = M.apply_calibration(val_logits, meta["calibration"])
    test_p = M.apply_calibration(test_logits, meta["calibration"])
    thresholds = meta["thresholds"]
    test_auc, test_ap = M.per_label_auc(test_y, test_p), M.per_label_ap(test_y, test_p)
    test_f1 = {l: M.f1_at(test_y[:, j], test_p[:, j], thresholds[l]) for j, l in enumerate(C.LABELS)}
    report = {"run_name": args.run_name, "val_macro_auc": M.macro(M.per_label_auc(val_y, val_p)),
              "test_macro_auc": M.macro(test_auc), "test_macro_pr_auc": M.macro(test_ap),
              "test_macro_f1": float(np.mean(list(test_f1.values()))), "test_auc": test_auc,
              "test_pr_auc": test_ap, "test_f1_at_tuned_threshold": test_f1, "thresholds": thresholds,
              "test_ece": {l: M.ece(test_y[:, j], test_p[:, j]) for j, l in enumerate(C.LABELS)},
              "original_train_rows": n_original, "train_rows": len(train_df), "settings": vars(args)}
    write_json(best_dir / "report.json", report)
    np.savez_compressed(best_dir / "test_preds.npz", test_probs=test_p, test_labels=test_y,
                        val_probs=val_p, val_labels=val_y)
    shutil.copyfile(run_dir / "history.json", best_dir / "history.json")
    print(f"\n=== TEST RESULTS === macro AUC {report['test_macro_auc']:.4f} | "
          f"macro PR-AUC {report['test_macro_pr_auc']:.4f} | macro F1 {report['test_macro_f1']:.4f}")

    del model, opt, ema, sched, groups, all_params     # free VRAM before loading the Predictor
    if cuda:
        torch.cuda.empty_cache()
    try:
        import reporting
        reporting.make_report(best_dir)
    except Exception as e:      # never lose a finished training run because of plotting
        print(f"\n[warn] could not build the report ({e}). Retry:  python reporting.py --model_dir {best_dir}")
    try:
        import evaluate
        from predict import Predictor
        evaluate.run_and_save(Predictor(best_dir), best_dir)
    except Exception as e:
        print(f"\n[warn] behaviour tests failed to run ({e}). Retry:  python evaluate.py {args.run_name}")
    print("\nDone. Launch the app with:  python app.py"
          + ("" if args.run_name == "main" else f" --model {args.run_name}"))
    return report


if __name__ == "__main__":
    main()
