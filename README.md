# Toxicity Detector v3

Six labels (toxic, severe toxic, obscene, threat, insult, identity hate) with calibrated percentages,
word- and sentence-level explanations, CSV batch scoring and a built-in model report.
Defaults are tuned for a 6 GB GPU (RTX 3060 laptop).

## 1. Setup (once)
Python 3.10 - 3.12. In PowerShell, inside the project folder:
```powershell
py -3.12 -m venv .venv
```
```powershell
.venv\Scripts\Activate.ps1
```
```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu124
```
```powershell
pip install -r requirements.txt
```

## 2. Data (once)
Put Jigsaw `train.csv` (or `train.csv.zip`) in `data/`
(Kaggle: jigsaw-toxic-comment-classification-challenge; accept the rules to download).

## 3. Check, then train
```powershell
python check_setup.py
```
```powershell
pytest -q tests
```
```powershell
python train.py --smoke
```
```powershell
python train.py
```
* `--smoke` is a quick 3,000-row check saved in `runs/smoke` (safe to delete). Its scores mean nothing.
* The full run is 3 epochs with early stopping. It is slower than earlier versions (longer windows,
  one extra epoch). Expect several hours; the progress bar shows the real ETA.
* Interrupted for any reason? `python train.py --resume` continues from the last save
  (every 500 optimizer steps and after each epoch), with the original settings.
* Out of GPU memory: close browsers / VS Code, then
  `python train.py --overwrite --batch_size 8` (this restarts the run).
* NaN problems: `--precision fp32`.
* Disk: allow about 3 GB per run (`last.pt` is large; delete it once you are happy with a run).

## 4. Results
Printed at the end and saved in `runs/main/best/`:
* `report/report.html` - per-label precision, recall, F1, specificity, AUC, PR-AUC, confusion matrices,
  ROC / PR curves, threshold and training curves, calibration plot.
* `eval.json` - behaviour tests (profanity, negation, quoting, idioms, obfuscation, sarcasm, threats)
  and identity-term false-positive rate.

Rebuild any time: `python reporting.py`, `python evaluate.py`.

## 5. Run the app
```powershell
python app.py
```
http://127.0.0.1:7860 - tabs for single-text analysis, CSV batch scoring, model report and notes.
`--share` creates a PUBLIC link with no password.

Command line: `python predict.py "some text"` or `python predict.py --file comments.csv --out scored.csv`.

## 6. Experiments (optional)
Each run has its own folder, so nothing gets overwritten. Same seed and `--data` = same val/test split.
```powershell
python train.py --run_name no_aug --no-augment
```
```powershell
python evaluate.py --compare no_aug main
```
More data (train only), e.g. Civil Comments or the Unintended Bias `train.csv`:
```powershell
python train.py --run_name civil --extra_data data\civil_train.csv
```
It needs a text column (`comment_text` or `text`) and toxicity, severe toxicity, obscene, threat, insult
and identity attack columns. Scores are cut at 0.5. Label definitions differ from Jigsaw's, so compare
the reports before keeping it. Other options: `--loss focal|asl`, `--pos_weight_cap 5`, `--epochs`.

## How it works
```
text -> normalise (spaced letters, leetspeak) -> windows -> DeBERTa-v3 -> mix of top 4 layers
     -> residual BiGRU -> one attention per label + max pool + CLS -> 6 logits
     -> per-label calibration -> per-label thresholds
```
Training: layer-wise learning-rate decay, multi-sample dropout, EMA of weights, early stopping,
head+tail truncation. Validation, test and app all use the same sliding-window scoring (max per label).

The behaviour sentences in `eval_cases.py` are never trained on (`augment.py` blocks any 4-word overlap).
If you edit the augmentation after looking at failures, those tests slowly stop being independent, so
add new sentences from time to time.

## Files
```
config.py     settings                   predict.py    inference + explanations
textnorm.py   anti-evasion cleanup       render.py     HTML for the UI
engine.py     windows + scoring          app.py        Gradio app
data.py       loading, extra data        evaluate.py   behaviour + bias tests
augment.py    counterfactual data        eval_cases.py the test sentences
model.py      architecture, losses, EMA  reporting.py  graphs and report.html
metrics.py    thresholds, calibration    check_setup.py
train.py      training                   tests/        offline tests
```

## Limits
Trained on English Wikipedia talk-page comments. Expect weaker results on slang, other languages, coded
language and sarcasm. Use it to assist human moderators, not to replace them. Models trained with
earlier versions of this project cannot be loaded; train again.
