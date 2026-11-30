"""Checks Python, packages, GPU and data before you train:    python check_setup.py"""
import importlib
import sys

OK, BAD = "  [ok]  ", "  [!!]  "


def main():
    problems = 0

    def report(good, message):
        nonlocal problems
        problems += not good
        print((OK if good else BAD) + message)

    report((3, 10) <= sys.version_info[:2] <= (3, 12),
           f"Python {sys.version.split()[0]} (need 3.10 - 3.12)")
    for name in ["torch", "transformers", "tokenizers", "sentencepiece", "google.protobuf", "sklearn",
                 "pandas", "numpy", "matplotlib", "gradio", "tqdm", "pytest"]:
        try:
            mod = importlib.import_module(name)
            report(True, f"{name} {getattr(mod, '__version__', '')}")
        except Exception as exc:
            report(False, f"{name} not usable: {exc}")
    try:
        import torch
        import transformers
        version = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
        if int(transformers.__version__.split(".")[0]) >= 5 and version < (2, 6):
            report(False, f"torch {torch.__version__} is too old for transformers {transformers.__version__} "
                          "(cannot load .bin model weights). Upgrade:  pip install -U torch "
                          "--index-url https://download.pytorch.org/whl/cu124")
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            report(True, f"GPU {torch.cuda.get_device_name(0)}: {free / 1e9:.1f} of {total / 1e9:.1f} GB free")
            if free / 1e9 < 4:
                print("        close browsers / VS Code / chat apps before training")
        else:
            report(False, "CUDA not available: install the CUDA build of PyTorch (see README)")
    except Exception as exc:
        report(False, f"GPU check failed: {exc}")
    try:
        import config as C
        from data import load_frame
        df = load_frame()
        counts = ", ".join(f"{l}={int(df[l].sum())}" for l in C.LABELS)
        report(True, f"training data: {len(df):,} rows ({counts})")
    except Exception as exc:
        report(False, str(exc))
    print("\nAll good. Next:  pytest -q tests" if not problems else f"\n{problems} problem(s) to fix first.")
    return problems


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
