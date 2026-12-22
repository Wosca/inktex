"""Bundle the page coordinator for Colab: code + ink bank + IAMonDo train/val, and the notebook that runs it.

    python -m v4.coordinator.pack_colab --out E:/math-recogniser-training/inktex_v4/phase6_coordinator/colab

The IAMonDo test split is never included. IAMonDo is research data: keep the zip on a private Drive.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import zipfile

ML_ROOT = Path(__file__).resolve().parents[2]
DATA = Path(r"E:\math-recogniser-training\inktex_v4\phase6_coordinator\data")
CODE = ("__init__", "schema", "pages", "grouping", "model", "ink_bank", "pagegen", "bimodal", "train_bimodal_page")
BUNDLE = "page_coordinator_bundle.zip"

INTRO = f"""# InkTeX page coordinator (about 30M, bimodal)

1. Upload `{BUNDLE}` to the `inktex_page` folder in **My Drive**.
2. Choose a **GPU** runtime (L4 or A100 if you have them, T4 works), then **Runtime > Run all**.

Checkpoints go to Drive every 1,000 steps. After a disconnect, run all cells again and training continues."""

CELLS = [
    f"""from google.colab import drive
drive.mount('/content/drive')
import os, zipfile, torch
ROOT = '/content/drive/MyDrive/inktex_page'
assert torch.cuda.is_available(), 'Pick a GPU runtime first'
print(torch.cuda.get_device_name(0), 'CPU cores:', os.cpu_count())
if not os.path.isdir('/content/page/data'):
    zipfile.ZipFile(f'{{ROOT}}/{BUNDLE}').extractall('/content/page')
!pip -q install "timm==1.0.31\"""",
    """RUN = f'{ROOT}/bimodal_30m_v2'
!cd /content/page && python -m v4.coordinator.train_bimodal_page --data data --out "{RUN}" --steps STEPS --batch 8""",
    """import json
rows = [json.loads(l) for l in open(f'{RUN}/metrics.jsonl')]
best = max(rows, key=lambda r: r['select'])
print('best step', best['step'])
for name in ('real', 'real_stroke_only', 'didi', 'synth'):
    print(name, {k: (v['group_recall'], v['group_precision']) for k, v in best[name]['classes'].items()})
print('relations on real diagrams', best['didi']['relation_f1'])""",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=30000)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.out / BUNDLE, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(ML_ROOT / "v4/__init__.py", "v4/__init__.py")
        for m in CODE:
            z.write(ML_ROOT / f"v4/coordinator/{m}.py", f"v4/coordinator/{m}.py")
        for f in ("ink_bank_v1.npz", "iamondo/train.npz", "iamondo/val.npz", "didi/didi_train.npz", "didi/didi_val.npz"):
            z.write(DATA / f, f"data/{f}")
    lines = lambda s: s.splitlines(keepends=True)  # noqa: E731
    cells = [{"cell_type": "markdown", "metadata": {}, "source": lines(INTRO)}]
    cells += [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": lines(c.replace("STEPS", str(args.steps)))} for c in CELLS]
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"name": "InkTeX page coordinator"},
                                       "kernelspec": {"display_name": "Python 3", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i}"
    text = json.dumps(nb, indent=1)
    (args.out / "page_coordinator.ipynb").write_text(text, encoding="utf-8")
    (ML_ROOT / "colab/page_coordinator.ipynb").write_text(text, encoding="utf-8")
    print(args.out, f"{(args.out / BUNDLE).stat().st_size / 2**20:.0f} MB")


if __name__ == "__main__":
    main()
