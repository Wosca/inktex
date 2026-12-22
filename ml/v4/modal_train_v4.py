"""Phase 4 Modal H100/A100-80GB Runner for InkTeX v4 (`v3.train_v3` on surgically de-poisoned `v4-shards`).

Uses two persistent Modal Volumes so uploads are one-time & crash recovery is instant:
  - `inktex-v4-shards`  mounted at `/data/v4-shards`
  - `inktex-v4-runs`    mounted at `/runs` (stores `init_ckpts/` + `stage_b0/`, `stage_b/`, `stage_c/`, `eval/`)

Usage (from `C:\\Users\\oscar\\Home\\Github\\inktex\\ml`):
  1. Upload shards + init checkpoint once:
       modal volume create inktex-v4-shards
       modal volume create inktex-v4-runs
       modal volume put inktex-v4-shards E:/math-recogniser-training/v4-shards /
       modal volume put inktex-v4-runs E:/math-recogniser-training/inktex_v3/stage_c/soup_top3.pt /init/soup_top3.pt
  2. Run Stage B0 -> Stage B -> Stage C on H100 (80 GB):
       modal run v4/modal_train_v4.py --stage b0 --gpu H100
       modal run v4/modal_train_v4.py --stage b  --gpu H100
       modal run v4/modal_train_v4.py --stage c  --gpu H100
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import modal

APP_NAME = "inktex-v4-train"
ML_LOCAL_DIR = Path(__file__).resolve().parents[1]

app = modal.App(APP_NAME)
shards_vol = modal.Volume.from_name("inktex-v4-shards", create_if_missing=True)
runs_vol = modal.Volume.from_name("inktex-v4-runs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        # Exact pin (= the local venv): the vision backbone is a timm module, so its forward maths, state_dict keys and the
        # stages_* / grad_checkpointing attributes model_v3 pokes all follow the timm version; checkpoints move both ways.
        "timm==1.0.31",
        "pyyaml>=6.0",
        "pillow>=10.0",
        "numpy>=1.26",
        "scipy>=1.13",
        "huggingface_hub>=0.25",
    )
    .add_local_dir(
        str(ML_LOCAL_DIR),
        remote_path="/workspace/ml",
        ignore=[
            "**/__pycache__/**",
            "**/.venv/**",
            "**/.pytest_cache/**",
            "**/*.pt",
            "**/*.pth",
            "**/*.npy",
            "**/*.tar",
            "**/*.jsonl",
        ],
    )
)


def _run_stage_impl(
    stage: str,
    run_name: str,
    config_rel: str,
    init_rel: str | None,
    resume: bool,
) -> dict[str, str]:
    import os
    import threading

    env = dict(os.environ)
    env["PYTHONPATH"] = "/workspace/ml"
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_HOME"] = "/runs/hf_cache"
    Path("/runs/hf_cache").mkdir(parents=True, exist_ok=True)

    shards_dir = Path("/data/v4-shards")
    out_dir = Path("/runs") / run_name / f"stage_{stage}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = Path("/workspace/ml") / config_rel

    cmd = [
        sys.executable,
        "-m",
        "v3.train_v3",
        "--config",
        str(cfg_path),
        "--shards",
        str(shards_dir),
        "--output",
        str(out_dir),
    ]
    recovery_pt = out_dir / "recovery.pt"
    if resume and recovery_pt.is_file():
        cmd.extend(["--resume", str(recovery_pt)])
    elif init_rel:
        init_path = Path("/runs") / init_rel
        if not init_path.is_file():
            raise FileNotFoundError(f"Missing init checkpoint on runs_vol: {init_path}")
        cmd.extend(["--init-from", str(init_path)])

    stop_evt = threading.Event()

    def _periodic_commit() -> None:
        while not stop_evt.wait(600.0):
            try:
                runs_vol.commit()
            except Exception as exc:
                print(f"[modal-v4] periodic commit warning: {exc}", flush=True)

    committer = threading.Thread(target=_periodic_commit, daemon=True)
    committer.start()
    try:
        print(f"[modal-v4] Executing: {' '.join(cmd)}", flush=True)
        proc = subprocess.run(cmd, cwd="/workspace/ml", env=env, check=False)
    finally:
        stop_evt.set()
        committer.join(timeout=5.0)
        runs_vol.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"train_v3 stage={stage} exited with code {proc.returncode}")
    return {"stage": stage, "out_dir": str(out_dir), "status": "ok"}


@app.function(
    image=image,
    gpu="H100",
    cpu=12,
    memory=49152,
    timeout=6 * 3600,
    volumes={"/data/v4-shards": shards_vol, "/runs": runs_vol},
)
def train_h100(stage: str, run_name: str, config_rel: str, init_rel: str | None, resume: bool = True) -> dict[str, str]:
    return _run_stage_impl(stage, run_name, config_rel, init_rel, resume)


@app.function(
    image=image,
    gpu="A100-80GB",
    cpu=10,
    memory=49152,
    timeout=6 * 3600,
    volumes={"/data/v4-shards": shards_vol, "/runs": runs_vol},
)
def train_a100_80gb(stage: str, run_name: str, config_rel: str, init_rel: str | None, resume: bool = True) -> dict[str, str]:
    return _run_stage_impl(stage, run_name, config_rel, init_rel, resume)


@app.local_entrypoint()
def main(
    stage: str = "b0",
    run_name: str = "v4_base170m",
    gpu: str = "H100",
    init_rel: str = "",
    resume: bool = True,
) -> None:
    stage_defaults = {
        "b0": ("configs/v4_base170m_stage_b0_vision.yaml", "init/soup_top3.pt"),
        "b": ("configs/v4_base170m_stage_b_bimodal.yaml", f"{run_name}/stage_b0/best.pt"),
        "c": ("configs/v4_base170m_stage_c_human.yaml", f"{run_name}/stage_b/best.pt"),
    }
    if stage not in stage_defaults:
        raise ValueError(f"Unknown stage {stage!r}; choose from {tuple(stage_defaults)}")
    cfg_rel, def_init = stage_defaults[stage]
    eff_init = init_rel or def_init
    fn = train_h100 if gpu.upper() == "H100" else train_a100_80gb
    res = fn.remote(stage=stage, run_name=run_name, config_rel=cfg_rel, init_rel=eff_init, resume=resume)
    print(f"[modal-v4] Completed: {res}", flush=True)
