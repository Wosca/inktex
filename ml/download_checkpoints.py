"""Download verified InkTeX model checkpoints and iPad ONNX bundles from GitHub Releases (zero extra deps)."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import urllib.request
import zipfile

REPO = "Wosca/inktex"

ARTIFACTS: dict[str, dict[str, str]] = {
    "v4": {
        "tag": "v0.7.0-inktex-v4",
        "filename": "inktex_v4_release.pt",
        "sha256": "6e98e1e5def3d5c90d85e1a8553c1992ecc88e5614fbc7b68886462c91a2da52",
        "description": "InkTeX v4 (190.6M ConvNeXt-V2 Base) Stage B+C Top-3 Soup bimodal PyTorch checkpoint (727.2 MB, CC BY-NC-SA 4.0)",
    },
    "v4-mini": {
        "tag": "v0.8.0-inktex-v4-mini",
        "filename": "inktex_v4_mini_release.pt",
        "sha256": "f8bb7804db665ce5a85552c4746005f2c8f470eaf7821779bbc5ba4f9db72bdc",
        "description": "InkTeX v4-Mini (84.4M ConvNeXt-V2 Nano) 2-teacher distilled bimodal PyTorch checkpoint (322.8 MB, CC BY-NC-SA 4.0)",
    },
    "v4-mini-lm": {
        "tag": "v0.8.0-inktex-v4-mini",
        "filename": "inktex_v4_mini_latex_prior.pt",
        "sha256": "f090c0f66e3ca4f77059f3b2e4ac6b75f19a015cdfe2d21ee3b4529e45338740",
        "description": "InkTeX v4-Mini Bidirectional LaTeX Prior (8.2M) distilled PyTorch checkpoint (35.1 MB, CC BY-NC-SA 4.0)",
    },
    "v4-mini-onnx-fp16": {
        "tag": "v0.8.0-inktex-v4-mini",
        "filename": "inktex-v4-mini-onnx-fp16.zip",
        "sha256": "275dd25e93d16a8fa573d0849a86d366824f3903f2bf30fed096ae2bdfac6a04",
        "description": "InkTeX v4-Mini + Tiny LM FP16 ONNX bundle (162.4 MB zip / 185 MB unzipped, CC BY-NC-SA 4.0)",
    },
    "v4-mini-onnx-int8": {
        "tag": "v0.8.0-inktex-v4-mini",
        "filename": "inktex-v4-mini-onnx-int8.zip",
        "sha256": "fc4b95b49ff613b8cc383b80b2db237a8e705ef53eac3c4c307fd781788718a2",
        "description": "InkTeX v4-Mini + Tiny LM INT8 ONNX bundle (124.7 MB zip / 142 MB unzipped, CC BY-NC-SA 4.0)",
    },
    "v4-lm": {
        "tag": "v0.7.0-inktex-v4",
        "filename": "inktex_v4_latex_prior.pt",
        "sha256": "89d1c42002299ad6c731b9520888e728d8b499245fb990279fe618c5663bcdfa",
        "description": "InkTeX v4 Bidirectional LaTeX Prior (32.5M) PyTorch checkpoint (123.0 MB, CC BY-NC-SA 4.0)",
    },
    "coordinator-v2": {
        "tag": "v0.7.0-inktex-v4",
        "filename": "inktex_v4_page_coordinator.pt",
        "sha256": "dd8bc472fafb5cee6a161692ca0b754ad15111443a97b29ae741aaf37677f907",
        "description": "InkTeX Page Coordinator v2 (30.9M bimodal, final EMA step 20k) PyTorch checkpoint (118.1 MB, CC BY-NC-SA 4.0)",
    },
    "coordinator-v2-onnx-fp16": {
        "tag": "v0.7.0-inktex-v4",
        "filename": "inktex-coordinator-v2-onnx-fp16.zip",
        "sha256": "4d3b4110c60b0917faa3f1ce9ee3549078fe541ca376461079e178d7584ed055",
        "description": "InkTeX Page Coordinator v2 FP16 ONNX bundle for Full Page mode (55.9 MB zip / 64 MB unzipped, CC BY-NC-SA 4.0)",
    },
    "v4-onnx-fp16": {
        "tag": "v0.7.0-inktex-v4",
        "filename": "inktex-v4-onnx-fp16.zip",
        "sha256": "6fbcbe5afdb1db1ef882b103c9883901e6af2e9980a99f5ee20e3af46f34589c",
        "description": "InkTeX v4 + LaTeX Prior FP16 ONNX bundle (382.9 MB zip / 436 MB unzipped, CC BY-NC-SA 4.0)",
    },
    "v4-onnx-int8": {
        "tag": "v0.7.0-inktex-v4",
        "filename": "inktex-v4-onnx-int8.zip",
        "sha256": "19c179a50f94a5a4a15732f1e12e5197a3c691de5fb846ad39c2d3d46f4c3fdd",
        "description": "InkTeX v4 + LaTeX Prior INT8 ONNX bundle (205.4 MB zip / 236 MB unzipped, CC BY-NC-SA 4.0)",
    },
    "v3": {
        "tag": "v0.6.0-inktex-v3",
        "filename": "inktex_v3_release.pt",
        "sha256": "0ca2fbd8ff586e84a95548c57a9b9e04330ebf12f07a72a73f2b98e1f0f1b5a5",
        "description": "InkTeX v3 (130M) Stage C Top-3 Soup bimodal PyTorch checkpoint (497.9 MB)",
    },
    "v2": {
        "tag": "v0.2.0-models",
        "filename": "inktex_v2_release.pt",
        "sha256": "58445f26faeb02187df72786afafca6fee7e344e71b050b8d7834ea21ee5e20a",
        "description": "InkTeX v2 Stage C Soup + Tier 1 WriterStyleEncoder PyTorch checkpoint (375.7 MB)",
    },
    "ipad-v2": {
        "tag": "v0.2.0-models",
        "filename": "inktex-v2-ipad-bundle-fp16.zip",
        "sha256": "062f72cf8fcfa69c4890bf177495873178840bab2a0f25017f7063159c1720f3",
        "description": "InkTeX v2 5-graph FP16 ONNX bundle for iPadOS (173.0 MB zip / 199 MB unzipped)",
    },
    "inkforge-v2": {
        "tag": "v0.3.0-inkforge",
        "filename": "inkforge_v2_release.pt",
        "sha256": "2cdda54c73ac535d10c6f2ab33a0eedef0916ee6c2473fa1e6001c206fc36b57",
        "description": "InkForge v2 (62.7M Stage 2.5 v2 STaR+DPO) handwritten math stroke generator checkpoint (239.3 MB)",
    },
    "inkforge-v2-styles": {
        "tag": "v0.3.0-inkforge",
        "filename": "inkforge_v2_writer_styles.npz",
        "sha256": "d1615c7e7719085dcbe06074f05238827105dc89c83c9cc7e4620c25c9a1c331",
        "description": "InkForge v2 658-writer real-human style latent bank (52 KB)",
    },
    "inkforge-v3": {
        "tag": "v0.4.0-inkforge",
        "filename": "inkforge_v3_release.pt",
        "sha256": "95cdec929638a22157b2a57a607178a462c1682370ebe64dcd19e6c6e322d8ee",
        "description": "InkForge v3 (75.3M split-2D attention, STaR+DPO polished) handwritten math stroke generator checkpoint (287.4 MB)",
    },
    "inkforge-v3-styles": {
        "tag": "v0.4.0-inkforge",
        "filename": "inkforge_v3_writer_styles.npz",
        "sha256": "e838340bf9d65ab7e71ecfa42d722bcbf14b2f34502737d66ba68fbea4b096c9",
        "description": "InkForge v3 658-writer real-human style latent bank (39 KB)",
    },
    "inkforge-timing": {
        "tag": "v0.5.0-inkforge-timing",
        "filename": "inkforge_timing.pt",
        "sha256": "76d1f917bc5bcb56f09b792b533d29e498480022525ecfaa182d53902d9aef87",
        "description": "InkForge learned pen-timing model (1.9M params, trained on MathWriting timestamps) (7.3 MB)",
    },
    "v1": {
        "tag": "v0.1.0-models",
        "filename": "inktex-75m-stage26-best.pt",
        "sha256": "d55df173d3d40205fea272fb4f874cbb7bd7cadf4587af91f09dd7d03b871528",
        "description": "Legacy InkTeX v1 Stage 2.6 PyTorch checkpoint (319.9 MB)",
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def download(out_dir: Path, *, artifact: str = "v2", extract_zip: bool = True) -> Path:
    spec = ARTIFACTS[artifact]
    tag = spec["tag"]
    filename = spec["filename"]
    expected_sha = spec["sha256"]

    dest = out_dir / filename
    out_dir.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        actual = sha256_file(dest)
        if actual == expected_sha:
            print(f"[ok] {dest} already exists and matches SHA-256")
            return _maybe_extract(dest, out_dir, extract_zip)
        print(f"[re-downloading] {dest} checksum mismatch ({actual[:12]} != {expected_sha[:12]})")

    url = f"https://github.com/{REPO}/releases/download/{tag}/{filename}"
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url} -> {dest}")

    def progress(blocks: int, block_size: int, total: int) -> None:
        if total > 0:
            pct = min(100.0, blocks * block_size * 100.0 / total)
            mb = blocks * block_size / (1024 * 1024)
            tot_mb = total / (1024 * 1024)
            print(f"\r  {mb:6.1f} / {tot_mb:6.1f} MB ({pct:5.1f}%)", end="", flush=True)

    try:
        urllib.request.urlretrieve(url, tmp, reporthook=progress)
        print()
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        raise SystemExit(
            f"Download failed ({exc}). You can also fetch via GitHub CLI:\n"
            f"  gh release download {tag} -R {REPO} -p {filename} -D {out_dir}"
        ) from exc

    actual = sha256_file(tmp)
    if actual != expected_sha:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"SHA-256 mismatch for {filename}: got {actual}, expected {expected_sha}")
    tmp.replace(dest)
    print(f"[verified] {dest} (sha256={actual[:16]}...)")
    return _maybe_extract(dest, out_dir, extract_zip)


def _maybe_extract(path: Path, out_dir: Path, extract_zip: bool) -> Path:
    if extract_zip and path.suffix.lower() == ".zip":
        print(f"Extracting {path} -> {out_dir}")
        with zipfile.ZipFile(path, "r") as zf:
            zf.extractall(out_dir)
        for candidate in (out_dir / path.stem, out_dir / "ipad-bundle-v2"):
            if candidate.is_dir():
                print(f"[ready] {candidate}")
                return candidate
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=tuple(ARTIFACTS.keys()),
        default="v4",
        help="Artifact to download: " + ", ".join(ARTIFACTS),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "checkpoints",
        help="Destination folder (default: <repo>/checkpoints)",
    )
    parser.add_argument(
        "--no-extract",
        action="store_true",
        help="Keep .zip archives compressed instead of extracting automatically",
    )
    args = parser.parse_args()
    download(args.output_dir, artifact=args.model, extract_zip=not args.no_extract)


if __name__ == "__main__":
    main()
