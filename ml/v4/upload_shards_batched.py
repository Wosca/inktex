"""Crash-proof, resumable batched uploader for Modal Volume `inktex-v4-shards`.

Uploads each split in small commits (~500 MB / 6-8 files per `batch_upload`) and skips files whose CONTENT is
already on the remote Modal Volume, avoiding multi-GB retry loops on home uplinks. Tar sizes are block-rounded, so a
rebuilt shard often has the old size: the volume keeps `<split>/.sha256.json` (name -> size + sha256, committed in the
same batch as the files it describes) and a file is skipped only if both match. Files without a remote hash
(uploaded by an older version) fall back to equal size AND remote mtime >= local mtime.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import time
from typing import Any

try:
    import modal
except ImportError:  # only main() needs it; upload_split works with any volume-like object
    modal = None  # type: ignore[assignment]

REMOTE_HASHES = ".sha256.json"  # shard readers use the manifest or shard-*.tar, so they never see it


def _is_not_found(exc: Exception) -> bool:
    return isinstance(exc, FileNotFoundError) or type(exc).__name__ == "NotFoundError"


def local_hashes(files: list[Path], cache_path: Path) -> dict[str, dict[str, Any]]:
    """``name -> {size, mtime_ns, sha256}``, re-hashing only files whose (size, mtime_ns) changed."""
    try:
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cache = {}
    out: dict[str, dict[str, Any]] = {}
    for p in files:
        st = p.stat()
        hit = cache.get(p.name)
        if not hit or (hit["size"], hit["mtime_ns"]) != (st.st_size, st.st_mtime_ns):
            digest = hashlib.sha256()
            with p.open("rb") as f:
                while block := f.read(1 << 22):
                    digest.update(block)
            hit = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": digest.hexdigest()}
        out[p.name] = hit
    if out != cache:
        tmp = cache_path.with_name(cache_path.name + ".tmp")
        tmp.write_text(json.dumps(out), encoding="utf-8")
        os.replace(tmp, cache_path)
    return out


def remote_state(vol: Any, remote_dir: str) -> tuple[dict[str, tuple[int, int]], dict[str, dict[str, Any]]]:
    """``(name -> (size, mtime), name -> {size, sha256})``. Only a missing directory counts as empty; other errors raise."""
    try:
        entries = {Path(e.path).name: (int(e.size), int(e.mtime)) for e in vol.listdir(remote_dir)}
    except Exception as exc:
        if not _is_not_found(exc):
            print(f"[upload] {remote_dir}: listdir failed ({type(exc).__name__}: {exc}); not treating the volume as empty", flush=True)
            raise
        print(f"[upload] {remote_dir}: not on the volume yet", flush=True)
        return {}, {}
    if REMOTE_HASHES not in entries:
        return entries, {}
    try:
        return entries, json.loads(b"".join(vol.read_file(f"{remote_dir.rstrip('/')}/{REMOTE_HASHES}")))
    except ValueError as exc:
        print(f"[upload] {remote_dir}: unreadable {REMOTE_HASHES} ({exc}); falling back to size + mtime", flush=True)
        return entries, {}


def already_uploaded(local: dict[str, Any], remote: tuple[int, int] | None, remote_hash: dict[str, Any] | None) -> bool:
    if remote is None or remote[0] != local["size"]:
        return False
    if remote_hash is not None:
        return remote_hash.get("sha256") == local["sha256"] and remote_hash.get("size") == local["size"]
    return remote[1] >= local["mtime_ns"] / 1e9


def upload_split(vol: modal.Volume, local_dir: Path, remote_dir: str, files_per_batch: int = 6) -> None:
    files = sorted(p for p in local_dir.iterdir() if p.is_file() and not p.name.startswith("."))
    existing, remote_hashes = remote_state(vol, remote_dir)
    # Cached beside the split, not in it: rebuilds hardlink/delete whole split dirs
    hashes = local_hashes(files, local_dir.parent / f".upload_sha256.{local_dir.name}.json")

    todo = [p for p in files if not already_uploaded(hashes[p.name], existing.get(p.name), remote_hashes.get(p.name))]
    todo_names = {p.name for p in todo}
    done_gb = sum(p.stat().st_size for p in files if p.name not in todo_names) / (1024**3)
    todo_gb = sum(p.stat().st_size for p in todo) / (1024**3)
    print(
        f"[upload] {remote_dir}: {len(files)-len(todo)}/{len(files)} already on volume ({done_gb:.2f} GB), "
        f"{len(todo)} remaining ({todo_gb:.2f} GB)",
        flush=True,
    )
    if not todo:
        return

    t0 = time.perf_counter()
    uploaded = 0
    for s in range(0, len(todo), files_per_batch):
        chunk = todo[s : s + files_per_batch]
        mb = sum(p.stat().st_size for p in chunk) / (1024**2)
        new_hashes = {**remote_hashes, **{p.name: {"size": hashes[p.name]["size"], "sha256": hashes[p.name]["sha256"]} for p in chunk}}
        sidecar = json.dumps(new_hashes, indent=0, sort_keys=True).encode("utf-8")
        t_b = time.perf_counter()
        for attempt in range(1, 5):
            try:
                with vol.batch_upload(force=True) as batch:
                    for p in chunk:
                        batch.put_file(str(p), f"{remote_dir.rstrip('/')}/{p.name}")
                    batch.put_file(io.BytesIO(sidecar), f"{remote_dir.rstrip('/')}/{REMOTE_HASHES}")
                remote_hashes = new_hashes
                break
            except Exception as exc:
                print(f"[upload] {remote_dir} batch {s//files_per_batch+1} attempt {attempt} failed: {exc}", flush=True)
                if attempt == 4:
                    raise
                time.sleep(5 * attempt)
        uploaded += len(chunk)
        dt = time.perf_counter() - t_b
        rate = mb / max(dt, 0.1)
        print(
            f"[upload] {remote_dir}: +{len(chunk)} files ({mb:.0f} MB in {dt:.1f}s, {rate:.1f} MB/s) "
            f"[{len(files)-len(todo)+uploaded}/{len(files)}, elapsed {(time.perf_counter()-t0)/60:.1f}m]",
            flush=True,
        )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--shards-dir", type=Path, default=Path(r"E:\math-recogniser-training\v4-shards"))
    p.add_argument("--volume", type=str, default="inktex-v4-shards")
    p.add_argument("--splits", nargs="+", default=["train_realink", "train_online_mw_synth"])
    p.add_argument("--files-per-batch", type=int, default=6)
    args = p.parse_args()

    if modal is None:
        raise SystemExit("modal is not installed in this environment (pip install modal)")
    vol = modal.Volume.from_name(args.volume, create_if_missing=True)
    for split in args.splits:
        local_dir = args.shards_dir / split
        if not local_dir.is_dir():
            raise FileNotFoundError(local_dir)
        upload_split(vol, local_dir, f"/{split}", files_per_batch=args.files_per_batch)
    print("[upload] ALL REQUESTED SPLITS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
