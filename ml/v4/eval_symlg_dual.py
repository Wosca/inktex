"""Official CROHME SymLG ExpRate under BOTH scorers, side by side, on CPU.

  adapter  the pinned 2019 organiser tools + our `crohme_symbols_srt_v1` adapter (`evaluation/crohme.py`), used for every earlier InkTeX score
  fork     the organisers' own 2023 LgEval (gitlab.univ-nantes.fr/crohme/lgeval, commit 7f2c4b66), with none of our normalisation

Reference points on val_crohme (1,358): the ground-truth LaTeX itself scores 1345 (adapter) and 1329 (fork).

  python -m v4.eval_symlg_dual --predictions <baseline.json> <other.json> ... --output-dir <new dir> --datasets val_crohme

The first file is the baseline for paired wins/losses. Test sets are refused unless `--allow-test` is given: run them once, pre-registered.
Predictions shared by several files are converted once. The conversion runs in WSL (pandoc, Perl XML::LibXML, bs4, lxml, numpy); on Linux it
runs directly. The fork is CC BY-NC-SA, so it is downloaded to `--fork-tools` and checked against a pinned digest, not kept in this repo.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import hashlib
import importlib.util
import io
import json
from math import comb
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
from typing import Any, Sequence
import urllib.request
import zipfile

# No numpy/torch or v3/v4 import here: this file also runs under the plain WSL Python
ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

ADAPTER_REVISION = "ee15cdbe02467fd29f386fd554b4bc2185110fcc"
FORK_REVISION = "7f2c4b66e964404f8ae5d1ea1e8676f25b06a54f"
FORK_URL = f"https://gitlab.univ-nantes.fr/crohme/lgeval/-/archive/{FORK_REVISION}/lgeval-{FORK_REVISION}.tar.gz"
FORK_DIGEST = "9c553b8d8f04b67ba853447e9cdd426a391fd9ba0367ddd89dd7398a73d1fab4"
SCORERS = ("adapter", "fork")
TEST_DATASETS = ("CROHME2019_test", "CROHME2023_test")
DATASETS = ("val_crohme", *TEST_DATASETS)
DEFAULT_ARCHIVE = Path(r"E:\math-recogniser-datasets\archives\CROHME23.zip")
DEFAULT_ADAPTER_TOOLS = Path(r"E:\math-recogniser-training\tools\crohme-eval")
DEFAULT_FORK_TOOLS = Path(r"E:\math-recogniser-training\tools\crohme-eval-2023")


# --------------------------------------------------------------------------- Pinned tools


def tree_digest(root: Path) -> str:
    h = hashlib.sha256()
    for path in sorted((p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts), key=lambda p: p.relative_to(root).as_posix()):
        h.update(path.relative_to(root).as_posix().encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def ensure_fork(root: Path) -> None:
    """Put the pinned 2023 tools in `root/lgeval` (their Python imports need that package name) and check their content."""
    package = root / "lgeval"
    if not package.exists():
        print(f"[symlg_dual] Downloading {FORK_URL}", flush=True)
        blob = urllib.request.urlopen(FORK_URL, timeout=60).read()
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp, tarfile.open(fileobj=io.BytesIO(blob)) as tar:
            tar.extractall(tmp, filter="data")
            (extracted,) = Path(tmp).iterdir()
            if tree_digest(extracted) != FORK_DIGEST:
                raise ValueError(f"Downloaded 2023 tools have digest {tree_digest(extracted)}, expected {FORK_DIGEST}")
            extracted.rename(package)
    if tree_digest(package) != FORK_DIGEST:
        raise ValueError(f"{package} differs from the pinned 2023 organiser tools; move it away to download them again")


def check_adapter_tools(root: Path) -> None:
    """Same per-file check as `evaluation/prepare.py`, which put these tools there."""
    for item in json.loads((root / "provenance.json").read_text(encoding="utf-8"))["files"]:
        data = (root / item["path"]).read_bytes()
        if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != item["git_blob_sha1"]:
            raise ValueError(f"{root / item['path']} differs from the pinned organiser tools")


# --------------------------------------------------------------------------- Preparation


def ground_truth_member(dataset: str, identity: str) -> str:
    parts = identity.split("/")
    folder = f"val/{parts[-2]}" if dataset == "val_crohme" else f"test/{dataset}"
    return f"TC11_CROHME23/SymLG/{folder}/{parts[-1]}.lg"


def load_systems(paths: Sequence[Path], datasets: Sequence[str] | None, allow_test: bool, ground_truth: bool) -> dict[str, dict[str, Any]]:
    """-> `{system: {file, sha256, crohme_rules, datasets: {name: {id: latex}}}}`, all systems covering the same equations."""
    systems: dict[str, dict[str, Any]] = {}
    for path in paths:
        blob = path.read_bytes()
        payload = json.loads(blob)
        names = [d for d in DATASETS if d in payload["datasets"] and (not datasets or d in datasets)]
        if datasets and set(names) != set(datasets):
            raise ValueError(f"{path} lacks {sorted(set(datasets) - set(names))}")
        if not names:
            raise ValueError(f"{path} has no CROHME dataset")
        tests = [d for d in names if d in TEST_DATASETS]
        if tests and not allow_test:
            raise ValueError(f"{path} holds {tests}. Test scoring needs --allow-test (or select --datasets val_crohme).")
        name = payload.get("rerank_preset") or path.stem
        if name in systems:
            name = path.stem
        if name in systems:
            raise ValueError(f"Two prediction files are both called {name!r}")
        rows = {d: payload["datasets"][d]["predictions"] for d in names}
        for d in names:
            if len({r["id"] for r in rows[d]}) != len(rows[d]):
                raise ValueError(f"{path} repeats equation ids in {d}")
        if ground_truth and not systems:
            truth = {d: {r["id"]: r["target"] for r in rows[d]} for d in names}
        systems[name] = {
            "file": str(path.resolve()), "sha256": hashlib.sha256(blob).hexdigest(), "checkpoint": payload.get("checkpoint"),
            "crohme_rules": payload.get("crohme_rules"), "datasets": {d: {r["id"]: r["prediction"] for r in rows[d]} for d in names},
        }
    first = next(iter(systems.values()))["datasets"]
    for name, s in systems.items():
        if {d: set(v) for d, v in s["datasets"].items()} != {d: set(v) for d, v in first.items()}:
            raise ValueError(f"{name} does not cover the same equations as the first file")
    if ground_truth:
        systems["ground_truth_latex"] = {"file": None, "sha256": None, "checkpoint": None, "crohme_rules": None, "datasets": truth}
    return systems


def unique_pairs(systems: dict[str, dict[str, Any]], archive_names: set[str]) -> tuple[list[tuple[str, str, str]], dict[str, list[str]]]:
    """Distinct `(dataset, id, latex)` to convert, and the ids per dataset that have no official graph."""
    pairs: dict[tuple[str, str, str], None] = {}
    missing: dict[str, dict[str, None]] = {}
    for s in systems.values():
        for d, preds in s["datasets"].items():
            missing.setdefault(d, {})
            for identity, latex in preds.items():
                if ground_truth_member(d, identity) in archive_names:
                    pairs[(d, identity, latex)] = None
                else:
                    missing[d][identity] = None
    return list(pairs), {d: list(v) for d, v in missing.items()}


def write_shard(directory: Path, items: list[tuple[int, tuple[str, str, str]]], archive: zipfile.ZipFile, adapter_hash: str) -> None:
    """One work folder in the layout `evaluation/crohme.py` reads. Files are named by pair number, so ids cannot clash."""
    data = directory / "pairs"
    for child in ("tex", "ground_truth", "mml", "inkml", "lg", "pred_symlg"):
        (data / child).mkdir(parents=True)
    for number, (dataset, identity, latex) in items:
        (data / "ground_truth" / f"{number:06d}.lg").write_bytes(archive.read(ground_truth_member(dataset, identity)))
        (data / "tex" / f"{number:06d}.txt").write_text(f"$$\n{latex}\n$$\n", encoding="utf-8", newline="\n")
    (directory / "manifest.json").write_text(json.dumps({
        "checkpoint": None, "tool_revision": ADAPTER_REVISION, "counts": {"pairs": len(items)},
        "symbol_normalization": "crohme_symbols_srt_v1", "normalization_sha256": adapter_hash,
    }), encoding="utf-8")


# --------------------------------------------------------------------------- Worker (Linux / WSL)


def failure_reasons(notes: Sequence[dict[str, Any] | None]) -> dict[str, str]:
    """A timeout can be the machine's fault rather than the prediction's, so it stays visible in the report."""
    return {n["id"]: n["stage"] + (" (timeout)" if "timeout_seconds" in n else "") for n in notes if n and n.get("failed")}


def score_fork_shard(work: Path, tools: Path, workers: int) -> dict[str, Any]:
    """The organisers' 2023 steps in their order: pandoc, process_mml (with `norm_mn`), mml2lg.pl, update_nodeTags, LgEval INTER."""
    from bs4 import BeautifulSoup

    from evaluation.crohme import convert_prediction, empty_prediction, render_prediction, tag_prediction

    package, data = tools / "lgeval", work / "pairs"
    sys.path.insert(0, str(tools))
    spec = importlib.util.spec_from_file_location("organiser_process_mml_2023", package / "convert2symLG/process_mml.py")
    organiser = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(organiser)
        from lgeval.src import compareTools
        from lgeval.src.lg import Lg
    compareTools.cmpNodes = compareTools.cmpEdges = compareTools.intersectMetric  # what `evallg.py ... INTER` sets

    failed: dict[str, str] = {}
    with ThreadPoolExecutor(workers) as pool:
        notes = list(pool.map(lambda f: render_prediction(f, data), sorted((data / "tex").glob("*.txt"))))
    for file in sorted((data / "mml").glob("*.mml")):
        try:
            organiser.mmlPath = str(file)  # their functions read these two module globals
            organiser.soup = BeautifulSoup(file.read_text(encoding="utf-8"), "lxml")
            clean = organiser.norm_mn(organiser.remove_unknown_tags(organiser.soup("math")[0]))
            organiser.write_mml(organiser.add_ID(clean), file.name, str(data / "inkml") + os.sep)
        except Exception as error:  # one malformed prediction is one wrong answer, not a failed run
            failed[file.stem] = f"mathml: {error!r}"
    with ThreadPoolExecutor(workers) as pool:
        inkml = [f for f in sorted((data / "inkml").glob("*.inkml")) if f.stem not in failed]
        notes += pool.map(lambda f: convert_prediction(f, data, package, "none"), inkml)
        notes += pool.map(lambda f: tag_prediction(f, data, package), sorted((data / "lg").glob("*.lg")))
    failed.update(failure_reasons(notes))

    rows, invalid = [], []
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        for target in sorted((data / "ground_truth").glob("*.lg")):
            predicted = data / "pred_symlg" / target.name
            if target.stem in failed or not predicted.exists() or not predicted.read_text(encoding="utf-8").strip():
                failed.setdefault(target.stem, "no graph")
                empty_prediction(data, target.stem, "conversion failed")
            output_graph, target_graph = Lg(str(predicted)), Lg(str(target))
            if target_graph.error:
                invalid.append(target.stem)
                continue
            output_graph.labelMissingEdges()
            target_graph.labelMissingEdges()
            metrics = dict(output_graph.compare(target_graph)[0])
            rows.append({"id": target.stem, "label_graph_errors": metrics["D_B"], "correct_structure": metrics["hasCorrectStructure"]})
    return {"per_equation": rows, "invalid_official_graphs": invalid, "failed": failed}


def run_worker(scorer: str, work: Path, tools: Path, workers: int) -> None:
    """Score one shard in a temporary Linux folder (small files on /mnt/... are slow), then write `<scorer>.json` next to it."""
    with tempfile.TemporaryDirectory(prefix="symlg_dual_") as tmp:
        local, local_tools = Path(tmp) / "work", Path(tmp) / "tools"
        shutil.copytree(work, local)
        shutil.copytree(tools, local_tools, ignore=shutil.ignore_patterns("__pycache__", ".git*"))
        if scorer == "adapter":
            subprocess.run([sys.executable, "-W", "ignore", str(ML_ROOT / "evaluation/crohme.py"), "--tools", str(local_tools), "--work", str(local),
                            "--workers", str(workers)], check=True, stdout=subprocess.DEVNULL)
            result = json.loads((local / "official_results.json").read_text(encoding="utf-8"))["datasets"]["pairs"]
            result["failed"] = {**dict.fromkeys(result["missing_conversions"], "no graph"), **failure_reasons(result["conversion_warnings"])}
        else:
            result = score_fork_shard(local, local_tools, workers)
    keep = ("per_equation", "invalid_official_graphs", "failed")
    (work / f"{scorer}.json").write_text(json.dumps({k: result[k] for k in keep}), encoding="utf-8")


def linux_path(path: Path) -> str:
    path = path.resolve()
    return f"/mnt/{path.drive[0].lower()}{path.as_posix()[2:]}" if path.drive else path.as_posix()


def launch_worker(scorer: str, work: Path, tools: Path, workers: int, distro: str) -> None:
    # The limit runs inside Linux: killing `wsl.exe` from Windows would leave the worker running
    command = ["timeout", "3600", "nice", "-n", "19", "env", "PYTHONDONTWRITEBYTECODE=1", "PYTHONWARNINGS=ignore", "python3", linux_path(Path(__file__)),
               "--worker", scorer, linux_path(work), linux_path(tools), str(workers)]
    if os.name == "nt":
        command = ["wsl", "-d", distro, "--exec", *command]
    done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if done.returncode or not (work / f"{scorer}.json").exists():
        raise RuntimeError(f"{scorer} scorer failed on {work}:\n{(done.stdout + done.stderr)[-3000:]}")


# --------------------------------------------------------------------------- Report


def mcnemar_p(wins: int, losses: int) -> float:
    n = wins + losses
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n) if n else 1.0


def summarise(systems: dict[str, dict[str, Any]], results: dict[str, dict[tuple[str, str, str], dict[str, Any]]],
              failures: dict[str, dict[tuple[str, str, str], str]], missing: dict[str, list[str]]) -> dict[str, Any]:
    """`results[scorer][pair]` is the scorer row, or absent when the official graph is missing or invalid -> per dataset, system, scorer."""
    report: dict[str, Any] = {}
    names = list(systems)
    for d in systems[names[0]]["datasets"]:
        report[d] = {"equations": len(systems[names[0]]["datasets"][d]), "missing_official_graphs": missing.get(d, []),
                     "invalid_official_graphs": {}, "systems": {}}
        for name in names:
            entry = report[d]["systems"][name] = {}
            for scorer in results:
                errors, failed, structure = {}, {}, 0
                for identity, latex in systems[name]["datasets"][d].items():
                    row = results[scorer].get((d, identity, latex))
                    if row is not None:
                        errors[identity] = row["label_graph_errors"]
                        structure += bool(row["correct_structure"])
                    if (d, identity, latex) in failures[scorer]:
                        failed[identity] = failures[scorer][(d, identity, latex)]
                excluded = [i for i in systems[name]["datasets"][d] if i not in errors and i not in set(missing.get(d, []))]
                if report[d]["invalid_official_graphs"].setdefault(scorer, excluded) != excluded:
                    raise RuntimeError(f"{scorer}: the systems were scored on different equations of {d}")
                n = len(errors)
                counts = [sum(e <= k for e in errors.values()) for k in range(3)]
                res = entry[scorer] = {"scorable": n, "correct": counts[0], "exprate": counts[0] / n if n else 0.0,
                                       "correct_with_0_to_2_errors": counts, "correct_structure": structure, "failed_conversions": failed, "errors_by_id": errors}
                if name != names[0] and systems[name]["file"]:
                    base = report[d]["systems"][names[0]][scorer]["errors_by_id"]
                    wins = sum(errors[i] == 0 and base[i] != 0 for i in errors)
                    losses = sum(errors[i] != 0 and base[i] == 0 for i in errors)
                    res["vs_first"] = {"wins": wins, "losses": losses, "p": mcnemar_p(wins, losses)}
    return report


def markdown(report: dict[str, Any]) -> str:
    lines = []
    for d, data in report.items():
        invalid = ", ".join(f"{len(v)} by the {k} scorer" for k, v in data["invalid_official_graphs"].items())
        lines += [f"### {d} ({data['equations']} equations)", "",
                  f"Not scorable: {len(data['missing_official_graphs'])} without an official graph; official graph rejected: {invalid}.", "",
                  "| System | Scorer | ExpRate | <=1 | <=2 | Structure | W/L vs first | Failed conversions |",
                  "|---|---|---|---|---|---|---|---|"]
        timeouts = 0
        for name, entry in data["systems"].items():
            for scorer, r in entry.items():
                n, c, v = r["scorable"], r["correct_with_0_to_2_errors"], r.get("vs_first")
                rate = lambda x: f"{100 * x / n:.2f}%" if n else "-"  # noqa: E731
                paired = f"{v['wins']}/{v['losses']} (p={v['p']:.2g})" if v else "-"
                lines.append(f"| {name} | {scorer} | **{c[0]}/{n} = {rate(c[0])}** | {rate(c[1])} | {rate(c[2])} | {rate(r['correct_structure'])} "
                             f"| {paired} | {len(r['failed_conversions'])} |")
                timeouts += sum("timeout" in reason for reason in r["failed_conversions"].values())
        if timeouts:
            lines += ["", f"**WARNING: {timeouts} conversions timed out and count as wrong. See `failed_conversions` in report.json.**"]
        lines.append("")
    return "\n".join(lines)


def git_state() -> dict[str, Any]:
    def run(*args: str) -> str | None:
        done = subprocess.run(["git", "-C", str(ML_ROOT), *args], capture_output=True, text=True)
        return done.stdout.strip() if done.returncode == 0 else None

    return {"commit": run("rev-parse", "HEAD"), "uncommitted_changes": bool(run("status", "--porcelain", "--", "."))}


def main(argv: Sequence[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--worker"]:
        scorer, work, tools, workers = argv[1:]
        return run_worker(scorer, Path(work), Path(tools), int(workers))

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--predictions", type=Path, nargs="+", required=True, help="prediction JSONs; the first is the paired baseline")
    p.add_argument("--output-dir", type=Path, required=True, help="new folder for report.json, report.md and the work files")
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=None, help="default: every CROHME dataset in the files")
    p.add_argument("--allow-test", action="store_true", help="permit CROHME 2019/2023 test scoring")
    p.add_argument("--ground-truth-check", action="store_true", help="also score the label LaTeX itself (how much the conversion loses)")
    p.add_argument("--jobs", type=int, default=3, help="shards per scorer; both scorers run at once")
    p.add_argument("--workers", type=int, default=2, help="threads per shard")
    p.add_argument("--distro", default="Ubuntu")
    p.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    p.add_argument("--adapter-tools", type=Path, default=DEFAULT_ADAPTER_TOOLS)
    p.add_argument("--fork-tools", type=Path, default=DEFAULT_FORK_TOOLS)
    args = p.parse_args(argv)
    if args.output_dir.exists():
        p.error(f"{args.output_dir} already exists")
    try:
        systems = load_systems(args.predictions, args.datasets, args.allow_test, args.ground_truth_check)
    except ValueError as e:
        p.error(str(e))
    ensure_fork(args.fork_tools)
    check_adapter_tools(args.adapter_tools)

    adapter_hash = hashlib.sha256((ML_ROOT / "training/mathml_symbols.py").read_bytes()).hexdigest()
    with zipfile.ZipFile(args.archive) as archive:
        pairs, missing = unique_pairs(systems, set(archive.namelist()))
        shards = [args.output_dir / "work" / f"shard{s}" for s in range(min(max(args.jobs, 1), len(pairs)))]
        for s, shard in enumerate(shards):
            write_shard(shard, list(enumerate(pairs))[s :: len(shards)], archive, adapter_hash)
    print(f"[symlg_dual] {len(systems)} systems, {len(pairs)} unique predictions, {len(shards)} shards x {len(SCORERS)} scorers", flush=True)

    tools = {"adapter": args.adapter_tools, "fork": args.fork_tools}
    with ThreadPoolExecutor(len(shards) * len(SCORERS)) as pool:
        for job in [pool.submit(launch_worker, sc, sh, tools[sc], args.workers, args.distro) for sh in shards for sc in SCORERS]:
            job.result()
    results: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = {sc: {} for sc in SCORERS}
    failures: dict[str, dict[tuple[str, str, str], str]] = {sc: {} for sc in SCORERS}
    for sc in SCORERS:
        blobs = [json.loads((sh / f"{sc}.json").read_text(encoding="utf-8")) for sh in shards]
        for blob in blobs:
            results[sc].update({pairs[int(r["id"])]: r for r in blob["per_equation"]})
            failures[sc].update({pairs[int(k)]: reason for k, reason in blob["failed"].items()})
        if len(results[sc]) + sum(len(b["invalid_official_graphs"]) for b in blobs) != len(pairs):
            raise RuntimeError(f"The {sc} scorer lost predictions: {len(results[sc])} of {len(pairs)} scored")

    report = summarise(systems, results, failures, missing)
    text = markdown(report)
    (args.output_dir / "report.json").write_text(json.dumps({
        "format": "inktex-symlg-dual-v1", "git": git_state(), "adapter_revision": ADAPTER_REVISION, "fork_revision": FORK_REVISION,
        "normalization_sha256": adapter_hash, "systems": {n: {k: v for k, v in s.items() if k != "datasets"} for n, s in systems.items()},
        "datasets": report,
    }, indent=1), encoding="utf-8")
    (args.output_dir / "report.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
