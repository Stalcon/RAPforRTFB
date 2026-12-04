"""Time GPU UMA relaxation, DFT geometry optimization, and DFT single points."""

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import mkdtemp
from time import perf_counter


REPO = Path(__file__).resolve().parents[2]
STAGE_COMMAND = """
import sys
from core import backend
from core.cli import main

if sys.argv[1] == "uma":
    backend.get_uma_device()
else:
    backend.get_dft_module()
raise SystemExit(main(sys.argv[1:]))
"""


def run_stage(stage, python, options, environment, workspace, rows):
    log = workspace / f"{stage}.log"
    print(f"Starting {stage} for {len(rows)} states. Log: {log}", flush=True)
    started = perf_counter()
    with log.open("w", encoding="utf-8") as stream:
        completed = subprocess.run(
            [str(python), "-u", "-c", STAGE_COMMAND, stage, *options],
            env=environment, stdout=stream, stderr=subprocess.STDOUT, check=False,
        )
    seconds = perf_counter() - started
    passed = []
    for row in rows:
        status = workspace / "calcs" / stage / row["id"] / row["state"] / "status.json"
        if status.is_file() and json.loads(status.read_text())["status"] == "complete":
            passed.append(row)
    result = {
        "seconds": seconds, "attempted": len(rows), "completed": len(passed),
        "returncode": completed.returncode, "log": str(log),
    }
    print(f"{stage}: {seconds:.1f} s, {len(passed)}/{len(rows)} states complete", flush=True)
    return passed, result


def prepare_orop(dataset, library):
    from rdkit import Chem

    from core.prep.build import check_stereo, write_monomer
    from core.prep.screen import RedoxMonomer

    seen = set()
    rows = []
    with dataset.open(newline="", encoding="utf-8-sig") as stream:
        records = sorted(csv.DictReader(stream), key=lambda row: row["LHS Id"])
    for record in records:
        smiles = record["LHS Compound"]
        source_id = record["LHS Id"]
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise ValueError(f"OROP {source_id}: invalid LHS SMILES")
        canonical = Chem.MolToSmiles(molecule)
        if canonical in seen or check_stereo(molecule):
            continue
        seen.add(canonical)
        charge = Chem.GetFormalCharge(molecule)
        multiplicity = 1 + sum(atom.GetNumRadicalElectrons() for atom in molecule.GetAtoms())
        monomer = RedoxMonomer(canonical, canonical, ["orop"], ["orop"], "none", source_id)
        monomer.initialize_states([charge], {charge: multiplicity})
        rows.extend(write_monomer(monomer, top_k=1, library=library))
    print(f"Prepared {len(rows)} OROP molecules from {len(records)} rows", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--manifest", type=Path,
                        default=REPO / "library" / "screening" / "manifest.csv")
    inputs.add_argument("--orop-csv", type=Path, help="Prepare OROP LHS molecules directly from this CSV")
    parser.add_argument("--library", type=Path, default=REPO / "library")
    parser.add_argument("--id", action="append", dest="ids", help="Select a molecule ID (repeatable)")
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--limit", type=int, help="Maximum number of molecule IDs (default: one)")
    size.add_argument("--all", action="store_true", help="Run every selected molecule")
    parser.add_argument("--backend", choices=("rocm", "cuda"), default="rocm")
    parser.add_argument("--uma-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--dft-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--uma-hsa-runtime", type=Path, help="Optional UMA-only WSL HSA preload")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--memory-mb", type=int, default=4000)
    parser.add_argument("--thermal", action="store_true", help="Include DFT thermal corrections")
    parser.add_argument("--output", type=Path, default=REPO / "calcs" / "gpu_time_test")
    args = parser.parse_args()
    if args.threads < 1 or args.memory_mb < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--threads, --memory-mb, and --limit must be positive")

    sys.path.insert(0, str(REPO / "src"))
    from core.paths import atomic_write_json, read_manifest, write_manifest

    source = args.orop_csv or args.manifest
    if not source.is_file():
        parser.error(f"input does not exist: {source}")
    started = perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    workspace = Path(mkdtemp(prefix="run-", dir=args.output.resolve()))
    library = workspace / "library"
    input_library = library if args.orop_csv else args.library
    rows = prepare_orop(source, library) if args.orop_csv else read_manifest(source)
    available = list(dict.fromkeys(row["id"] for row in rows))
    if args.ids:
        missing = sorted(set(args.ids) - set(available))
        if missing:
            parser.error(f"IDs missing from manifest: {', '.join(missing)}")
        available = list(dict.fromkeys(args.ids))
    limit = args.limit if args.limit is not None else (None if args.all or args.ids else 1)
    selected = set(available[:limit])
    rows = [row for row in rows if row["id"] in selected]
    if not rows:
        parser.error("manifest contains no selected states")
    for molecule_id in selected:
        if not any((input_library / molecule_id / "conformers").glob("conf_*.xyz")):
            parser.error(f"no conformers in {input_library / molecule_id / 'conformers'}")
    if args.uma_hsa_runtime and not args.uma_hsa_runtime.is_file():
        parser.error(f"HSA runtime does not exist: {args.uma_hsa_runtime}")

    shutil.copytree(REPO / "config", workspace / "config")
    for molecule_id in selected if not args.orop_csv else ():
        conformers = input_library / molecule_id / "conformers"
        destination = library / molecule_id / "conformers"
        destination.mkdir(parents=True)
        for xyz in conformers.glob("conf_*.xyz"):
            shutil.copy2(xyz, destination / xyz.name)
    write_manifest(rows, workspace / "inputs.csv")
    summary = {
        "status": "interrupted", "backend": args.backend, "thermal": args.thermal,
        "orop_csv" if args.orop_csv else "manifest": str(source.resolve()),
        "input_molecules": len(selected),
        "input_states": len(rows), "threads": args.threads, "memory_mb": args.memory_mb,
        "setup_seconds": perf_counter() - started, "stages": {},
    }
    env = os.environ.copy()
    env.update(RAP_ROOT=str(workspace), BACKEND=args.backend, DFT_BACKEND=args.backend,
               SP_BACKEND="rocm" if args.backend == "rocm" else "auto")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(REPO / "src"), env.get("PYTHONPATH"))))
    uma_env = env.copy()
    if args.uma_hsa_runtime:
        uma_env["LD_PRELOAD"] = os.pathsep.join(filter(None, (
            str(args.uma_hsa_runtime.resolve()), uma_env.get("LD_PRELOAD"),
        )))
    threads = ["--threads", str(args.threads)]
    dft_options = [*threads, "--memory-mb", str(args.memory_mb)]
    stages = (
        ("uma", args.uma_python, threads, uma_env),
        ("dft", args.dft_python, dft_options + (["--thermal"] if args.thermal else []), env),
        ("sp", args.dft_python, dft_options, env),
    )
    summary_path = workspace / "timing.json"
    try:
        for stage, python, options, environment in stages:
            if not rows:
                break
            write_manifest(rows, library / "manifest.csv")
            rows, timing = run_stage(stage, python, options, environment, workspace, rows)
            summary["stages"][stage] = timing
            atomic_write_json(summary_path, summary)
        summary["status"] = (
            "complete" if len(rows) == summary["input_states"]
            and all(stage["returncode"] == 0 for stage in summary["stages"].values())
            else "partial" if rows else "failed"
        )
    except OSError as exc:
        summary.update(status="failed", error=str(exc))
        print(f"GPU benchmark failed: {exc}", file=sys.stderr)
    finally:
        summary["total_seconds"] = perf_counter() - started
        atomic_write_json(summary_path, summary)
        print(f"Total: {summary['total_seconds']:.1f} s. Report: {summary_path}", flush=True)
    return 0 if summary["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
