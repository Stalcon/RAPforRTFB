"""Prepare grafted products from both databases before allocating GPU time."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import os
from pathlib import Path
import warnings

from core.paths import LIBRARY, ROOT, atomic_write_json, canonical_smiles, load_config, write_manifest
from core.prep.build import conformer_settings, write_monomer
from core.prep.screen import screen_mol
from core.selection.scoring import screen_polymer_capacity


def prepare_candidate(job):
    monomer, conformers, resume, library, failures = job
    failure_path = failures / f"{monomer.id}.json"
    settings = conformer_settings(conformers, 0xC0FFEE)
    if resume and failure_path.exists():
        try:
            failure = json.loads(failure_path.read_text())
            if failure["settings"] == settings and isinstance(failure["message"], str):
                return [], [monomer.id, failure["message"]]
        except (OSError, ValueError, KeyError, TypeError):
            pass
    try:
        rows = write_monomer(monomer, top_k=conformers, resume=resume, library=library)
    except (ValueError, RuntimeError) as exc:
        message = str(exc)
        atomic_write_json(failure_path, {"settings": settings, "message": message})
        return [], [monomer.id, message]
    failure_path.unlink(missing_ok=True)
    return rows, None


def collect_results(results, total, rows, issues):
    for completed, (candidate_rows, issue) in enumerate(results, start=1):
        rows.extend(candidate_rows)
        if issue is not None:
            issues.append(issue)
        if completed % 100 == 0 or completed == total:
            print(f"Conformer prep: {completed}/{total} candidates checked", flush=True)


def prepare(databases, directory, compositions, conformers, *, workers=1,
            resume=False, library=LIBRARY):
    if conformers < 1 or workers < 1:
        raise ValueError("conformers and workers must be positive")
    minimum = load_config("scorecard_config")["THRESHOLDS"]["material_capacity"][0]
    precursors, products, sources, issues = {}, {}, {}, []
    for database, path, id_field in databases:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if not {id_field, "smiles"}.issubset(reader.fieldnames or []):
                raise ValueError(f"missing identifier or SMILES in {path}")
            for row in reader:
                origin = [database, row[id_field]]
                try:
                    smiles = canonical_smiles(row["smiles"])
                except (TypeError, ValueError) as exc:
                    issues.append([origin, str(exc)])
                    continue
                precursors.setdefault(smiles, []).append(origin)
    for smiles, origins in precursors.items():
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="no graftable site")
                grafts = screen_mol(smiles)
        except ValueError as exc:
            issues.append([origins, str(exc)])
            continue
        if not grafts:
            issues.append([origins, "no supported graft"])
        for monomer in grafts:
            products[monomer.id] = monomer
            sources.setdefault(monomer.id, []).append({"precursor": smiles, "origins": origins,
                                                      "attachment": monomer.attachment})
    unknown = compositions.keys() - products.keys()
    if unknown:
        raise ValueError(f"unknown composition IDs: {sorted(unknown)}")
    rows, capacities, jobs = [], {}, []
    for gid, monomer in products.items():
        designs = compositions.get(gid, [{}])
        if not isinstance(designs, list) or not designs:
            raise ValueError(f"{gid} needs a nonempty list of polymer compositions")
        capacities[gid] = [screen_polymer_capacity(d.get("mass_g_mol"), d.get("graft_count"),
                                                    d.get("electrons_per_graft"), minimum_mAh_g=minimum)
                           for d in designs]
        if all(result["decision"] == "fail" for result in capacities[gid]):
            continue
        if len(monomer.charge_states) < 2:
            issues.append([gid, "redox couple requires an explicit state assignment"])
            continue
        jobs.append((monomer, conformers, resume, library, directory / "failures"))

    print(f"Conformer prep: {len(jobs)} candidates, {workers} worker(s)", flush=True)
    if workers == 1 or len(jobs) < 2:
        collect_results(map(prepare_candidate, jobs), len(jobs), rows, issues)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as executor:
            try:
                results = executor.map(prepare_candidate, jobs, chunksize=4)
                collect_results(results, len(jobs), rows, issues)
            except BaseException:
                executor.shutdown(cancel_futures=True)
                raise
    directory.mkdir(parents=True, exist_ok=True)
    atomic_write_json(directory / "preparation.json", {"sources": sources, "capacity": capacities,
                                                       "review": issues})
    write_manifest(rows, directory / "manifest.csv")
    print(f"{len(precursors)} unique precursors, {len(products)} grafted products, {len(rows)} queued states")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d3tales", type=Path, default=ROOT / "data/D3TaLES/d3tales_public.csv")
    parser.add_argument("--resolved", type=Path, default=ROOT / "data/ReSolvedDB/ReSolvedData.csv")
    parser.add_argument("--directory", type=Path, help="Report directory (default: LIBRARY/screening)")
    parser.add_argument("--library", type=Path, default=LIBRARY, help="Conformer output directory")
    parser.add_argument("--compositions", type=Path)
    parser.add_argument("--conformers", type=int, default=3)
    parser.add_argument("--workers", type=int, default=1,
                        help=f"Parallel CPU workers (default: 1; detected: {os.cpu_count()})")
    parser.add_argument("--resume", action="store_true",
                        help="Reuse validated conformers and recorded failures for these settings")
    args = parser.parse_args()
    prepare([("D3TaLES", args.d3tales, "_id"), ("ReSolved", args.resolved, "index_mol")],
            args.directory or args.library / "screening",
            json.loads(args.compositions.read_text()) if args.compositions else {}, args.conformers,
            workers=args.workers, resume=args.resume, library=args.library)
