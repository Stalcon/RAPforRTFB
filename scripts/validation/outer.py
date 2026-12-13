"""Benchmark the production single-cavity model against Hsu et al. MDFT reductions."""
import argparse
import json
from pathlib import Path
from statistics import mean

from common import (OUTPUT, REFERENCE_DATA, canonical_smiles, error_metrics, input_hashes,
                    refine_geometry, run_report, screening_geometry, screening_seeds, seed_xyz)
from core.paths import EV_KJ, load_config
from core.properties.calculate_properties import outer_sphere_report
from core.properties.reorg import lambda_o



def predict(row, args, dielectric):
    root = args.work_dir / args.geometry / row["id"]
    smiles = canonical_smiles(row["smiles"])
    if args.geometry == "screening":
        seeds = screening_seeds(smiles, root / "seeds")
    else:
        seed = seed_xyz(smiles, root / "seed.xyz")
    records = {}
    for charge, label in [(0, "neutral"), (-1, "anion")]:
        directory = root / label
        if args.geometry == "screening":
            seed, mult, complete = screening_geometry(smiles, seeds, charge, directory)
            row[label + "_all_uma_seeds_passed"] = complete
        else:
            mult = 1 - charge
        xyz = refine_geometry(smiles, seed, charge, mult, directory, args.threads)
        records[charge] = dict(geometry=str(xyz), charge=charge, mult=mult,
                               geometry_source="xtb_alpb", method={"solvent": "acetonitrile"})
    report = outer_sphere_report([dict(from_delta=0, to_delta=-1)], records)
    pair = report["pairs"][0]
    if pair["status"] != "complete":
        raise ValueError(pair["error"])
    alternate = lambda_o(pair["candidate_radius_A"], dielectric["eps_static"], dielectric["eps_optical"])
    row.update(states=records, outer_sphere=report, screening_eV=pair["lambda_outer_eV"],
               figure7_dielectrics_eV=alternate)
    for field in ("screening", "figure7_dielectrics"):
        row[field + "_error_eV"] = row[field + "_eV"] - row["reference_eV"]


def summarize(rows):
    valid = [r for r in rows if r["status"] == "complete"]
    metrics = {}
    for field in ("screening_eV", "figure7_dielectrics_eV"):
        stats = error_metrics([r[field] for r in valid], [r["reference_eV"] for r in valid])
        if len(valid) < 3:
            stats.update(pearson=None, spearman=None)
        metrics[field] = stats
    return metrics


def run(args):
    if args.threads < 1 or load_config("electrolyte")["solvent"]["name"] != "acetonitrile":
        raise ValueError("Requires positive threads and acetonitrile")
    source = json.loads(args.benchmark.read_text())
    rows = source["compounds"]
    dielectric = source["figure_7_dielectrics"]
    for row in rows:
        row["reference_eV"] = mean(row["mdft_kJ_mol"]) / EV_KJ
        try:
            predict(row, args, dielectric)
            row["status"] = "complete"
        except (ValueError, RuntimeError, OSError, ImportError) as exc:
            row.update(status="failed", error=str(exc))
        print(row["id"], row["status"], row.get("error", ""), flush=True)
    valid = sum(r["status"] == "complete" for r in rows)
    return dict(status="complete" if valid == len(rows) else "partial" if valid else "failed",
                doi=source["doi"], source=source["source"], method=source["method"],
                inputs=input_hashes(args.benchmark),
                geometry=args.geometry, figure_7_dielectrics=dielectric,
                scope="Computational comparison only. AQ uses the mean of two MDFT values. "
                      "Bias is prediction minus reference in eV. Small-panel ranks are descriptive.",
                requested=len(rows), completed=valid, metrics=summarize(rows),
                metrics_by_origin={k: summarize([r for r in rows if r["origin"] == k])
                                   for k in sorted({r["origin"] for r in rows})}, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", choices=["screening", "direct"], default="screening",
                        help="Start xTB/ALPB from UMA screening geometries or directly from RDKit")
    parser.add_argument("--benchmark", type=Path, default=REFERENCE_DATA / "hsu.json")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--work-dir", type=Path, default=OUTPUT / "outer")
    parser.add_argument("--out", type=Path, default=OUTPUT / "outer/outer.json")
    raise SystemExit(run_report(parser, run))
