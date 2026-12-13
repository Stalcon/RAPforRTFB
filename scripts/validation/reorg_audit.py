"""Audit matched DS1 gas comparisons. No simulation or production corrections."""

import argparse
import csv
import json
from math import ceil, isclose
from pathlib import Path
from statistics import median

import numpy as np
from scipy.stats import rankdata
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

from common import OUTPUT, REFERENCE_DATA, error_metrics, input_hashes, run_report
from core.paths import canonical_smiles

STAGES = ("initial_gas", "refined_gas")


def matched(report):
    rows, missing = [], {}
    for entry in report["results"]:
        pair = entry.get("comparisons", {})
        if not all(pair.get(k, {}).get("minimum_consistent") for k in STAGES):
            missing[entry["id"]] = entry.get("error") or entry.get("failures")
            continue
        parent = canonical_smiles(entry["smiles"])
        row = dict(id=entry["id"], parent=parent, reference=entry["reference_eV"],
                   scaffold=MurckoScaffoldSmiles(smiles=parent) or "acyclic")
        for k in STAGES:
            p = pair[k]
            x = p["four_point_sum_eV"]
            if not isclose(x, p["oxidized_distortion_eV"] + p["reduced_distortion_eV"], abs_tol=1e-7):
                raise ValueError(f"Four-point sum mismatch for {entry['id']}")
            row[k] = x
        rows.append(row)
    return rows, missing


def analyze(rows, stage, external):
    y = [r["reference"] for r in rows]
    x = [r[stage] for r in rows]
    if min(x) <= 0 or min(y) <= 0:
        raise ValueError("Ratio analysis requires strictly positive energies")
    scale = median(b / a for a, b in zip(x, y))
    out = {"raw": error_metrics(x, y), "median_abs_error": median(abs(a-b) for a,b in zip(x,y)),
           "full_sample_scale": scale}
    for group in ("parent", "scaffold"):
        scaled, naive = [], []
        for test in rows:
            train = [r for r in rows if r[group] != test[group]]
            if not train:
                raise ValueError(f"No training data outside {group}")
            factor = median(r["reference"] / r[stage] for r in train)
            scaled.append(factor * test[stage])
            naive.append(median(r["reference"] for r in train))
            test[stage + "_" + group + "_cv"] = scaled[-1]
        out[group] = dict(groups=len({r[group] for r in rows}), scaled=error_metrics(scaled, y),
                          median_only=error_metrics(naive, y))
    for k in (5, ceil(len(rows) / 4)):
        def lowest(field):
            return {r["id"] for r in sorted(rows, key=lambda r: (r[field], r["id"]))[:k]}
        out[f"lowest_{k}"] = dict(overlap=sorted(lowest(stage) & lowest("reference")),
                                  expected_random_hits=k*k/len(rows))
    if external:
        others = [r for r in external if r["parent"] not in {item["parent"] for item in rows}]
        refs = [r["reference"] for r in others]
        out["d3tales_stress_test"] = dict(raw=error_metrics([r[stage] for r in others], refs),
                                          scaled=error_metrics([scale*r[stage] for r in others], refs))
    return out


def uncertainty(rows, draws=5000):
    """Resample whole scaffolds, retaining both predictions for each endpoint."""
    groups = sorted({r["scaffold"] for r in rows})
    members = [np.array([i for i,r in enumerate(rows) if r["scaffold"] == g]) for g in groups]
    values = np.array([[r["reference"], r["initial_gas"], r["refined_gas"]] for r in rows])
    rng = np.random.default_rng(313)
    stats = []
    for sample in rng.integers(len(groups), size=(draws, len(groups))):
        block = values[np.concatenate([members[j] for j in sample])]
        errors = np.abs(block[:, 1:] - block[:, :1]).mean(axis=0)
        if np.any(np.ptp(block, axis=0) == 0):
            continue
        rho = np.corrcoef(rankdata(block, axis=0), rowvar=False)[0, 1:]
        stats.append([errors[0] - errors[1], *rho, rho[1] - rho[0]])
    names = ["initial_minus_refined_MAE_eV", "initial_rho", "refined_rho", "refined_minus_initial_rho"]
    return dict(zip(names, np.percentile(stats, [2.5, 97.5], axis=0).T.tolist()))


def run(args):
    files = [args.csv]
    with args.csv.open(encoding="utf-8-sig", newline="") as stream:
        source = {r["ID_No"]: r for r in csv.DictReader(stream)}
    result = {"status": "complete", "units": "eV", "scope": "Exploratory gas comparisons on matched pairs"}
    for channel in ("hole", "electron"):
        path = args.directory / (channel + ".json")
        files.append(path)
        report = json.loads(path.read_text())
        if report["channel"] != channel or len({r["id"] for r in report["results"]}) != report["requested"]:
            raise ValueError(f"Invalid IDs or channel in {path}")
        rows, missing = matched(report)
        for r in rows:
            ref = source[r["id"]]
            if (canonical_smiles(ref["SMILES"]) != r["parent"] or
                    float(ref[channel.title() + " Reorganisation Energy (eV)"]) != r["reference"]):
                raise ValueError(f"DS1 mismatch for {r['id']}")
        external = []
        other = OUTPUT / "inner/d3tales/v3" / f"d3tales_{channel}_30.json"
        if other.exists():
            external, _ = matched(json.loads(other.read_text()))
            files.append(other)
        stats = {k: analyze(rows, k, external) for k in STAGES}
        for k in STAGES:
            print(channel, k, "MAE", stats[k]["raw"]["MAE"], "scaffold CV", stats[k]["scaffold"]["scaled"]["MAE"])
        result[channel] = dict(stats=stats, rows=rows, unmatched=missing,
                               scaffold_bootstrap_95=uncertainty(rows))
    if args.out.resolve() in {f.resolve() for f in files}:
        raise ValueError("Output would overwrite an input")
    result["input_hashes"] = input_hashes(*files)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=OUTPUT / "inner/zollner30")
    parser.add_argument("--csv", type=Path, default=REFERENCE_DATA / "DS1.csv")
    parser.add_argument("--out", type=Path, default=OUTPUT / "inner/zollner30" / "audit.json")
    raise SystemExit(run_report(parser, run))
