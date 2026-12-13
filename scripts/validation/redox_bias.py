"""Evaluate a constant redox offset by holding out each parent or scaffold in turn."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from rdkit import Chem
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

from common import OUTPUT, error_metrics, input_hashes, run_report


def evaluate(rows, group):
    folds = defaultdict(list)
    for row in rows:
        folds[row[group]].append(row)
    if len(folds) < 2:
        raise ValueError(f"Need at least two distinct {group} groups")
    for key, held_out in folds.items():
        train = [r for r in rows if r[group] != key]
        offset = fmean(r["calc_V"] - r["exp_V"] for r in train)
        for r in held_out:
            r[group + "_offset_V"] = offset
            r[group + "_corrected_V"] = r["calc_V"] - offset
    return {"folds": len(folds), "largest_fold": max(map(len, folds.values()))}


def summarize(rows):
    return {field: error_metrics([r[field] for r in rows], [r["exp_V"] for r in rows])
            for field in ("calc_V", "parent_corrected_V", "scaffold_corrected_V")}


def run(args):
    if args.out.resolve() in (args.report.resolve(), args.panel.resolve()):
        raise ValueError("Choose an output separate from the inputs")
    report = json.loads(args.report.read_text())
    panel = json.loads(args.panel.read_text())
    comparison = report["functional_comparison"]
    if comparison["geometry_stage"] != "refined":
        raise ValueError("Expected a functional comparison on refined geometries")

    def index(rows):
        result = {(r["id"], r["event"]): r for r in rows}
        if len(result) != len(rows):
            raise ValueError("Duplicate endpoint")
        return result

    targets = index(panel["endpoints"])
    baseline = index(report["results"])
    functionals = index(comparison["results"])
    if not targets or targets.keys() != baseline.keys() or targets.keys() != functionals.keys():
        raise ValueError("Panel and report must have identical nonempty endpoint sets")
    methods = defaultdict(list)
    for key, target in targets.items():
        original, paired = baseline[key], functionals[key]
        if original["exp_V"] != target["exp_V"] or paired["exp_V"] != target["exp_V"]:
            raise ValueError(f"Reference mismatch for {key}")
        mol = Chem.MolFromSmiles(target["parent_smiles"])
        if mol is None:
            raise ValueError(f"Invalid parent for {key}")
        parent = Chem.MolToSmiles(mol)
        scaffold = MurckoScaffoldSmiles(mol=mol) or "acyclic"
        predictions = {"initial_" + comparison["baseline"]: original["initial_V"]}
        for xc in comparison["matched_metrics"]:
            predictions["refined_" + xc] = paired[xc]["calc_V"]
        for name, value in predictions.items():
            if value is None:
                raise ValueError(f"Missing prediction for {name} {key}")
            methods[name].append(dict(id=key[0], event=key[1], parent=parent, scaffold=scaffold,
                                      exp_V=target["exp_V"], calc_V=value))

    results = {}
    for name, rows in methods.items():
        folds = {group: evaluate(rows, group) for group in ("parent", "scaffold")}
        by_event = {event: summarize([r for r in rows if r["event"] == event])
                    for event in sorted({r["event"] for r in rows})}
        results[name] = dict(folds=folds, overall=summarize(rows), by_event=by_event, rows=rows)
        print(name, {k: round(v["MAE"], 4) for k, v in results[name]["overall"].items()})
    return {"status": "complete", "input_hashes": input_hashes(args.report, args.panel),
            "scope": "Internal cross-validation. Subtract training mean signed error in V. "
                     "All acyclic parents share a scaffold group. Each endpoint has equal weight.",
            "methods": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=OUTPUT / "redox/rop313/functionals/pbe0_full.json")
    parser.add_argument("--panel", type=Path, default=OUTPUT / "redox/rop313/rop313_panel.json")
    parser.add_argument("--out", type=Path, default=OUTPUT / "redox/rop313/bias/redox_bias_cv.json")
    raise SystemExit(run_report(parser, run))
