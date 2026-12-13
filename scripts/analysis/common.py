"""Read archived screening reports without importing any simulation engines."""
import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from core.paths import load_config, to_float
from core.properties.descriptors import capacity

LIMITS = load_config("scorecard_config")["THRESHOLDS"]
WINDOW = tuple(LIMITS["redox_window"])
POOLS = ("anolyte", "catholyte")
KEY = ["id", "from_delta", "to_delta"]
BLUE, ORANGE, GREEN = "#295789", "#c65129", "#007b71"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.titlepad": 12, "font.size": 10, "pdf.fonttype": 42,
                     "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, GREEN])})


def options(all_sections=False):
    parser = argparse.ArgumentParser(description="Analyze archived RAP screening results")
    parser.add_argument("--baseline", type=Path, default=ROOT / "calcs/full-manifest")
    parser.add_argument("--refined", type=Path, default=ROOT / "calcs/shortlist-solvation")
    parser.add_argument("--output", type=Path, default=ROOT / "results/analysis")
    parser.add_argument("--reference", type=Path, default=ROOT.parent /
                        "RTFB-materials-research/manuscript/si_tables/S7_scored_candidates.csv")
    parser.add_argument("--redox-report", type=Path, help="Paired screening benchmark for sensitivity analysis")
    if all_sections:
        parser.add_argument("--all", action="store_true", help="Also run properties, selection and cells")
    return parser.parse_args()


def table(folder, name, frame):
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_csv(folder / f"{name}.csv", index=False)


def summary(folder, **values):
    folder.mkdir(parents=True, exist_ok=True)
    # Convert numpy scalars and missing statistics to portable JSON.
    payload = pd.Series(values, dtype=object).to_json(double_precision=12, indent=2)
    (folder / "summary.json").write_text(payload + "\n", encoding="utf-8")
    print(folder, payload)


def panels(n=1, height=4.6):
    fig, axes = plt.subplots(1, n, figsize=(7 if n == 1 else 5.8*n, height),
                             layout="constrained", squeeze=False)
    for ax in axes[0]:
        ax.grid(axis="y", color="#dee5eb", linewidth=.6)
        ax.set_axisbelow(True)
    return fig, axes[0]


def save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def indexed(rows):
    result = {}
    for row in rows:
        key = row["from_delta"], row["to_delta"]
        if key in result:
            raise ValueError(f"Duplicate transition {key}")
        result[key] = row
    return result


def extract(report, gid, stage, status, seconds, error):
    if report and report.get("id") != gid:
        raise ValueError(f"Report ID mismatch for {gid}")
    desc = report.get("descriptors") or {}
    repeat = report.get("ideal_repeat") or {}
    family = gid.split("_")[0]
    inner = report.get("reorganization") or {}
    outer = report.get("outer_sphere") or {}
    candidate = dict(id=gid, stage=stage, family=family, smiles=report.get("smiles"),
                     status=status, error=error, seconds=seconds, redox=report.get("redox_status", "missing"),
                     reorganization=inner.get("status"), outer=outer.get("status"),
                     mass_g_mol=desc.get("mol_weight_g_mol"), repeat_g_mol=repeat.get("mass_g_mol"),
                     formal_charge=desc.get("formal_charge"), cLogP=desc.get("cLogP"),
                     tpsa_A2=desc.get("tpsa_A2"), counterions=repeat.get("added_counterions"))
    rows = []
    if candidate["redox"] != "complete":
        return candidate, rows
    pairs = indexed(inner.get("pairs", []))
    solvent = indexed(outer.get("pairs", []))
    waves = indexed(report["redox_screen"])
    if not waves:
        raise ValueError(f"Empty completed report for {gid}")
    for (a, b), w in waves.items():
        if abs(b) != abs(a) + 1 or abs(b-a) != 1:
            raise ValueError(f"Unexpected transition for {gid}: {a} to {b}")
        v = to_float(w["potential_V_vs_Fc"])
        inside = WINDOW[0] <= v <= WINDOW[1]
        if inside != w["inside_configured_window"]:
            raise ValueError(f"Configured window disagrees with archived data for {gid}")
        p, o = pairs.get((a, b), {}), solvent.get((a, b), {})
        valid = p.get("status") == "complete" and p.get("minimum_consistent") is True
        rows.append(dict(id=gid, family=family, stage=stage, from_delta=a, to_delta=b,
                         pool=POOLS[int(b > 0)], step=abs(b), potential_V=v, inside=inside,
                         recorded_initial_V=w.get("baseline_potential_V_vs_Fc"),
                         four_status=p.get("status"), minimum_consistent=p.get("minimum_consistent"),
                         four_needs_review=p.get("needs_review"),
                         four_quality_flags=",".join(p.get("quality", {}).get("flags", [])),
                         four_review_status=p.get("functional_review", {}).get("status"),
                         four_review_change_eV=p.get("functional_review", {}).get("change_eV"),
                         raw_four_eV=p.get("four_point_sum_eV"),
                         four_eV=to_float(p["four_point_sum_eV"]) if valid else np.nan,
                         ox_eV=p.get("oxidized_distortion_eV"), red_eV=p.get("reduced_distortion_eV"),
                         outer_eV=to_float(o["lambda_outer_eV"]) if o.get("status") == "complete" else np.nan,
                         radius_A=o.get("candidate_radius_A"), outer_model=outer.get("model"),
                         four_error=p.get("error"), outer_error=o.get("error")))
    return candidate, rows


def branches(waves, candidates, window=WINDOW):
    """One row per role. Stop counting electrons at the first unavailable step."""
    mass = candidates.set_index("id").repeat_g_mol
    rows = []
    for (gid, pool), group in waves.sort_values("step").groupby(["id", "pool"]):
        used = []
        for w in group.itertuples():
            if w.step != len(used)+1 or not window[0] <= w.potential_V <= window[1]:
                break
            used.append(w)
        n = len(used)
        rows.append(dict(id=gid, pool=pool, electrons=n,
                         mean_V=np.mean([w.potential_V for w in used]) if n else np.nan,
                         capacity_mAh_g=capacity(mass[gid], n) if pd.notna(mass[gid]) else np.nan,
                         review_reorganization=any(w.four_needs_review is True for w in used),
                         reorganization_flags=",".join(sorted({flag for w in used
                                                              for flag in w.four_quality_flags.split(",") if flag})),
                         max_four_eV=np.max([w.four_eV for w in used]) if n else np.nan,
                         max_outer_eV=np.max([w.outer_eV for w in used]) if n else np.nan))
    return pd.DataFrame(rows).merge(candidates, on="id", validate="many_to_one")


@dataclass
class Data:
    candidates: pd.DataFrame
    waves: pd.DataFrame
    matched: pd.DataFrame
    initial: pd.DataFrame
    refined: pd.DataFrame


def collect(args):
    candidates, waves = [], []
    index = read_csv(args.refined / "refinement-index.csv")
    ids = {r["id"] for r in index}
    shortlist = read_csv(args.refined / "shortlist.csv")
    if len(ids) != len(index) or len(ids) != len(shortlist) or ids != {r["id"] for r in shortlist}:
        raise ValueError("Duplicate IDs or mismatch between refinement index and shortlist")
    for path in sorted((args.baseline / "results").glob("*.json")):
        receipt = read_json(path)
        if receipt["id"] != path.stem:
            raise ValueError(f"Receipt ID mismatch: {path}")
        c, w = extract(receipt.get("properties") or {}, path.stem, "initial",
                       receipt["status"], receipt.get("worker_seconds"), receipt.get("error"))
        candidates.append(c)
        waves.extend(w)
    if not ids.issubset({c["id"] for c in candidates}):
        raise ValueError("Shortlist IDs missing from baseline results. Check --baseline.")
    for item in index:
        path = args.refined / item["properties"]
        report = read_json(path) if path.is_file() else {}
        if not report and item["status"] == "complete":
            raise FileNotFoundError(f"Missing completed report: {path}")
        c, w = extract(report, item["id"], "refined", item["status"],
                       float(item["seconds"]) if item["seconds"] else None, item["details"])
        if w and len(w) != int(item["expected_waves"]):
            raise ValueError(f"Unexpected wave count: {path}")
        candidates.append(c)
        waves.extend(w)
    c, w = pd.DataFrame(candidates), pd.DataFrame(waves)
    if w.empty:
        raise ValueError("No completed redox reports")
    if c.groupby("id").smiles.nunique().gt(1).any():
        raise ValueError("Candidate SMILES changed between stages. Check input identity.")
    if w.outer_model.nunique() > 1:
        raise ValueError("Separate outer-sphere models before combining estimates")
    c["shortlisted"] = c.id.isin(ids)
    before, after = w[w.stage == "initial"], w[w.stage == "refined"]
    if after.empty:
        raise ValueError("No completed refined redox reports")
    matched = after.merge(before, on=KEY, how="left", suffixes=("", "_initial"), validate="one_to_one")
    if not np.allclose(matched.potential_V_initial, matched.recorded_initial_V.astype(float),
                       atol=1e-7, rtol=0):
        raise ValueError("Baseline voltages differ from refinement inputs")
    matched["shift_V"] = matched.potential_V - matched.potential_V_initial
    matched["abs_shift_V"] = matched.shift_V.abs()
    matched["four_shift_eV"] = matched.four_eV - matched.four_eV_initial
    matched["review_shift"] = matched.abs_shift_V > 1
    paired = before[before.id.isin(after.id)]
    if len(paired) != len(after):
        raise ValueError("Initial and refined transitions differ for the matched candidates")
    initial = branches(paired, c[c.stage == "initial"])
    refined = branches(after, c[c.stage == "refined"])
    for frame in (initial, refined):
        frame["review_shift"] = frame.id.isin(matched.loc[matched.review_shift, "id"])
    folder = args.output / "datasets"
    for name, frame in [("candidates", c), ("transitions", w), ("matched_transitions", matched),
                        ("initial_matched_roles", initial), ("refined_roles", refined),
                        ("failures", c[c.status != "complete"])]:
        table(folder, name, frame)
    return Data(c, w, matched, initial, refined)
