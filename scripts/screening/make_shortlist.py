"""Shortlist candidates from a screening run."""
import argparse
from collections import Counter
from itertools import zip_longest
import json
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from core.paths import load_config, safe_name, to_float
from core.selection.output import raw_pareto_front, write_table


def audit_candidate(gid, path):
    audit = {"id": gid, "receipt_status": None, "redox_status": "missing",
             "reorganization_status": None, "redox_waves": 0, "error": None}
    try:
        receipt = json.loads(path.read_text())
    except FileNotFoundError:
        return audit, None
    except (OSError, ValueError) as exc:
        return dict(audit, redox_status="invalid_receipt", error=str(exc)), None
    if not isinstance(receipt, dict) or receipt.get("id") != gid:
        return dict(audit, redox_status="invalid_receipt", error="Receipt ID differs from plan"), None

    report = receipt.get("properties")
    audit.update(receipt_status=receipt.get("status"), error=receipt.get("error"))
    if not isinstance(report, dict) or report.get("id") != gid:
        return dict(audit, redox_status="invalid_receipt", error="Missing or mismatched property report"), None
    waves = report.get("redox_screen") or []
    if not isinstance(waves, list):
        return dict(audit, redox_status="invalid_receipt", error="Redox waves must be a list"), None
    redox = report.get("redox_status")
    if redox == "skipped":
        status = "capacity_excluded"
    elif redox == "complete":
        status = "usable" if waves else "no_redox_waves"
    else:
        status = "failed" if receipt.get("status") == "failed" else "pending"
    audit.update(redox_status=status, redox_waves=len(waves),
                 reorganization_status=(report.get("reorganization") or {}).get("status"))
    return audit, report if status == "usable" else None


def screening_rows(report):
    """Use the recorded contiguous electron count and repeat-unit capacity."""
    waves = {(wave["from_delta"], wave["to_delta"]): wave for wave in report["redox_screen"]}
    for branch, direction, pool in (("reduction", -1, "anolyte"), ("oxidation", 1, "catholyte")):
        if (0, direction) not in waves:
            continue
        capacity = report["molecular_capacity"][branch]
        electrons = int(capacity["electrons_inside_screening_window"])
        potentials = [to_float(waves[(step * direction, (step + 1) * direction)]["potential_V_vs_Fc"])
                      for step in range(electrons)]
        next_wave = waves.get((electrons * direction, (electrons + 1) * direction))
        repeat_capacity = capacity.get("estimated_repeat_window_mAh_g")
        yield {
            "id": report["id"], "smiles": report.get("smiles"), "electrode_pool": pool,
            "branch": branch, "usable_electrons": electrons,
            "mean_usable_potential_V_vs_Fc": mean(potentials) if potentials else None,
            "usable_wave_potentials_V_vs_Fc": json.dumps(potentials),
            "repeat_window_capacity_mAh_g": to_float(repeat_capacity) if repeat_capacity is not None else None,
            "next_wave_potential_V_vs_Fc": next_wave["potential_V_vs_Fc"] if next_wave else None,
            "next_wave_inside_window": next_wave["inside_configured_window"] if next_wave else None,
            "reorganization_status": (report.get("reorganization") or {}).get("status"),
        }


def pareto_fronts(screened):
    pools = {
        pool: [row for row in screened if row["electrode_pool"] == pool
               and row["usable_electrons"] > 0 and row["repeat_window_capacity_mAh_g"] is not None]
        for pool in ("anolyte", "catholyte")
    }
    while any(pools.values()):
        fronts = []
        for pool, cohort in pools.items():
            front = raw_pareto_front(
                cohort, pool=pool, e_key="mean_usable_potential_V_vs_Fc", cap_key="repeat_window_capacity_mAh_g",
            )
            fronts.append(front)
            front_ids = {row["id"] for row in front}
            pools[pool] = [row for row in cohort if row["id"] not in front_ids]
        yield fronts


def select_shortlist(screened, size=None):
    fronts = pareto_fronts(screened)
    first = next(fronts, ([], []))
    if size is None:
        return [*first[0], *first[1]]

    selected = {}

    def add(rows, reason, limit):
        for row in rows:
            selected.setdefault(row["id"], {**row, "selection_reason": reason})
            if len(selected) >= limit:
                break

    def by_electrode(layer):
        ranked = [sorted(front, key=lambda row: -row["repeat_window_capacity_mAh_g"]) for front in layer]
        for pair in zip_longest(*ranked):
            yield from (row for row in pair if row is not None)

    add(by_electrode(first), "pareto_front", size)
    if len(selected) == size:
        return list(selected.values())

    lower, upper = load_config("scorecard_config")["THRESHOLDS"]["redox_window"]
    borderline = []
    for row in screened:
        if row["next_wave_inside_window"] is False:
            voltage = to_float(row["next_wave_potential_V_vs_Fc"])
            distance = max(lower - voltage, voltage - upper)
            if distance > 0:
                borderline.append((distance, row))
    borderline.sort(key=lambda item: (item[0], item[1]["id"]))
    borderline = [row for _, row in borderline]

    # Use about a quarter of the extra slots to test waves just outside the window.
    cutoff_limit = len(selected) + (size - len(selected) + 3) // 4
    add(borderline, "near_voltage_cutoff", cutoff_limit)
    if len(selected) < size:
        for layer in fronts:
            add(by_electrode(layer), "next_pareto_front", size)
            if len(selected) == size:
                break
    if len(selected) < size:
        add(borderline, "near_voltage_cutoff", size)
    return list(selected.values())


def make_shortlist(run, output, size=None):
    plan = json.loads((run / "plan.json").read_text())
    candidates = sorted({safe_name(gid) for gid in plan["candidates"]})
    audit, screened = [], []
    for gid in candidates:
        entry, report = audit_candidate(gid, run / "results" / f"{gid}.json")
        audit.append(entry)
        if report is not None:
            try:
                rows = list(screening_rows(report))
            except (KeyError, TypeError, ValueError) as exc:
                entry.update(redox_status="invalid_receipt", error=f"Invalid screening data: {exc}")
            else:
                screened.extend(rows)

    shortlist = select_shortlist(screened, size)
    write_table(audit, output / "candidate_audit.csv")
    write_table(screened, output / "screening.csv")
    write_table(shortlist, output / "shortlist.csv")
    print(f"Planned candidates: {len(candidates)}")
    print("Redox outcomes:", dict(Counter(row["redox_status"] for row in audit)))
    print("Reorganization outcomes for usable redox results:", dict(Counter(
        row["reorganization_status"] or "unreported" for row in audit if row["redox_status"] == "usable"
    )))
    print("Shortlisted rows by electrode:", dict(Counter(row["electrode_pool"] for row in shortlist)))
    if size is not None:
        print(f"Shortlisted {len(shortlist)} of {size} requested unique candidates.")
    print(f"Tables: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Vast run directory containing plan.json and results/")
    parser.add_argument("--output", type=Path, help="Output directory (default: shortlist/ inside the run)")
    parser.add_argument("--size", type=int, help="Target number of unique candidates (default: first Pareto fronts)")
    args = parser.parse_args()
    if not (args.run / "plan.json").is_file() or not (args.run / "results").is_dir():
        parser.error("--run must contain plan.json and a results directory")
    if args.size is not None and args.size < 1:
        parser.error("--size must be positive")
    make_shortlist(args.run, args.output or args.run / "shortlist", args.size)


if __name__ == "__main__":
    main()
