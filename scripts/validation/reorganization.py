"""Compare gas-phase four-point reorganization energies with D3TaLES calculations."""

import argparse
import csv
import json
import math
from pathlib import Path

from ase.io import read

from common import screening_seeds, screening_geometry, refine_geometry, error_metrics
from common import OUTPUT, calculation_options, check_graph, input_hashes, resources, run_report, seed_xyz
from core.modeling.dft import optimize_state
from core.paths import ROOT, to_float
from core.properties.reorg import calculate_pair, nelsen_4pt

D3TALES = ROOT / "data" / "D3TaLES" / "d3tales_public.csv"
CHANNELS = {"hole": (1, "cation1"), "electron": (0, "anion1")}
# Allow for rounding in the two component energies and the reported total.
ROUNDING_TOLERANCE_EV = 0.00015


def compare(args, row, hashes):
    from core.paths import safe_name
    gid = safe_name(row["_id"])
    if to_float(row["groundState_charge"]) != 0:
        raise ValueError("this comparator requires a neutral D3TaLES ground state")
    q_ox, ion = CHANNELS[args.channel]
    reference = to_float(row[f"{args.channel}_reorganization_energy"])
    ion_relaxation = to_float(row[f"relaxation_groundState_{ion}"])
    neutral_relaxation = to_float(row[f"relaxation_{ion}_groundState"])
    ox_dist, red_dist = ((ion_relaxation, neutral_relaxation) if args.channel == "hole"
                         else (neutral_relaxation, ion_relaxation))
    replay = nelsen_4pt(0.0, ox_dist, 0.0, red_dist, surface="gas")
    error = replay["four_point_sum_eV"] - reference
    report = {"status": "complete", "id": gid, "smiles": row["smiles"],
              "mode": args.mode, "channel": args.channel, "reference_eV": reference,
              "reference_replay": replay, "reference_rounding_error_eV": error,
              "scope": "Gas-phase computed comparator at a different electronic level.",
              "input_hashes": hashes}
    if not replay["minimum_consistent"] or abs(error) > ROUNDING_TOLERANCE_EV + 1e-9:
        raise ValueError("D3TaLES directional terms are negative or inconsistent with the total")
    if args.mode == "replay":
        return report

    directory = args.work_dir / gid / args.channel
    if args.mode == "screening":
        return screening_pairs(args, row, report, directory / "screening", q_ox)
    seed = seed_xyz(row["smiles"], directory / "seed.xyz")
    electron_count = int(sum(read(seed).numbers))
    limits = resources(args)
    minima, mults = {}, {}
    for label, charge in (("oxidized", q_ox), ("reduced", q_ox - 1)):
        mults[label] = 1 + (electron_count - charge) % 2
        minima[label] = optimize_state(
            seed, charge, mults[label], directory=directory / label,
            settings={"solvent": None, "basis": "def2-svpd" if charge < 0 else "def2-svp"},
            **limits,
        )
        check_graph(row["smiles"], minima[label]["geometry"])
    comparison = calculate_pair(
        minima["oxidized"]["geometry"], minima["reduced"]["geometry"], q_ox,
        mults["oxidized"], mults["reduced"], directory=directory / "cross_points",
        settings={"solvent": None}, **limits,
    )
    report.update({
        "status": "complete" if comparison["minimum_consistent"] else "invalid_minimum_ordering",
        "fresh_result": comparison, "fresh_minus_reference_eV": comparison["four_point_sum_eV"] - reference,
        "geometry_records": {label: {"hash": data["record_hash"], "method": data["method"]}
                             for label, data in minima.items()},
        "spin_policy": "lowest multiplicity of correct electron parity; spin ordering unchecked",
    })
    return report


def screening_pairs(args, row, report, directory, q_ox):
    smiles = row["smiles"]
    seeds = screening_seeds(smiles, directory / "conformers")
    xyz, mult = {}, {}
    for charge in (q_ox, q_ox-1):
        state = directory / str(charge)
        xyz[charge], mult[charge], _ = screening_geometry(smiles, seeds, charge, state)
    report["scope"] = "D3TaLES gas reference. Matched gas single points and separate equilibrium solution estimates."
    report["comparisons"] = {}
    report["failures"] = {}
    for stage in ("initial", "refined"):
        if stage == "refined":
            try:
                for charge in xyz:
                    xyz[charge] = refine_geometry(smiles, xyz[charge], charge, mult[charge],
                                                  directory / str(charge), args.threads)
            except Exception as exc:
                report["failures"][stage] = str(exc)
                break
        for surface, settings in (("gas", {"solvent": None}), ("solution", None)):
            key = f"{stage}_{surface}"
            try:
                pair = calculate_pair(xyz[q_ox], xyz[q_ox-1], q_ox, mult[q_ox], mult[q_ox-1],
                                      directory=directory / key, settings=settings, **resources(args))
                pair.pop("points")
                if not pair["minimum_consistent"]:
                    report["failures"][key] = "Negative distortion component"
                report["comparisons"][key] = pair
            except Exception as exc:
                report["failures"][key] = str(exc)
    if report["failures"]:
        report["status"] = "incomplete"
    return report


def audit_outer(root):
    from scipy.constants import elementary_charge, epsilon_0
    from core.paths import load_config
    solvent = load_config("electrolyte")["solvent"]
    checked, issues, unavailable = 0, [], 0
    with (root / "refinement-index.csv").open(encoding="utf-8-sig", newline="") as stream:
        for item in csv.DictReader(stream):
            path = root / item["properties"]
            if not path.is_file():
                issues.append({"id": item["id"], "error": "missing report"})
                continue
            report = json.loads(path.read_text())
            outer = report.get("outer_sphere") or {}
            if report.get("id") != item["id"]:
                raise ValueError(f"Incorrect ID in {path}")
            if report.get("redox_status") != "complete":
                unavailable += int(item["expected_waves"])
                continue
            if (outer.get("model") != "born_single_cavity" or outer.get("solvent") != solvent["name"]
                    or outer.get("eps_static") != solvent["eps_r"]
                    or outer.get("eps_optical") != solvent["eps_optical"]
                    or outer.get("probe_radius_A") != solvent["probe_radius_A"]):
                issues.append({"id": item["id"], "error": "missing or incompatible cavity model"})
                continue
            if len(outer["pairs"]) != int(item["expected_waves"]):
                issues.append({"id": item["id"], "error": "unexpected pair count"})
            for pair in outer["pairs"]:
                if pair["status"] != "complete":
                    unavailable += 1
                    continue
                radius = (pair["from_radius_A"] + pair["to_radius_A"]) / 2
                if radius <= 0:
                    raise ValueError(f"Nonpositive radius in {path}")
                response = 1 / solvent["eps_optical"] - 1 / solvent["eps_r"]
                expected = elementary_charge * response / (8 * math.pi * epsilon_0 * radius * 1e-10)
                checked += 1
                if (pair["charge_transfer_e"] != 1 or not math.isclose(radius, pair["candidate_radius_A"])
                        or not math.isclose(expected, pair["lambda_outer_eV"], rel_tol=1e-7)):
                    issues.append({"id": item["id"], "expected_eV": expected, "record": pair})
    return {"status": "complete" if checked and not issues and not unavailable else "incomplete",
            "checked": checked, "unavailable": unavailable, "issues": issues,
            "scope": "Born arithmetic from archived radii and configured dielectric constants"}


def run(args):
    if args.mode == "outer":
        if args.out == OUTPUT / "reorganization.json":
            args.out = OUTPUT / "outer_audit.json"
        return audit_outer(args.refined)
    ids = list(dict.fromkeys(args.ids or ["06ASFG"]))
    wanted = set(ids)
    with args.dataset.open(newline="", encoding="utf-8-sig") as stream:
        rows = {}
        for row in csv.DictReader(stream):
            gid = row["_id"]
            if gid in wanted:
                if gid in rows:
                    raise ValueError(f"Duplicate D3TaLES ID {gid}")
                rows[gid] = row
    hashes = input_hashes(args.dataset)
    reports = []
    for gid in ids:
        try:
            reports.append(compare(args, rows[gid], hashes))
        except Exception as exc:
            reports.append({"id": gid, "status": "failed", "error": str(exc)})
    if args.mode != "screening" and len(ids) == 1:
        return reports[0]
    if args.out == OUTPUT / "reorganization.json":
        args.out = OUTPUT / f"reorganization_{args.mode}_{args.channel}.json"
    paired = [r for r in reports if all(r.get("comparisons", {}).get(stage, {}).get("minimum_consistent")
                                        for stage in ("initial_gas", "refined_gas"))]
    metrics = {}
    for stage in ("initial_gas", "refined_gas"):
        for component in ("four_point_sum_eV", "oxidized_distortion_eV", "reduced_distortion_eV"):
            metrics[f"{stage}_{component}"] = error_metrics(
                [r["comparisons"][stage][component] for r in paired],
                [r["reference_eV"] if component == "four_point_sum_eV" else r["reference_replay"][component]
                 for r in paired])
    return {"status": "complete" if all(r["status"] == "complete" for r in reports) else "incomplete",
            "mode": args.mode, "channel": args.channel, "requested": len(ids), "matched_gas_eV": metrics,
            "results": reports}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refined", type=Path, default=ROOT / "calcs/shortlist-solvation")
    parser.add_argument("--dataset", type=Path, default=D3TALES)
    parser.add_argument("--id", dest="ids", action="append", help="Exact D3TaLES ID (default: benzene).")
    parser.add_argument("--channel", choices=CHANNELS, default="hole")
    parser.add_argument("--mode", choices=("replay", "fresh", "screening", "outer"), default="replay")
    parser.add_argument("--work-dir", type=Path, default=OUTPUT / "reorganization_states")
    parser.add_argument("--out", type=Path, default=OUTPUT / "reorganization.json")
    calculation_options(parser)
    raise SystemExit(run_report(parser, run))
