"""Compare gas-phase four-point reorganization energies with D3TaLES calculations."""

import argparse
import csv
import json
import math
from pathlib import Path

from ase.io import read

from common import screening_seeds, screening_conformers, refine_geometry, error_metrics
from core.properties.descriptors import rmsd
from common import OUTPUT, calculation_options, check_graph, input_hashes, resources, run_report, seed_xyz
from core.modeling.dft import optimize_state
from core.paths import ROOT, to_float
from core.properties.reorg import calculate_pair, nelsen_4pt, review_flagged_pair

D3TALES = ROOT / "data" / "D3TaLES" / "d3tales_public.csv"
CHANNELS = {"hole": (1, "cation1"), "electron": (0, "anion1")}
# Allow for rounding in the two component energies and the reported total.
ROUNDING_TOLERANCE_EV = 0.00015


def compare(args, row, hashes):
    from core.paths import safe_name
    gid = safe_name(row["ID_No"] if args.dataset_format == "zollner" else row["_id"])
    if args.dataset_format == "zollner":
        q_ox, _ = CHANNELS[args.channel]
        reference = to_float(row[f"{args.channel.title()} Reorganisation Energy (eV)"])
        if reference < 0:
            raise ValueError("Negative reference reorganization energy")
        report = {"status": "complete", "id": gid, "smiles": row["SMILES"],
                  "mode": args.mode, "channel": args.channel, "reference_eV": reference,
                  "input_hashes": hashes}
        return screening_pairs(args, {"smiles": row["SMILES"]}, report,
                               args.work_dir / gid / args.channel / "screening", q_ox)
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
        settings={"solvent": None}, smiles=row["smiles"], **limits,
    )
    report.update({
        "status": "complete" if comparison["minimum_consistent"] else "invalid_minimum_ordering",
        "fresh_result": comparison, "fresh_minus_reference_eV": comparison["four_point_sum_eV"] - reference,
        "geometry_records": {label: {"hash": data["record_hash"], "method": data["method"]}
                             for label, data in minima.items()},
        "spin_policy": "lowest multiplicity of correct electron parity; spin ordering unchecked",
    })
    return report


def evaluate_pair(args, xyz, mult, q_ox, directory, settings, *, smiles=None):
    pair = calculate_pair(xyz[q_ox], xyz[q_ox-1], q_ox, mult[q_ox], mult[q_ox-1],
                          directory=directory, settings=settings, check_scf=args.check_scf, smiles=smiles, **resources(args))
    pair.pop("points")
    review_flagged_pair(pair, getattr(args, "review_functional", None), xyz[q_ox], xyz[q_ox-1],
                        q_ox, mult[q_ox], mult[q_ox-1], directory=directory,
                        settings=settings, smiles=smiles, **resources(args))
    return pair


def recover_pair(args, smiles, original, xyz, mult, q_ox, directory, settings):
    """Relax both states on the same surface when either distortion is negative."""
    geometries = xyz.copy()
    relaxed = {}
    for charge, component in ((q_ox, "oxidized_distortion_eV"),
                              (q_ox - 1, "reduced_distortion_eV")):
        other = q_ox - 1 if charge == q_ox else q_ox
        seed = other if original[component] < -1e-6 else charge
        record = optimize_state(xyz[seed], charge, mult[charge], settings=settings,
                                directory=directory / str(charge), retry_step_limit=True,
                                **resources(args))
        check_graph(smiles, record["geometry"])
        geometries[charge] = record["geometry"]
        relaxed[str(charge)] = {"seed_charge": seed, "method": record["method"], "hash": record["record_hash"]}
    result = evaluate_pair(args, geometries, mult, q_ox, directory / "points", settings, smiles=smiles)
    result["relaxed_states"] = relaxed
    return result


def match_ion(neutral_xyz, conformers, energy_window):
    """Choose the closest heavy-atom geometry among low-energy ion conformers."""
    neutral = read(neutral_xyz)
    heavy = neutral.numbers > 1
    choices = []
    for item in conformers:
        penalty = item["energy_eV"] - conformers[0]["energy_eV"]
        if penalty > energy_window:
            continue
        ion = read(item["geometry"])
        if ion.get_chemical_symbols() != neutral.get_chemical_symbols():
            raise ValueError("Conformer atom order mismatch")
        distance = rmsd(neutral.positions[heavy], ion.positions[heavy])
        choices.append((distance, penalty, item["geometry"]))
    distance, penalty, geometry = min(choices)
    return geometry, {"eligible": len(choices), "energy_penalty_eV": penalty,
                      "lowest_energy_rmsd_A": choices[0][0], "selected_rmsd_A": distance}


def screening_pairs(args, row, report, directory, q_ox):
    smiles = row["smiles"]
    seeds = screening_seeds(smiles, directory / "conformers")
    xyz, mult = {}, {}
    for charge in (0, 2 * q_ox - 1):
        state = directory / str(charge)
        candidates, mult[charge], _ = screening_conformers(smiles, seeds, charge, state)
        xyz[charge] = candidates[0]["geometry"]
        if charge and args.match_window is not None:
            xyz[charge], report["conformer_match"] = match_ion(xyz[0], candidates, args.match_window)
    source = "Zollner DS1" if args.dataset_format == "zollner" else "D3TaLES"
    report["scope"] = f"{source} gas reference. Gas single points and separate equilibrium solution estimates."
    report["comparisons"] = {}
    report["failures"] = {}
    report["before_recovery"] = {}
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
                work = directory / key
                pair = evaluate_pair(args, xyz, mult, q_ox, work, settings, smiles=smiles)
                report["comparisons"][key] = pair
                if args.recover_negative and not pair["minimum_consistent"]:
                    report["before_recovery"][key] = pair
                    pair = recover_pair(args, smiles, pair, xyz, mult, q_ox,
                                        work / "dft_retry", settings)
                    report["comparisons"][key] = pair
                review = pair.get("functional_review", {})
                if review.get("status") == "failed":
                    report["failures"][key + "_review"] = review["error"]
                if not pair["minimum_consistent"]:
                    report["failures"][key] = "Negative distortion component"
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


def valid_totals(rows, key, *, before_retry=False):
    totals = {}
    for row in rows:
        pair = row.get("comparisons", {}).get(key)
        if before_retry:
            pair = row.get("before_recovery", {}).get(key, pair)
        if pair and pair["minimum_consistent"]:
            totals[row["id"]] = pair["four_point_sum_eV"]
    return totals


def benchmark_changes(previous, reports):
    """Measure coverage and compare errors on the same IDs for each surface."""
    changes = {}
    for key in ("initial_gas", "refined_gas", "initial_solution", "refined_solution"):
        old = valid_totals(previous, key)
        seeded = valid_totals(reports, key, before_retry=True)
        new = valid_totals(reports, key)
        common = sorted(old.keys() & new.keys())
        retried = [r["id"] for r in reports if key in r.get("before_recovery", {})]
        flagged = []
        for row in reports:
            pair = row.get("comparisons", {}).get(key, {})
            original = row.get("before_recovery", {}).get(key, {})
            if any(item["review"] for result in (original, pair)
                   for item in result.get("scf_comparison", {}).values()):
                flagged.append(row["id"])
        change = {"previous_valid": len(old), "before_retry_valid": len(seeded),
                  "scf_review": flagged,
                  "current_valid": len(new),
                  "gained": sorted(new.keys() - old.keys()), "lost": sorted(old.keys() - new.keys()),
                  "dft_retries": retried, "recovered": sorted(set(retried) & new.keys())}
        if key.endswith("_gas"):
            reference = {r["id"]: r["reference_eV"] for r in reports if r["id"] in new}
            recovered = change["recovered"]
            change["recovered_eV"] = error_metrics(
                [new[i] for i in recovered], [reference[i] for i in recovered])
            for name, values in (("previous", old), ("current", new)):
                change[name + "_common_eV"] = error_metrics(
                    [values[i] for i in common], [reference[i] for i in common])
        changes[key] = change
    return changes


def run(args):
    if getattr(args, "review_functional", None):
        if args.mode != "screening":
            raise ValueError("--review-functional requires --mode screening")
        args.check_scf = True
    if args.dataset_format == "zollner" and (
            args.mode != "screening" or not args.ids or args.dataset == D3TALES):
        raise ValueError("Zollner requires --mode screening, --dataset and explicit --id values")
    if args.match_window is not None and (not math.isfinite(args.match_window) or args.match_window < 0):
        raise ValueError("--match-window requires a finite nonnegative energy in eV")
    if (args.baseline or args.recover_negative or args.check_scf or args.match_window is not None) and args.mode != "screening":
        raise ValueError("Benchmark options require --mode screening")
    if args.mode == "outer":
        if args.out == OUTPUT / "inner/d3tales/baseline/reorganization.json":
            args.out = OUTPUT / "outer/outer_audit.json"
        return audit_outer(args.refined)
    previous = None
    if args.baseline:
        baseline = json.loads(args.baseline.read_text())
        if baseline["mode"] != "screening" or baseline["channel"] != args.channel:
            raise ValueError("Baseline must be a screening report for the same channel")
        previous = baseline["results"]
        available = {r["id"]: r for r in previous}
        ids = list(dict.fromkeys(args.ids or available))
        missing = set(ids) - available.keys()
        if not ids or missing:
            raise ValueError(f"Expected a nonempty baseline containing all IDs. Missing: {sorted(missing)}")
        previous = [available[gid] for gid in ids]
        if args.out == OUTPUT / "inner/d3tales/baseline/reorganization.json":
            args.out = OUTPUT / "inner" / args.dataset_format / "retries" / f"{args.baseline.stem}_retry.json"
        if args.out.resolve() == args.baseline.resolve():
            raise ValueError("Choose an output separate from the baseline")
    else:
        ids = list(dict.fromkeys(args.ids or ["06ASFG"]))
    wanted = set(ids)
    with args.dataset.open(newline="", encoding="utf-8-sig") as stream:
        rows = {}
        for row in csv.DictReader(stream):
            gid = row["ID_No"] if args.dataset_format == "zollner" else row["_id"]
            if gid in wanted:
                if gid in rows:
                    raise ValueError(f"Duplicate dataset ID {gid}")
                rows[gid] = row
    hashes = input_hashes(args.dataset)
    if previous:
        for old in previous:
            if old.get("input_hashes") and set(old["input_hashes"].values()) != set(hashes.values()):
                raise ValueError("Baseline uses a different dataset")
    reports = []
    for index, gid in enumerate(ids, 1):
        print(f"{args.channel} {index}/{len(ids)} {gid}", flush=True)
        try:
            reports.append(compare(args, rows[gid], hashes))
        except Exception as exc:
            reports.append({"id": gid, "status": "failed", "error": str(exc)})
    if args.mode != "screening" and len(ids) == 1:
        return reports[0]
    if args.out == OUTPUT / "inner/d3tales/baseline/reorganization.json":
        args.out = OUTPUT / "inner" / args.dataset_format / "baseline" / f"reorganization_{args.mode}_{args.channel}.json"
    paired = [r for r in reports if all(r.get("comparisons", {}).get(stage, {}).get("minimum_consistent")
                                        for stage in ("initial_gas", "refined_gas"))]
    metrics = {}
    for stage in ("initial_gas", "refined_gas"):
        components = ["four_point_sum_eV"]
        if args.dataset_format == "d3tales":
            components.extend(("oxidized_distortion_eV", "reduced_distortion_eV"))
        for component in components:
            metrics[f"{stage}_{component}"] = error_metrics(
                [r["comparisons"][stage][component] for r in paired],
                [r["reference_eV"] if component == "four_point_sum_eV" else r["reference_replay"][component]
                 for r in paired])
    # A nonnegative occupied orbital is a warning, not a reason to censor a result.
    anion_review = {stage: [r["id"] for r in reports
                            if r.get("comparisons", {}).get(stage, {}).get("nonnegative_anion_homo")]
                    for stage in ("initial_gas", "refined_gas")}
    comparison = benchmark_changes(previous, reports) if previous else None
    return {"status": "complete" if all(r["status"] == "complete" for r in reports) else "incomplete",
            "nonnegative_anion_homo_ids": anion_review,
            "recover_negative": args.recover_negative, "baseline_comparison": comparison,
            "check_scf": args.check_scf, "match_window_eV": args.match_window,
            "mode": args.mode, "channel": args.channel, "requested": len(ids), "matched_gas_eV": metrics,
            "results": reports}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refined", type=Path, default=ROOT / "calcs/shortlist-solvation")
    parser.add_argument("--dataset-format", choices=("d3tales", "zollner"), default="d3tales")
    parser.add_argument("--dataset", type=Path, default=D3TALES)
    parser.add_argument("--baseline", type=Path, help="Repeat the IDs in an earlier screening report")
    parser.add_argument("--review-functional", choices=("pbe0", "b3lyp"),
                        help="Check SCF guesses and compare flagged pairs with another functional")
    parser.add_argument("--check-scf", action="store_true",
                        help="Compare default and projected charged cross-point guesses")
    parser.add_argument("--match-window", type=float, metavar="EV",
                        help="Match ion geometry to neutral within EV of the lowest UMA ion energy")
    parser.add_argument("--recover-negative", action="store_true",
                        help="Relax both charge states with DFT once for inconsistent pairs")
    parser.add_argument("--id", dest="ids", action="append", help="Exact dataset ID, repeatable.")
    parser.add_argument("--channel", choices=CHANNELS, default="hole")
    parser.add_argument("--mode", choices=("replay", "fresh", "screening", "outer"), default="replay")
    parser.add_argument("--work-dir", type=Path, default=OUTPUT / "inner/states")
    parser.add_argument("--out", type=Path, default=OUTPUT / "inner/d3tales/baseline/reorganization.json")
    calculation_options(parser)
    raise SystemExit(run_report(parser, run))
