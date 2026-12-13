"""Compare calculated redox potentials with measured values in acetonitrile."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

from ase.io import read

from common import (screening_seeds, screening_geometry, refine_geometry, error_metrics,
                    OUTPUT, REFERENCE_DATA, calculation_options, input_hashes, resources,
                     run_report, seed_xyz, state_free_energy)
from core.paths import safe_name, to_float
from core.properties.potentials import disproportionation, redox_potential

PANEL = REFERENCE_DATA / "redox.json"
FC_SEEDS = REFERENCE_DATA / "ferrocene"


def endpoints(row):
    oxidized, reduced = row["event"].split("->")
    return row["id"], oxidized, reduced


def first_charge(row):
    """Read the charge of the oxidized state from its label."""
    _, state, _ = endpoints(row)
    if state.startswith("ox"):
        return int(state[2:] or "1")
    if state == "neu":
        return 0
    if state.startswith("red"):
        return -int(state[3:])
    raise ValueError(f"unknown redox state {state}")


def scores(rows):
    metrics = error_metrics([r["calc_V"] for r in rows], [r["exp_V"] for r in rows])
    return {key if key in ("n", "pearson", "spearman") else key + "_V": value
            for key, value in metrics.items()}


def summarize(rows):
    by_family, by_wave, by_study, pairs = (defaultdict(list) for _ in range(4))
    for row in rows:
        by_family[row["family"]].append(row)
        by_wave[str(row["wave"])].append(row)
        by_study[row["study_id"]].append(row)
        pairs[row["id"], row["study_id"]].append(row)
    spacings = []
    for (molecule, study_id), group in pairs.items():
        if sorted(r["wave"] for r in group) != [1, 2]:
            continue
        first, second = sorted(group, key=lambda r: r["wave"])
        exp = first["exp_V"] - second["exp_V"]
        calc = first["calc_V"] - second["calc_V"]
        high, low = sorted(group, key=first_charge, reverse=True)
        spacings.append({"id": molecule, "study_id": study_id, "exp_V": exp, "calc_V": calc,
                         "error_V": calc - exp,
                         "calc_disproportionation": disproportionation(high["calc_V"], low["calc_V"]),
                         "literature_implied_disproportionation": disproportionation(high["exp_V"], low["exp_V"])})
    return {"overall": scores(rows), "molecules": len({r["id"] for r in rows}),
            "studies": len(by_study), "by_family": {k: scores(v) for k, v in by_family.items()},
            "by_wave": {k: scores(v) for k, v in by_wave.items()},
            "by_study": {k: scores(v) for k, v in by_study.items()},
            "wave1_minus_wave2": spacings, "spacing_metrics": scores(spacings)}


def inputs(panel):
    data = json.loads(PANEL.read_text())[panel]
    rows = data["endpoints"]
    if panel == "primary":
        coverage = (len(rows), len({r["id"] for r in rows}), len({r["study_id"] for r in rows}))
        if coverage != (39, 30, 7) or any(row["tier"] != "A" for row in rows):
            raise ValueError("expected the frozen tier-A panel of 39 endpoints, 30 molecules, and 7 studies")
    states = {tuple(key.split(":")): to_float(value) for key, value in data["state_G_eV"].items()}
    return rows, states, data["protocol"]


def archived_record(total, identity, charge, label):
    # Replay has only the total free energy. Carry it through the usual potential formula.
    return {"status": "complete", "thermal_status": "passed", "identity": identity,
            "charge": charge, "method": {"snapshot": label, "solvent": "acetonitrile"},
            "thermal_protocol": {"snapshot": label}, "e_smd_eV": total, "g_thermal_eV": 0.0}


def run(args):
    if getattr(args, "compare_functional", None) and args.mode != "screening":
        raise ValueError("--compare-functional requires --mode screening")
    if args.dft_geometry and args.mode != "screening":
        raise ValueError("--dft-geometry requires --mode screening")
    if args.benchmark is None:
        rows, archived, label = inputs(args.panel)
        hashes = input_hashes(PANEL)
    else:
        if args.mode != "screening":
            raise ValueError("External benchmarks require --mode screening")
        benchmark = json.loads(args.benchmark.read_text(encoding="utf-8"))
        if benchmark["solvent"] != "acetonitrile" or benchmark["reference"] != "Fc+/Fc":
            raise ValueError("Expected experimental measurements in MeCN vs Fc+/Fc")
        rows = benchmark["endpoints"]
        if not rows:
            raise ValueError("Empty experimental benchmark")
        args.panel = safe_name(benchmark.get("name", args.benchmark.stem))
        hashes = {**benchmark.get("input_hashes", {}), **input_hashes(args.benchmark)}
    if args.ids:
        unknown = set(args.ids) - {row["id"] for row in rows}
        if unknown:
            raise ValueError(f"unknown panel IDs: {', '.join(sorted(unknown))}")
        rows = [r for r in rows if r["id"] in args.ids]
    requirements = {("ferrocene", "ox"): (None, 1), ("ferrocene", "neu"): (None, 0)}
    for row in rows:
        gid, oxidized, reduced = endpoints(row)
        charge = first_charge(row)
        for state, q in ((oxidized, charge), (reduced, charge - 1)):
            key = gid, state
            current = row["parent_smiles"], q
            if key in requirements and requirements[key] != current:
                raise ValueError(f"inconsistent identity or charge for {gid}:{state}")
            requirements[key] = current

    if args.mode == "screening":
        return paired_screening(args, rows, requirements, hashes)
    records, failures = {}, {}
    for (gid, state), (smiles, charge) in requirements.items():
        key = gid, state
        if args.mode == "replay":
            records[key] = archived_record(archived[key], smiles or gid, charge, label)
            continue
        directory = args.work_dir / gid
        try:
            if gid == "ferrocene":
                seed = FC_SEEDS / ("oxidized.xyz" if charge else "neutral.xyz")
                hashes.update(input_hashes(seed))
            else:
                seed = seed_xyz(smiles, directory / "seed.xyz")
            mult = 1 + (sum(read(seed).numbers) - charge) % 2
            records[key] = state_free_energy(seed, charge, int(mult), directory / state,
                                             smiles=smiles, thermal_model=args.thermal_model,
                                             **resources(args))
        except (OSError, RuntimeError, ValueError, NotImplementedError) as exc:
            failures[f"{gid}:{state}"] = str(exc)

    results = []
    fc = [("ferrocene", state) for state in ("ox", "neu")]
    for row in rows:
        gid, oxidized, reduced = endpoints(row)
        keys = [(gid, oxidized), (gid, reduced), *fc]
        if any(key not in records for key in keys):
            continue
        calc = redox_potential(*(records[key] for key in keys))["E_vs_Fc_V"]
        if args.mode == "replay" and abs(calc - row["calc_V"]) > 1e-8:
            raise ValueError(f"archived state totals disagree with benchmark {gid}:{row['event']}")
        results.append({**row, "archived_calc_V": row["calc_V"], "calc_V": calc,
                        "error_V": calc - row["exp_V"]})
    return {"status": "complete" if len(results) == len(rows) else "incomplete",
            "mode": args.mode, "panel": args.panel,
            "protocol": label if args.mode == "replay" else "RAPforRTFB portable DFT + " + args.thermal_model,
            "fresh_spin_policy": "lowest multiplicity of correct electron parity; spin ordering unchecked"
            if args.mode == "fresh" else None,
            "scope": "Retrospective measured parent comparison in MeCN on the Fc/Fc+ scale. No fitting.",
            "input_hashes": hashes,
            "requested_endpoints": len(rows), "state_failures": failures,
            "state_record_hashes": {":".join(k): r["record_hash"] for k, r in records.items()
                                    if "record_hash" in r},
            "results": results, "summary": summarize(results)}


def paired_screening(args, rows, requirements, hashes):
    from core.modeling.sp import single_point
    from core.properties.context import require_compatible
    from core.protocol import ACTIVE_SP
    from core.selection.output import write_table
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run_screening import reference

    if args.out == OUTPUT / "redox.json":
        args.out = OUTPUT / f"screening_{args.panel}.json"
    root = args.work_dir / "screening" / args.panel
    from core.modeling.solvate import xtb_binary
    xtb_binary()
    limits = resources(args)
    neutral, oxidized = reference(False, directory=root / "ferrocene", **limits)
    fc = oxidized["e_smd_eV"] - neutral["e_smd_eV"]
    hashes.update(input_hashes(FC_SEEDS / "neutral.xyz", FC_SEEDS / "oxidized.xyz"))
    states = {"initial": {}, "refined": {}}
    if args.dft_geometry:
        from core.modeling.dft import optimize_state
        from common import check_graph
        states["dft"] = {}
    seeds, failures, limited = {}, {}, []
    for (gid, state), (smiles, charge) in requirements.items():
        if gid == "ferrocene":
            continue
        print(f"Benchmark {gid} {state}", flush=True)
        directory = root / gid / state
        stage = "initial"
        try:
            if gid not in seeds:
                seeds[gid] = screening_seeds(smiles, root / gid / "conformers")
            xyz, mult, complete = screening_geometry(smiles, seeds[gid], charge, directory)
            if not complete:
                limited.append(f"{gid}:{state}")
            for stage, records in states.items():
                if stage == "refined":
                    xyz = refine_geometry(smiles, xyz, charge, mult, directory, args.threads)
                elif stage == "dft":
                    geometry = optimize_state(xyz, charge, mult, directory=directory / "dft_opt",
                                              retry_step_limit=True, **limits)
                    xyz = geometry["geometry"]
                    check_graph(smiles, xyz)
                record = single_point(xyz, charge, mult, out=directory / stage / "electronic.json", **limits)
                require_compatible([record, neutral, oxidized])
                records[gid, state] = record
        except Exception as exc:
            failures[f"{stage}:{gid}:{state}"] = str(exc)
            print(f"{stage} failed for {gid} {state}: {exc}", flush=True)

    results = []
    for row in rows:
        gid, high, low = endpoints(row)
        result = {key: row[key] for key in ("id", "name", "family", "wave", "study_id", "event", "exp_V")}
        for stage, records in states.items():
            value = None
            if (gid, high) in records and (gid, low) in records:
                value = records[gid, high]["e_smd_eV"] - records[gid, low]["e_smd_eV"] - fc
            result[stage + "_V"] = value
            result[stage + "_error_V"] = None if value is None else value - row["exp_V"]
        results.append(result)
    paired = [r for r in results if r["initial_V"] is not None and r["refined_V"] is not None]

    if args.dft_geometry:
        paired = [r for r in paired if r["dft_V"] is not None]

    def statistics(stage, cohort):
        return summarize([dict(r, calc_V=r[stage + "_V"], error_V=r[stage + "_error_V"])
                          for r in cohort if r[stage + "_V"] is not None])

    write_table(results, args.out.with_suffix(".csv"))
    report = {"status": "complete" if len(paired) == len(rows) else "incomplete",
              "mode": args.mode, "panel": args.panel, "requested_endpoints": len(rows),
              "matched_endpoints": len(paired), "state_failures": failures, "limited_sampling": limited,
              "reference_eV": fc, "single_point": ACTIVE_SP, "input_hashes": hashes,
              "scope": "Measured soluble parent potentials in MeCN vs Fc. Electronic energies, parity spins.",
              "state_hashes": {stage: {f"{gid}:{state}": rec["record_hash"]
                                      for (gid, state), rec in records.items()} for stage, records in states.items()},
              "results": results, "summary": {stage: statistics(stage, results) for stage in states},
              "matched": {stage: statistics(stage, paired) for stage in states}}
    shifts = {r["id"]: r["local_exp_V"] - r["exp_V"] for r in rows if "local_exp_V" in r}
    report["reference_audit"] = {
        "fc_neutral_eV": neutral["e_smd_eV"],
        "fc_oxidized_eV": oxidized["e_smd_eV"],
        "local_minus_panel_V": shifts,
        "by_event": {
            event: {stage: statistics(stage, [r for r in results if r["event"] == event])["overall"]
                    for stage in states}
            for event in sorted({r["event"] for r in rows})
        },
        "state_qc": {stage: {f"{gid}:{state}": rec["qc"] for (gid, state), rec in records.items()}
                     for stage, records in states.items()},
    }
    if getattr(args, "compare_functional", None):
        stage = "dft" if args.dft_geometry else "refined"
        comparison = compare_functionals(args.compare_functional, results, stage, states[stage],
                                         neutral, oxidized, root / "functionals" / stage, limits)
        report["functional_comparison"] = comparison
        if comparison["failures"] or comparison["matched_endpoints"] != len(results):
            report["status"] = "incomplete"
    if paired:
        report["absolute_error_improved"] = sum(abs(r["refined_error_V"]) < abs(r["initial_error_V"]) for r in paired)
        report["change_in_MAE_V"] = (report["matched"]["refined"]["overall"]["MAE_V"]
                                     - report["matched"]["initial"]["overall"]["MAE_V"])
        from core.paths import atomic_write_json
        atomic_write_json(args.out, report)
        plot_errors(paired, args.out)
    return report


def compare_functionals(functionals, rows, stage, states, neutral, oxidized, root, limits):
    """Change only the single-point functional on the same geometries and spins."""
    from core.modeling.sp import single_point
    from core.properties.context import require_compatible
    from core.protocol import ACTIVE_SP

    baseline = ACTIVE_SP["xc"]
    methods = list(dict.fromkeys([baseline, *functionals]))
    references, failures, hashes = {}, {}, {}
    results = [{k: row[k] for k in ("id", "event", "exp_V")} for row in rows]
    for xc in methods:
        records = {}
        hashes[xc] = {}
        inputs = {("ferrocene", "neutral"): neutral, ("ferrocene", "oxidized"): oxidized}
        for (gid, state), source in {**inputs, **states}.items():
            try:
                record = source
                if xc != baseline:
                    print(f"Single point {xc} {gid} {state}", flush=True)
                    record = single_point(source["geometry"], source["charge"], source["mult"],
                                          settings={"xc": xc}, retry_scf=True,
                                          out=root / xc / gid / (state + ".json"), **limits)
                if record["method"]["xc"] != xc:
                    raise ValueError("unexpected functional")
                records[gid, state] = record
                hashes[xc][f"{gid}:{state}"] = record["record_hash"]
            except Exception as exc:
                failures[f"{xc}:{gid}:{state}"] = str(exc)
                print(f"{xc} failed for {gid} {state}: {exc}", flush=True)
                if gid == "ferrocene":
                    break
        if not inputs.keys() <= records.keys():
            continue
        require_compatible(list(records.values()))
        fc = records["ferrocene", "oxidized"]["e_smd_eV"] - records["ferrocene", "neutral"]["e_smd_eV"]
        references[xc] = fc
        for row in results:
            gid, high, low = endpoints(row)
            if (gid, high) in records and (gid, low) in records:
                value = records[gid, high]["e_smd_eV"] - records[gid, low]["e_smd_eV"] - fc
                row[xc] = {"calc_V": value, "error_V": value - row["exp_V"]}

    matched = [r for r in results if all(xc in r for xc in methods)]
    metrics = {}
    for xc in methods:
        stats = scores([dict(r, **r[xc]) for r in matched])
        if len(matched) > 1:
            # Removing the mean error cancels any common reference offset.
            stats["centered_MAE_V"] = sum(abs(r[xc]["error_V"] - stats["bias_V"])
                                          for r in matched) / len(matched)
        metrics[xc] = stats
        print(f"{xc} on {stage} geometries: {stats}", flush=True)
    return {"geometry_stage": stage, "baseline": baseline, "reference_eV": references,
            "matched_endpoints": len(matched), "matched_metrics": metrics,
            "results": results, "state_hashes": hashes, "failures": failures}


def plot_errors(rows, path):
    from statistics import mean
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), layout="constrained")
    limits = [r[k] for r in rows for k in ("exp_V", "initial_V", "refined_V")]
    families = sorted({r["family"] for r in rows})
    for index, (stage, color) in enumerate([("initial", "#295789"), ("refined", "#c65129")]):
        ax = axes[0, index]
        ax.scatter([r["exp_V"] for r in rows], [r[stage+"_V"] for r in rows], color=color)
        ax.plot([min(limits), max(limits)], [min(limits), max(limits)], "--", color="gray")
        ax.set(title=stage.capitalize(), xlabel="Measured (V vs Fc)", ylabel="Predicted (V vs Fc)", aspect="equal")
        errors = [r[stage+"_error_V"] for r in rows]
        axes[1, 0].scatter(errors, range(len(rows)), label=stage, color=color, s=14)
        means = [mean(abs(r[stage+"_error_V"]) for r in rows if r["family"] == f)
                 for f in families]
        axes[1, 1].barh([i + .36*index for i in range(len(families))], means, height=.35, color=color)
    axes[1, 0].axvline(0, color="gray", ls="--")
    axes[1, 0].set(xlabel="Predicted minus measured (V)", ylabel="Matched endpoint index")
    axes[1, 0].legend()
    axes[1, 1].set_yticks([i+.18 for i in range(len(families))], families)
    axes[1, 1].set_xlabel("Mean absolute error (V)")
    fig.suptitle(f"Measured parent potentials in acetonitrile ({len(rows)} paired steps)")
    for extension in (".png", ".pdf"):
        fig.savefig(path.with_suffix(extension), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-functional", action="append", choices=("pbe0", "b3lyp"),
                        help="Compare single points against the baseline on DFT geometries "
                             "if requested, otherwise refined geometries. Repeatable.")
    parser.add_argument("--dft-geometry", action="store_true",
                        help="Also optimize the refined geometries with DFT/SMD for comparison")
    parser.add_argument("--benchmark", type=Path, help="External MeCN benchmark JSON for screening mode.")
    parser.add_argument("--panel", choices=("primary", "bmepz"), default="primary")
    parser.add_argument("--mode", choices=("replay", "fresh", "screening"), default="replay")
    parser.add_argument("--id", dest="ids", action="append", help="Select an exact panel ID, repeatable.")
    parser.add_argument("--thermal-model", choices=("qrrho", "rrho"), default="qrrho")
    parser.add_argument("--work-dir", type=Path, default=OUTPUT / "redox_states")
    parser.add_argument("--out", type=Path, default=OUTPUT / "redox.json")
    calculation_options(parser)
    raise SystemExit(run_report(parser, run))
