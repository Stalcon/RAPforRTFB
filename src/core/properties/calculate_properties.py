"""Calculate screening properties and record which criteria still need evidence."""
from core.paths import RESULTS, atomic_write_json, load_config, safe_name, to_float
from core.properties import descriptors
from core.properties.polymer import vinylbenzyl_repeat
from core.selection.scoring import capacity_ceiling_decision, scorecard_row

PROPERTY_ROOT = RESULTS / "properties"


def report_path(gid, *, root=PROPERTY_ROOT):
    return root / safe_name(gid) / "properties.json"


def prepared_capacities(manifest):
    """Read declared polymer design ceilings already evaluated during preparation."""
    import json

    path = manifest.with_name("preparation.json")
    return json.loads(path.read_text()).get("capacity", {}) if path.is_file() else {}


def prepare_report(rows, prepared, thresholds, *, root=PROPERTY_ROOT):
    gid = rows[0]["id"]
    by_delta = {int(row["n_e"]): row for row in rows}
    rest = by_delta[0]
    descriptor = descriptors.solubility_proxy(rest["smiles"])
    # Count adjacent manifest states outward from rest on each branch.
    branches = {}
    for name, direction in (("oxidation", 1), ("reduction", -1)):
        delta = direction
        while delta in by_delta:
            delta += direction
        electrons = abs(delta) - 1
        branches[name] = {"assumed_electrons": electrons, "theoretical_mAh_g":
                          descriptors.capacity(descriptor["mol_weight_g_mol"], electrons)}
    minimum = thresholds["material_capacity"][0]
    electrons = max(branch["assumed_electrons"] for branch in branches.values())
    repeat = vinylbenzyl_repeat(rest["smiles"], electrons) if electrons else None
    # Older preparation reports wrote a single empty ceiling for unspecified designs.
    if repeat and (not prepared or (len(prepared) == 1 and prepared[0].get("capacity_ceiling_mAh_g") is None)):
        prepared = [repeat]
    capacities = []
    for design in prepared or ({"capacity_ceiling_mAh_g": None},):
        ceiling = design["capacity_ceiling_mAh_g"]
        capacities.append({**design, "minimum_mAh_g": minimum,
                           "decision": capacity_ceiling_decision(ceiling, minimum)})
    below_floor = all(item["decision"] == "fail" for item in capacities)
    candidate = {"identity": gid, "operating_context": "screening", "route_context": "unspecified"}
    evidence = {}
    if below_floor:
        evidence["material_capacity"] = {
            **candidate, "qualified": True,
            "capacity_ceiling_mAh_g": max(to_float(item["capacity_ceiling_mAh_g"]) for item in capacities)}
    calculations = {
        "route_thermodynamics": {"status": "pending", "reason": "balanced grafting reaction records required"},
        "motif_association": {"status": "pending", "reason": "matched pair and frozen fragment records required"},
        "occupancy_sensitivity": {"status": "pending", "reason": "matched polymer occupancy records required"},
    }
    report = {
        "id": gid, "smiles": rest["smiles"], "descriptors": descriptor,
        "molecular_capacity": {"scope": "single molecule; assumes all adjacent manifest states are accessible",
                               **branches},
        "ideal_repeat": repeat, "polymer_capacity": capacities, "polymer_calculations": calculations,
        "scorecard": scorecard_row(candidate, evidence, thresholds),
        "redox_status": "skipped" if below_floor else "pending",
        "reorganization": {"status": "pending"},
    }
    atomic_write_json(report_path(gid, root=root), report)
    return report


def _state_checkpoint(directory, record):
    from core.protocol import file_hash

    state_dir = directory / record["state"]
    if record.get("geometry_source") in ("uma", "xtb_alpb"):
        state_dir = state_dir / "conformers" / file_hash(record["geometry"])
    checkpoint = state_dir / "electronic.chk"
    return checkpoint if checkpoint.is_file() else None


def outer_sphere_report(waves, records, *, mediator_radius_A=None, distance_A=None):
    from functools import cache
    from core.properties.reorg import lambda_o, lambda_se_contact, sasa_radius

    solvent = load_config("electrolyte")["solvent"]
    probe_radius = solvent["probe_radius_A"]
    eps_s, eps_op = solvent["eps_r"], solvent["eps_optical"]

    @cache
    def state_radius(delta):
        return sasa_radius(records[delta]["geometry"], probe_radius)

    pairs = []
    for wave in waves:
        start, end = wave["from_delta"], wave["to_delta"]
        pair = {"from_delta": start, "to_delta": end}
        try:
            initial, final = records[start], records[end]
            if any(record["method"].get("solvent") != solvent["name"] for record in (initial, final)):
                raise ValueError("outer-sphere solvent must match both electronic records")
            electrons = abs(final["charge"] - initial["charge"])
            if electrons != 1:
                raise ValueError("outer-sphere estimate requires an adjacent one-electron wave")
            initial_radius, final_radius = state_radius(start), state_radius(end)
            radius = (initial_radius + final_radius) / 2
            if mediator_radius_A is None:
                energy = lambda_o(radius, eps_s, eps_op, electrons)
            else:
                separation = radius + mediator_radius_A if distance_A is None else distance_A
                energy = lambda_se_contact(radius, eps_s, eps_op, electrons,
                                           partner_radius_A=mediator_radius_A, distance_A=separation)
                pair["center_distance_A"] = separation
            pair.update(status="complete", lambda_outer_eV=energy, charge_transfer_e=electrons,
                        from_radius_A=initial_radius, to_radius_A=final_radius, candidate_radius_A=radius)
        except (OSError, ValueError, RuntimeError) as exc:
            pair.update(status="failed", error=str(exc))
        pairs.append(pair)
    comparison = {
        "status": "pending" if not pairs else "partial" if any(p["status"] == "failed" for p in pairs) else "complete",
        "model": "born_single_cavity" if mediator_radius_A is None else "marcus_two_sphere",
        "solvent": solvent["name"], "eps_static": eps_s, "eps_optical": eps_op,
        "radius_method": "equivalent sphere from RDKit FreeSASA using van der Waals radii",
        "probe_radius_A": probe_radius, "geometry_source": next(iter(records.values()), {}).get("geometry_source"),
        "pairs": pairs,
    }
    if mediator_radius_A is not None:
        comparison.update(mediator_radius_A=mediator_radius_A,
                          distance_model="contact" if distance_A is None else "specified")
    return comparison


def finish_report(report, waves, records, args, directory, *, root=PROPERTY_ROOT):
    from core.properties.reorg import checked_distortions, review_flagged_pair

    report["redox_status"] = "complete"
    lower, upper = load_config("scorecard_config")["THRESHOLDS"]["redox_window"]
    report["redox_screen"] = [
        {**wave, "inside_configured_window": lower <= wave["potential_V_vs_Fc"] <= upper}
        for wave in waves
    ]
    in_window = {(wave["from_delta"], wave["to_delta"]) for wave in report["redox_screen"]
                 if wave["inside_configured_window"]}
    for name, direction in (("oxidation", 1), ("reduction", -1)):
        delta = 0
        while (delta, delta + direction) in in_window:
            delta += direction
        branch = report["molecular_capacity"][name]
        branch["electrons_inside_screening_window"] = abs(delta)
        branch["estimated_window_mAh_g"] = descriptors.capacity(
            report["descriptors"]["mol_weight_g_mol"], abs(delta))
        if report["ideal_repeat"]:
            branch["estimated_repeat_window_mAh_g"] = descriptors.capacity(
                report["ideal_repeat"]["mass_g_mol"], abs(delta))
    if getattr(args, "outer_sphere", False):
        report["outer_sphere"] = outer_sphere_report(
            waves, records, mediator_radius_A=args.mediator_radius, distance_A=args.mediator_distance)
    if args.reorganization:
        from core.modeling.sp import single_point

        pairs = []
        for wave in waves:
            high, low = sorted((wave["from_delta"], wave["to_delta"]), reverse=True)
            ox, red = records[high], records[low]
            label = {"from_delta": wave["from_delta"], "to_delta": wave["to_delta"]}
            try:
                from ase.io import read

                if read(ox["geometry"]).get_chemical_symbols() != read(red["geometry"]).get_chemical_symbols():
                    raise ValueError("paired geometries need matching atom order")
                pair = directory / f"reorganization_{low}_{high}"
                options = {"threads": args.threads, "memory_mb": args.memory_mb, "retry_scf": True}
                ox_at_red = single_point(red["geometry"], ox["charge"], ox["mult"],
                                         out=pair / "ox_at_red.json", checkpoint=_state_checkpoint(directory, ox), **options)
                red_at_ox = single_point(ox["geometry"], red["charge"], red["mult"],
                                         out=pair / "red_at_ox.json", checkpoint=_state_checkpoint(directory, red), **options)
                xc = getattr(args, "review_functional", None)
                check = bool(xc or getattr(args, "check_scf", False) or getattr(args, "finalists", None))
                result = checked_distortions(ox, ox_at_red, red, red_at_ox, pair, smiles=report["smiles"],
                                             check_scf=check, **options)
                review_flagged_pair(result, xc, ox["geometry"], red["geometry"], ox["charge"],
                                    ox["mult"], red["mult"], smiles=report["smiles"], directory=pair,
                                    threads=args.threads, memory_mb=args.memory_mb)
                pairs.append({**label, "status": "complete", **result})
            except Exception as exc:
                pairs.append({**label, "status": "failed", "error": str(exc)})
        status = "pending" if not pairs else "partial" if any(p["status"] == "failed" for p in pairs) else "complete"
        report["reorganization"] = {"status": status, "geometry_source": next(iter(records.values())).get(
                                        "geometry_source", "uma" if args.uma_geometry else "dft"),
                                    "pairs": pairs}
    atomic_write_json(report_path(report["id"], root=root), report)
    if args.reorganization and any(p.get("functional_review", {}).get("status") == "failed" for p in pairs):
        return False
    return all(report[name]["status"] != "partial" for name in ("reorganization", "outer_sphere") if name in report)
