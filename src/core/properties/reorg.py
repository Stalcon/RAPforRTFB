"""Calculate reorganization energies from four-point, solvent, and continuum models."""
from math import pi, sqrt

from core.paths import to_float
from .context import require_compatible

COULOMB_EV_A = 14.3996454784255

# Evidence and sensitivity checks are in the project README.
ENERGY_TOLERANCE_EV = 1e-6
SCF_SPREAD_EV = 0.01
BOND_CHANGE_A = 0.30
HEAVY_RMSD_A = 0.75
ANION_HOMO_EV = 0.0


def nelsen_4pt(e_ox_at_ox, e_ox_at_red, e_red_at_red, e_red_at_ox, *, surface):
    if surface not in ("gas", "equilibrium_solution"):
        raise ValueError("declare gas or equilibrium_solution surface")
    oo, or_, rr, ro = map(to_float, (e_ox_at_ox, e_ox_at_red, e_red_at_red, e_red_at_ox))
    ox, red = or_ - oo, ro - rr
    return {"oxidized_distortion_eV": ox, "reduced_distortion_eV": red,
            "four_point_sum_eV": ox + red, "surface": surface,
            "minimum_consistent": min(ox, red) >= -ENERGY_TOLERANCE_EV,
            "scope": "electronic distortion costs; not a measured transfer rate"}


def _check_state_points(points, home, cross, directory, settings, resources):
    """Compare two guesses at fixed geometry, charge and spin before taking differences."""
    from core.modeling.sp import single_point

    original = points[cross]
    audit = {"cross_guess": original["initial_guess"], "cross_eV": original["energy_eV"],
             "home_eV": points[home]["energy_eV"]}
    checkpoint = directory / f"{cross}.chk"
    if original["initial_guess"] == "projected":
        alternate = directory / f"{cross}_default.json"
        try:
            default = single_point(original["geometry"], original["charge"], original["mult"],
                                   settings=settings, out=alternate, **resources)
        except (RuntimeError, ValueError, OSError) as exc:
            audit["default_error"] = str(exc)
        else:
            require_compatible([original, default])
            audit["default_eV"] = default["energy_eV"]
            audit["spread_eV"] = abs(default["energy_eV"] - original["energy_eV"])
            if default["energy_eV"] < original["energy_eV"]:
                points[cross] = default
                checkpoint = alternate.with_suffix(".chk")

    # Limit reverse projection to disagreement above 10 meV or negative distortion.
    negative = points[cross]["energy_eV"] < audit["home_eV"] - ENERGY_TOLERANCE_EV
    audit["review"] = audit.get("spread_eV", 0) > SCF_SPREAD_EV or "spread_eV" not in audit
    if negative or audit["review"]:
        if not checkpoint.is_file():
            audit["reverse_error"] = "missing cross-point checkpoint"
        else:
            state = points[home]
            try:
                reverse = single_point(state["geometry"], state["charge"], state["mult"],
                                       settings=settings, checkpoint=checkpoint,
                                       out=directory / f"{home}_reverse.json", **resources)
            except (RuntimeError, ValueError, OSError) as exc:
                audit["reverse_error"] = str(exc)
            else:
                require_compatible([state, reverse])
                audit["reverse_guess"] = reverse["initial_guess"]
                audit["reverse_eV"] = reverse["energy_eV"]
                if reverse["energy_eV"] < state["energy_eV"]:
                    points[home] = reverse
        audit["review"] = True
    return audit


def pair_quality(result, points, *, smiles=None):
    """Flag pairs for review using saved geometries and electronic diagnostics."""
    flags = []
    if not result["minimum_consistent"]:
        flags.append("negative_distortion")
    if result.get("home_energy_changed"):
        flags.append("scf_home_energy_changed")
    if any(item.get("spread_eV", 0) > SCF_SPREAD_EV for item in result["scf_comparison"].values()):
        flags.append("scf_guess_disagreement")
    if any(item.get("review") for item in result["scf_comparison"].values()):
        flags.append("scf_cross_point_review")
    homo = {key: point["qc"]["homo_eV"] for key, point in points.items()
            if point["charge"] < 0 and not point["method"].get("solvent")
            and "homo_eV" in point.get("qc", {})}
    if any(value >= ANION_HOMO_EV for value in homo.values()):
        flags.append("nonnegative_gas_anion_homo")
    result["quality"] = {"flags": flags, "gas_anion_homo_eV": homo,
                         "scf_checked_points": sorted(result["scf_comparison"]),
                         "scf_spread_threshold_eV": SCF_SPREAD_EV,
                         "anion_homo_threshold_eV": ANION_HOMO_EV,
                         "energy_tolerance_eV": ENERGY_TOLERANCE_EV}
    if smiles is not None:
        from ase.io import read
        from rdkit import Chem
        from core.paths import canonical_smiles
        from .descriptors import rmsd

        ox, red = (read(points[key]["geometry"]) for key in ("oo", "rr"))
        molecule = Chem.AddHs(Chem.MolFromSmiles(canonical_smiles(smiles)))
        symbols = [atom.GetSymbol() for atom in molecule.GetAtoms()]
        if ox.get_chemical_symbols() != symbols or red.get_chemical_symbols() != symbols:
            flags.append("bond_mapping_unavailable")
        else:
            changes = []
            for bond in molecule.GetBonds():
                i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                a, b = ox.get_distance(i, j), red.get_distance(i, j)
                changes.append({"atoms": [i, j], "elements": [symbols[i], symbols[j]],
                                "oxidized_A": float(a), "reduced_A": float(b),
                                "absolute_change_A": float(abs(a - b))})
            changes.sort(key=lambda item: item["absolute_change_A"], reverse=True)
            heavy = ox.numbers > 1
            displacement = float(rmsd(ox.positions[heavy], red.positions[heavy])) if heavy.any() else None
            # Review thresholds are heuristics, not criteria for bond cleavage.
            stretched = [item for item in changes if item["absolute_change_A"] >= BOND_CHANGE_A]
            if stretched:
                flags.append("large_bond_length_change")
            if displacement is not None and displacement >= HEAVY_RMSD_A:
                flags.append("large_heavy_atom_rmsd")
            result["quality"].update(heavy_atom_rmsd_A=displacement,
                                     bond_change_threshold_A=BOND_CHANGE_A, rmsd_threshold_A=HEAVY_RMSD_A,
                                     largest_bond_change=changes[0] if changes else None,
                                     flagged_bonds=stretched)
    result["needs_review"] = bool(flags)
    return result


def checked_distortions(ox, ox_at_red, red, red_at_ox, directory, *, smiles=None,
                        check_scf=False, **resources):
    """Recheck inconsistent solution points without overwriting redox records."""
    points = dict(ox=ox, ox_at_red=ox_at_red, red=red, red_at_ox=red_at_ox)
    require_compatible(list(points.values()))
    if ox["charge"] != red["charge"] + 1:
        raise ValueError("expected adjacent charge states")
    audit = {}
    for home, cross in (("ox", "ox_at_red"), ("red", "red_at_ox")):
        negative = points[cross]["energy_eV"] < points[home]["energy_eV"] - ENERGY_TOLERANCE_EV
        if negative or (check_scf and points[home]["charge"] != 0):
            audit[cross] = _check_state_points(points, home, cross, directory, None, resources)
    result = nelsen_4pt(*(points[k]["energy_eV"] for k in ("ox", "ox_at_red", "red", "red_at_ox")),
                        surface="equilibrium_solution")
    result["scf_comparison"] = audit
    result["home_energy_changed"] = any(points[k]["energy_eV"] < original["energy_eV"] - ENERGY_TOLERANCE_EV
                                        for k, original in (("ox", ox), ("red", red)))
    return pair_quality(result, {"oo": points["ox"], "rr": points["red"],
                                 "or": points["ox_at_red"], "ro": points["red_at_ox"]}, smiles=smiles)


def calculate_pair(ox_xyz, red_xyz, q_ox, mult_ox, mult_red, *, directory, settings=None,
                   check_scf=False, smiles=None, **resources):
    from pathlib import Path
    from ase.io import read
    from core.modeling.sp import single_point
    from .descriptors import rmsd
    ox_atoms, red_atoms = read(ox_xyz), read(red_xyz)
    if ox_atoms.get_chemical_symbols() != red_atoms.get_chemical_symbols():
        raise ValueError("paired XYZ files must have identical atom order")
    heavy = ox_atoms.numbers > 1
    displacement = rmsd(ox_atoms.positions[heavy], red_atoms.positions[heavy]) if heavy.any() else None
    directory = Path(directory)
    resources["retry_scf"] = True
    points = {}
    audit = {}
    for home, cross, xyz, other, charge, mult in (
        ("oo", "or", ox_xyz, red_xyz, q_ox, mult_ox),
        ("rr", "ro", red_xyz, ox_xyz, q_ox - 1, mult_red),
    ):
        points[home] = single_point(xyz, charge, mult, settings=settings,
                                    out=directory / f"{home}.json", **resources)
        # Start each vertical calculation from the same charge state's density.
        checkpoint = directory / f"{home}.chk"
        points[cross] = single_point(other, charge, mult, settings=settings,
                                     checkpoint=checkpoint if checkpoint.is_file() else None,
                                     out=directory / f"{cross}.json", **resources)
        if check_scf and (charge != 0 or points[cross]["energy_eV"] < points[home]["energy_eV"] - ENERGY_TOLERANCE_EV):
            audit[cross] = _check_state_points(points, home, cross, directory, settings, resources)
    require_compatible(list(points.values()))
    surface = "equilibrium_solution" if points["oo"]["method"].get("solvent") else "gas"
    homo = {k: v["qc"]["homo_eV"] for k, v in points.items() if "homo_eV" in v.get("qc", {})}
    changed = any(item.get("reverse_eV", item["home_eV"]) < item["home_eV"] - ENERGY_TOLERANCE_EV
                  for item in audit.values())
    result = {"home_energy_changed": changed, "anion_homo_eV": homo, "nonnegative_anion_homo": any(e >= ANION_HOMO_EV for e in homo.values()) if homo else None,
            **nelsen_4pt(*(points[k]["energy_eV"] for k in ("oo", "or", "rr", "ro")), surface=surface),
            "initial_guesses": {k: v.get("initial_guess") for k, v in points.items()},
            "scf_comparison": audit, "heavy_atom_rmsd_A": displacement,
            "points": points}
    return pair_quality(result, points, smiles=smiles)


def review_flagged_pair(result, xc, ox_xyz, red_xyz, q_ox, mult_ox, mult_red, *,
                        smiles, directory, settings=None, **resources):
    """Compare all four energies at fixed geometries without replacing the primary result."""
    if not xc or not result["needs_review"]:
        return
    if xc not in ("pbe0", "b3lyp"):
        raise ValueError("Unsupported review functional")
    review = {"xc": xc, "status": "failed"}
    result["functional_review"] = review
    try:
        alternate = calculate_pair(ox_xyz, red_xyz, q_ox, mult_ox, mult_red,
                                   directory=directory / "review" / xc,
                                   settings={**(settings or {}), "xc": xc},
                                   smiles=smiles, check_scf=True, **resources)
        points = alternate.pop("points")
        review.update(status="complete", result=alternate, method=points["oo"]["method"],
                      record_hashes={k: v["record_hash"] for k, v in points.items()},
                      change_eV=alternate["four_point_sum_eV"] - result["four_point_sum_eV"])
    except Exception as exc:
        review["error"] = str(exc)


def directional_relaxation(initial_eq, final_at_initial_eq, final_nonequilibrium, final_eq):
    a, b, c, d = map(to_float, (initial_eq, final_at_initial_eq, final_nonequilibrium, final_eq))
    return {"total_solution_relaxation_eV": c - d,
            "equilibrium_geometry_component_eV": b - d,
            "frozen_slow_increment_eV": c - b, "vertical_charge_change_eV": c - a}


def summarize_relaxations(forward, reverse, tolerance=0.05):
    a, b = (to_float(r["total_solution_relaxation_eV"]) for r in (forward, reverse))
    if not 0 < tolerance < 1:
        raise ValueError("relative tolerance must be between zero and one")
    average = (a + b) / 2
    asymmetry = abs(a - b) / average if average > 0 else None
    return {"forward_eV": a, "reverse_eV": b, "relative_asymmetry": asymmetry,
            "symmetric_approximation_passes": min(a, b) >= 0 and asymmetry is not None and asymmetry <= tolerance,
            "scope": "requires matched nonequilibrium inputs; do not add gas or outer-sphere terms again"}


def _pekar(eps_s, eps_op):
    eps_s, eps_op = to_float(eps_s), to_float(eps_op)
    if not 1 <= eps_op <= eps_s:
        raise ValueError("require 1 <= optical <= static dielectric")
    return 1 / eps_op - 1 / eps_s


def lambda_o(radius_A, eps_s, eps_op, z=1):
    """Estimate the Born solvent response for a single spherical cavity."""
    radius_A, z = to_float(radius_A), to_float(z)
    if radius_A <= 0:
        raise ValueError("positive cavity radius required")
    return COULOMB_EV_A * z**2 / (2 * radius_A) * _pekar(eps_s, eps_op)


def lambda_het(radius_A, electrode_distance_A, eps_s, eps_op, z=1):
    """Estimate the solvent response next to a planar electrode.

    Measure the distance from the ion center to the electrode.
    """
    a, d, z = map(to_float, (radius_A, electrode_distance_A, z))
    if a <= 0 or d < a:
        raise ValueError("sphere must not intersect the electrode")
    return COULOMB_EV_A * z**2 * (1 / (2 * a) - 1 / (4 * d)) * _pekar(eps_s, eps_op)


def lambda_se_contact(radius_A, eps_s, eps_op, z=1, *, partner_radius_A=None, distance_A=None):
    """Estimate the solvent response between two nonoverlapping spheres.

    By default, use equal radii and place the spheres in contact.
    """
    a = to_float(radius_A)
    b = a if partner_radius_A is None else to_float(partner_radius_A)
    d = a + b if distance_A is None else to_float(distance_A)
    z = to_float(z)
    if min(a, b) <= 0 or d < a + b:
        raise ValueError("positive, nonoverlapping cavities required")
    return COULOMB_EV_A * z**2 * (1 / (2 * a) + 1 / (2 * b) - 1 / d) * _pekar(eps_s, eps_op)


def sasa_radius(geometry, probe_radius_A):
    """Return the radius of a sphere with the same solvent-accessible area."""
    from rdkit import Chem
    from rdkit.Chem import rdFreeSASA

    probe_radius_A = to_float(probe_radius_A)
    if probe_radius_A <= 0:
        raise ValueError("positive solvent probe radius required")
    molecule = Chem.MolFromXYZFile(str(geometry))
    if molecule is None or not molecule.GetNumAtoms():
        raise ValueError(f"could not read geometry for solvent-accessible area: {geometry}")
    periodic_table = Chem.GetPeriodicTable()
    radii = [periodic_table.GetRvdw(atom.GetAtomicNum()) for atom in molecule.GetAtoms()]
    options = rdFreeSASA.SASAOpts()
    options.probeRadius = probe_radius_A
    area = to_float(rdFreeSASA.CalcSASA(molecule, radii, opts=options))
    if area <= 0:
        raise ValueError(f"nonpositive solvent-accessible area: {geometry}")
    return sqrt(area / (4 * pi))
