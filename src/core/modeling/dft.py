"""Optimize molecular geometries and calculate thermal corrections."""
from collections import deque
from pathlib import Path
import sys

import numpy as np
from ase import Atoms
from ase.io import read
from core import backend
from core.paths import DFT, UMA, LIBRARY, HARTREE_EV, write_xyz
from core.protocol import GEOMETRY, SCREEN_GEOMETRY, file_hash, protocol_hash, load_record, write_record, runtime_versions
from .sp import make_mf, electronic_checks, solve_checked
from .jobs import run_rows


def _atoms(molecule):
    return Atoms([molecule.atom_symbol(i) for i in range(molecule.natm)],
                 positions=molecule.atom_coords(unit="Angstrom"))


def thermal_correction(mf, *, directory, temperature=298.15, pressure=101325.0,
                       model="rrho", cutoffs=(25.0, 50.0, 100.0)):
    """Get the thermal correction from a DFT Hessian."""
    from pyscf.hessian import thermo
    from pyscf.data import nist
    from scipy.constants import Boltzmann, Planck, speed_of_light
    if temperature <= 0 or pressure <= 0 or model not in ("rrho", "qrrho"):
        raise ValueError("positive thermodynamic conditions and rrho/qrrho required")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    gradient = mf.nuc_grad_method()
    gradient.grid_response = True
    center = backend.host_array(gradient.kernel())
    if not np.isfinite(center).all() or np.max(np.abs(center)) > 4.5e-4:
        raise ValueError("geometry fails maximum Cartesian gradient threshold")
    hessian_driver = mf.Hessian()
    hessian_driver.grid_response = True
    hessian = backend.host_array(hessian_driver.kernel())
    n = mf.mol.natm
    matrix = hessian.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    np.save(directory / "hessian.npy", hessian)
    np.save(directory / "gradient.npy", center)
    if not np.isfinite(matrix).all() or np.max(np.abs(matrix - matrix.T)) > 1e-6:
        raise ValueError("Hessian fails finite/symmetry check")
    original_molecule = mf.mol.copy()
    original_energy = float(mf.e_tot)
    coords = original_molecule.atom_coords()
    target = next((i for i in range(n) if mf.mol.atom_charge(i) == 8), n - 1)
    columns = [(0, 1), (target, 2)]
    probes = []
    scanner = gradient.as_scanner()
    for atom, axis in columns:
        for step in (0.0005, 0.001):
            gradients = []
            for sign in (-1, 1):
                displaced = coords.copy()
                displaced[atom, axis] += sign * step
                molecule = original_molecule.copy().set_geom_(displaced, unit="Bohr")
                _, value = scanner(molecule)
                if not scanner.base.converged:
                    raise ValueError("displaced-gradient SCF did not converge")
                gradients.append(np.asarray(backend.host_array(value)).ravel())
            fd = (gradients[1] - gradients[0]) / (2 * step)
            exact = matrix[:, 3 * atom + axis]
            error = float(np.linalg.norm(fd - exact) / max(np.linalg.norm(exact), 1e-12))
            probes.append({"atom": atom, "axis": axis, "step_bohr": step, "relative_error": error})
            np.save(directory / f"probe_{atom}_{axis}_{step}.npy", gradients)
    # Use the original geometry for thermochemistry after the displaced gradients.
    mf.reset(original_molecule)
    mf.e_tot = original_energy
    if any(not np.isfinite(p["relative_error"]) or p["relative_error"] > 0.01 for p in probes):
        raise ValueError(f"Hessian derivative check failed: {probes}")
    modes = thermo.harmonic_analysis(mf.mol, hessian, imaginary_freq=False)
    frequencies = np.asarray(modes["freq_wavenumber"], dtype=float)
    if not np.isfinite(frequencies).all() or np.any(frequencies < -5) or np.any(frequencies == 0):
        raise ValueError("unstable or zero internal vibrational mode")
    partition = thermo.thermo(mf, np.abs(modes["freq_au"]), temperature, pressure)
    # Add electronic spin entropy separately from the nuclear terms.
    nuclear = sum(partition[k][0] for k in ("G_trans", "G_rot", "G_vib"))
    electronic_entropy = -temperature * partition["S_elec"][0]
    rrho = float((nuclear + electronic_entropy) * HARTREE_EV)
    values = {}
    if model == "qrrho":
        # Blend oscillator and rotor entropy for each mode using a fixed rotor inertia.
        nu = np.abs(frequencies) * speed_of_light * 100
        x = Planck * nu / (Boltzmann * temperature)
        expneg = np.exp(-x)
        s_ho = Boltzmann * (x * expneg / (-np.expm1(-x)) - np.log(-np.expm1(-x)))
        inertia = Planck / (8 * np.pi**2 * nu)
        reduced = inertia * 1e-44 / (inertia + 1e-44)
        s_rotor = Boltzmann * (0.5 + np.log(np.sqrt(8 * np.pi**3 * reduced * Boltzmann * temperature / Planck**2)))
        for cutoff in cutoffs:
            if cutoff <= 0:
                raise ValueError("positive rotor cutoff required")
            weight = 1 / (1 + (cutoff / np.abs(frequencies))**4)
            correction = -temperature * float(np.sum((1 - weight) * (s_rotor - s_ho))) / nist.HARTREE2J * HARTREE_EV
            values[str(float(cutoff))] = rrho + correction
        if "50.0" not in values:
            raise ValueError("primary 50 cm^-1 cutoff required")
    protocol = {"model": "PySCF-RRHO" if model == "rrho" else "entropy-only-qRRHO-fixed-inertia",
                "engine": "gpu4pyscf" if backend.is_gpu_mean_field(mf) else "pyscf_cpu",
                "implementation_versions": runtime_versions(),
                "temperature_K": temperature, "pressure_Pa": pressure,
                "standard_state": "1atm" if pressure == 101325 else f"{pressure}Pa",
                "mode_projection": "PySCF mass-weighted translation/rotation exclusion",
                "spin_entropy": "-kT ln(multiplicity)", "frequency_scale": 1.0,
                "primary_cutoff_cm": 50 if model == "qrrho" else None,
                "rotor_inertia_kg_m2": 1e-44 if model == "qrrho" else None,
                "manuscript_kernel_equivalent": False}
    return {"thermal_status": "passed", "thermal_protocol": protocol,
            "g_thermal_eV": values["50.0"] if model == "qrrho" else rrho,
            "thermal_by_cutoff_eV": values, "frequencies_cm": frequencies.tolist(),
            "symmetry_number": int(partition["sym_number"][0]), "derivative_probes": probes,
            "gradient_max_Ha_bohr": float(np.max(np.abs(center)))}


def optimize_state(xyz, charge, mult, *, directory, settings=None, thermal=False,
                   thermal_model="rrho", seed_hessian=None, maxsteps=100, memory_mb=4000, threads=4,
                   retry_step_limit=False):
    xyz = Path(xyz).resolve()
    chosen = {**GEOMETRY, **(settings or {})}
    if charge < 0 and "basis" not in (settings or {}):
        chosen["basis"] = "def2-svpd"
    method = {**chosen, "engine": backend.get_dft_backend_name(),
              "accelerator": backend.resolve_dft_backend(), "implementation_versions": runtime_versions()}
    request = {**method, "maxsteps": maxsteps, "seed_hessian": file_hash(seed_hessian) if seed_hessian else None}
    key = protocol_hash(file_hash(xyz), charge, mult, request)
    directory = Path(directory)
    work = directory / "attempts" / key[:20]
    work.mkdir(parents=True, exist_ok=True)
    geometry_file = work / "geometry.json"
    mf = None
    if geometry_file.exists():
        record = load_record(geometry_file)
    else:
        record, mf = _optimize_geometry(xyz, charge, mult, chosen, method, key, work,
                                        maxsteps, memory_mb, threads, seed_hessian, retry_step_limit)
        if "basis" not in (settings or {}):
            record["thermal_geometry_family"]["basis"] = "def2-svpd if anionic; def2-svp otherwise"
        write_record(geometry_file, record)
    if thermal:
        if thermal_model not in ("rrho", "qrrho"):
            raise ValueError("unknown thermal model")
        thermal_dir = work / thermal_model
        cached = thermal_dir / "result.json"
        if cached.exists():
            return write_record(directory / "result.json", load_record(cached))
        if mf is None:
            mf = make_mf(read(record["geometry"]), charge, mult, chosen, memory_mb=memory_mb, threads=threads)
            solve_checked(mf, record["scf_checkpoint"])
            if abs(float(mf.e_tot) - record["energy_eV"] / HARTREE_EV) > 10 * chosen["conv_tol"]:
                raise RuntimeError("thermal restart changed the electronic energy")
        record.update(thermal_correction(mf, directory=thermal_dir, model=thermal_model))
        for path in thermal_dir.glob("*.npy"):
            record["sources"][str(path.resolve())] = file_hash(path)
        write_record(cached, record)
    return write_record(directory / "result.json", record)


def _optimize_geometry(xyz, charge, mult, chosen, method, key, work, maxsteps, memory_mb, threads, seed_hessian, retry_step_limit):
    from pyscf.geomopt.geometric_solver import kernel
    from pyscf.scf import chkfile
    restart = work / "checkpoint.xyz"
    def make_scanner(path):
        mf = make_mf(read(path), charge, mult, chosen, memory_mb=memory_mb, threads=threads)
        mf.chkfile = str(work / "scf.chk")
        gradient = mf.nuc_grad_method()
        gradient.grid_response = True
        return gradient.as_scanner()

    recent_energies = deque(maxlen=5)
    last = {}

    def checkpoint(env):
        recent_energies.append(float(env["energy"]))
        write_xyz(_atoms(env["mol"]), restart)
        last.update(coords=env["mol"].atom_coords().copy(), mf=env["g_scanner"].base,
                    gradient=np.asarray(backend.host_array(env["gradients"])).copy())

    options = {}
    if seed_hessian and not restart.exists():
        options["hess_data"] = np.load(seed_hessian, allow_pickle=False).tolist()
    scanner = make_scanner(restart if restart.exists() else xyz)
    converged, molecule = kernel(scanner, maxsteps=maxsteps, callback=checkpoint,
                                 assert_convergence=True, convergence_gmax=4.5e-4, **options)
    retried = False
    # PySCF returns False when geomeTRIC exhausts its iteration budget.
    # Give a near-converged geometry more steps if its energy is still falling.
    if (not converged and retry_step_limit and len(recent_energies) == 5
            and np.isfinite(recent_energies).all()
            and recent_energies[0] - recent_energies[-1] > chosen["conv_tol"]
            and np.max(np.linalg.norm(last["gradient"], axis=1)) <= 2 * 4.5e-4):
        retry_steps = min(maxsteps, 50)
        print(f"Geometry reached the step limit. Retrying {work} from its checkpoint "
              f"for up to {retry_steps} steps.", flush=True)
        retried = True
        last.clear()
        converged, molecule = kernel(make_scanner(restart), maxsteps=retry_steps, callback=checkpoint,
                                     assert_convergence=True, convergence_gmax=4.5e-4)
    geometry = (work / "opt.xyz").resolve()
    write_xyz(_atoms(molecule), geometry)
    if last and np.array_equal(last["coords"], molecule.atom_coords()) and last["mf"].converged:
        mf = last["mf"]
        qc = electronic_checks(mf)
        maximum = float(np.max(np.abs(last["gradient"])))
    else:
        mf = make_mf(_atoms(molecule), charge, mult, chosen, memory_mb=memory_mb, threads=threads)
        qc, _ = solve_checked(mf)
        gradient = mf.nuc_grad_method()
        gradient.grid_response = True
        maximum = float(np.max(np.abs(backend.host_array(gradient.kernel()))))
    if not converged or not np.isfinite(maximum) or maximum > 4.5e-4:
        detail = " after checkpoint retry" if retried else ""
        raise RuntimeError(f"geometry optimization failed{detail} (max gradient {maximum})")
    orbitals = work / "optimized.chk"
    chkfile.dump_scf(mf.mol, str(orbitals), float(mf.e_tot), backend.host_array(mf.mo_energy),
                     backend.host_array(mf.mo_coeff), backend.host_array(mf.mo_occ), overwrite_mol=True)
    record = {"status": "complete", "optimization_status": "passed", "step_limit_retried": retried, "thermal_status": "not_requested",
              "charge": int(charge), "mult": int(mult), "method": method, "protocol_hash": key,
              "energy_eV": float(mf.e_tot) * HARTREE_EV,
              "qc": {**qc, "gradient_max_Ha_bohr": maximum}, "geometry": str(geometry),
              "sources": {str(xyz): file_hash(xyz), str(geometry): file_hash(geometry)}}
    if chosen.get("solvent"):
        record["e_smd_eV"] = record["energy_eV"]
    record["thermal_geometry_family"] = dict(method)
    record["scf_checkpoint"] = str(orbitals.resolve())
    record["sources"][str(orbitals.resolve())] = file_hash(orbitals)
    return record, mf


def run_batch(*, from_library=False, screening=False, parent_geometry=None, uma_conformers=None, uma_force_hessian=False, first_passing_hessian=False,
              thermal=False, **kwargs):
    if first_passing_hessian and not thermal:
        raise ValueError("first_passing_hessian requires thermal calculations")
    root = DFT / "screening" if screening else DFT

    def worker(row, directory, **options):
        seeds = {}
        uma_complete = True
        if from_library:
            paths = sorted((LIBRARY / row["id"] / "conformers").glob("conf_*.xyz"))
            mult = int(row["mult_hint"])
        else:
            record = load_record(UMA / row["id"] / row["state"] / "result.json")
            if record.get('status') != 'complete':
                raise ValueError('UMA state did not complete with a valid graph')
            # Use the declared multiplicity until DFT establishes the spin ordering.
            uma_complete = record.get("sampling_complete", True)
            mult = int(row["mult_hint"])
            from .uma import select_conformers
            conformers = select_conformers(record, mult, uma_conformers)
            paths = [Path(c["geometry"]) for c in conformers]
            seeds = {Path(c["geometry"]): c.get("optimizer_hessian") for c in conformers}
            if uma_force_hessian:
                from .uma import force_hessian
                for path in paths:
                    seed = directory / ("uma_hessian_" + protocol_hash(file_hash(path), int(row["charge"]),
                                        mult, record["method"])[:20] + ".npy")
                    if not seed.exists():
                        matrix = force_hessian(path, row["charge"], mult, model=record["method"]["model"])
                        temporary = seed.with_suffix(".tmp.npy")
                        np.save(temporary, matrix)
                        temporary.replace(seed)
                    seeds[path] = seed
        if screening:
            options["retry_step_limit"] = True
            options["settings"] = {k: SCREEN_GEOMETRY[k] for k in ("xc", "grid_level", "conv_tol", "auxbasis", "only_dfj")}
        if parent_geometry:
            paths.append(Path(parent_geometry))
        paths = list({file_hash(path): path for path in paths}.values())
        if not paths:
            raise ValueError("no conformers for declared multiplicity")
        from core.properties.integrity import assess

        charge = int(row["charge"])
        attempts = []
        failures = []
        for index, path in enumerate(paths):
            attempt = {"directory": directory / "conformers" / f"conf_{index:03}",
                       "seed_hessian": seeds.get(path), **options}
            try:
                record = optimize_state(path, charge, mult, thermal=thermal and not first_passing_hessian,
                                        **attempt)
                integrity = assess(row["smiles"], read(record["geometry"]))
                if integrity["passed"]:
                    record["integrity"] = integrity
                    attempts.append((path, attempt, record))
                else:
                    failures.append({"input": record["geometry"], "error": integrity["errors"]})
            except Exception as exc:
                failures.append({"input": str(path), "error": str(exc)})
        if not attempts:
            raise RuntimeError(f"no conformer passed optimization and graph checks: {failures}")

        thermal_coverage = []
        if first_passing_hessian:
            attempts.sort(key=lambda item: item[2]["energy_eV"])
            best = None
            for path, options_for_conformer, geometry in attempts:
                status = "skipped_after_pass"
                if best is None:
                    try:
                        best = optimize_state(path, charge, mult, thermal=True, **options_for_conformer)
                        best["integrity"] = geometry["integrity"]
                        status = "passed"
                    except Exception as exc:
                        failures.append({"input": geometry["geometry"], "stage": "thermal", "error": str(exc)})
                        status = "failed"
                thermal_coverage.append({"geometry": geometry["geometry"], "thermal_status": status})
            if best is None:
                raise RuntimeError(f"no conformer passed thermal checks: {failures}")
        else:
            best = min((record for _, _, record in attempts), key=lambda record: record["energy_eV"])

        completed = [record for _, _, record in attempts]
        return write_record(directory / "result.json", {
            **best, "identity": row["smiles"], "id": row["id"], "state": row["state"],
            "selection": ("lowest geometry-level electronic energy passing thermal checks"
                          if first_passing_hessian else "lowest geometry-level electronic energy among completed conformers"),
            "sampling_complete": uma_complete and not failures,
            "failed_attempts": failures,
            "thermal_coverage": thermal_coverage or [
                {"geometry": record["geometry"], "thermal_status": record["thermal_status"]}
                for record in completed],
            "conformers": [{k: r[k] for k in ("geometry", "energy_eV", "mult")} for r in completed]})
    return run_rows(worker, root, **kwargs)


if __name__ == "__main__":
    from core.cli import main
    raise SystemExit(main(["dft", *sys.argv[1:]]))
