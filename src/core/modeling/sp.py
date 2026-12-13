"""DFT single points and matched-reference bookkeeping."""
from copy import copy
from functools import wraps
import gc
import importlib
from pathlib import Path
import sys

import numpy as np
from ase.io import read
from core import backend
from core.paths import DFT, SP, UMA, HARTREE_EV, free_energy
from core.protocol import ACTIVE_SP, file_hash, protocol_hash, load_record, write_record, audit, runtime_versions
from .jobs import run_rows


def def2_cores(atoms, basis):
    """Return the number of replaced core electrons per def2 atom type."""
    cores = {}
    for symbol, number in zip(atoms.get_chemical_symbols(), atoms.numbers):
        name = basis.get(symbol, basis.get("default")) if isinstance(basis, dict) else basis
        if number <= 36 or not isinstance(name, str) or not name.lower().startswith("def2"):
            continue
        if number <= 54:
            cores[symbol] = 28
        elif number <= 57:
            cores[symbol] = 46
        elif 72 <= number <= 86:
            cores[symbol] = 60
        else:
            raise ValueError(f"No supported def2 basis and ECP combination for {symbol}")
    return cores


def configure_smd_cds(solvent):
    """Use proton numbers for the SMD cavity, dispersion and solvent structure term."""
    if not solvent.mol.has_ecp():
        return
    module = importlib.import_module(type(solvent).__module__)
    original = module.get_cds_legacy
    solvent._rap_cds = True
    if getattr(original, "_rap_cds", False):
        return

    # Both the energy and gradient drivers call this module function.
    @wraps(original)
    def cds(smdobj):
        if not getattr(smdobj, "_rap_cds", False):
            return original(smdobj)
        from pyscf.data.elements import charge
        local = copy(smdobj)
        local.mol = copy(smdobj.mol)
        numbers = np.array([charge(symbol) for symbol in smdobj.mol.elements], dtype=np.int32)
        local.mol.atom_charges = lambda: numbers
        return original(local)

    cds._rap_cds = True
    module.get_cds_legacy = cds


def make_mf(atoms, charge, mult, settings=None, *, memory_mb=4000, threads=4, dft_module=None):
    from pyscf import gto, lib
    settings = {**ACTIVE_SP, **(settings or {})}
    symbols = atoms.get_chemical_symbols()
    basis = settings["basis"]
    cores = def2_cores(atoms, basis)
    ecp = {symbol: basis.get(symbol, basis.get("default")) if isinstance(basis, dict) else basis
           for symbol in cores}
    electrons = int(sum(atoms.numbers)) - sum(cores.get(s, 0) for s in symbols) - int(charge)
    if int(charge) != charge or int(mult) != mult or mult < 1 or mult - 1 > electrons or (electrons - mult + 1) % 2:
        raise ValueError("invalid charge/multiplicity for this geometry")
    if memory_mb < 256 or threads < 1:
        raise ValueError("positive threads and at least 256 MB required")
    lib.num_threads(threads)
    mol = gto.M(atom=list(zip(symbols, atoms.positions)),
                unit="Angstrom", basis=basis, ecp=ecp, charge=int(charge), spin=int(mult) - 1,
                max_memory=memory_mb, verbose=0)
    for index, symbol in enumerate(symbols):
        if symbol in cores and mol.atom_nelec_core(index) != cores[symbol]:
            raise ValueError(f"Missing or incorrect def2 ECP for {symbol}")
    module = dft_module if dft_module is not None else backend.get_dft_module()
    mf = module.RKS(mol) if mult == 1 else module.UKS(mol)
    mf.xc = settings["xc"]
    if settings.get("dispersion"):
        mf.disp = settings["dispersion"]
    if settings["density_fit"]:
        mf = mf.density_fit(auxbasis=settings.get("auxbasis"), only_dfj=settings["only_dfj"])
    mf.grids.level = settings["grid_level"]
    if settings.get("solvent"):
        mf = mf.SMD()
        mf.with_solvent.solvent = settings["solvent"]
        if cores:
            configure_smd_cds(mf.with_solvent)
        if "solvent_grid_order" in settings:
            mf.with_solvent.lebedev_order = settings["solvent_grid_order"]
    mf.conv_tol = settings["conv_tol"]
    mf.max_cycle = settings["max_cycle"]
    return mf


def electronic_checks(mf):
    if not mf.converged or not np.isfinite(float(mf.e_tot)):
        raise RuntimeError("SCF did not converge to a finite energy")
    spin = mf.mol.spin / 2
    actual = float(mf.spin_square()[0])
    error = abs(actual - spin * (spin + 1))
    if not np.isfinite(actual) or error > 0.1:
        raise RuntimeError(f"spin contamination: |S^2-S(S+1)|={error}")
    checks = {"scf_converged": True, "s2": actual, "spin_error": error,
              "spin_ordering_verified": False}
    if isinstance(mf.mol.natm, int) and mf.mol.has_ecp():
        if getattr(getattr(mf, "with_solvent", None), "_rap_cds", False):
            checks["smd_cds_atomic_numbers"] = True
        checks["ecp_core_electrons"] = {
            mf.mol.atom_pure_symbol(i): mf.mol.atom_nelec_core(i)
            for i in range(mf.mol.natm) if mf.mol.atom_nelec_core(i)
        }
    return checks


def solve_checked(mf, checkpoint=None, *, retry_scf=False):
    from pyscf.scf import hf, uhf
    if checkpoint:
        try:
            guess = (hf if mf.mol.spin == 0 else uhf).init_guess_by_chkfile(
                mf.mol, str(checkpoint), project=True)
            if backend.is_gpu_mean_field(mf):
                import cupy
                guess = cupy.asarray(guess)
            mf.kernel(dm0=guess)
            return electronic_checks(mf), "projected"
        except (ValueError, RuntimeError, OSError, KeyError, np.linalg.LinAlgError):
            pass
    mf.kernel()
    if retry_scf and not mf.converged:
        return _retry_scf(mf), "level_shift_restart"
    return electronic_checks(mf), "default"


def _retry_scf(mf):
    """Stabilize a density briefly, then solve again with the original settings."""
    shift, cycles = mf.level_shift, mf.max_cycle
    try:
        mf.level_shift = 0.3
        mf.max_cycle = min(40, cycles)
        mf.kernel(dm0=mf.make_rdm1())
        density = mf.make_rdm1()
    finally:
        mf.level_shift, mf.max_cycle = shift, cycles
    mf.kernel(dm0=density)
    return electronic_checks(mf)


def _release_gpu_memory():
    from .uma import load_model

    load_model.cache_clear()
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    cupy = sys.modules.get("cupy")
    if cupy is not None:
        cupy.get_default_memory_pool().free_all_blocks()


def single_point(xyz, charge, mult, *, settings=None, out=None, checkpoint=None, memory_mb=4000, threads=4,
                 retry_scf=False):
    xyz = Path(xyz).resolve()
    settings = {**ACTIVE_SP, **(settings or {})}
    engine = backend.get_sp_backend_name()
    versions = runtime_versions()
    dft_module = None
    if engine == "gpu4pyscf-rocm":
        dft_module = backend.get_rocm_dft_module()
        import cupy
        import gpu4pyscf
        versions.update(cupy=cupy.__version__, gpu4pyscf=gpu4pyscf.__version__,
                        hip_runtime=cupy.cuda.runtime.runtimeGetVersion())
    method = {**settings, "engine": engine, "accelerator": "rocm" if dft_module else backend.resolve_dft_backend(),
              "implementation_versions": versions}
    key = protocol_hash(file_hash(xyz), charge, mult, {**method, "retry_scf": retry_scf, "initial_checkpoint": file_hash(checkpoint) if checkpoint else None})
    if out and Path(out).exists():
        try:
            old = load_record(out)
        except ValueError:
            old = {}
        if old.get("protocol_hash") == key and old.get("status") == "complete":
            return old
    atoms = read(xyz)

    def calculate(*, host_integrals=False):
        mf = make_mf(atoms, charge, mult, settings, memory_mb=memory_mb, threads=threads,
                     dft_module=dft_module)
        storage = None
        if host_integrals:
            fitting = getattr(mf, "with_df", None)
            if hasattr(fitting, "use_gpu_memory"):
                fitting.use_gpu_memory = False
                storage = "host"
                print("Storing density-fitting integrals in system RAM on retry.", flush=True)
        if out:
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            mf.chkfile = str(Path(out).with_suffix(".chk"))
        checks, guess = solve_checked(mf, checkpoint, retry_scf=retry_scf)
        if charge < 0 and not settings.get("solvent"):
            energies = np.asarray(backend.host_array(mf.mo_energy))
            occupied = np.asarray(backend.host_array(mf.mo_occ)) > 0
            checks["homo_eV"] = float(energies[occupied].max()) * HARTREE_EV
        return float(mf.e_tot) * HARTREE_EV, checks, guess, storage

    gpu = method["accelerator"] in ("cuda", "rocm")
    torch = sys.modules.get("torch")
    if gpu and torch is not None and torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    try:
        energy, checks, initial_guess, storage = calculate()
    except Exception as exc:
        message = str(exc).lower()
        if not gpu or not any(token in message for token in
                              ("out of memory", "outofmemory", "cudaerrormemoryallocation",
                               "cublas_status_alloc_failed", "cusolver_status_alloc_failed")):
            raise
    else:
        message = None
    if message is not None:
        print(f"GPU memory allocation failed for {xyz}. Releasing UMA and retrying once.", flush=True)
        _release_gpu_memory()
        energy, checks, initial_guess, storage = calculate(host_integrals=True)
    record = {"status": "complete", "quantity": "electronic_energy", "energy_eV": energy,
              "charge": int(charge), "mult": int(mult), "method": method, "initial_guess": initial_guess, "qc": checks,
              "geometry": str(xyz), "protocol_hash": key, "sources": {str(xyz): file_hash(xyz)}}
    if storage:
        record["density_fitting_storage"] = storage
    if settings.get("solvent"):
        record["e_smd_eV"] = record["energy_eV"]
    if out:
        record = write_record(out, record)
    return record


def fc_reference(oxidized, reduced):
    from core.properties.context import require_compatible
    require_compatible([oxidized, reduced], thermodynamic=True)
    if oxidized["charge"] != 1 or reduced["charge"] != 0:
        raise ValueError("Fc reference requires +1 and neutral states")
    if oxidized.get("identity") != reduced.get("identity"):
        raise ValueError("Fc states must have the same exact identity")
    return {"absolute_potential_V": free_energy(oxidized) - free_energy(reduced),
            "identity": oxidized["identity"], "method": oxidized["method"],
            "thermal_protocol": oxidized["thermal_protocol"],
            "scope": "caller must establish that this exact identity is ferrocene"}


def run_uma_geometry_batch(*, rows, uma_conformers, threads, memory_mb):
    from .uma import select_conformers

    def worker(row, directory):
        source = UMA / row["id"] / row["state"] / "result.json"
        geometry = load_record(source)
        if geometry["status"] != "complete" or geometry["identity"] != row["smiles"]:
            raise ValueError("UMA geometry must pass the candidate graph checks")
        mult = int(row["mult_hint"])
        conformers = select_conformers(geometry, mult, uma_conformers)
        results, failures = [], []
        for conformer in conformers:
            xyz = conformer["geometry"]
            try:
                result = single_point(xyz, int(row["charge"]), mult, threads=threads, memory_mb=memory_mb,
                                      out=directory / "conformers" / file_hash(xyz) / "electronic.json")
                results.append(result)
            except Exception as exc:
                failures.append({"geometry": xyz, "error": str(exc)})
        if not results:
            raise RuntimeError(f"No UMA geometry gave a passing single point: {failures}")
        best = min(results, key=lambda item: item["e_smd_eV"])
        record = dict(best, id=row["id"], state=row["state"], identity=row["smiles"],
                      geometry_source="uma", thermal_status="not_requested",
                      sampling_complete=geometry.get("sampling_complete", True) and not failures,
                      failed_conformers=failures, completed_conformers=len(results),
                      sources={**best["sources"], str(source.resolve()): file_hash(source)})
        return write_record(directory / "result.json", record)

    return run_rows(worker, SP / "uma_geometry", rows=rows)


def run_batch(*, screening=False, **kwargs):
    dft_root = DFT / "screening" if screening else DFT
    def worker(row, directory, **options):
        source = dft_root / row["id"] / row["state"] / "result.json"
        geometry = load_record(source)
        if geometry.get("optimization_status") != "passed":
            raise ValueError("DFT optimization must pass before the active single point")
        record = single_point(geometry["geometry"], int(row["charge"]), int(geometry["mult"]),
                              out=directory / "electronic.json", checkpoint=geometry.get("scf_checkpoint"), **options)
        record.update(identity=row["smiles"], id=row["id"], state=row["state"],
                      sources={**record["sources"], str(source.resolve()): file_hash(source)})
        from collections import Counter
        record["composition"] = dict(Counter(read(geometry["geometry"]).get_chemical_symbols()))
        for name in ("g_thermal_eV", "thermal_status", "thermal_protocol", "thermal_by_cutoff_eV"):
            if name in geometry:
                record[name] = geometry[name]
        if "thermal_protocol" in record:
            record["thermal_protocol"] = {**record["thermal_protocol"],
                                           "geometry_protocol": geometry["thermal_geometry_family"]}
        return write_record(directory / "result.json", record)
    return run_rows(worker, SP / "screening" if screening else SP, **kwargs)


if __name__ == "__main__":
    from core.cli import main
    raise SystemExit(main(["sp", *sys.argv[1:]]))
