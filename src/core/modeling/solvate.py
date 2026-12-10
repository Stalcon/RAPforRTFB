"""Relax molecular geometries with GFN2-xTB/ALPB in acetonitrile."""
from functools import cache
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from ase.io import read
import numpy as np

from core.paths import atomic_write_text
from core.properties.integrity import assess
from core.protocol import file_hash, load_record, protocol_hash, write_record


@cache
def xtb_binary():
    binary = shutil.which(os.environ.get("XTB_BIN", "xtb"))
    if not binary:
        raise RuntimeError("Install the xTB CLI or set XTB_BIN to its executable")
    return Path(binary).resolve()


@cache
def xtb_version(binary):
    return subprocess.run([str(binary), "--version"], check=True, capture_output=True,
                          text=True, timeout=30).stdout.strip()


def optimize(xyz, charge, mult, *, smiles, directory, threads=2):
    """Return a checked, reusable geometry record for one charge and spin state."""
    xyz = Path(xyz).resolve()
    atoms = read(xyz)
    electrons = int(sum(atoms.numbers)) - charge
    if (int(charge) != charge or int(mult) != mult or not 1 <= mult <= electrons + 1
            or (electrons - mult + 1) % 2):
        raise ValueError("invalid charge/multiplicity for xTB geometry")
    binary = xtb_binary()
    method = {"model": "GFN2-xTB", "solvation": "ALPB", "solvent": "acetonitrile",
              "optimization": "tight", "xtb_version": xtb_version(binary), "identity": smiles}
    input_hash = file_hash(xyz)
    key = protocol_hash(input_hash, charge, mult, method)
    work = Path(directory).resolve() / key
    record_path = work / "result.json"
    try:
        cached = load_record(record_path)
    except (FileNotFoundError, ValueError):
        cached = {}
    if cached.get("status") == "complete" and cached.get("protocol_hash") == key:
        return cached

    work.mkdir(parents=True, exist_ok=True)
    log = work / "xtb.log"
    output = work / "opt.xyz"
    with TemporaryDirectory(dir=work) as scratch:
        scratch = Path(scratch)
        shutil.copyfile(xyz, scratch / "input.xyz")
        command = [str(binary), "input.xyz", "--gfn", "2", "--alpb", method["solvent"],
                   "--chrg", str(int(charge)), "--uhf", str(int(mult) - 1),
                   "--opt", method["optimization"]]
        env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
                   OPENBLAS_NUM_THREADS=str(threads))
        try:
            with log.open("w") as stream:
                result = subprocess.run(command, cwd=scratch, env=env, stdout=stream,
                                        stderr=subprocess.STDOUT, timeout=1800)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"xTB geometry optimization timed out; see {log}") from exc
        if result.returncode:
            raise RuntimeError(f"xTB exited with code {result.returncode}; see {log}")
        optimized = scratch / "xtbopt.xyz"
        if ((scratch / "NOT_CONVERGED").exists() or not optimized.is_file()
                or "GEOMETRY OPTIMIZATION CONVERGED" not in log.read_text(errors="replace")):
            raise RuntimeError(f"xTB geometry did not converge; see {log}")
        relaxed = read(optimized)
        if relaxed.get_chemical_symbols() != atoms.get_chemical_symbols() or not np.isfinite(relaxed.positions).all():
            raise ValueError(f"invalid xTB geometry or changed atom order; see {log}")
        checks = assess(smiles, relaxed)
        if not checks["passed"]:
            raise ValueError(f"xTB geometry failed molecular integrity checks: {checks}")
        atomic_write_text(output, optimized.read_text())
    return write_record(record_path, {
        "status": "complete", "quantity": "optimized_geometry", "geometry": str(output),
        "charge": int(charge), "mult": int(mult), "method": method, "qc": checks,
        "protocol_hash": key, "sources": {str(xyz): input_hash, str(output): file_hash(output)},
    })
