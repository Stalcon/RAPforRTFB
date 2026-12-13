"""Run grafted candidate calculations on a shared queue of local GPUs."""
import argparse
from collections import defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from tempfile import mkdtemp
from time import perf_counter

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from core.paths import (
    DFT, LIBRARY, RESULTS, ROOT, SP, UMA, atomic_write_json, atomic_write_text, free_energy, load_config,
    read_manifest, safe_name, to_float, write_manifest,
)
from core.protocol import load_record


SOLVATED_PROPERTIES = RESULTS / "solvated_properties"


def review_options(parser):
    parser.add_argument("--check-scf", action="store_true",
                        help="Check charged cross-point SCF guesses (automatic for finalists with reorganization)")
    parser.add_argument("--review-functional", choices=("pbe0", "b3lyp"),
                        help="Check SCF guesses and recalculate flagged pairs at fixed geometries")


def refine_candidate(rows, args, property_report):
    from ase.io import read
    from core.modeling import solvate, sp
    from core.modeling.jobs import state_lock
    from core.properties.calculate_properties import finish_report
    from core.properties.context import require_compatible
    from core.protocol import ACTIVE_SP, digest, file_hash, write_record

    gid = safe_name(rows[0]["id"])
    baseline_dir = SP / "uma_geometry" / gid
    directory = SP / "solvated_geometry" / gid
    files = None
    if args.baseline_results:
        receipt = json.loads((args.baseline_results / f"{gid}.json").read_text())
        baseline = receipt["waves"]
        files = receipt["files"]
    else:
        baseline = json.loads((baseline_dir / "waves.json").read_text())
    if not baseline or baseline.get("id") != gid or not baseline.get("waves"):
        raise ValueError(f"{gid} has no baseline electronic redox waves to refine")
    reference_eV = to_float(baseline["Fc_oxidized_minus_reduced_eV"])
    by_delta = {int(row["n_e"]): row for row in rows}
    deltas = sorted({wave[key] for wave in baseline["waves"] for key in ("from_delta", "to_delta")})
    records = {}
    corrected = {}
    baseline_states = {}
    with state_lock(directory):
        for delta in deltas:
            row = by_delta[delta]
            state = safe_name(row["state"])
            if files is None:
                record = load_record(baseline_dir / state / "result.json")
                seed = Path(record["geometry"])
            else:
                record = json.loads(files[f"calcs/sp/uma_geometry/{gid}/{state}/result.json"])
                payload = {key: value for key, value in record.items() if key != "record_hash"}
                if digest(payload) != record.get("record_hash"):
                    raise ValueError(f"{gid}/{state}: changed baseline record")
                geometry = record["geometry"]
                expected = record["sources"][geometry]
                prefix = f"calcs/uma/{gid}/{state}/"
                xyz = next((value for path, value in files.items()
                            if path.startswith(prefix) and geometry.endswith("/" + path)), None)
                if xyz is None:
                    raise ValueError(f"{gid}/{state}: selected UMA geometry is missing from the receipt")
                if hashlib.sha256(xyz.encode("utf-8")).hexdigest() != expected:
                    raise ValueError(f"{gid}/{state}: changed baseline geometry")
                seed = directory / state / f"uma-{expected}.xyz"
                if not seed.is_file() or file_hash(seed) != expected:
                    atomic_write_text(seed, xyz)
            if (record.get("status") != "complete" or record.get("geometry_source") != "uma"
                    or record.get("identity") != row["smiles"] or record.get("id") != gid
                    or record.get("state") != state or record.get("charge") != int(row["charge"])
                    or any(record["method"].get(key) != value for key, value in ACTIVE_SP.items())):
                raise ValueError(f"{gid}/{state}: baseline differs from the active screening protocol")
            state_dir = directory / state
            cores = sp.def2_cores(read(seed), ACTIVE_SP["basis"])
            qc = record.get("qc", {})
            if cores and (qc.get("ecp_core_electrons") != cores or not qc.get("smd_cds_atomic_numbers")):
                corrected[delta] = sp.single_point(
                    seed, record["charge"], record["mult"], threads=args.threads,
                    memory_mb=args.memory_mb, out=state_dir / "baseline_ecp.json")
            baseline_states[delta] = corrected.get(delta, record)
            geometry = solvate.optimize(seed, record["charge"], record["mult"], smiles=row["smiles"],
                                        directory=state_dir / "xtb", threads=args.threads)
            xyz = geometry["geometry"]
            energy = sp.single_point(xyz, record["charge"], record["mult"], threads=args.threads,
                                     memory_mb=args.memory_mb,
                                     out=state_dir / "conformers" / file_hash(xyz) / "electronic.json")
            records[delta] = write_record(state_dir / "result.json", {
                **energy, "id": gid, "state": state, "identity": row["smiles"], "geometry_source": "xtb_alpb",
                "geometry_protocol_hash": geometry["protocol_hash"],
                "baseline_record_hash": record["record_hash"],
            })
        require_compatible(list(records.values()))
        waves = []
        for wave in baseline["waves"]:
            low, high = sorted((wave["from_delta"], wave["to_delta"]))
            voltage = records[high]["e_smd_eV"] - records[low]["e_smd_eV"] - reference_eV
            previous = wave["potential_V_vs_Fc"]
            if high in corrected or low in corrected:
                require_compatible([baseline_states[high], baseline_states[low], records[high]])
                previous = baseline_states[high]["e_smd_eV"] - baseline_states[low]["e_smd_eV"] - reference_eV
            waves.append({"from_delta": wave["from_delta"], "to_delta": wave["to_delta"],
                          "potential_V_vs_Fc": voltage, "baseline_potential_V_vs_Fc": previous,
                          "potential_shift_V": voltage - previous})
        atomic_write_json(directory / "waves.json", {
            "id": gid, "energy_basis": "electronic", "geometry_source": "xtb_alpb",
            "Fc_oxidized_minus_reduced_eV": reference_eV, "waves": waves,
            "deferred_states": baseline.get("deferred_states", []),
            "baseline_ecp_recalculated": sorted(corrected),
        })
        if not finish_report(property_report, waves, records, args, directory, root=SOLVATED_PROPERTIES):
            raise RuntimeError("one or more reorganization estimates failed; see the property report")
    return gid


def bind_worker(gpu, threads, cpus, use_uma=True):
    for variable in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        os.environ[variable] = gpu
    if cpus:
        os.sched_setaffinity(0, cpus)
    from core import backend
    backend.configure_threads(threads, threads)
    accelerator = backend.resolve_dft_backend()
    if accelerator not in ("cuda", "rocm"):
        raise RuntimeError("GPU screening requires CUDA or ROCm")
    backend.get_dft_module(accelerator)
    if accelerator == "cuda":
        print(f"GPU {gpu} tensor contraction engine: {backend.cuda_tensor_engine()}", flush=True)
    if use_uma and backend.resolve_backend() != accelerator:
        raise RuntimeError("UMA and DFT must use the selected GPU")
    if use_uma:
        import torch
        torch.set_num_threads(threads)


def reference(final, threads, memory_mb, *, directory=None):
    from core.modeling.dft import optimize_state
    from core.modeling.sp import single_point
    from core.protocol import SCREEN_GEOMETRY
    root = directory or SP / "references" / ("final" if final else "screening")
    records = []
    for label, charge, spin in (("neutral", 0, 1), ("oxidized", 1, 2)):
        seed = ROOT / "data/validation/ferrocene" / (label + ".xyz")
        geom = optimize_state(seed, charge, spin, directory=root / label,
                              settings=None if final else SCREEN_GEOMETRY, thermal=final, retry_step_limit=not final,
                              thermal_model="qrrho", threads=threads, memory_mb=memory_mb)
        sp = single_point(geom["geometry"], charge, spin, out=root / label / "sp.json",
                          checkpoint=geom["scf_checkpoint"], threads=threads, memory_mb=memory_mb)
        sp.update(identity="ferrocene", charge=charge, thermal_status=geom["thermal_status"])
        if final:
            sp.update(g_thermal_eV=geom["g_thermal_eV"], thermal_protocol={
                **geom["thermal_protocol"], "geometry_protocol": geom["thermal_geometry_family"]})
        records.append(sp)
    return records


def failed_first_waves(rows, evidence, window):
    """Only a qualified interval wholly outside the operating window can stop a branch."""
    direction_failures = set()
    for row in rows:
        delta = int(row["n_e"])
        event = evidence.get(row["state"], {})
        if abs(delta) != 1 or event.get("qualified") is not True:
            continue
        if (event.get("identity") != row["smiles"] or event.get("solvent") != "acetonitrile"
                or event.get("reference") != "Fc+/Fc" or event.get("to_charge") != int(row["charge"])
                or event.get("from_charge") != int(row["charge"]) - delta):
            raise ValueError("first-wave evidence differs from the queued couple")
        low, high = map(to_float, event["interval_V"])
        if low > high:
            raise ValueError("reversed first-wave interval")
        if high < window[0] or low > window[1]:
            direction_failures.add(delta)
    return direction_failures


def run_candidate(rows, args, fc, blocked, property_report=None):
    if getattr(args, "solvate", False):
        start = perf_counter()
        try:
            return refine_candidate(rows, args, property_report)
        finally:
            print(f"{rows[0]['id']}: solvated refinement took {perf_counter() - start:.2f} s", flush=True)
    from core.modeling import uma, dft, sp
    from core.modeling.jobs import state_lock
    final = bool(args.finalists)
    root = DFT if final else DFT / "screening"
    sp_root = SP if final else SP / ("uma_geometry" if args.uma_geometry else "screening")
    gid = rows[0]["id"]
    from core.properties.potentials import redox_potential
    from core.properties.context import require_compatible
    geometries, records, waves, deferred, incomplete = {}, {}, [], [], []
    if fc:
        fc_reduced, fc_oxidized = fc
        ref_delta = (free_energy(fc_oxidized) - free_energy(fc_reduced) if final else
                     fc_oxidized["e_smd_eV"] - fc_reduced["e_smd_eV"])
    # Hold ownership across UMA, DFT and SP so simultaneous launches cannot mix their outputs.
    with state_lock(LIBRARY / gid / "screening_job"):
        for row in sorted(rows, key=lambda r: abs(int(r["n_e"]))):
            delta = int(row["n_e"])
            if abs(delta) > 1 and (args.first_wave_only or (1 if delta > 0 else -1) in blocked):
                deferred.append(row["state"])
                continue
            neighbor = delta - (1 if delta > 0 else -1)
            outcome = uma.run_batch(rows=[row], extra_steps=300)[0]
            if outcome["status"] != "complete":
                raise RuntimeError(str(outcome))
            if args.uma_only:
                records[delta] = load_record(UMA / gid / row["state"] / "result.json")
                if not records[delta].get("sampling_complete", True):
                    incomplete.append(row["state"])
                if delta and neighbor in records:
                    ox, red = sorted((delta, neighbor), reverse=True)
                    waves.append({"from_delta": neighbor, "to_delta": delta,
                                  "gas_phase_delta_eV": records[ox]["energy_eV"] - records[red]["energy_eV"]})
                continue
            if args.uma_geometry:
                outcome = sp.run_uma_geometry_batch(rows=[row], uma_conformers=args.uma_conformers,
                                                    threads=args.threads, memory_mb=args.memory_mb)[0]
                if outcome["status"] != "complete":
                    raise RuntimeError(str(outcome))
                record = load_record(sp_root / gid / row["state"] / "result.json")
                geo = record
            else:
                options = dict(rows=[row], threads=args.threads, memory_mb=args.memory_mb, screening=not final)
                stages = [(dft.run_batch, {**options, "thermal": final, "thermal_model": "qrrho",
                                           "first_passing_hessian": final and not args.all_finalist_hessians,
                                           "uma_conformers": None if final else args.uma_conformers,
                                           "uma_force_hessian": args.uma_force_hessian,
                                           "parent_geometry": geometries.get(neighbor) if delta else None}),
                          (sp.run_batch, options)]
                for stage, kwargs in stages:
                    outcome = stage(**kwargs)[0]
                    if outcome["status"] != "complete":
                        raise RuntimeError(str(outcome))
                geo = load_record(root / gid / row["state"] / "result.json")
                geometries[delta] = geo["geometry"]
                record = load_record(sp_root / gid / row["state"] / "result.json")
            if not geo.get("sampling_complete", True):
                incomplete.append(row["state"])
            records[delta] = record
            if delta and neighbor in records:
                oxidized, reduced = sorted((delta, neighbor), reverse=True)
                ox, red = records[oxidized], records[reduced]
                if final:
                    potential = redox_potential(ox, red, fc_oxidized, fc_reduced)["E_vs_Fc_V"]
                else:
                    require_compatible([ox, red, fc_oxidized, fc_reduced])
                    potential = ox["e_smd_eV"] - red["e_smd_eV"] - ref_delta
                waves.append({"from_delta": neighbor, "to_delta": delta, "potential_V_vs_Fc": potential})
        if args.uma_only:
            name = "first_wave.json" if args.first_wave_only else "waves.json"
            atomic_write_json(UMA / gid / name, {"id": gid, "energy_basis": "UMA gas-phase electronic",
                              "waves": waves, "deferred_states": deferred, "incomplete_conformer_sampling": incomplete})
            return gid
        atomic_write_json(sp_root / gid / ("first_wave.json" if args.first_wave_only else "waves.json"),
                          {"id": gid, "energy_basis": "G" if final else "electronic",
                           "geometry_source": "uma" if args.uma_geometry else "dft",
                           "Fc_oxidized_minus_reduced_eV": ref_delta, "waves": waves, "deferred_states": deferred,
                           "incomplete_conformer_sampling": incomplete})
        if property_report is not None:
            from core.properties.calculate_properties import finish_report

            if not finish_report(property_report, waves, records, args, sp_root / gid):
                raise RuntimeError("one or more reorganization pairs failed; see the property report")
    return gid


def run(args):
    groups = defaultdict(list)
    for row in read_manifest(args.manifest):
        groups[row["id"]].append(row)
    selected = set(args.finalists or args.ids or groups)
    if selected - groups.keys():
        raise ValueError(f"unknown candidate IDs: {sorted(selected - groups.keys())}")
    evidence = json.loads(args.first_wave_evidence.read_text()) if args.first_wave_evidence else {}
    thresholds = load_config("scorecard_config")["THRESHOLDS"]
    window = thresholds["redox_window"]
    property_reports = {}
    if getattr(args, "properties", False) and not args.dry_run:
        from core.properties.calculate_properties import PROPERTY_ROOT, prepare_report, prepared_capacities

        capacities = prepared_capacities(args.manifest)
        report_root = SOLVATED_PROPERTIES if getattr(args, "solvate", False) else PROPERTY_ROOT
        excluded = set()
        for gid in sorted(selected):
            report = prepare_report(groups[gid], capacities.get(gid), thresholds, root=report_root)
            if report["redox_status"] == "skipped":
                excluded.add(gid)
            else:
                property_reports[gid] = (report,)
        selected -= excluded
        print(f"{len(excluded)} candidates below the declared polymer capacity floor", flush=True)
    refine = getattr(args, "solvate", False)
    blocked = {gid: failed_first_waves(groups[gid], evidence.get(gid, {}), window) for gid in selected}
    atom_limit = getattr(args, "small_atom_limit", 30)
    large, small = deque(), deque()
    sizes = {}
    for gid in selected:
        if refine:
            from rdkit import Chem

            sizes[gid] = Chem.AddHs(Chem.MolFromSmiles(groups[gid][0]["smiles"])).GetNumAtoms()
        else:
            xyz = next((LIBRARY / gid / "conformers").glob("conf_*.xyz"))
            with xyz.open() as stream:
                sizes[gid] = int(stream.readline())
    for gid in sorted(selected, key=lambda g: (-sizes[g], g)):
        (large if sizes[gid] > atom_limit else small).append(gid)
    print(f"{len(selected)} candidates, {len(large)} above {atom_limit} atoms, {len(small)} at or below", flush=True)
    if args.dry_run or not selected:
        return 0
    if refine:
        from core.modeling.solvate import xtb_binary

        xtb_binary()
    devices = args.gpus.split(",")
    if len(set(devices)) != len(devices) or any(not d.isdigit() for d in devices):
        raise ValueError("supply unique numeric GPU IDs")
    if args.cpu_sets and len(args.cpu_sets) != len(devices):
        raise ValueError("supply one CPU affinity list per GPU")
    active, failures = {}, []
    with ExitStack() as stack:
        pools = []
        for index, gpu in enumerate(devices):
            cpus = set()
            if args.cpu_sets:
                for part in args.cpu_sets[index].split(","):
                    bounds = list(map(int, part.split("-")))
                    cpus.update(range(bounds[0], bounds[-1] + 1))
            pools.append(stack.enter_context(ProcessPoolExecutor(
                max_workers=args.small_workers, mp_context=multiprocessing.get_context("spawn"),
                initializer=bind_worker, initargs=(gpu, args.threads, cpus, not refine))))
        from core.modeling.jobs import state_lock
        fc = None
        if not args.uma_only and not refine:
            reference_mode = "final" if args.finalists else "screening"
            with state_lock(SP / "references" / reference_mode):
                fc = pools[0].submit(reference, bool(args.finalists), args.threads, args.memory_mb).result()
        while large or small or active:
            for index, pool in enumerate(pools):
                running = [gid for device, gid in active.values() if device == index]
                if large and not running:
                    gid = large.popleft()
                    active[pool.submit(run_candidate, groups[gid], args, fc, blocked[gid], *property_reports.get(gid, ()))] = (index, gid)
                    continue
                if any(sizes[g] > atom_limit for g in running):
                    continue
                for _ in range(args.small_workers - len(running)):
                    if small:
                        gid = small.popleft()
                        active[pool.submit(run_candidate, groups[gid], args, fc, blocked[gid], *property_reports.get(gid, ()))] = (index, gid)
            for future in wait(active, return_when=FIRST_COMPLETED).done:
                _, gid = active.pop(future)
                try:
                    future.result()
                except Exception as exc:
                    failures.append(gid)
                    print(f"{gid} failed: {exc}", flush=True)
    if failures:
        print("Retry candidate IDs:", *failures)
    return int(bool(failures))


DATABASES = {"D3TaLES", "ReSolved"}
SIZE_BOUNDS = (30, 40, 50, 60, 80)


def select_panel(rows, sources, library, count, seed, atom_range=None):
    groups = defaultdict(list)
    for row in rows:
        safe_name(row["state"])
        groups[safe_name(row["id"])].append(row)

    details = {}
    bins = defaultdict(deque)
    rng = random.Random(seed)
    ids = sorted(groups)
    rng.shuffle(ids)
    for gid in ids:
        states = groups[gid]
        if not any(int(row["n_e"]) == 0 for row in states) or not any(
            abs(int(row["n_e"])) == 1 for row in states
        ):
            continue
        origins = {
            database for source in sources.get(gid, [])
            for database, _ in source["origins"]
        } & DATABASES
        files = sorted((library / gid / "conformers").glob("conf_*.xyz"))
        if not origins or not files:
            continue
        with files[0].open() as stream:
            atoms = int(stream.readline())
        if atom_range and not atom_range[0] <= atoms <= atom_range[1]:
            continue
        if len(files) != int(states[0]["n_conf"]):
            raise ValueError(f"{gid} conformer count differs from the prepared manifest")
        details[gid] = {"atoms": atoms, "sources": sorted(origins), "conformers": len(files)}
        bins[sum(atoms > edge for edge in SIZE_BOUNDS)].append(gid)

    # Start with the largest charged candidate, then cycle through the size bands.
    charged = [gid for gid in details if any(int(row["charge"]) for row in groups[gid])]
    if not charged:
        raise ValueError("no prepared candidates with charged states were found")
    largest = max(charged, key=lambda gid: details[gid]["atoms"])
    ordered = []
    while any(bins.values()):
        for size in sorted(bins):
            if bins[size]:
                ordered.append(bins[size].popleft())

    if atom_range:
        ordered.sort(key=lambda gid: -details[gid]["atoms"])

    # Keep complete candidates together and require coverage of both databases.
    selected = {(len(groups[largest]), frozenset(details[largest]["sources"])): (largest,)}
    target = (count, frozenset(DATABASES))
    for gid in ordered:
        if target in selected:
            break
        if gid == largest:
            continue
        origins = frozenset(details[gid]["sources"])
        for (size, covered), cohort in list(selected.items()):
            next_size = size + len(groups[gid])
            if next_size <= count:
                selected.setdefault((next_size, covered | origins), (*cohort, gid))
    if target not in selected:
        raise ValueError(f"could not select {count} states from whole candidates across both databases")
    panel = selected[target]
    return [row for gid in panel for row in groups[gid]], {gid: details[gid] for gid in panel}


def run_pilot(argv):
    parser = argparse.ArgumentParser(
        prog="run_screening.py pilot", description="Time the production workflow on 50 charge states.",
    )
    parser.add_argument("--manifest", type=Path, default=REPO / "library/screening/manifest.csv")
    parser.add_argument("--preparation", type=Path, help="Defaults to preparation.json beside the manifest")
    parser.add_argument("--library", type=Path, default=REPO / "library")
    parser.add_argument("--states", type=int, default=50)
    parser.add_argument("--atom-range", type=int, nargs=2, metavar=("MIN", "MAX"),
                        help="Select candidates in this inclusive atom range, favoring the largest")
    parser.add_argument("--seed", type=int, default=7800)
    parser.add_argument("--backend", choices=("cuda", "rocm"), default="cuda")
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--memory-mb", type=int, default=4000)
    parser.add_argument("--uma-geometry", action="store_true", help="Calculate DFT/SMD energies directly on UMA geometries")
    parser.add_argument("--uma-conformers", type=int, default=2)
    parser.add_argument("--small-workers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--small-atom-limit", type=int, default=30,
                        help="Maximum atom count for candidates that may share a GPU (default: 30)")
    parser.add_argument("--uma-force-hessian", action="store_true")
    parser.add_argument("--output", type=Path, default=REPO / "calcs/screening_pilot")
    parser.add_argument("--reorganization", action="store_true",
                        help="Include property reporting and reorganization single points in the timing.")
    parser.add_argument("--dry-run", action="store_true", help="Save the panel without starting GPU work")
    review_options(parser)
    args = parser.parse_args(argv)
    if (args.check_scf or args.review_functional) and not args.reorganization:
        parser.error("Review options require --reorganization")
    if args.small_atom_limit < 1:
        parser.error("--small-atom-limit must be positive")
    if args.atom_range and not 1 <= args.atom_range[0] <= args.atom_range[1]:
        parser.error("--atom-range requires positive bounds in ascending order")

    if args.uma_geometry and args.uma_force_hessian:
        parser.error("--uma-force-hessian requires DFT geometry optimization")
    preparation = args.preparation or args.manifest.with_name("preparation.json")
    try:
        prepared = json.loads(preparation.read_text())
        rows, panel = select_panel(read_manifest(args.manifest), prepared["sources"], args.library,
                                   args.states, args.seed, args.atom_range)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))

    args.output.mkdir(parents=True, exist_ok=True)
    workspace = Path(mkdtemp(prefix="run-", dir=args.output.resolve()))
    manifest = workspace / "library/screening/manifest.csv"
    write_manifest(rows, manifest)
    atomic_write_json(workspace / "panel.json", {
        "seed": args.seed, "manifest": str(args.manifest.resolve()),
        "states": len(rows), "candidates": panel,
    })
    print(f"Selected {len(rows)} charge states across {len(panel)} candidates. Output: {workspace}", flush=True)
    if args.dry_run:
        return 0

    shutil.copytree(REPO / "config", workspace / "config")
    shutil.copytree(REPO / "data/validation/ferrocene", workspace / "data/validation/ferrocene")
    for gid in panel:
        shutil.copytree(args.library / gid / "conformers", workspace / "library" / gid / "conformers")
    if args.reorganization:
        capacities = prepared.get("capacity", {})
        atomic_write_json(manifest.with_name("preparation.json"), {
            "capacity": {gid: capacities[gid] for gid in panel if gid in capacities},
        })
    environment = os.environ.copy()
    environment.update(RAP_ROOT=str(workspace), BACKEND=args.backend, DFT_BACKEND=args.backend,
                       SP_BACKEND="auto")
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, (
        str(REPO / "src"), environment.get("PYTHONPATH"),
    )))
    command = [
        sys.executable, "-u", str(Path(__file__).resolve()), "--manifest", str(manifest),
        "--gpus", args.gpus, "--threads", str(args.threads), "--memory-mb", str(args.memory_mb),
        "--uma-conformers", str(args.uma_conformers), "--small-workers", str(args.small_workers),
        "--small-atom-limit", str(args.small_atom_limit),
    ]
    if args.uma_geometry:
        command.append("--uma-geometry")
    if args.uma_force_hessian:
        command.append("--uma-force-hessian")
    if args.reorganization:
        command.append("--reorganization")
        if args.check_scf:
            command.append("--check-scf")
        if args.review_functional:
            command.extend(["--review-functional", args.review_functional])
    log = workspace / "screening.log"
    print(f"Running production screening. Log: {log}", flush=True)
    started = perf_counter()
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.run(command, env=environment, stdout=stream, stderr=subprocess.STDOUT)
    seconds = perf_counter() - started
    counts = {}
    sp_mode = "uma_geometry" if args.uma_geometry else "screening"
    for stage in (("uma", "sp") if args.uma_geometry else ("uma", "dft", "sp")):
        root = workspace / "calcs" / stage
        if stage != "uma":
            root /= sp_mode
        counts[stage] = dict.fromkeys(("complete", "failed", "running", "unattempted"), 0)
        for row in rows:
            receipt = root / row["id"] / row["state"] / "status.json"
            status = json.loads(receipt.read_text())["status"] if receipt.is_file() else "unattempted"
            counts[stage][status] = counts[stage].get(status, 0) + 1
    sp_complete = counts["sp"]["complete"]
    complete_candidates = {
        gid for gid in panel
        if (workspace / "calcs/sp" / sp_mode / gid / "waves.json").is_file()
    }
    reorg_counts = {}
    excluded = set()
    if args.reorganization:
        for gid in panel:
            path = workspace / "results/properties" / gid / "properties.json"
            report = json.loads(path.read_text()) if path.is_file() else {}
            if report.get("redox_status") == "skipped":
                excluded.add(gid)
                continue
            status = report.get("reorganization", {}).get("status", "pending")
            reorg_counts[status] = reorg_counts.get(status, 0) + 1
            if status != "complete":
                complete_candidates.discard(gid)
    completed_states = sum(row["id"] in complete_candidates for row in rows)
    excluded_states = sum(row["id"] in excluded for row in rows)
    waves_complete = len(complete_candidates)
    passed = (process.returncode == 0 and completed_states + excluded_states == len(rows)
              and sp_complete + excluded_states == len(rows))
    summary = {
        "status": "complete" if passed else "partial" if sp_complete else "failed",
        "backend": args.backend, "returncode": process.returncode,
        "selected_states": len(rows), "completed_states": completed_states,
        "completed_candidate_reports": waves_complete,
        "seconds_including_reference": seconds,
        "completed_states_per_hour": completed_states * 3600 / seconds,
        "single_points_per_hour": sp_complete * 3600 / seconds,
        "state_counts": counts, "command": command, "log": str(log),
    }
    if args.reorganization:
        summary.update(reorganization_candidate_counts=reorg_counts,
                       capacity_excluded_states=excluded_states)
    atomic_write_json(workspace / "timing.json", summary)
    print(f"{sp_complete}/{len(rows)} single points in {seconds:.1f} s. Report: {workspace / 'timing.json'}")
    return int(not passed)


if __name__ == "__main__":
    if sys.argv[1:2] == ["pilot"]:
        raise SystemExit(run_pilot(sys.argv[2:]))
    parser = argparse.ArgumentParser(description=__doc__, epilog="Use 'pilot --help' for the timing test.")
    parser.add_argument("--manifest", type=Path, default=LIBRARY / "screening/manifest.csv")
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--cpu-sets", nargs="+", help="Linux CPU lists, one per GPU in device order")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--memory-mb", type=int, default=4000)
    parser.add_argument("--small-workers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--small-atom-limit", type=int, default=30,
                        help="Maximum atom count for candidates that may share a GPU (default: 30)")
    parser.add_argument("--uma-geometry", action="store_true", help="Calculate DFT/SMD energies directly on UMA geometries")
    parser.add_argument("--uma-conformers", type=int, default=2)
    parser.add_argument("--uma-only", action="store_true", help="stop after gas-phase UMA triage")
    parser.add_argument("--solvate", action="store_true",
                        help="Refine previously screened --ids with GFN2-xTB/ALPB and DFT/SMD")
    parser.add_argument("--baseline-results", type=Path,
                        help="Collected orchestrator results directory for --solvate; default: local UMA screening records")
    parser.add_argument("--outer-sphere", action="store_true",
                        help="Estimate solvent reorganization for each refined redox wave")
    parser.add_argument("--mediator-radius", type=float, metavar="ANGSTROM",
                        help="Effective mediator radius for the two-sphere estimate")
    parser.add_argument("--mediator-distance", type=float, metavar="ANGSTROM",
                        help="Center-to-center separation for the two-sphere estimate (default: contact)")
    parser.add_argument("--uma-force-hessian", action="store_true", help="use finite differences of UMA forces for the optimizer seed")
    parser.add_argument("--first-wave-evidence", type=Path, help="qualified first-wave intervals by product ID and state")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--ids", nargs="+", help="run the screening protocol for these product IDs")
    selection.add_argument("--finalists", nargs="+", help="run the full thermal protocol for these IDs")
    parser.add_argument("--all-finalist-hessians", action="store_true",
                        help="check Hessians for every finalist conformer")
    parser.add_argument("--first-wave-only", action="store_true", help="defer subsequent waves for a later run")
    parser.add_argument("--properties", action="store_true", help="write property reports and scorecards")
    parser.add_argument("--reorganization", action="store_true",
                        help="add two cross-geometry single points per reported redox wave")
    review_options(parser)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if (args.check_scf or args.review_functional) and not args.reorganization:
        parser.error("--check-scf and --review-functional require --reorganization")
    args.properties = args.properties or args.reorganization or args.solvate
    if args.solvate and (not args.ids or args.uma_only or args.uma_force_hessian
                         or args.first_wave_only or args.first_wave_evidence):
        parser.error("--solvate requires --ids and refines the waves already present in the baseline")
    if args.baseline_results and (not args.solvate or not args.baseline_results.is_dir()):
        parser.error("--baseline-results requires --solvate and an existing results directory")
    if args.outer_sphere and not args.solvate:
        parser.error("--outer-sphere requires --solvate")
    if args.mediator_radius is not None and not args.outer_sphere:
        parser.error("--mediator-radius requires --outer-sphere")
    if args.mediator_distance is not None and args.mediator_radius is None:
        parser.error("--mediator-distance requires --mediator-radius")
    for name in ("mediator_radius", "mediator_distance"):
        value = getattr(args, name)
        if value is not None:
            try:
                valid = to_float(value) > 0
            except ValueError:
                valid = False
            if not valid:
                parser.error(f"--{name.replace('_', '-')} requires a positive finite value")
    if args.properties and args.uma_only:
        parser.error("property screening requires DFT single points")
    if args.small_atom_limit < 1:
        parser.error("--small-atom-limit must be positive")
    if args.uma_geometry and (args.finalists or args.uma_only or args.uma_force_hessian):
        parser.error("--uma-geometry requires electronic screening with DFT single points")
    if args.uma_only and args.finalists:
        parser.error("--uma-only and --finalists select different protocols")
    if args.all_finalist_hessians and not args.finalists:
        parser.error("--all-finalist-hessians requires --finalists")
    if not args.manifest.is_file():
        parser.error("prepare the screening manifest first")
    raise SystemExit(run(args))
