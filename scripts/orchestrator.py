"""Distribute a prepared screening library across rented Vast hosts using SSH aliases."""
import argparse
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import io
import json
from pathlib import Path
import os
import re
import shutil
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace
import shlex
import subprocess
import sys
import tarfile
import uuid

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from core.paths import atomic_write_json, read_manifest, safe_name, write_manifest


def host_spec(value):
    host, _, devices = value.partition("=")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", host):
        raise argparse.ArgumentTypeError("Use an SSH config alias, e.g. vast-a=0,1")
    devices = devices.split(",")
    if not all(d.isascii() and d.isdigit() for d in devices) or len(set(devices)) != len(devices):
        raise argparse.ArgumentTypeError("Supply distinct GPU IDs for each host")
    return host, devices


# Spherical basis functions per atom for the screening single point (def2-TZVPD).
BASIS_SIZE = {"H": 9, "B": 37, "C": 37, "N": 37, "O": 40, "F": 40,
              "Si": 43, "P": 43, "S": 46, "Cl": 46, "Se": 57, "Br": 57, "I": 59}


def xyz_size(path, gid):
    with path.open() as stream:
        atoms = int(stream.readline())
        next(stream)
        elements = [line.split()[0] for line in stream if line.strip()]
    if len(elements) != atoms:
        raise ValueError(f"{gid}: atom count differs from XYZ header")
    # For unlisted elements, use a heavy-atom estimate for queue ordering.
    return atoms, sum(BASIS_SIZE.get(element, 59) for element in elements)


def gpu_memory(hosts):
    memory = {}
    for host, devices in hosts.items():
        reply = ssh(host, "nvidia-smi --query-gpu=index,memory.total --format=csv,noheader,nounits",
                    capture_output=True, text=True)
        inventory = {}
        for line in reply.stdout.splitlines():
            match = re.fullmatch(r"\s*(\d+)\s*,\s*(\d+)\s*", line)
            if match:
                inventory[match[1]] = int(match[2])
        missing = set(devices) - inventory.keys()
        if missing:
            raise WorkerDisconnected(f"{host}: GPU inventory missing indices {', '.join(sorted(missing))}")
        for gpu in devices:
            # Whole GiB groups boards that differ only in driver-reserved memory.
            memory[host, gpu] = round(inventory[gpu] / 1024)
    return memory


def memory_queues(candidates, sizes, capacities):
    tiers = sorted(capacities.values(), reverse=True)
    queues = {tier: deque() for tier in tiers}
    ranked = sorted(candidates, key=sizes.__getitem__, reverse=True)
    for index, gid in enumerate(ranked):
        tier = tiers[index * len(tiers) // len(ranked)]
        queues[tier].append(gid)
    return queues


def candidate_queues(plan, capacities):
    known = {device: value for device, value in capacities.items() if value}
    if len(set(known.values())) > 1 and "basis_sizes" in plan:
        return memory_queues(plan["candidates"], plan["basis_sizes"], known)
    return {max(capacities.values()): deque(plan["candidates"])}


def screening_sources():
    return [Path(__file__).resolve(), REPO / "scripts/run_screening.py",
            *sorted((REPO / "src").rglob("*.py")), *sorted((REPO / "config").glob("*.json")),
            *sorted((REPO / "data/validation/ferrocene").glob("*.xyz"))]


def prepare(args):
    groups = defaultdict(list)
    for row in read_manifest(args.manifest):
        groups[safe_name(row["id"])].append(row)
        safe_name(row["state"])
    hosts = dict(args.host)
    if len(hosts) != len(args.host) or not groups:
        raise ValueError("Require distinct host aliases and a nonempty screening manifest")
    preparation = args.manifest.with_name("preparation.json")
    basis_sizes = {}
    weights = {}
    files = {}
    for gid, rows in groups.items():
        files[gid] = sorted((args.library / gid / "conformers").glob("conf_*.xyz"))
        if not files[gid] or any(int(r["n_conf"]) != len(files[gid]) for r in rows):
            raise ValueError(f"{gid}: conformer files do not match the manifest")
        atoms, basis_sizes[gid] = xyz_size(files[gid][0], gid)
        weights[gid] = atoms ** 2 * (len(rows) + 2 * (len(rows) - 1) * args.reorganization)
    args.run.mkdir(parents=True, exist_ok=False)
    plan = dict(version=2, remote="/workspace/rap-screen-" + uuid.uuid4().hex,
                hosts=hosts, basis_sizes=basis_sizes, candidates=sorted(groups, key=lambda g: (-weights[g], g)),
                python=args.python, reorganization=args.reorganization, stop=not args.keep_running,
                prune_intermediates=not args.keep_intermediates,
                check_scf=getattr(args, "check_scf", False),
                review_functional=getattr(args, "review_functional", None))
    with tarfile.open(args.run / "input.tar.gz", "w:gz", compresslevel=1) as tar:
        tar.add(args.manifest, "library/screening/manifest.csv")
        if preparation.is_file():
            tar.add(preparation, "library/screening/preparation.json")
        for path in screening_sources():
            tar.add(path, path.relative_to(REPO))
        for gid, conformers in files.items():
            for path in conformers:
                tar.add(path, f"library/{gid}/conformers/{path.name}")
    atomic_write_json(args.run / "plan.json", plan)
    return plan


def prepare_refinement(args):
    candidates = [safe_name(candidate) for candidate in args.ids]
    if len(set(candidates)) != len(candidates):
        raise ValueError("Refinement requires distinct candidate IDs")
    rows = [row for row in read_manifest(args.manifest) if row["id"] in candidates]
    if {row["id"] for row in rows} != set(candidates):
        raise ValueError("Each refinement candidate must appear in the manifest")
    baselines = [args.baseline_results / f"{candidate}.json" for candidate in candidates]
    for candidate, path in zip(candidates, baselines):
        receipt = json.loads(path.read_text())
        waves = receipt.get("waves") or {}
        if (receipt.get("id") != candidate or receipt.get("status") != "complete"
                or waves.get("id") != candidate or not waves.get("waves") or not receipt.get("files")):
            raise ValueError(f"{candidate}: expected a completed baseline with electronic redox waves and geometries")

    host, devices = args.host
    command = [args.python, "-u", "scripts/run_screening.py", "--gpus", ",".join(devices),
               "--solvate", "--manifest", "library/screening/manifest.csv",
               "--baseline-results", "baseline-results"]
    if args.outer_sphere:
        command.append("--outer-sphere")
    if args.reorganization:
        command.append("--reorganization")
        if getattr(args, "check_scf", False):
            command.append("--check-scf")
        if getattr(args, "review_functional", None):
            command.extend(["--review-functional", args.review_functional])
    command.extend(["--ids", *candidates])
    plan = dict(version=3, remote="/workspace/rap-refine-" + uuid.uuid4().hex,
                hosts={host: devices}, python=args.python, candidates=candidates, command=command)
    args.run.mkdir(parents=True, exist_ok=False)
    manifest = args.run / "manifest.csv"
    write_manifest(rows, manifest)
    with tarfile.open(args.run / "input.tar.gz", "w:gz") as tar:
        tar.add(manifest, "library/screening/manifest.csv")
        preparation = args.manifest.with_name("preparation.json")
        if preparation.is_file():
            tar.add(preparation, "library/screening/preparation.json")
        for path in screening_sources():
            tar.add(path, path.relative_to(REPO))
        for path in baselines:
            tar.add(path, f"baseline-results/{path.name}")
    atomic_write_json(args.run / "plan.json", plan)
    return plan


SSH_ATTEMPTS = 3
SSH_RETRY_DELAY = 5
WORKER_RECOVERY_DELAY = 30
WORKER_STALL_LIMIT = 1800


class WorkerDisconnected(ConnectionError):
    pass


def retry_ssh(operation, label, *, progress=None):
    failures = 0
    while failures < SSH_ATTEMPTS:
        previous_progress = progress() if progress is not None else None
        try:
            return operation()
        except (WorkerDisconnected, BrokenPipeError, subprocess.SubprocessError) as exc:
            if progress is not None and progress() != previous_progress:
                failures = 0
            failures += 1
            if failures == SSH_ATTEMPTS:
                raise
            print(f"{label}: {exc}; reconnecting ({failures + 1}/{SSH_ATTEMPTS})", flush=True)
            time.sleep(SSH_RETRY_DELAY)


def ssh(host, command, **kwargs):
    kwargs.setdefault("timeout", 90)
    return subprocess.run(["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
                           "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
                           host, command], check=True, **kwargs)


def cuda_setup(python):
    return (
        'export RAP_ROOT="$PWD" PYTHONPATH="$PWD/src" BACKEND=cuda DFT_BACKEND=cuda SP_BACKEND=auto',
        f"site=$({python} -c 'import sysconfig; print(sysconfig.get_path(\"purelib\"))')",
        'if [ -d "$site/nvidia" ]; then',
        '    libs=$(find "$site/nvidia" -type d -name lib | paste -sd: -)',
        '    export LD_LIBRARY_PATH="$libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"',
        "fi",
    )


def launch(host, plan, directory):
    remote = plan["remote"] + "/" + host
    # A completed upload can be reused if the connection broke before launch.
    with (directory / "input.tar.gz").open("rb") as stream:
        ssh(host, f"mkdir -p {remote} && cd {remote} && flock .upload sh -c " + shlex.quote(
            "if [ -e ready ]; then cat >/dev/null; else tar xzf - && touch ready; fi"), stdin=stream, timeout=600)
    python = shlex.quote(plan["python"])
    property_flags = " --properties" if plan.get("properties") else ""
    if plan.get("reorganization"):
        property_flags += " --reorganization"
    devices = ",".join(plan["hosts"][host])
    screening = (
        f"{python} -u scripts/run_screening.py --manifest library/screening/manifest.csv "
        f"--gpus {devices} --uma-geometry --uma-conformers 1 --small-workers 1{property_flags}"
    )
    command = "\n".join(("set -e", *cuda_setup(python), screening))
    job = ('[ -e exit-code ] && exit 0\n(\n' + command +
           '\n) >screening.log 2>&1\ncode=$?\nprintf "%s\\n" "$code" >exit-code.tmp\nmv exit-code.tmp exit-code')
    ssh(host, f"cd {remote} && (nohup flock -n .job bash -c {shlex.quote(job)} </dev/null >/dev/null 2>&1 &)")
    print(f"{host}: launch requested; log at {remote}/screening.log", flush=True)


def collect(host, plan, directory):
    remote = plan["remote"] + "/" + host
    code = "\n".join((
        "import json",
        "from pathlib import Path",
        "",
        "exit_path = Path('exit-code')",
        "reports = Path('calcs/sp/uma_geometry').glob('*/waves.json')",
        "properties = Path('results/properties').glob('*/properties.json')",
        "print(json.dumps({",
        "    'exit_code': int(exit_path.read_text()) if exit_path.exists() else None,",
        "    'reports': [json.loads(path.read_text()) for path in reports],",
        "    'properties': [json.loads(path.read_text()) for path in properties],",
        "}))",
    ))
    result = ssh(host, f"cd {remote} && {shlex.quote(plan['python'])} -c {shlex.quote(code)}",
                 capture_output=True, text=True)
    snapshot = json.loads(result.stdout)
    completed = {r["id"] for r in snapshot["reports"]}
    excluded = {r["id"] for r in snapshot["properties"] if r["redox_status"] == "skipped"}
    missing = sorted(set(plan["shards"][host]) - completed - excluded)
    snapshot["capacity_excluded_candidates"] = sorted(excluded)
    snapshot["missing_candidates"] = missing
    atomic_write_json(directory / "results.json", snapshot)
    print(f"{host}: {len(completed)}/{len(plan['shards'][host])} redox reports, {len(excluded)} capacity exclusions; exit code {snapshot['exit_code']}", flush=True)
    return snapshot["exit_code"] == 0 and not missing



def read_json(path):
    return json.loads(path.read_text())


def prune_intermediates(gid):
    for stage in ("uma", "sp/uma_geometry"):
        for path in (Path("calcs") / stage / gid).rglob("*"):
            if path.suffix in (".chk", ".traj", ".npy") and path.is_file():
                path.unlink(missing_ok=True)


def worker(gpu, reorganization, check_scf=False, review_functional=None):
    """Serve one candidate at a time while keeping the GPU model warm."""
    import fcntl
    # Reserve SSH stdout for replies, including when native libraries print to fd 1.
    replies = os.fdopen(os.dup(1), "w", buffering=1)
    with open(f"gpu-{gpu}.log", "a") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    from run_screening import bind_worker, reference, run_candidate
    from core.paths import load_config
    from core.properties.calculate_properties import prepare_report, prepared_capacities, report_path

    bind_worker(gpu, 8, set())
    manifest = Path("library/screening/manifest.csv")
    groups = defaultdict(list)
    for row in read_manifest(manifest):
        groups[row["id"]].append(row)
    capacities = prepared_capacities(manifest)
    thresholds = load_config("scorecard_config")["THRESHOLDS"]
    args = SimpleNamespace(finalists=None, uma_only=False, first_wave_only=False,
                           uma_geometry=True, uma_conformers=1, threads=8, memory_mb=4000,
                           reorganization=reorganization, check_scf=check_scf, review_functional=review_functional)
    fc = None
    for line in sys.stdin:
        command = line.strip()
        prune = command.startswith("prune ")
        gid = safe_name(command.removeprefix("prune "))
        receipt = Path("receipts") / (gid + ".json")
        if prune:
            if read_json(receipt)["status"] != "complete":
                raise ValueError(f"Cannot prune intermediates for incomplete candidate {gid}")
            prune_intermediates(gid)
            print(json.dumps(dict(id=gid, pruned=True)), file=replies, flush=True)
            continue
        if not receipt.exists():
            started = time.monotonic()
            report = prepare_report(groups[gid], capacities.get(gid), thresholds)
            status, error = "excluded", None
            if report["redox_status"] != "skipped":
                if fc is None:
                    with open("reference.lock", "a") as lock:
                        fcntl.flock(lock, fcntl.LOCK_EX)
                        fc = reference(False, args.threads, args.memory_mb)
                try:
                    run_candidate(groups[gid], args, fc, set(), report)
                    status = "complete"
                except Exception as exc:
                    status, error = "failed", str(exc)
            waves = Path("calcs/sp/uma_geometry") / gid / "waves.json"
            files = {}
            for stage in ("uma", "sp/uma_geometry"):
                for path in (Path("calcs") / stage / gid).rglob("*"):
                    if path.suffix in (".json", ".xyz"):
                        files[str(path)] = path.read_text()
            result = dict(id=gid, status=status, error=error, properties=read_json(report_path(gid)),
                          waves=read_json(waves) if waves.exists() else None, files=files,
                          worker_seconds=time.monotonic() - started)
            atomic_write_json(receipt, result)
        print(json.dumps(read_json(receipt)), file=replies, flush=True)


def upload(host, plan, root):
    remote = plan["remote"]
    ready = ssh(host, f"if test -f {remote}/ready; then echo ready; fi", capture_output=True, text=True)
    if ready.stdout.strip() == "ready":
        return
    with (root / "input.tar.gz").open("rb") as stream:
        ssh(host, f"mkdir -p {remote} && cd {remote} && flock .upload sh -c " + shlex.quote(
            "if [ -e ready ]; then cat >/dev/null; else tar xzf - && touch ready; fi"), stdin=stream)


def collect_refinement_outputs(root, host, directory, *, finished):
    metadata = {"exit-code", "elapsed-seconds", "screening.log"}
    required = "exit-code elapsed-seconds screening.log" if finished else "screening.log"
    archive_command = (f"cd {directory} && {{ printf '%s\\0' {required}; "
                       "for folder in results/solvated_properties calcs/sp/solvated_geometry; do "
                       "if test -d \"$folder\"; then find \"$folder\" -type f "
                       "\\( -name '*.json' -o -name '*.xyz' -o -name '*.log' \\) -print0; fi; done; "
                       "} | tar -czf - --null -T -")
    archive = ssh(host, archive_command, capture_output=True, timeout=300 if finished else 90)
    with tarfile.open(fileobj=io.BytesIO(archive.stdout), mode="r:gz") as files:
        members = files.getmembers()
        output_prefixes = ("results/solvated_properties/", "calcs/sp/solvated_geometry/")
        if any(not member.isfile() or ".." in Path(member.name).parts
               or (member.name not in metadata and not member.name.startswith(output_prefixes))
               for member in members):
            raise ValueError("Refinement output archive contains an unexpected path")
        files.extractall(root, members=members, filter="data")


def dispatch_refinement(root, plan):
    with run_lock(root / "controller.lock"):
        status = root / "refinement.json"
        if status.exists():
            return int(bool(read_json(status)["exit_code"]))
        host = next(iter(plan["hosts"]))
        directory = shlex.quote(plan["remote"])
        retry_ssh(lambda: upload(host, plan, root), host)
        command = "\n".join(("set -e", *cuda_setup(shlex.quote(plan["python"])), shlex.join(plan["command"])))
        job = ("test ! -f exit-code || exit 0\nSECONDS=0\n(\n" + command +
               ") >>screening.log 2>&1\ncode=$?\n"
               "printf '%s\\n' \"$SECONDS\" >elapsed-seconds\n"
               "printf '%s\\n' \"$code\" >exit-code.tmp\nmv exit-code.tmp exit-code")
        launch_job = (f"cd {directory} && (nohup flock -n .job bash -c {shlex.quote(job)} "
                      "</dev/null >/dev/null 2>&1 &)")
        retry_ssh(lambda: ssh(host, launch_job), host)
        print(f"{host}: refinement submitted for {', '.join(plan['candidates'])}", flush=True)
        copied = 0
        restarts = 0
        probe = (f"cd {directory} && if test -f exit-code; then printf 'done\\n'; "
                 "elif flock -n .job true; then printf 'idle\\n'; "
                 "elif test -f screening.log; then grep -cF 'solvated refinement took ' screening.log || :; fi")
        while True:
            response = retry_ssh(lambda: ssh(host, probe, capture_output=True, text=True), host)
            progress = response.stdout.strip()
            if progress == "done":
                break
            if progress == "idle":
                if restarts >= SSH_ATTEMPTS - 1:
                    raise WorkerDisconnected(f"{host}: refinement exited repeatedly without a completion record")
                restarts += 1
                print(f"{host}: restarting an interrupted refinement ({restarts}/{SSH_ATTEMPTS - 1})", flush=True)
                retry_ssh(lambda: ssh(host, launch_job), host)
            if progress.isdigit() and int(progress) > copied:
                try:
                    collect_refinement_outputs(root, host, directory, finished=False)
                    copied = int(progress)
                except (OSError, subprocess.SubprocessError, tarfile.TarError) as exc:
                    print(f"{host}: interim result copy will retry ({type(exc).__name__})", flush=True)
            time.sleep(10)
        retry_ssh(lambda: collect_refinement_outputs(root, host, directory, finished=True), host)
        code = int((root / "exit-code").read_text())
        elapsed = int((root / "elapsed-seconds").read_text())
        atomic_write_json(status, dict(host=host, candidates=plan["candidates"],
                                       exit_code=code, elapsed_seconds=elapsed))
        print(f"{host}: refinement finished in {elapsed} s with exit code {code}", flush=True)
        return int(bool(code))


@contextmanager
def connection(host, gpu, plan):
    python = shlex.quote(plan["python"])
    reorganization = int(plan["reorganization"])
    options = []
    if plan.get("check_scf"):
        options.append("--check-scf")
    if plan.get("review_functional"):
        options.extend(["--review-functional", plan["review_functional"]])
    worker_args = shlex.join([str(gpu), str(reorganization), *options])
    cmd = "\n".join((
        "set -e",
        f"cd {shlex.quote(plan['remote'])}",
        *cuda_setup(python),
        f"exec flock -w 30 gpu-{gpu}.lock {python} -u scripts/orchestrator.py worker {worker_args}",
    ))
    with subprocess.Popen(["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
                           "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3", host, cmd],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as process:
        try:
            yield process
        finally:
            process.stdin.close()
            process.stdout.close()


def summarize(root, plan):
    counts = defaultdict(int)
    failures = []
    for path in (root / "results").glob("*.json"):
        result = read_json(path)
        counts[result["status"]] += 1
        if result["status"] == "failed":
            failures.append(result["id"])
    remaining = len(plan["candidates"]) - sum(counts.values())
    print(f"{dict(counts)}; {remaining} awaiting collection.", flush=True)
    if failures:
        print("Failed candidate IDs:", *sorted(failures))
    return int(bool(remaining or failures))


@contextmanager
def run_lock(path, *, wait=False):
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK if wait else msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def dispatch(root, plan):
    with run_lock(root / "controller.lock"):
        return dispatch_locked(root, plan)


def instance_states():
    response = subprocess.run(["vastai", "show", "instances", "--raw"], check=True,
                              capture_output=True, text=True, timeout=60)
    return {str(item["id"]): item.get("actual_status") for item in json.loads(response.stdout)}


def stop_instance(instance):
    if instance_states().get(instance) in ("stopped", "exited"):
        return
    subprocess.run(["vastai", "stop", "instance", instance], check=True, timeout=60)
    for _ in range(30):
        if instance_states().get(instance) in ("stopped", "exited"):
            return
        time.sleep(2)
    raise RuntimeError(f"Vast has not confirmed that {instance} stopped")


def stop_and_record(root, host, instance):
    marker = root / f"stopped-{instance}.json"
    if marker.exists():
        return
    stop_instance(instance)
    atomic_write_json(marker, {"host": host, "instance_id": instance})


def retire_idle_instances(root, plan):
    if not plan["stop"] or "basis_sizes" not in plan:
        return
    memory_file, ids_file = root / "gpu-memory.json", root / "instances.json"
    tier_file = root / "queue-tiers.json"
    if not all(path.is_file() for path in (memory_file, ids_file, tier_file)):
        return
    with run_lock(root / "retirement.lock", wait=True):
        memory, ids = read_json(memory_file), read_json(ids_file)
        capacities = {f"{host}.{gpu}": memory.get(f"{host}.{gpu}", 0)
                      for host, gpus in plan["hosts"].items() for gpu in gpus}
        if len(set(capacities.values())) < 2 or not all(capacities.values()):
            return
        tiers = read_json(tier_file)
        saved = {path.stem for path in (root / "results").glob("*.json")}
        pending_tiers = {tiers[gid] for gid in plan["candidates"] if gid not in saved}
        if not pending_tiers:
            return
        lowest_pending = min(pending_tiers)
        for host, gpus in plan["hosts"].items():
            instance = ids.get(host)
            if not instance or (root / f"stopped-{instance}.json").exists():
                continue
            if max(capacities[f"{host}.{gpu}"] for gpu in gpus) >= lowest_pending:
                continue
            if any((root / "assigned" / f"{host}.{gpu}.json").exists() for gpu in gpus):
                continue
            try:
                stop_and_record(root, host, instance)
                print(f"{host}: stopped after collecting all eligible candidates and confirming cleanup", flush=True)
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                print(f"{host}: early stop will be retried: {exc}", flush=True)


def dispatch_locked(root, plan):
    results = root / "results"
    results.mkdir(exist_ok=True)
    pending = root / "assigned"
    pending.mkdir(exist_ok=True)
    retry_policy = root / "retry-until.json"
    retry_manifest = root / "retry-candidates.json"
    first_failures = root / "first-pass-failures"
    retry_deadline = read_json(retry_policy)["deadline_unix"] if retry_policy.is_file() else 0
    retry_candidates = set(read_json(retry_manifest)) if retry_manifest.is_file() else set()
    if retry_candidates and time.time() < retry_deadline:
        for gid in retry_candidates:
            old, current = first_failures / f"{gid}.json", results / f"{gid}.json"
            if current.is_file() and not old.exists():
                os.replace(current, old)
    if retry_candidates and time.time() >= retry_deadline:
        for gid in retry_candidates:
            old, current = first_failures / f"{gid}.json", results / f"{gid}.json"
            if old.is_file() and not current.exists():
                atomic_write_json(current, read_json(old))
    jobs = [gid for gid in plan["candidates"] if not (results / (gid + ".json")).exists()]
    prune = plan.get("prune_intermediates", False)

    def needs_pruning(gid):
        result = results / (gid + ".json")
        return prune and result.is_file() and read_json(result)["status"] == "complete"

    ids_file = root / "instances.json"
    ids = read_json(ids_file) if ids_file.exists() else {}
    if plan["stop"]:
        if not shutil.which("vastai"):
            raise RuntimeError("Install and authenticate the Vast CLI on the controller before launch.")
        visible = instance_states() if set(plan["hosts"]) - ids.keys() else {}
    devices = [(host, gpu) for host, gpus in plan["hosts"].items() for gpu in gpus]
    stopped_hosts = {host for host, instance in ids.items() if (root / f"stopped-{instance}.json").exists()}
    active_hosts = [host for host in plan["hosts"] if host not in stopped_hosts]
    memory_file = root / "gpu-memory.json"
    saved = read_json(memory_file) if memory_file.exists() else {}
    capacities = {(host, gpu): saved.get(f"{host}.{gpu}", 0) for host, gpu in devices}

    def record_setup(host, instance, memory):
        if plan["stop"]:
            if instance in ids.values() and ids.get(host) != instance:
                raise ValueError("Use one SSH alias per distinct Vast instance")
            if ids.get(host) != instance:
                ids[host] = instance
                atomic_write_json(ids_file, ids)
        capacities.update(memory)

    def save_memory():
        atomic_write_json(memory_file, {f"{h}.{g}": value for (h, g), value in capacities.items()})

    def setup(host):
        def connect_host():
            instance = ids.get(host)
            if plan["stop"] and instance is None:
                reply = ssh(host, 'printf "%s" "${CONTAINER_ID:-$(hostname)}"',
                            capture_output=True, text=True)
                match = re.fullmatch(r"(?:C\.)?([1-9][0-9]*)", reply.stdout.strip())
                if not match or match[1] not in visible:
                    raise ValueError(f"Cannot identify an accessible Vast instance for {host}")
                instance = match[1]
            memory = gpu_memory({host: plan["hosts"][host]}) if "basis_sizes" in plan else {}
            return instance, memory

        return retry_ssh(connect_host, host)

    online = set()
    if active_hosts and (jobs or (prune and any(needs_pruning(read_json(path)["id"]) for path in pending.glob("*.json")))):
        with ThreadPoolExecutor(max_workers=len(active_hosts)) as pool:
            setup_tasks = {host: pool.submit(setup, host) for host in active_hosts}
            for host, task in setup_tasks.items():
                try:
                    instance, memory = task.result()
                except (OSError, subprocess.SubprocessError) as exc:
                    print(f"{host}: unavailable after setup retries: {exc}", flush=True)
                    continue
                record_setup(host, instance, memory)
                online.add(host)
        with ThreadPoolExecutor(max_workers=len(active_hosts)) as pool:
            uploads = {host: pool.submit(retry_ssh, lambda host=host: upload(host, plan, root), host)
                       for host in online}
            for host, task in uploads.items():
                try:
                    task.result()
                except (OSError, subprocess.SubprocessError) as exc:
                    print(f"{host}: upload unavailable after retries: {exc}", flush=True)
                    online.remove(host)
        save_memory()

    # Rank the original workload so a disconnect or resume does not change a candidate's tier.
    tier_file = root / "queue-tiers.json"
    if tier_file.is_file():
        tiers = read_json(tier_file)
        queues = {tier: deque() for tier in sorted(set(tiers.values()), reverse=True)}
        ranked = plan["candidates"]
        if len(queues) > 1:
            ranked = sorted(ranked, key=plan["basis_sizes"].__getitem__, reverse=True)
        for gid in ranked:
            queues[tiers[gid]].append(gid)
    else:
        queues = candidate_queues(plan, capacities)
        tiers = {gid: tier for tier, bucket in queues.items() for gid in bucket}
        if plan["stop"] and "basis_sizes" in plan:
            atomic_write_json(tier_file, tiers)
    unfinished = set(jobs)
    for tier, bucket in queues.items():
        queues[tier] = deque(gid for gid in bucket if gid in unfinished)
        if len(queues) > 1:
            print(f"{tier} GiB GPU tier: {len(queues[tier])} pending candidates", flush=True)
    online_devices = {device for device in devices if device[0] in online}

    leases = {}
    for device in devices:
        host, gpu = device
        lease = pending / f"{host}.{gpu}.json"
        if lease.exists():
            gid = read_json(lease)["id"]
            if gid in unfinished and device in online_devices:
                leases[device] = gid
                queues[tiers[gid]].remove(gid)
            elif needs_pruning(gid):
                leases[device] = gid
            else:
                lease.unlink()

    changed = threading.Condition()
    in_flight = set(leases) & online_devices
    host_recovery = {host: threading.Lock() for host in plan["hosts"]}
    last_progress = time.monotonic()

    def has_work(device):
        capacity = capacities[device]
        return (device in leases
                or any(bucket and (not capacity or tier <= capacity) for tier, bucket in queues.items())
                or any(other in leases and leases[other] in tiers and
                       (not capacity or tiers[leases[other]] <= capacity) for other in in_flight))

    def serve(device):
        host, gpu = device
        lease = pending / f"{host}.{gpu}.json"
        completed = 0

        def request(proc, command):
            proc.stdin.write(command + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line.endswith("\n"):
                raise WorkerDisconnected(f"{host} GPU {gpu}: incomplete reply during {command}")
            try:
                return json.loads(line)
            except json.JSONDecodeError as exc:
                raise WorkerDisconnected(f"{host} GPU {gpu}: invalid JSON reply during {command}") from exc

        def work():
            nonlocal completed, last_progress
            with connection(host, gpu, plan) as proc:
                while True:
                    with changed:
                        while device not in leases:
                            if retry_candidates and time.time() >= retry_deadline:
                                return
                            available = next((bucket for tier, bucket in queues.items()
                                              if tier <= capacities[device] and bucket), None)
                            if available:
                                gid = available[0]
                                atomic_write_json(lease, {"id": gid})
                                available.popleft()
                                leases[device] = gid
                                in_flight.add(device)
                            elif in_flight:
                                changed.wait()
                            else:
                                return
                        gid = leases[device]
                    result_path = results / (gid + ".json")
                    if result_path.exists():
                        result = read_json(result_path)
                    else:
                        if gid in retry_candidates:
                            folder = shlex.quote(plan["remote"] + "/receipts")
                            current = shlex.quote(f"{safe_name(gid)}.json")
                            backup = shlex.quote(f"{safe_name(gid)}.first-pass.json")
                            ssh(host, f"if cd {folder} 2>/dev/null && test -f {current} && test ! -e {backup}; "
                                      f"then mv -- {current} {backup}; fi")
                        result = request(proc, gid)
                        if result["id"] != gid or result["status"] not in ("complete", "excluded", "failed"):
                            raise ValueError(f"Invalid worker reply for {gid}")
                        atomic_write_json(result_path, dict(result, host=host, gpu=gpu))
                    # Keep the assignment until the worker confirms cleanup, so a reconnect can retry it.
                    if prune and result["status"] == "complete":
                        if request(proc, f"prune {gid}") != {"id": gid, "pruned": True}:
                            raise ValueError(f"Invalid cleanup reply for {gid}")
                    with changed:
                        lease.unlink()
                        del leases[device]
                        in_flight.remove(device)
                        last_progress = time.monotonic()
                        changed.notify_all()
                    completed += 1
                    print(f"{host} GPU {gpu}: {gid} {result['status']}", flush=True)

        label = f"{host} GPU {gpu}"

        def go_offline():
            with changed:
                online_devices.discard(device)
                in_flight.discard(device)
                gid = leases.get(device)
                if gid is not None:
                    if not (results / (gid + ".json")).exists():
                        del leases[device]
                        lease.unlink()
                        queues[tiers[gid]].appendleft(gid)
                        print(f"{gid}: returned to the {tiers[gid]} GiB queue", flush=True)
                changed.notify_all()

        with changed:
            ready = device in online_devices
        try:
            while True:
                if ready:
                    try:
                        retry_ssh(work, label, progress=lambda: completed)
                        return
                    except (OSError, subprocess.SubprocessError) as exc:
                        print(f"{label}: disconnected; will retry in the background: {exc}", flush=True)
                        go_offline()
                        ready = False
                with changed:
                    if not has_work(device) or time.monotonic() - last_progress >= WORKER_STALL_LIMIT:
                        return
                    changed.wait_for(lambda: not has_work(device), timeout=WORKER_RECOVERY_DELAY)
                    if not has_work(device):
                        return
                try:
                    with host_recovery[host]:
                        instance, memory = setup(host)
                        upload(host, plan, root)
                    with changed:
                        record_setup(host, instance, memory)
                        save_memory()
                        online_devices.add(device)
                        if device in leases:
                            in_flight.add(device)
                        changed.notify_all()
                    print(f"{label}: rejoined the screening queue", flush=True)
                    ready = True
                except (OSError, subprocess.SubprocessError) as exc:
                    print(f"{label}: background reconnect failed: {exc}", flush=True)
        finally:
            go_offline()

    active_devices = [device for device in devices if device[0] in active_hosts]
    if (jobs or leases) and active_devices:
        finished = threading.Event()

        def retire_when_idle():
            while not finished.wait(60):
                try:
                    retire_idle_instances(root, plan)
                except (OSError, ValueError) as exc:
                    print(f"Early retirement check will be retried: {exc}", flush=True)

        retirement = threading.Thread(target=retire_when_idle) if plan["stop"] else None
        if retirement:
            retirement.start()
        try:
            with ThreadPoolExecutor(max_workers=max(256, len(active_devices))) as pool:
                workers = {pool.submit(serve, device) for device in active_devices}
                while workers:
                    for path in sorted((root / "ready-hosts").glob("*.json")):
                        host = path.stem
                        if host in plan["hosts"]:
                            continue
                        registration = read_json(path)
                        instance = str(registration["instance_id"])
                        gpus = registration["gpus"]
                        if (host != f"vast-{instance}" or not re.fullmatch(r"[1-9][0-9]*", instance)
                                or not gpus or any(not re.fullmatch(r"[0-9]+", gpu) or not isinstance(gib, int)
                                                   or gib < 39 for gpu, gib in gpus.items())):
                            raise ValueError(f"Invalid verified registration for {host}")
                        memory = {(host, gpu): gib for gpu, gib in gpus.items()}
                        with changed:
                            record_setup(host, instance, memory)
                            save_memory()
                            host_recovery[host] = threading.Lock()
                            plan["hosts"] = {**plan["hosts"], host: list(gpus)}
                            atomic_write_json(root / "plan.json", plan)
                            online_devices.update(memory)
                            changed.notify_all()
                        workers.update(pool.submit(serve, device) for device in memory)
                        print(f"{host}: added {len(memory)} verified GPU workers to the live queue", flush=True)
                    done, workers = wait(workers, timeout=5, return_when=FIRST_COMPLETED)
                    for worker_result in done:
                        worker_result.result()
        finally:
            finished.set()
            if retirement:
                retirement.join()
    if retry_candidates and time.time() >= retry_deadline:
        for gid in retry_candidates:
            old, current = first_failures / f"{gid}.json", results / f"{gid}.json"
            if old.is_file() and not current.exists():
                atomic_write_json(current, read_json(old))
    if (retry_deadline > time.time() and not retry_manifest.exists()
            and all((results / f"{gid}.json").is_file() for gid in plan["candidates"])):
        failed = [gid for gid in plan["candidates"] if read_json(results / f"{gid}.json")["status"] == "failed"]
        if failed:
            first_failures.mkdir(exist_ok=True)
            atomic_write_json(retry_manifest, failed)
            print(f"Starting one retry pass for {len(failed)} failed candidates", flush=True)
            return dispatch_locked(root, plan)
    outcome = summarize(root, plan)
    if any(not (results / (gid + ".json")).is_file() for gid in plan["candidates"]):
        raise RuntimeError("Collection incomplete; restore an eligible GPU and resume with launch")
    if prune and any(pending.glob("*.json")):
        print("Some collected candidates still have unconfirmed remote cleanup.", flush=True)
    if plan["stop"]:
        errors = []
        with run_lock(root / "retirement.lock", wait=True):
            for host, instance in ids.items():
                try:
                    stop_and_record(root, host, instance)
                except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                    print(f"{instance}: {exc}", file=sys.stderr)
                    errors.append(instance)
        unknown = set(plan["hosts"]) - ids.keys()
        if unknown:
            print(f"Check Vast manually for hosts without a confirmed instance ID: {', '.join(sorted(unknown))}",
                  flush=True)
            outcome = 1
        if errors:
            raise RuntimeError(f"Stop failed for instances {errors}; rerun launch to retry")
    return outcome


def review_options(parser):
    parser.add_argument("--check-scf", action="store_true")
    parser.add_argument("--review-functional", choices=("pbe0", "b3lyp"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    start = commands.add_parser("start", help="Run the shared GPU queue and collect each result")
    start.add_argument("--keep-running", action="store_true", help="leave the Vast instances running after collection")
    start.add_argument("--keep-intermediates", action="store_true",
                       help="keep checkpoints, trajectories, and NumPy work files on the Vast workers")
    start.add_argument("--host", type=host_spec, action="append", required=True, metavar="SSH_ALIAS=GPU_IDS")
    start.add_argument("--manifest", type=Path, default=REPO / "library/screening/manifest.csv")
    start.add_argument("--library", type=Path, default=REPO / "library")
    start.add_argument("--reorganization", action="store_true", help="run extra DFT single points for reorganization")
    start.add_argument("--python", default="/venv/redox/bin/python", help="Python on each Vast instance")
    refine = commands.add_parser("refine", help="Run solvated refinement on one host and collect its timing and results")
    refine.add_argument("--host", type=host_spec, required=True, metavar="SSH_ALIAS=GPU_IDS")
    refine.add_argument("--manifest", type=Path, default=REPO / "library/screening/manifest.csv")
    refine.add_argument("--baseline-results", type=Path, required=True)
    refine.add_argument("--ids", nargs="+", required=True)
    refine.add_argument("--outer-sphere", action="store_true")
    refine.add_argument("--reorganization", action="store_true")
    refine.add_argument("--python", default="/venv/rap-cuda/bin/python")
    review_options(start)
    review_options(refine)
    for cmd in (start, refine, commands.add_parser("launch", help="Resume an existing run"),
                commands.add_parser("collect", help="Show collection progress"),
                commands.add_parser("retire-idle", help="Stop instances with no remaining eligible work")):
        cmd.add_argument("--run", type=Path, required=True, help="Local run directory")
    args = parser.parse_args()
    if args.action in ("start", "refine") and (args.check_scf or args.review_functional) and not args.reorganization:
        parser.error("Review options require --reorganization")
    if args.action == "refine":
        return dispatch_refinement(args.run, prepare_refinement(args))
    plan = prepare(args) if args.action == "start" else json.loads((args.run / "plan.json").read_text())
    if plan.get("version") == 3:
        if args.action == "launch":
            return dispatch_refinement(args.run, plan)
        if args.action == "collect":
            status = args.run / "refinement.json"
            if status.exists():
                print(status.read_text(), end="")
                return int(bool(read_json(status)["exit_code"]))
            print("Refinement results have not been collected")
            return 1
    if args.action == "retire-idle":
        if plan.get("version") != 2:
            parser.error("retire-idle requires a shared GPU queue run")
        retire_idle_instances(args.run, plan)
        return 0
    if plan.get("version") == 2:
        if args.action == "collect":
            return summarize(args.run, plan)
        return dispatch(args.run, plan)
    action = collect if args.action == "collect" else launch
    ok = True
    with ThreadPoolExecutor(max_workers=len(plan["hosts"])) as pool:
        futures = {host: pool.submit(action, host, plan, args.run / host) for host in plan["hosts"]}
        for host, future in futures.items():
            try:
                if future.result() is False:
                    ok = False
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                print(f"{host}: {exc} {getattr(exc, 'stderr', '') or ''}", file=sys.stderr)
                ok = False
    return int(not ok)


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        parser = argparse.ArgumentParser()
        review_options(parser)
        options = parser.parse_args(sys.argv[4:])
        worker(sys.argv[2], sys.argv[3] == "1", options.check_scf, options.review_functional)
    else:
        raise SystemExit(main())
