"""Distribute a prepared screening library across rented Vast hosts using SSH aliases."""
import argparse
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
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
        inventory = dict(line.split(",") for line in reply.stdout.strip().splitlines())
        for gpu in devices:
            # Whole GiB groups boards that differ only in driver-reserved memory.
            memory[host, gpu] = round(int(inventory[gpu]) / 1024)
    return memory


def memory_queues(candidates, sizes, capacities):
    tiers = sorted(capacities.values(), reverse=True)
    queues = {tier: deque() for tier in tiers}
    ranked = sorted(candidates, key=sizes.__getitem__, reverse=True)
    for index, gid in enumerate(ranked):
        tier = tiers[index * len(tiers) // len(ranked)]
        queues[tier].append(gid)
    return queues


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
                prune_intermediates=not args.keep_intermediates)
    with tarfile.open(args.run / "input.tar.gz", "w:gz", compresslevel=1) as tar:
        tar.add(args.manifest, "library/screening/manifest.csv")
        if preparation.is_file():
            tar.add(preparation, "library/screening/preparation.json")
        for path in [Path(__file__).resolve(), REPO / "scripts/run_screening.py",
                     *sorted((REPO / "src").rglob("*.py")), *sorted((REPO / "config").glob("*.json")),
                     *sorted((REPO / "data/validation/ferrocene").glob("*.xyz"))]:
            tar.add(path, path.relative_to(REPO))
        for gid, conformers in files.items():
            for path in conformers:
                tar.add(path, f"library/{gid}/conformers/{path.name}")
    atomic_write_json(args.run / "plan.json", plan)
    return plan


SSH_ATTEMPTS = 3
SSH_RETRY_DELAY = 5


class WorkerDisconnected(ConnectionError):
    pass


def retry_ssh(operation, label):
    for attempt in range(1, SSH_ATTEMPTS + 1):
        try:
            return operation()
        except (WorkerDisconnected, BrokenPipeError, subprocess.SubprocessError) as exc:
            if attempt == SSH_ATTEMPTS:
                raise
            print(f"{label}: {exc}; reconnecting ({attempt + 1}/{SSH_ATTEMPTS})", flush=True)
            time.sleep(SSH_RETRY_DELAY)


def ssh(host, command, **kwargs):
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
            "if [ -e ready ]; then cat >/dev/null; else tar xzf - && touch ready; fi"), stdin=stream)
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


def worker(gpu, reorganization):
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
                           reorganization=reorganization)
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


@contextmanager
def connection(host, gpu, plan):
    python = shlex.quote(plan["python"])
    reorganization = int(plan["reorganization"])
    cmd = "\n".join((
        "set -e",
        f"cd {shlex.quote(plan['remote'])}",
        *cuda_setup(python),
        f"exec flock -w 30 gpu-{gpu}.lock {python} -u scripts/orchestrator.py worker {gpu} {reorganization}",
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


def dispatch(root, plan):
    with (root / "controller.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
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


def dispatch_locked(root, plan):
    results = root / "results"
    results.mkdir(exist_ok=True)
    pending = root / "assigned"
    pending.mkdir(exist_ok=True)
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
    memory_file = root / "gpu-memory.json"
    saved = read_json(memory_file) if memory_file.exists() else {}
    capacities = {(host, gpu): saved.get(f"{host}.{gpu}", 0) for host, gpu in devices}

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
    if jobs or (prune and any(needs_pruning(read_json(path)["id"]) for path in pending.glob("*.json"))):
        with ThreadPoolExecutor(max_workers=len(plan["hosts"])) as pool:
            setup_tasks = {host: pool.submit(setup, host) for host in plan["hosts"]}
            for host, task in setup_tasks.items():
                try:
                    instance, memory = task.result()
                except (OSError, subprocess.SubprocessError) as exc:
                    print(f"{host}: unavailable after setup retries: {exc}", flush=True)
                    continue
                if plan["stop"]:
                    if instance in ids.values() and ids.get(host) != instance:
                        raise ValueError("Use one SSH alias per distinct Vast instance")
                    ids[host] = instance
                    atomic_write_json(ids_file, ids)
                capacities.update(memory)
                online.add(host)
        with ThreadPoolExecutor(max_workers=len(plan["hosts"])) as pool:
            uploads = {host: pool.submit(retry_ssh, lambda host=host: upload(host, plan, root), host)
                       for host in online}
            for host, task in uploads.items():
                try:
                    task.result()
                except (OSError, subprocess.SubprocessError) as exc:
                    print(f"{host}: upload unavailable after retries: {exc}", flush=True)
                    online.remove(host)
        atomic_write_json(memory_file, {f"{h}.{g}": value for (h, g), value in capacities.items()})

    # Rank the original workload so a disconnect or resume does not change a candidate's tier.
    queues = {max(capacities.values()): deque(plan["candidates"])}
    known = {device: value for device, value in capacities.items() if value}
    if len(set(known.values())) > 1:
        queues = memory_queues(plan["candidates"], plan["basis_sizes"], known)
    tiers = {gid: tier for tier, bucket in queues.items() for gid in bucket}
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
                if device in online_devices:
                    leases[device] = gid
            elif gid not in unfinished or any(capacities[other] >= tiers[gid] for other in online_devices):
                lease.unlink()

    changed = threading.Condition()
    in_flight = set(leases)

    def serve(device):
        host, gpu = device
        lease = pending / f"{host}.{gpu}.json"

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
            with connection(host, gpu, plan) as proc:
                while True:
                    with changed:
                        while device not in leases:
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
                        changed.notify_all()
                    print(f"{host} GPU {gpu}: {gid} {result['status']}", flush=True)

        try:
            retry_ssh(work, f"{host} GPU {gpu}")
        except (WorkerDisconnected, BrokenPipeError, subprocess.SubprocessError) as exc:
            print(f"{host} GPU {gpu}: offline for this launch: {exc}", flush=True)
        finally:
            with changed:
                online_devices.discard(device)
                gid = leases.pop(device, None)
                if gid is not None:
                    in_flight.discard(device)
                    if not (results / (gid + ".json")).exists() and any(
                            capacities[other] >= tiers[gid] for other in online_devices):
                        lease.unlink()
                        queues[tiers[gid]].appendleft(gid)
                        print(f"{gid}: returned to the {tiers[gid]} GiB queue", flush=True)
                changed.notify_all()

    if (jobs or leases) and online_devices:
        with ThreadPoolExecutor(max_workers=len(online_devices)) as pool:
            for _ in pool.map(serve, sorted(online_devices)):
                pass
    outcome = summarize(root, plan)
    if any(not (results / (gid + ".json")).is_file() for gid in plan["candidates"]):
        raise RuntimeError("Collection incomplete; restore an eligible GPU and resume with launch")
    if prune and any(pending.glob("*.json")):
        print("Some collected candidates still have unconfirmed remote cleanup.", flush=True)
    if plan["stop"]:
        errors = []
        for host, instance in ids.items():
            marker = root / f"stopped-{instance}.json"
            if marker.exists():
                continue
            try:
                stop_instance(instance)
                atomic_write_json(marker, {"host": host, "instance_id": instance})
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
    for cmd in (start, commands.add_parser("launch", help="Resume an existing run"),
                commands.add_parser("collect", help="Show collection progress")):
        cmd.add_argument("--run", type=Path, required=True, help="Local run directory")
    args = parser.parse_args()
    plan = prepare(args) if args.action == "start" else json.loads((args.run / "plan.json").read_text())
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
        worker(sys.argv[2], sys.argv[3] == "1")
    else:
        raise SystemExit(main())
