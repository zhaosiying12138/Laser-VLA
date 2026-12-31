"""Exclusive WSL2 build and measurement windows shared by the SM120 harnesses.

Only the standard library is used here. In particular, probing an idle window
must not create a CUDA context in the controller process.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

COORD_DIR = Path('/tmp/laser_vla_resource_coord')
_COMPILERS = r'cicc|nvcc|cc1plus|clang\+\+|clang-[0-9]+|lld|cargo|ninja|iree-compile'


def write_json(path: Path, data: Any) -> None:
    """Publish only a complete, standards-compliant JSON document."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode='w', delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write('\n')
            f.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _read(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text())
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f'Expected object in {path}')
    return data


def _ancestors() -> set[int]:
    parents = set()
    pid = os.getpid()
    while pid and pid not in parents:
        parents.add(pid)
        pid = int(Path('/proc', str(pid), 'stat').read_text().rsplit(') ', 1)[1].split()[1])
    return parents


def _active_compilers() -> list[str]:
    p = subprocess.run(['pgrep', '-fa', _COMPILERS], capture_output=True, text=True, timeout=15)
    if p.returncode not in (0, 1):
        raise RuntimeError(f'pgrep failed: {p.stderr}')
    active = []
    ancestors = _ancestors()
    for line in p.stdout.splitlines():
        pid = int(line.split(None, 1)[0])
        if pid in ancestors:
            continue
        # A yielded worker's parent still mentions its command in argv. Inspect
        # the executable to distinguish it from a running compiler or linker.
        try:
            proc = Path('/proc', str(pid))
            comm = (proc / 'comm').read_text().strip()
            exe = (proc / 'exe').readlink().name
            argv0 = (proc / 'cmdline').read_bytes().split(b'\0', 1)[0].decode(errors='replace')
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            active.append(line[:150])
            continue
        if any(re.search(_COMPILERS, s) for s in (comm, exe, Path(argv0).name)):
            active.append(line[:150])
    return active


def _check(*args: str) -> str:
    return subprocess.check_output(args, text=True, timeout=20).strip()


def _cpu_sample() -> tuple[int, int]:
    ticks = list(map(int, Path('/proc/stat').read_text().splitlines()[0].split()[1:9]))
    return sum(ticks), ticks[3] + ticks[4]


def _peer_idle(ack: dict[str, Any]) -> bool:
    state = ack.get('state', 'IDLE')
    if state == 'YIELDED':
        # A waiting guard wakes every three seconds. Let it observe the lease
        # removal first, even when another measurement is ready immediately.
        pid = ack.get('pid')
        return isinstance(pid, int) and pid > 0 and not Path('/proc', str(pid)).exists()
    return state == 'IDLE'


def probe(*, build: bool = False, coord_dir: Path = COORD_DIR) -> dict[str, Any]:
    reasons = []
    start = _cpu_sample()
    free = _check('free', '-h')
    mem = Path('/proc/meminfo').read_text()
    available = int(re.search(r'^MemAvailable:\s+(\d+) kB', mem, re.M)[1]) / (1024 ** 2)
    active = _active_compilers()
    ack = _read(coord_dir / 'zcode_ack.json')
    if active:
        reasons.append('external compiler')
    if available < 16:
        reasons.append(f'available RAM {available:.2f} GiB')
    if not _peer_idle(ack):
        reasons.append(f'zcode {ack.get("state")}')
    state = dict(timestamp=time.time(), free=free, available_gib=available,
                 compilers=active, zcode_ack=ack, reasons=reasons)
    if not build:
        # Include iowait in idle, exclude guest counters already counted in user.
        time.sleep(0.5)
        end = _cpu_sample()
        cpu = 100.0 * (1 - (end[1] - start[1]) / (end[0] - start[0]))
        gpu = _check('nvidia-smi', '--query-gpu=utilization.gpu,memory.used,temperature.gpu,'
                     'power.draw,clocks.sm,clocks.mem,uuid,driver_version', '--format=csv,noheader,nounits')
        apps = _check('nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader')
        if len(gpu.splitlines()) != 1:
            raise RuntimeError(f'Expected one visible RTX device, got {gpu!r}')
        util, memory, temperature, power, sm, mem_clock, uuid, driver = map(str.strip, gpu.split(','))
        util = int(util)
        if not 0 <= util <= 5:
            reasons.append('GPU utilization')
        if apps:
            reasons.append('active compute apps')
        if not 0 <= cpu < 10:
            reasons.append('CPU utilization')
        state.update(cpu_util_pct=cpu, gpu_util_pct=util, gpu_mem_used_mib=int(memory),
                     temperature_c=temperature, power_w=power, sm_clock_mhz=sm,
                     mem_clock_mhz=mem_clock, gpu_uuid=uuid, driver_version=driver,
                     compute_apps=apps.splitlines())
    state['is_idle'] = not reasons
    return state


@contextmanager
def _lease(reason: str, *, build: bool, coord_dir: Path, deadline: float) -> Iterator[None]:
    mode = 'HEAVY_BUILD' if build else 'EXCLUSIVE_PROFILE'
    ttl = 600 if build else 300
    coord_dir.mkdir(parents=True, exist_ok=True)
    lease = coord_dir / 'laser_lease.json'
    ancestors = _ancestors()
    # Allow a live outer coordinator to retain ownership across subprocesses.
    # Never overwrite/release its lease or accept an unrelated process as ours.
    def inherited() -> bool:
        old = _read(lease)
        return (old.get('owner') == 'laser_vla' and old.get('pid') in ancestors
                and old.get('expires_at', 0) > time.time())

    if inherited():
        yield
        if not inherited():
            raise RuntimeError('Outer resource lease expired or changed during measurement')
        return
    # The peer can stop its current job as soon as it sees laser_lease.json.
    # Never publish intent first. Acquire the peer's existing flock and verify
    # its acknowledgment *before* taking ownership. Release after a single
    # compilation or run so queued peer work can proceed between measurements.
    with (coord_dir / 'laser_lease.lock').open('a') as guard, \
            (coord_dir / 'zcode_heavy.lock').open('a') as peer:
        while True:
            try:
                timeout = max(0.0, deadline - time.monotonic())
                local = subprocess.run(['flock', '-x', '-w', f'{timeout:.3f}',
                                        str(guard.fileno())], pass_fds=(guard.fileno(),))
                if local.returncode == 1:
                    raise TimeoutError('Laser work queue is busy')
                local.check_returncode()
                # Queue behind the current work unit instead of racing a chain
                # of short jobs with status polling. flock inherits our open
                # file description, so its lock lasts until this block exits.
                budget = max(0.0, deadline - time.monotonic())
                result = subprocess.run(['flock', '-x', '-w', f'{budget:.3f}',
                                         str(peer.fileno())], pass_fds=(peer.fileno(),))
                if result.returncode == 1:
                    raise TimeoutError('Peer still holds its build lock')
                result.check_returncode()
                old = _read(lease)
                ack = _read(coord_dir / 'zcode_ack.json')
                if (old.get('expires_at', 0) <= time.time()
                        and _peer_idle(ack)):
                    break
            except BlockingIOError:
                pass
            fcntl.flock(peer, fcntl.LOCK_UN)
            fcntl.flock(guard, fcntl.LOCK_UN)
            if time.monotonic() >= deadline:
                raise TimeoutError(f'Resource lock is busy. Laser lease {_read(lease)}, '
                                   f'peer {_read(coord_dir / "zcode_ack.json")}')
            time.sleep(1)
        owned = dict(mode=mode, owner='laser_vla', pid=os.getpid(), reason=reason,
                     acquired_at=int(time.time()))
        stop = threading.Event()
        errors = []

        def renew() -> None:
            write_json(lease, dict(owned, expires_at=int(time.time()) + ttl))

        def heartbeat() -> None:
            try:
                while not stop.wait(60):
                    if not inherited():
                        raise RuntimeError('Lost ownership of resource lease')
                    renew()
            except Exception as exc:
                errors.append(exc)

        renew()
        th = threading.Thread(target=heartbeat, daemon=True)
        th.start()
        try:
            yield
            if errors:
                raise errors[0]
            if not inherited():
                raise RuntimeError('Lost ownership of resource lease')
        finally:
            stop.set()
            th.join()
            if _read(lease).get('pid') == os.getpid():
                lease.unlink(missing_ok=True)


@contextmanager
def resource_window(reason: str, *, build: bool = False, max_wait_s: float = 3600,
                    coord_dir: Path = COORD_DIR) -> Iterator[dict[str, Any]]:
    """Require actual idle conditions. Timing variance alone never rejects a run."""
    deadline = time.monotonic() + max_wait_s
    while True:
        # Wait for unrelated load to settle outside *both* locks. A queued
        # build must be free to proceed while the display GPU is occupied.
        before = probe(build=build, coord_dir=coord_dir)
        if before['is_idle']:
            with _lease(reason, build=build, coord_dir=coord_dir, deadline=deadline):
                # The first observation can go stale while waiting for a peer.
                before = probe(build=build, coord_dir=coord_dir)
                if before['is_idle']:
                    evidence = dict(verified=False, pre=before)
                    yield evidence
                    if not build:
                        after = probe(coord_dir=coord_dir)
                        # Only the rolling sample of our own GPU use can settle.
                        # Never reject a run because of its measured latency.
                        if after['reasons'] == ['GPU utilization']:
                            evidence['rolling_sample'] = after
                            time.sleep(1.25)
                            after = probe(coord_dir=coord_dir)
                        evidence['post'] = after
                        if not after['is_idle']:
                            raise RuntimeError(f'{reason} postflight failed: {after}')
                    evidence['verified'] = True
                    return
        if time.monotonic() >= deadline:
            raise TimeoutError(f'{reason} preflight failed: {before}')
        time.sleep(1)
