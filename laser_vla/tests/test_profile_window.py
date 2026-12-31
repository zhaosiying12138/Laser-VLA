"""The cooperating build must never see a new lease during its own work."""
import fcntl
import json
import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from profile_window import _lease, write_json


def test_peer_owns_resources_until_natural_completion(tmp_path):
    path = tmp_path / 'laser_lease.json'
    with (tmp_path / 'zcode_heavy.lock').open('a') as peer:
        fcntl.flock(peer, fcntl.LOCK_EX)
        with pytest.raises(TimeoutError):
            with _lease('run', build=False, coord_dir=tmp_path, deadline=time.monotonic()):
                pytest.fail('took a lease over an active build')
        assert not path.exists()
    write_json(tmp_path / 'zcode_ack.json', {'state': 'BUSY'})
    with pytest.raises(TimeoutError):
        with _lease('compile', build=True, coord_dir=tmp_path, deadline=time.monotonic()):
            pytest.fail('preempted a busy peer')
    assert not path.exists()
    write_json(tmp_path / 'zcode_ack.json', {'state': 'IDLE'})
    with pytest.raises(ValueError, match='abort unit'):
        with _lease('compile', build=True, coord_dir=tmp_path, deadline=time.monotonic()):
            original = json.loads(path.read_text())
            assert original['pid'] == os.getpid() and original['mode'] == 'HEAVY_BUILD'
            with _lease('test', build=True, coord_dir=tmp_path, deadline=time.monotonic()):
                assert json.loads(path.read_text()) == original
            assert json.loads(path.read_text()) == original
            raise ValueError('abort unit')
    assert not path.exists()


def test_atomic_json_rejects_nonfinite_values(tmp_path):
    path = tmp_path / 'published.json'
    write_json(path, {'v': 1})
    with pytest.raises(ValueError):
        write_json(path, {'v': float('nan')})
    assert json.loads(path.read_text()) == {'v': 1}


def test_waiting_peer_gets_next_window(tmp_path):
    write_json(tmp_path / 'zcode_ack.json', {'state': 'YIELDED', 'pid': os.getpid()})
    with pytest.raises(TimeoutError):
        with _lease('compile', build=True, coord_dir=tmp_path, deadline=time.monotonic()):
            pytest.fail('raced the guard waiting for lease removal')
    assert not (tmp_path / 'laser_lease.json').exists()


def test_waiting_for_idle_does_not_hold_resources(tmp_path, monkeypatch):
    import profile_window as window
    path = tmp_path / 'laser_lease.json'
    # Contention before acquisition and while queuing both release the lease.
    observations = iter([False, True, False, True, True, True])
    waits = []
    monkeypatch.setattr(window, 'probe', lambda **kw: {'is_idle': next(observations), 'reasons': []})
    monkeypatch.setattr(window.time, 'sleep', lambda seconds: waits.append(path.exists()))
    with window.resource_window('probe', coord_dir=tmp_path) as evidence:
        assert path.exists()
        assert not evidence['verified']
    assert not path.exists() and evidence['verified']
    assert waits == [False, False]
