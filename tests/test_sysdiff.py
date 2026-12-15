"""Sistem farkı (sysdiff) testleri — yük öncesi/sonrası süreç/port karşılaştırması.

Başlatılan yardımcı süreçler ZARARSIZDIR (yalnızca kısa süre uyur) ve test sonunda
kesinlikle sonlandırılır.
"""

from __future__ import annotations

import subprocess
import sys
import time

import pytest

from modelguard.dynamic import sysdiff

pytestmark = pytest.mark.skipif(not sysdiff.available(), reason="psutil gerekli")


def test_new_process_detected():
    # Arrange — önce fotoğraf, sonra zararsız bir uyuyan süreç başlat.
    before = sysdiff.snapshot()
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"])
    try:
        time.sleep(0.5)  # süreç sistem tablosuna girsin
        after = sysdiff.snapshot()
        # Act
        d = sysdiff.diff(before, after)
        # Assert — yeni süreç, farkta PID'iyle görünmeli.
        assert any(pid == proc.pid for pid, _ in d.new_procs), d.new_procs
    finally:
        proc.kill()
        proc.wait(timeout=5)


def test_own_pid_is_ignored():
    # Aynı fotoğraf ignore_pids ile süzülünce o PID farkta çıkmamalı.
    snap = sysdiff.snapshot()
    # Yapay bir "yeni" süreç ekleyip ignore ile elenmesini doğrula.
    fake_pid = max(snap.procs) + 1 if snap.procs else 999999
    after = sysdiff.Snapshot(
        procs={**snap.procs, fake_pid: ("fake", time.time())},
        listening=snap.listening,
    )
    d = sysdiff.diff(snap, after, ignore_pids={fake_pid})
    assert all(pid != fake_pid for pid, _ in d.new_procs)


def test_no_change_empty_diff():
    snap = sysdiff.snapshot()
    d = sysdiff.diff(snap, snap)
    assert d.new_procs == [] and d.new_ports == []


def _snap(procs, parents, listening=()):
    return sysdiff.Snapshot(procs=procs, listening=set(listening), parents=parents)


def test_root_pids_ignores_process_started_by_system_service():
    # Arrange — svchost (pid 10) existed before; during the scan it starts WmiPrvSE (pid 50),
    # while the loader (pid 20) starts a payload (pid 30) that starts a child (pid 31).
    before = _snap({10: ("svchost.exe", 1.0), 20: ("python.exe", 2.0)}, {10: 4, 20: 1})
    after = _snap(
        {10: ("svchost.exe", 1.0), 30: ("cmd.exe", 3.0), 31: ("payload.exe", 3.5),
         50: ("WmiPrvSE.exe", 3.2)},
        {10: 4, 30: 20, 31: 30, 50: 10},
    )
    # Act
    d = sysdiff.diff(before, after, root_pids={20})
    # Assert — the loader's tree stays (even though the loader itself has exited), the service child goes.
    assert sorted(pid for pid, _ in d.new_procs) == [30, 31]


def test_root_pids_keeps_orphan_whose_parent_died():
    # A detached process whose parent is gone cannot be ruled out, so it is kept.
    before = _snap({10: ("svchost.exe", 1.0)}, {10: 4})
    after = _snap({10: ("svchost.exe", 1.0), 40: ("beacon.exe", 3.0)}, {10: 4, 40: 777})
    d = sysdiff.diff(before, after, root_pids={20})
    assert [pid for pid, _ in d.new_procs] == [40]


def test_root_pids_ignores_port_opened_by_unrelated_process():
    before = _snap({10: ("svchost.exe", 1.0)}, {10: 4})
    after = _snap({10: ("svchost.exe", 1.0), 30: ("payload.exe", 3.0)}, {10: 4, 30: 20},
                  listening={(10, 5355), (30, 4444)})
    d = sysdiff.diff(before, after, root_pids={20})
    assert d.new_ports == [(30, 4444)]


def test_without_root_pids_every_new_process_counts():
    before = _snap({10: ("svchost.exe", 1.0)}, {10: 4})
    after = _snap({10: ("svchost.exe", 1.0), 50: ("WmiPrvSE.exe", 3.0)}, {10: 4, 50: 10})
    d = sysdiff.diff(before, after)
    assert [pid for pid, _ in d.new_procs] == [50]
