"""A locked project folder must not lose a finished Metashape build."""
import importlib.util
import sys
import types
from pathlib import Path

import pytest


@pytest.fixture
def ms(monkeypatch):
    monkeypatch.setitem(sys.modules, "Metashape", types.ModuleType("Metashape"))
    f = Path(__file__).resolve().parent.parent / "metashape_scripts" / "ms_multiface_texture.py"
    spec = importlib.util.spec_from_file_location("ms_multiface_texture_under_test", f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    return m


class _Doc:
    def __init__(self, error, times):
        self.error, self.times, self.calls = error, times, []

    def save(self, *a):
        self.calls.append(a)
        if len(self.calls) <= self.times:
            raise RuntimeError(self.error)


def test_lock_is_waited_out(ms):
    d = _Doc("Can't replace file or directory: Access is denied (5): x.files/", 2)
    ms.save_doc(d, "a.psx")
    assert d.calls == [("a.psx",)] * 3


def test_other_errors_and_a_lasting_lock_still_fail(ms):
    d = _Doc("Disk full", 1)
    with pytest.raises(RuntimeError):
        ms.save_doc(d)
    assert len(d.calls) == 1
    with pytest.raises(RuntimeError):
        ms.save_doc(_Doc("Access is denied", 99))
