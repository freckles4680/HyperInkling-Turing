"""The wizard's table and its scaling to other GPU sizes (no GPU, standard library).

    python3 -m pytest -q tests/test_wizard.py
"""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "wizard", Path(__file__).resolve().parent.parent / "scripts" / "wizard.py")
wizard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wizard)


def test_table_is_keyed_by_gpu_size():
    tables = wizard.load_table()
    assert wizard.REF_GPU_GIB in tables
    rows = tables[wizard.REF_GPU_GIB]
    assert rows[("gpu", "dspark", True, 8, 2048)] == 267520


def test_unmeasured_size_falls_back_to_reference():
    tables = {24: {"a": 1}}
    assert wizard.pick_table(tables, 22.0) == ({"a": 1}, 24)
    tables[22] = {"b": 2}
    assert wizard.pick_table(tables, 22.0) == ({"b": 2}, 22)


def test_memory_shift():
    assert wizard.memory_shift(24, 24, "dspark") == 0
    # 2 GiB less at 0.95 utilization, 18 KiB per token with DSpark.
    assert wizard.memory_shift(22, 24, "dspark") == -int(2 * 0.95 * 2**20 / 18)
    assert wizard.memory_shift(22, 24, "off") < wizard.memory_shift(22, 24, "dspark")


def test_turing_estimate_lands_on_the_measured_length():
    tables = wizard.load_table()
    key, gib, measured = wizard.TURING_MEASURED
    rows, ref = wizard.pick_table(tables, gib)
    estimate = wizard.expected(rows, *key) + wizard.memory_shift(gib, ref, key[1])
    assert estimate + wizard.turing_shift(tables) == measured


def _run(monkeypatch, capsys, answers, *argv):
    feed = iter(answers)
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(feed, ""))
    monkeypatch.setattr("sys.argv", ["wizard.py", "--print", *argv])
    wizard.main()
    return capsys.readouterr().out


def test_turing_defaults_ask_for_dflash2_with_async_off(monkeypatch, capsys):
    out = _run(monkeypatch, capsys, [], "--gpu-gib", "22", "--compute-cap", "7.5")
    assert "SPEC=dflash2\n" in out and "ASYNC=0\n" in out
    assert "hf download incoai/Inkling-2-Mini-DFlash2" in out


def test_dflash2_context_on_turing_follows_the_measured_differences(monkeypatch, capsys):
    import re

    def longest(answers):
        out = _run(monkeypatch, capsys, answers, "--gpu-gib", "22", "--compute-cap", "7.5")
        return int(re.search(r"expected ~(\d+)k", out).group(1))

    # checkpoint, requests, tower, drafter, adaptive, image, chunk, async
    dspark = longest(["", "", "", "b", "", "", "", "y"])
    on = longest(["", "", "", "a", "", "", "", "y"])
    off = longest(["", "", "", "a", "", "", "", "n"])
    assert dspark - on == 14 and off - on == 20


def test_every_drafter_choice_writes_its_spec(monkeypatch, capsys):
    for choice, spec in (("a", "dflash2"), ("b", "dspark"), ("c", "off")):
        out = _run(monkeypatch, capsys, ["", "", "", choice], "--gpu-gib", "24",
                   "--compute-cap", "8.6")
        assert f"SPEC={spec}\n" in out
