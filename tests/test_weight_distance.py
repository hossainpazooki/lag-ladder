"""tools/weight_distance.py: the distance record on two small made-up checkpoints, and `--by-tensor`, the table of each
tensor's change (these need torch and safetensors, and are skipped without them); and the two tables of ledger 0048,
against the distances 0042 sealed and against what the entry states."""
import csv
import hashlib
import importlib.util
import json
import math
import re

import pytest

from lag_ladder import REPO_ROOT


@pytest.fixture
def wd():
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    spec = importlib.util.spec_from_file_location("weight_distance", REPO_ROOT / "tools" / "weight_distance.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def args(tmp_path, wd):
    """Writer and reader: one tensor moved by 2 per element, one by 1, one not at all, and an integer tensor."""
    import torch
    from safetensors.torch import save_file
    w = {"a.k_proj.weight": torch.full((2, 3), 4.0), "b.weight": torch.full((4,), 1.0), "c.bias": torch.ones(5),
         "ids": torch.arange(3)}
    r = {"a.k_proj.weight": torch.full((2, 3), 6.0), "b.weight": torch.full((4,), 0.0), "c.bias": torch.ones(5),
         "ids": torch.arange(3) + 1}
    for name, t in (("w", w), ("r", r)):
        (tmp_path / name).mkdir()
        save_file(t, str(tmp_path / name / "model.safetensors"))
    return ["--writer", str(tmp_path / "w"), "--reader", str(tmp_path / "r"), "--out", str(tmp_path / "d.json")]


def _rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_by_tensor_writes_each_tensors_change_against_an_even_spread(tmp_path, wd, args):
    assert wd.main([*args, "--by-tensor", str(tmp_path / "t.csv")]) == 0
    rows = _rows(tmp_path / "t.csv")
    assert [r["tensor"] for r in rows] == ["a.k_proj.weight", "b.weight", "c.bias"]      # floating tensors, by name
    assert [int(r["elements"]) for r in rows] == [6, 4, 5]
    assert [float(r["delta_norm"]) for r in rows] == [math.sqrt(24), 2.0, 0.0]
    even = math.sqrt(28 / 15)                                  # the whole change's rms per element
    assert [float(r["over_even"]) for r in rows] == pytest.approx([2 / even, 1 / even, 0.0], rel=1e-12)
    rec = json.loads((tmp_path / "d.json").read_text(encoding="utf-8"))
    whole = math.sqrt(sum(float(r["delta_norm"]) ** 2 for r in rows)) / rec["writer_norm"]
    assert whole == pytest.approx(rec["rel_delta_all"], rel=1e-12)        # the rows add up to the record's distance


def test_the_record_is_the_same_with_and_without_the_table(tmp_path, wd, args):
    assert wd.main(args) == 0
    plain = (tmp_path / "d.json").read_bytes()
    assert not (tmp_path / "t.csv").exists()
    assert wd.main([*args, "--by-tensor", str(tmp_path / "t.csv")]) == 0
    assert (tmp_path / "d.json").read_bytes() == plain


def test_by_tensor_refuses_tensors_on_one_side_only(tmp_path, wd, args):
    import torch
    from safetensors.torch import save_file
    save_file({"b.weight": torch.zeros(4)}, str(tmp_path / "r" / "model.safetensors"))
    with pytest.raises(SystemExit, match="one side only"):
        wd.main([*args, "--by-tensor", str(tmp_path / "t.csv")])
    assert not (tmp_path / "t.csv").exists()


# --- the two tables of ledger 0048, and what the entry states from them -------------------------------------

NAMES = {"embedding": "the embedding", "matrix": "attention and MLP matrices", "bias": "bias vectors", "norm": "layer norms"}


def _kind(name):
    k = re.sub(r"^model\.layers\.\d+\.", "", name)
    return ("embedding" if "embed_tokens" in k else "bias" if k.endswith(".bias")
            else "norm" if "norm" in k else "matrix")


def _table(g):
    """The rows as numbers, the file's sha256 with LF line ends, and the squared norm of the whole change."""
    p = REPO_ROOT / "docs" / f"2026-12-29-weight-change-by-tensor-step-{g}.csv"
    rows = {r["tensor"]: (int(r["elements"]), float(r["writer_norm"]), float(r["delta_norm"]), float(r["over_even"]))
            for r in _rows(p)}
    sha = hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return rows, sha, sum(d * d for _, _, d, _ in rows.values())


def _pct(x):
    return f"{x:.2%}" if x > 0.01 else f"{x:.3%}"


@pytest.mark.parametrize("g", [1, 32])
def test_each_table_adds_up_to_the_sealed_distance(g):
    rows, _, whole = _table(g)
    seal = json.loads((REPO_ROOT / "ledger" / "predictions" / "ownrun-noise-cut.json").read_text(encoding="utf-8"))
    pin = seal["prediction"]["kept_weights"]["rel_delta_all_to_step_0"][str(g)]
    assert len(rows) == 338
    assert math.sqrt(whole / sum(w * w for _, w, _, _ in rows.values())) == pytest.approx(pin, rel=1e-12)
    even = math.sqrt(whole / sum(n for n, _, _, _ in rows.values()))
    assert all(q == pytest.approx(d / math.sqrt(n) / even, rel=1e-12) for n, _, d, q in rows.values())


def test_entry_0048_states_what_the_tables_give():
    ledger = (REPO_ROOT / "ledger" / "ledger.md").read_text(encoding="utf-8")
    entry = " ".join(ledger[ledger.index("### 0048 "):].split("\n### ")[0].split())      # its lines joined
    t = {g: _table(g) for g in (1, 32)}
    weights = sum(n for n, _, _, _ in t[1][0].values())
    for kind, name in NAMES.items():
        share, read = [], []
        for rows, _, whole in t.values():
            own = [v for k, v in rows.items() if _kind(k) == kind]
            q = [v[3] for v in own]
            share.append(_pct(sum(v[2] ** 2 for v in own) / whole))
            read.append(f"{min(q):.3f}" if len(q) == 1 else f"{min(q):.3f} to {max(q):.3f}")
        held = _pct(sum(v[0] for v in own) / weights)
        assert f"| {name} | {len(own)} | {held} | {share[0]} / {share[1]} | {read[0]} | {read[1]} |" in entry
    for g, (rows, sha, _) in t.items():
        most, least = max(rows, key=lambda k: rows[k][3]), min(rows, key=lambda k: rows[k][3])
        assert f"At g = {g} the greatest is {rows[most][3]:.3f} (`{most.removeprefix('model.')}`)" in entry
        assert f"{rows[least][3]:.2f} to {rows[most][3]:.2f} times" in entry and _kind(least) == "embedding"
        assert f"(sha256 `{sha[:16]}…`)" in entry or f"(`{sha[:16]}…`)" in entry
    low = [min(v[3] for v in t[g][0].values()) for g in (1, 32)]
    assert f"the least is the embedding, {low[0]:.3f} and {low[1]:.3f}." in entry
    high = [k for k, v in t[1][0].items() if v[3] > 1.05]
    assert len(high) == 15 and {_kind(k) for k in high} == {"norm"} and "Fifteen tensors read over 1.05, all layer norms" in entry
    assert max(v[3] for v in t[32][0].values()) < 2 and "None is over 2." in entry
    rms = math.sqrt(t[1][2] / weights)
    assert f"{1e-6 / rms:.2f} times the root mean square change of {rms * 1e7:.2f}e-7" in entry
    top = max(v[2] ** 2 / whole for rows, _, whole in t.values() for k, v in rows.items() if _kind(k) != "embedding")
    assert top <= 0.011 and "none holds more than 1.1% of the squared change" in entry
