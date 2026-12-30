"""lag_ladder.summarize_weight_controls (ledger 0050) on made-up records, and the shipped configuration against 0042's seal."""
import json

import pytest

from lag_ladder import REPO_ROOT
from lag_ladder import summarize_weight_controls as sw


@pytest.fixture(scope="module")
def cfg():
    """The shipped configuration, with a corpus continuation of two tokens in place of 256."""
    c = sw.load_config(REPO_ROOT / sw.CONFIG)
    c["texts"][1]["length"] = c["texts"][1]["prefix_len"] + 2
    return c


def test_the_configuration_holds_the_seals_checkpoints_and_sixty_six_readers():
    cfg = sw.load_config(REPO_ROOT / sw.CONFIG)
    assert [(t["name"], t["rows"], t.get("prefix_len"), t.get("length")) for t in cfg["texts"]] == [
        ("rollout", [0, 10], None, None), ("corpus", [40, 50], 768, 1024)]
    kept = json.loads((REPO_ROOT / "ledger" / "predictions" / "ownrun-noise-cut.json").read_text(encoding="utf-8"))["prediction"]["kept_weights"]
    assert cfg["weights_sha256"] == kept["model_safetensors_sha256"]
    assert cfg["rel_norm"] == kept["rel_delta_all_to_step_0"]
    plan = sw.planned(cfg)
    assert len(plan) == 66 and {f"{s}-{i}" for a, s, i in plan.values() if a == "whole"} == set(cfg["noise_sha256"])
    count = {a: sum(p[0] == a for p in plan.values()) for a in cfg["draws"]}
    assert count == {"trained": 6, "whole": 10, "equal": 2, "gauss": 16, "signs": 16, "rotation": 16}
    assert {s for a, s, _ in plan.values() if a in ("equal", "gauss", "signs", "rotation")} == {1, 32}
    assert [f"{v:.3e}" for v in cfg["limits"]["path"].values()] == ["4.679e-03", "1.303e-02", "2.937e-02", "6.379e-02", "8.881e-02",
                                                                    "8.914e-02"]        # as 0044 states them


VALUE = {"trained": 1e-2, "equal": 8e-3, "whole": 1e-7, "gauss": 2e-7, "signs": 2.1e-7, "rotation": 9e-7}


def _records(cfg, root, value=None, floor=1e-12):
    """A run whose readers read VALUE, a draw i reading (1 + i / 100) times it, with one far sequence the median drops."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "readers").mkdir()
    (root / "run.json").write_text(json.dumps({"schema": sw.SCHEMA, "registered_by": cfg["registered_by"], 
                                               "step_0_floor": {t: {"passes": 1e-12, "jitter": 1e-12} for t in ("rollout", "corpus")}}))
    for n, (name, (arm, g, i)) in enumerate(sw.planned(cfg).items()):
        v = {**VALUE, **(value or {})}[arm] * (1 + i / 100)
        digest = {"trained": cfg["weights_sha256"].get(str(g)), "whole": cfg["noise_sha256"].get(f"{g}-{i}")}.get(arm) or f"{n:064d}"
        rows = []
        for t in cfg["texts"]:
            for s in range(*t["rows"]):
                x = v * (100 if s == t["rows"][0] else 1)
                r = {"text": t["name"], "seq": s, "prefix_len": t.get("prefix_len", 90), "tokens": 2, "row_sha256": f"{s}", "kl": [0.5 * x, 1.5 * x],
                     "floor": [floor] * 2}
                if arm == "trained":
                    r |= {"kl16": [cfg["limits"]["path"][str(g)]] * 2, "floor16": [1e-7] * 2, "scrambled": [1.0] * 2, "identity": 0.0}
                rows.append(r)
        made = {"arm": arm, "step": g, "draw": i, "seed": sw.seed_of(arm, g, i, cfg["seed_key"]), "worst": {k: [0.0, None, 197] for k, _ in sw.LIMITS}, "whole_size_miss": 0.0,
                "cosine_with_trained": {"trained": 1.0, "equal": cfg["limits"]["equal_cosine"].get(str(g))}.get(arm, 0.0), "weights": 1000, "unchanged": 1, "weights_sha256": digest}
        (root / "readers" / f"{name}.json").write_text(json.dumps({"schema": sw.SCHEMA, "reader": name, "made": made, "rows": rows}))
    return root


def test_values_ratios_and_which_arms_are_apart(cfg, tmp_path):
    s = sw.summarize(cfg, _records(cfg, tmp_path / "r"))
    x = s["steps"]["32"]["texts"]["rollout"]
    assert x["arms"]["trained"]["mean"] == pytest.approx(1e-2) and len(x["arms"]["gauss"]["draws"]) == 8
    assert x["arms"]["gauss"]["mean"] == pytest.approx(2e-7 * 1.035) and x["arms"]["gauss"]["greatest"] == pytest.approx(2.14e-7)
    assert x["trained_over"]["gauss"] == {"value": pytest.approx(1e-2 / 2.07e-7), "bound": None}
    assert x["pairs"]["rotation/gauss"]["apart"] and x["pairs"]["rotation/gauss"]["value"] == pytest.approx(4.5)
    assert not x["pairs"]["signs/gauss"]["apart"]                       # 2.10e-7 to 2.25e-7 against 2.00e-7 to 2.14e-7
    assert "apart" not in x["gauss_over_whole"]                         # three draws against eight: a number, no verdict
    assert x["trained_float16"] == cfg["limits"]["path"]["32"]
    mid = s["steps"]["8"]["texts"]["corpus"]
    assert set(mid["arms"]) == {"trained", "whole"} and mid["pairs"] == {} and mid["gauss_over_whole"] is None
    assert s["steps"]["1"]["unchanged_share"] == 1e-3 and "no verdict" in sw.render(s)


def test_a_reading_at_its_floor_makes_a_bound(cfg, tmp_path):
    s = sw.summarize(cfg, _records(cfg, tmp_path / "r", floor=1.05e-7))
    x = s["steps"]["1"]["texts"]["rollout"]
    assert x["arms"]["gauss"]["at_floor"] == 6                          # 2.00e-7 to 2.10e-7, against twice 1.05e-7
    top = (6 * 2.1e-7 + 2.12e-7 + 2.14e-7) / 8                          # a draw at the floor counts as twice its floor
    assert x["trained_over"]["gauss"] == {"value": pytest.approx(1e-2 / top), "bound": "lower"}
    assert x["pairs"]["rotation/gauss"]["bound"] == "lower" and x["pairs"]["rotation/gauss"]["apart"] is None
    assert x["gauss_over_whole"] == {"value": None, "bound": "unread"} and "no verdict" in sw.render(s)


def test_the_larger_of_the_two_floors_counts(cfg, tmp_path):
    root = _records(cfg, tmp_path / "r")
    env = json.loads((root / "run.json").read_text())
    env["step_0_floor"]["corpus"]["jitter"] = 9.9e-11
    (root / "run.json").write_text(json.dumps(env))
    s = sw.summarize(cfg, root)
    _change(root, "gauss-1-0", lambda r: [x.update(kl=[1.5e-10] * 2) for x in r["rows"]])
    t = sw.summarize(cfg, root)["steps"]["1"]["texts"]
    assert s["steps"]["1"]["texts"]["corpus"]["arms"]["gauss"]["at_floor"] == 0
    assert t["corpus"]["arms"]["gauss"]["at_floor"] == 1 and t["rollout"]["arms"]["gauss"]["at_floor"] == 0


def _change(root, name, edit):
    p = root / "readers" / f"{name}.json"
    r = json.loads(p.read_text())
    edit(r)
    p.write_text(json.dumps(r))


@pytest.mark.parametrize("name, edit, match", [
    ("gauss-1-3", lambda r: r["made"]["worst"].update(matrix=[1.0, "x", 197]), "outside a registered limit"),
    ("rotation-32-0", lambda r: r["made"]["worst"].update(spectrum=[1.0, "x", 197]), "outside a registered limit"),
    ("rotation-32-1", lambda r: r["made"]["worst"].update(lean=[1.0, "x", 197]), "lean"),
    ("signs-32-1", lambda r: r["made"]["worst"].update(cosine=[1.0, "x", 197]), "cosine"),
    ("rotation-1-0", lambda r: r["made"].update(cosine_with_trained=1.0), "cosine"),
    ("whole-4-0", lambda r: r["made"].update(weights_sha256="0" * 64), "not the recorded"),
    ("trained-8", lambda r: r["made"].update(weights_sha256="0" * 64), "not the recorded"),
    ("signs-1-0", lambda r: r["rows"].pop(), "sequences"),
    ("signs-1-0", lambda r: r["rows"][3]["kl"].pop(), "short"),
    ("signs-1-0", lambda r: r["rows"][3].update(floor=[float("nan")] * 2), "not finite"),
    ("trained-2", lambda r: r["rows"][0].update(identity=1e-6), "identity"),
    ("trained-2", lambda r: [x.update(kl16=[1.0] * 2) for x in r["rows"]], "0044"),
    ("trained-2", lambda r: [x.update(scrambled=[0.0] * 2) for x in r["rows"]], "scrambled"),
    ("rotation-32-2", lambda r: r["made"]["worst"].update(spectrum=[float("nan"), "x", 197]), "spectrum"),
    ("rotation-32-2", lambda r: r["made"]["worst"].update(lean=[0.0, None, 196]), "not every matrix"),
    ("equal-32", lambda r: r["made"].update(cosine_with_trained=-0.821), "cosine"),
    ("gauss-32-2", lambda r: r["made"].update(seed=7), "seed"),
    ("gauss-32-2", lambda r: [x.update(prefix_len=700) for x in r["rows"] if x["text"] == "corpus"], "another place"),
    ("gauss-32-2", lambda r: r["rows"][0].update(row_sha256="x"), "same tokens"),
    ("gauss-32-2", lambda r: r["rows"].append({**r["rows"][0], "text": "more"}), "sequences"),
    ("equal-1", lambda r: r["made"].update(step=32), "not this reader")])
def test_a_record_that_does_not_hold_is_refused(cfg, tmp_path, name, edit, match):
    root = _records(cfg, tmp_path / "r")
    _change(root, name, edit)
    with pytest.raises(ValueError, match=match):
        sw.summarize(cfg, root)


def test_a_missing_a_surplus_and_a_doubled_reader_are_refused(cfg, tmp_path):
    root = _records(cfg, tmp_path / "r")
    p = root / "readers" / "gauss-1-0.json"
    body = p.read_text()
    p.unlink()
    with pytest.raises(ValueError, match="missing"):
        sw.summarize(cfg, root)
    p.write_text(body)
    (root / "readers" / "gauss-2-0.json").write_text(body)
    with pytest.raises(ValueError, match="not planned"):
        sw.summarize(cfg, root)
    (root / "readers" / "gauss-2-0.json").unlink()
    twin = json.loads(body)["made"]["weights_sha256"]
    _change(root, "gauss-1-1", lambda r: r["made"].update(weights_sha256=twin))
    with pytest.raises(ValueError, match="same weights"):
        sw.summarize(cfg, root)


def test_a_run_above_the_floor_limit_is_refused(cfg, tmp_path):
    root = _records(cfg, tmp_path / "r")
    env = json.loads((root / "run.json").read_text())
    env["step_0_floor"]["corpus"]["jitter"] = 1e-9
    (root / "run.json").write_text(json.dumps(env))
    with pytest.raises(ValueError, match="floor is over"):
        sw.summarize(cfg, root)
