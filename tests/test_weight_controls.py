"""tools/weight_controls.py (ledger 0050, 0051) on a two-layer model and made-up checkpoints: what each arm keeps, the digests, the
halts, and one whole run. These need torch, transformers and safetensors, and are skipped without them."""
import copy
import importlib.util
import json
import math

import numpy as np
import pytest

from lag_ladder import REPO_ROOT


TIGHT = 1e-5          # float16 on one cache only moves the made-up readings by seven times this and more


def _tool(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "tools" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def wc():
    for m in ("torch", "transformers", "safetensors"):
        pytest.importorskip(m)
    return _tool("weight_controls")


def _gen(seed=0):
    import torch
    return torch.Generator().manual_seed(seed)


@pytest.mark.parametrize("shape", [(40, 6), (6, 40), (9, 9)])
def test_a_rotation_keeps_the_singular_values_and_loses_the_directions(wc, shape):
    import torch
    d = torch.outer(torch.ones(shape[0]), torch.ones(shape[1])) + 0.01 * torch.randn(shape, generator=_gen())
    s = wc.singular_values(d)
    assert torch.allclose(s, torch.linalg.svdvals(d.double()), atol=1e-6 * float(s[0]))          # descending
    draws = torch.stack([wc.rotated(shape, s, _gen(i)) for i in range(400)])
    assert draws.shape[1:] == shape
    for x in draws[:5]:
        assert torch.allclose(torch.linalg.svdvals(x.double()), torch.linalg.svdvals(d.double()), atol=1e-5 * float(s[0]))
    even = float((d ** 2).sum()) / d.numel()                    # no row, column or weight is favoured on average
    assert float((draws ** 2).mean(0).mean(0).max()) < 1.35 * even and float((draws ** 2).mean(0).mean(1).max()) < 1.35 * even
    cos = (draws * d).sum((1, 2)) / (d ** 2).sum()
    assert abs(float(cos.mean())) < 0.05 and float(cos.abs().max()) < 0.95


@pytest.mark.parametrize("shape", [(300, 80), (80, 300)])
def test_a_matrix_turned_on_one_side_only_is_seen(wc, shape):
    """It has the size and the spectrum of a rotation and no cosine with D; only its lean on D's strongest direction tells."""
    import torch
    m, n = shape
    d = 5 * torch.outer(torch.randn(m, generator=_gen(1)), torch.randn(n, generator=_gen(2))) / math.sqrt(m) + 0.01 * torch.randn(shape, generator=_gen(3))
    spec = wc.spectrum_of(d)
    assert torch.allclose(spec[0], wc.singular_values(d), atol=1e-6 * float(spec[0][0]))
    assert all(x.untyped_storage().nbytes() == 8 * x.numel() for x in spec)          # nothing larger is kept alive
    left, right = wc.haar(m, _gen(4)).float() @ d, d @ wc.haar(n, _gen(5)).float()
    for one_side in (left, right):
        assert wc.lean(one_side, spec) == pytest.approx(1, abs=0.05) and abs(wc.dot(one_side, d)) / wc.dot(d, d) < 0.3
    assert max(wc.lean(wc.rotated(shape, spec[0], _gen(i)), spec) for i in range(20)) < 0.25


def test_a_rotation_has_the_law_of_two_dense_ones(wc):
    """Second and fourth moments, and two that tie rows to columns, against U D V^T with U and V drawn whole."""
    import torch
    m, n, k = 5, 3, 6000
    d = torch.randn(m, n, generator=_gen(0)) * torch.tensor([3.0, 1.0, 0.3])
    s, g = wc.singular_values(d), _gen(11)
    a = torch.stack([wc.rotated((m, n), s, g).double() for _ in range(k)])
    b = torch.stack([wc.haar(m, g) @ d.double() @ wc.haar(n, g).T for _ in range(k)])
    for f in (lambda x: x[:, 0, 0] ** 2, lambda x: x[:, 0, 0] ** 4, lambda x: x[:, 0, 0] ** 2 * x[:, -1, -1] ** 2,
              lambda x: x[:, 0, 0] * x[:, 0, -1] * x[:, -1, 0] * x[:, -1, -1]):
        p, q = f(a), f(b)
        assert abs(float((p.mean() - q.mean()) / ((p.var() + q.var()) / k).sqrt())) < 4


def test_what_each_arm_keeps(wc):
    import torch
    d = torch.tensor([[3.0, -1.0, 0.0], [0.5, 2.0, -0.25]])
    e = wc.raw_change("equal", d, _gen())
    assert torch.equal(torch.sign(e), torch.sign(d)) and e[0, 2] == 0
    assert len({round(abs(float(v)), 5) for v in e.flatten() if v != 0}) == 1 and wc.norm(e) == pytest.approx(wc.norm(d), rel=1e-6)
    s = wc.raw_change("signs", d, _gen(3))
    assert torch.equal(s.abs(), d.abs()) and not torch.equal(s, d)
    big = torch.randn(200, 100, generator=_gen(8))
    flip = wc.raw_change("signs", big, _gen(9)) / big
    assert abs(float(flip.mean())) < 0.03 and float(flip.mean(0).abs().max()) < 0.4 and float(flip.mean(1).abs().max()) < 0.5
    z = wc.raw_change("gauss", big, _gen(10)).double()
    assert float((z ** 4).mean() / (z ** 2).mean() ** 2) == pytest.approx(3, abs=0.15)
    for arm in ("gauss", "rotation"):
        v = wc.raw_change(arm, d[0], _gen(1))
        assert wc.norm(v) == pytest.approx(wc.norm(d[0]), rel=1e-6) and not torch.allclose(v, d[0], rtol=0.1)
    with pytest.raises(wc.Refusal):
        wc.raw_change("half", d, _gen())


def test_a_vector_is_rescaled_after_rounding(wc):
    import torch
    w, x = torch.full((64,), 100.0), torch.randn(64, generator=_gen(2)) * 1e-5
    size = wc.norm(x)
    once, many = (abs(wc.norm(wc.place(w, x, size, r)[1]) / size - 1) for r in (False, True))
    assert once > 5e-3 and many < once / 2
    y, got = wc.place(w, x, size, True)
    assert torch.equal(y - w, got)


def test_one_change_for_every_weight_rounds_one_way(wc):
    """Why `equal` has a size limit of its own (0051): near one weight size every weight rounds the change alike."""
    import torch
    w = torch.rand(300, 200, generator=_gen(1)) + 1                       # float32 lies 1.2e-7 apart here
    d = torch.randn(300, 200, generator=_gen(2)) * 1e-6
    size = wc.norm(d)
    miss = {arm: abs(wc.norm(wc.place(w, wc.raw_change(arm, d, _gen(3)), size, False)[1]) / size - 1) for arm in ("equal", "signs", "gauss")}
    assert miss["equal"] > 10 * max(miss["signs"], miss["gauss"])


def test_noise_cannot_always_be_placed_at_a_small_vectors_size(wc):
    """Why `gauss` and `rotation` have a limit of their own on a vector (0051): one weight's float32 step is over the vector's change."""
    import torch
    w, d = torch.full((256,), 8.0), torch.full((256,), 5e-7)             # float32 lies 9.5e-7 apart at 8
    w[128:] = 16.0
    size = wc.norm(d)
    miss = [abs(wc.norm(wc.place(w, wc.raw_change("gauss", d, _gen(i), None), size, True)[1]) / size - 1) for i in range(400)]
    assert 3e-2 < max(miss) < 2e-1 and 0 < sum(m > 3e-2 for m in miss) < 200
    assert [wc.size_limit(a, k) for a, k in (("equal", "matrix"), ("equal", "vector"), ("signs", "vector"), ("gauss", "matrix"), ("gauss", "vector"),
                                             ("rotation", "vector"))] == ["equal_matrix_size", "vector_size", "vector_size", "matrix_size", "drawn_vector_size", "drawn_vector_size"]


def test_kl_is_fresh_over_stale(wc):
    import torch
    p, q = torch.tensor([[0.9, 0.1]]).log(), torch.tensor([[0.5, 0.5]]).log()
    assert wc.kl_per_token(p, q) == pytest.approx([0.9 * math.log(1.8) + 0.1 * math.log(0.2)], rel=1e-6)


def test_streams_are_apart_and_whole_takes_0042s_seeds(wc):
    seeds = [wc.seed_of(a, g, i, "k") for a in ("gauss", "signs", "rotation") for g in (1, 32) for i in range(8)]
    assert len(set(seeds)) == 48 and [wc.seed_of("whole", 32, i, "k") for i in range(3)] == [0, 1, 2]


# --- a two-layer model, three checkpoints ----------------------------------------------------------------------

@pytest.fixture(scope="module")
def small(wc, tmp_path_factory):
    """step_0, step_1 and step_4 of a two-layer Qwen2, its texts, and a configuration that fits them."""
    import torch
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, Qwen2Config
    d = tmp_path_factory.mktemp("wc")
    torch.manual_seed(0)
    mc = Qwen2Config(vocab_size=50, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
                     num_key_value_heads=2, max_position_embeddings=128, tie_word_embeddings=True)
    new = lambda: AutoModelForCausalLM.from_config(mc, dtype=torch.float32)      # noqa: E731
    w0 = {k: v.detach().clone() for k, v in new().named_parameters()}
    digests = {}
    for g in (0, 1, 4):
        w = {k: (v + g * 2e-3 * torch.randn(v.shape, generator=_gen(7))).contiguous() for k, v in w0.items()}
        (d / "ck" / f"step_{g}").mkdir(parents=True)
        save_file(w, str(d / "ck" / f"step_{g}" / "model.safetensors"), metadata={"format": "pt"})
        digests[str(g)] = wc.sha256_file(d / "ck" / f"step_{g}" / "model.safetensors")
    (d / "ck" / "step_0" / "config.json").write_text(json.dumps(mc.to_dict()), encoding="utf-8")
    rows = np.random.default_rng(0).integers(0, 50, size=(3, 24))
    (d / "tok").mkdir()
    np.save(d / "tok" / "r.npy", rows)
    np.save(d / "tok" / "c.npy", rows[:, ::-1].copy())
    (d / "tok" / "r.json").write_text(json.dumps({"prefix_len": [8, 9, 10], "length": [20, 24, 22]}), encoding="utf-8")
    dist = {}
    for g in (1, 4):
        a, b = wc.Weights(d / "ck" / "step_0"), wc.Weights(d / "ck" / f"step_{g}")
        dist[str(g)] = math.sqrt(sum(wc.dot(b.get(k) - a.get(k), b.get(k) - a.get(k)) for k in a.names)
                                 / sum(wc.dot(a.get(k), a.get(k)) for k in a.names))
    ts = {g: wc.Weights(d / "ck" / f"step_{g}") for g in (0, 4)}
    xs = [(ts[4].get(k) - ts[0].get(k)).double() for k in ts[0].names]
    cosine = sum(float(x.norm()) * float(x.abs().sum()) / math.sqrt(x.numel()) for x in xs) / sum(float(x.norm()) ** 2 for x in xs)
    cfg = {"registered_by": "0051", "matrices": sum(x.ndim == 2 for x in xs), "results_dir": "unused", "seed_key": "test", "weights_sha256": digests, "rel_norm": dist, "noise_sha256": {},
           "draws": {"trained": {"1": 1, "4": 1}, "whole": {"4": 1}, "equal": {"4": 1}, "gauss": {"4": 2}, "signs": {"4": 2},
                     "rotation": {"4": 2}},
           "limits": {"matrix_size": 1e-3, "equal_matrix_size": 1e-3, "vector_size": 3e-2, "drawn_vector_size": 2e-1, "whole_size": 1e-3, "spectrum": 1e-3, "cosine_max": 0.5,
                      "matrix_cosine_max": 0.5, "vector_cosine_max": 0.9, "lean_max": 9.0, "single_size": 1e-3,
                      "equal_cosine": {"4": cosine}, "equal_cosine_off": 1e-3, "floor_max": 1.0, "jitter": 1e-3, "path_rel": 1e-2, "scrambled_min": 0.0, "floor_factor": 2.0, "path": {}},
           "texts": [{"name": "rollout", "tokens": "r.npy", "spans": "r.json", "rows": [0, 3]},
                     {"name": "corpus", "tokens": "c.npy", "prefix_len": 12, "length": 24, "rows": [1, 3]}]}
    # 0042's reader, by 0042's own tool
    pc = _tool("perturb_checkpoint")
    assert pc.main(["--local-path", str(d / "ck" / "step_0"), "--rel-norm", repr(dist["4"]), "--seed", "0", "--out", str(d / "n")]) == 0
    cfg["noise_sha256"]["4-0"] = wc.sha256_file(d / "n" / "model.safetensors")
    return d, cfg, new


def _by_hand(wc, small, g, dtype16):
    """(B1) on the rollout text for a kept step, by transformers alone: whole-sequence caches cut to the prefix."""
    import torch
    from safetensors.torch import load_file
    d, cfg, new = small
    out = []
    for u in [u for u in wc.units(cfg, d / "tok") if u[0] == "rollout"]:
        _, _, x, n, e = u
        ids, caches = torch.from_numpy(x[:e])[None], []
        for s in (g, 0):
            m = new()
            m.load_state_dict(load_file(str(d / "ck" / f"step_{s}" / "model.safetensors")), strict=False)
            m.eval()
            with torch.no_grad():
                p = m(input_ids=ids[:, :n - 1], use_cache=True).past_key_values
            if dtype16:
                for layer in p.layers:
                    layer.keys, layer.values = layer.keys.half().float(), layer.values.half().float()
            caches.append(p)
        m = new()
        m.load_state_dict(load_file(str(d / "ck" / f"step_{g}" / "model.safetensors")), strict=False)
        m.eval()
        with torch.no_grad():
            a, b = (torch.log_softmax(m(input_ids=ids[:, n - 1:e - 1], past_key_values=c, use_cache=True).logits[0].double(), -1) for c in caches)
        out.append(float((a.exp() * (a - b)).sum(-1).mean()))
    return float(np.median(out))


@pytest.fixture(scope="module")
def ran(wc, small):
    import torch
    d, cfg, new = small
    cfg["limits"]["path"] = {g: _by_hand(wc, small, int(g), True) for g in ("1", "4")}
    said = []
    wc.run(cfg, d / "ck", d / "tok", d / "out", new(), torch.device("cpu"), log=said.append)
    return d, cfg, new, said


def test_a_run_reads_every_reader_and_its_values_are_those_made_by_hand(wc, small, ran):
    d, cfg, _, _ = ran
    names = [r[0] for r in wc.readers(cfg)]
    assert names == ["trained-1", "trained-4", "whole-4-0", "equal-4", "gauss-4-0", "gauss-4-1", "signs-4-0", "signs-4-1",
                     "rotation-4-0", "rotation-4-1"]
    recs = {n: json.loads((d / "out" / "readers" / f"{n}.json").read_text(encoding="utf-8")) for n in names}
    for g in (1, 4):
        rows = [r for r in recs[f"trained-{g}"]["rows"] if r["text"] == "rollout"]
        assert wc.median_of_means([r["kl"] for r in rows]) == pytest.approx(_by_hand(wc, small, g, False), rel=1e-3)
        both, neither = _by_hand(wc, small, g, True), _by_hand(wc, small, g, False)
        assert wc.median_of_means([r["kl16"] for r in rows]) == pytest.approx(both, rel=TIGHT)
        assert both != pytest.approx(neither, rel=20 * TIGHT)
        assert recs[f"trained-{g}"]["made"]["weights_sha256"] == cfg["weights_sha256"][str(g)]
        assert all(r["identity"] == 0 for r in recs[f"trained-{g}"]["rows"])
        assert all(max(r["scrambled"]) > 1e3 * max(r["floor"]) for r in recs[f"trained-{g}"]["rows"])      # never its own cache
    assert len({r["made"]["weights_sha256"] for r in recs.values()}) == len(names)
    assert recs["whole-4-0"]["made"]["weights_sha256"] == cfg["noise_sha256"]["4-0"]       # byte for byte 0042's tool
    sizes = [r["made"]["change_norm"] for n, r in recs.items() if "-4" in n]         # as realized, after rounding
    assert len(set(sizes)) > 1 and max(sizes) == pytest.approx(min(sizes), rel=1e-4)


def test_the_read_out_takes_the_runs_own_records(ran):
    from lag_ladder import summarize_weight_controls as sw
    d, cfg, _, _ = ran
    s = sw.summarize(cfg, d / "out")
    assert s["readers"] == 10 and set(s["steps"]) == {"1", "4"}
    assert set(s["steps"]["4"]["texts"]["corpus"]["pairs"]) == {"rotation/gauss", "signs/gauss", "signs/rotation"}


def test_tensors_of_one_shape_get_draws_of_their_own(wc, small):
    import torch
    d, cfg, new = small
    base, late, model = wc.Weights(d / "ck" / "step_0"), wc.Weights(d / "ck" / "step_4"), new()
    a, b = (f"model.layers.{i}.mlp.up_proj.weight" for i in (0, 1))
    for arm in ("gauss", "signs", "rotation"):
        wc.make(arm, 4, 0, base, late, model, cfg, {})
        p = dict(model.named_parameters())
        x, y = ((p[k].detach() - base.get(k)) / ((late.get(k) - base.get(k)) if arm == "signs" else 1) for k in (a, b))
        assert abs(wc.dot(x, y)) / (wc.norm(x) * wc.norm(y)) < 0.15


def test_what_does_not_reach_the_model_is_refused(wc, small):
    import torch
    model = small[2]()
    k = "model.layers.1.mlp.up_proj.weight"
    y = torch.zeros_like(dict(model.named_parameters())[k])
    assert torch.equal(wc.install(model, k, y), dict(model.named_parameters())[k])
    with pytest.raises(wc.Refusal, match="did not reach"):
        wc.install(model.double(), k, y)
    with pytest.raises(wc.Refusal, match="did not reach"):
        wc.install(small[2](), k, y + float("nan"))


def test_a_run_cut_short_ends_as_one_that_was_not(wc, ran, tmp_path):
    import shutil
    import torch
    d, cfg, new, _ = ran
    shutil.copytree(d / "out", tmp_path / "o")
    gone = [tmp_path / "o" / "readers" / f"{n}.json" for n in ("equal-4", "gauss-4-1", "rotation-4-0")]
    whole = [p.read_bytes() for p in gone]
    for p in gone:
        p.unlink()
    wc.run(cfg, d / "ck", d / "tok", tmp_path / "o", new(), torch.device("cpu"), log=lambda _: None)
    assert [p.read_bytes() for p in gone] == whole


def test_a_run_is_finished_with_its_own_files_or_not_at_all(wc, ran, tmp_path, monkeypatch):
    import shutil
    import torch
    d, cfg, new, _ = ran
    go = lambda o: wc.run(cfg, d / "ck", d / "tok", o, new(), torch.device("cpu"), log=lambda _: None)      # noqa: E731
    shutil.copytree(d / "out" / "readers", tmp_path / "a" / "readers")
    with pytest.raises(wc.Refusal, match="no run.json"):
        go(tmp_path / "a")
    shutil.copytree(d / "out", tmp_path / "b")
    (tmp_path / "b" / "readers" / "signs-4-0.json").write_bytes((tmp_path / "b" / "readers" / "signs-4-1.json").read_bytes())
    with pytest.raises(wc.Refusal, match="another reader"):
        go(tmp_path / "b")
    was = wc.fingerprint(d / "ck")
    monkeypatch.setattr(wc, "fingerprint", lambda c: {**was, "files": {**was["files"], wc.CONFIG: "0" * 64}})
    with pytest.raises(wc.Refusal, match="other files"):
        go(d / "out")


def test_a_second_run_makes_nothing_again(wc, ran):
    import torch
    d, cfg, new, _ = ran
    said = []
    wc.run(cfg, d / "ck", d / "tok", d / "out", new(), torch.device("cpu"), log=said.append)
    assert sum("on record" in x for x in said) == 10 and not any("made" in x for x in said)


def test_a_smoke_reads_the_trained_readers_and_makes_one_of_every_other_arm(wc, ran, tmp_path):
    import torch
    d, cfg, new, _ = ran
    cfg, said = copy.deepcopy(cfg), []
    cfg["draws"]["gauss"] = {"1": 2, "4": 2}
    wc.run(cfg, d / "ck", d / "tok", tmp_path / "a", new(), torch.device("cpu"), smoke=True, log=said.append)
    assert sorted(p.stem for p in (tmp_path / "a" / "readers").iterdir()) == ["trained-1", "trained-4"]
    made = [x for x in said if "made and not read" in x]
    assert [x.split(":")[0] for x in made] == ["whole-4-0", "equal-4", "gauss-1-0", "gauss-4-0", "signs-4-0", "rotation-4-0"] and made[-1] == said[-1]
    assert [x.endswith(", as recorded") for x in made] == [True] + 5 * [False]
    full = json.loads((d / "out" / "readers" / "rotation-4-0.json").read_text(encoding="utf-8"))["made"]["weights_sha256"]
    assert full[:12] in made[-1]                                       # what the run reads later
    for g in ("8", "16"):                                              # only the first and the last kept step
        cfg["draws"]["whole"][g] = 1
    cfg["limits"]["lean_max"] = 0.0
    with pytest.raises(wc.Refusal, match="gauss step 1 draw 0"):       # a limit that cannot hold stops the smoke
        wc.run(cfg, d / "ck", d / "tok", tmp_path / "b", new(), torch.device("cpu"), smoke=True, log=lambda _: None)


@pytest.mark.parametrize("where, key, value, match", [
    ("noise_sha256", "4-0", "0" * 64, "digest"), ("weights_sha256", "4", "0" * 64, "digest"), ("limits", "cosine_max", 0.0, "cosine"),
    ("limits", "spectrum", 0.0, "spectrum"),
    ("limits", "lean_max", 0.0, "strongest"), ("limits", "matrix_cosine_max", 0.0, "cosine with"),
    ("limits", "vector_cosine_max", 0.0, "cosine with"), ("limits", "single_size", -1.0, "single weights"), ("limits", "floor_max", -1.0, "floor"),
    ("limits", "equal_cosine", {"4": 0.1}, "equal step 4"), ("limits", "equal_matrix_size", float("nan"), "equal step 4 .*size"), ("limits", "equal_matrix_size", 0.0, "equal step 4 .*size"),
    ("limits", "matrix_size", 0.0, "gauss step 4 .*size"), ("limits", "vector_size", 0.0, "equal step 4 .*size"),
    ("limits", "drawn_vector_size", 0.0, "gauss step 4 .*size"), ("limits", "scrambled_min", 1e9, "scrambled"),
    ("limits", "path", {"1": 1.0, "4": 1.0}, "0044")])
def test_a_reader_outside_a_limit_stops_the_run(wc, ran, tmp_path, where, key, value, match):
    import torch
    d, cfg, new, _ = ran
    bad = copy.deepcopy(cfg)
    bad[where][key] = value
    with pytest.raises(wc.Refusal, match=match):
        wc.run(bad, d / "ck", d / "tok", tmp_path, new(), torch.device("cpu"), log=lambda _: None)


def test_the_jitter_reads_rounding_and_not_the_change(ran):
    env = json.loads((ran[0] / "out" / "run.json").read_text(encoding="utf-8"))
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in (ran[0] / "out" / "readers").glob("gauss*")]
    least = min(sum(r["kl"]) / len(r["kl"]) for x in recs for r in x["rows"])
    assert set(env["step_0_floor"]) == {"rollout", "corpus"} and all(0 < f["jitter"] < 1e-3 * least for f in env["step_0_floor"].values())


def test_a_span_that_does_not_fit_its_row_is_refused(wc, small):
    d, cfg, _ = small
    bad = copy.deepcopy(cfg)
    bad["texts"][1]["length"] = 25
    with pytest.raises(wc.Refusal, match="do not fit"):
        wc.units(bad, d / "tok")


def test_the_gate_refuses_an_uncommitted_entry(wc, small):
    d, cfg, _ = small
    with pytest.raises(wc.Refusal, match="no entry 9999"):
        wc.check({**cfg, "registered_by": "9999"}, d / "ck", d / "tok")
