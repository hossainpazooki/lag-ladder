"""The torch-free contract of `tools/kimi_sitting.py` (design §16; 0045's page, 0046's build choices): indexing at the
registered geometry, row hashes, KL and top tokens, per-layer composition, the restore and state-file gates, the plan
counts of the plan's line 108, `check`'s refusals, blinding, and the driver end to end on the 27-layer fake at a small
geometry. The tool is imported as a module; it must not import torch, fla or transformers at import time."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

import lag_ladder
from tests import fake_kimi
from tests.fake_kimi import FakeBackend, fake_code_sha256

REPO = lag_ladder.REPO_ROOT
TOOL = REPO / "tools" / "kimi_sitting.py"
CONFIG = REPO / "config" / "kimi_sitting.toml"
V = 163840


@pytest.fixture(scope="module")
def ks():
    if not TOOL.exists():
        pytest.fail("tools/kimi_sitting.py not built")
    for name in ("torch", "fla", "transformers"):
        sys.modules.pop(name, None)
    spec = importlib.util.spec_from_file_location("kimi_sitting", TOOL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["kimi_sitting"] = mod
    spec.loader.exec_module(mod)
    # speed only: the snapshot layout's checksums through the tool's digest, which equals score_hybrid's
    for f in (TOOL, REPO / "config" / "kimi_passages.json"):
        assert mod.sha256_file(f) == mod.sh.sha256_file(f)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(mod.sh, "sha256_file", mod.sha256_file)
        yield mod


# --- small-geometry config and sources ----------------------------------------------------------------------------

SMALL = {"window": 16, "scored": 4, "cut_session1": 12, "cuts_session2": (12, 4, 8)}
# every block kind on fewer ranks, for the end-to-end run (the registered ranks are pinned by the l.108 test)
SMALL_RANKS = {"rank1": (1,), "ranks2-8": (2,), "ranks9-12": (3,), "ranks13-20": (13,), "union": (1, 2),
               "s2-768": (1, 2), "cut256": (1,), "cut512": (1,)}


def small_config_text(**over) -> str:
    t = CONFIG.read_text(encoding="utf-8")
    subs = {
        "window = 1024": f"window = {SMALL['window']}",
        "scored = 256": f"scored = {SMALL['scored']}",
        "cut_session1 = 768": f"cut_session1 = {SMALL['cut_session1']}",
        "cuts_session2 = [768, 256, 512]": "cuts_session2 = [12, 4, 8]",
        "vocab_size = 163840": f"vocab_size = {fake_kimi.VOCAB}",
        'base_modeling_sha256 = "de8607248bb5fdcf1bc46bd5a7afc810bdb4bdadd3fa0198dcbb8598a1c5f9f5"':
            f'base_modeling_sha256 = "{fake_code_sha256("base")}"',
        'instruct_modeling_sha256 = "d79b365e37378881b9f1585007a56e236ca27a414920943cb85d1dacb75dda99"':
            f'instruct_modeling_sha256 = "{fake_code_sha256("instruct")}"',
    }
    subs.update(over)
    for a, b in subs.items():
        assert t.count(a) == 1, a
        t = t.replace(a, b)
    return t


def small_cfg(ks, tmp: Path, **over):
    p = tmp / "kimi_sitting.toml"
    p.write_text(small_config_text(**over), encoding="utf-8")
    return ks.load_config(p)


def small_sources(ks, tmp: Path, october=True, n=20, seed=5):
    rng = np.random.default_rng(seed)
    passages = [{"rank": r, "id": f"p{r}", "label": f"r{r:02d}",
                 "tokens": rng.integers(0, fake_kimi.VOCAB, SMALL["window"]).astype(np.int64)} for r in range(1, n + 1)]
    oct_ = {"oct0": rng.integers(0, fake_kimi.VOCAB, SMALL["window"]).astype(np.int64),
            "oct1": rng.integers(0, fake_kimi.VOCAB, SMALL["window"]).astype(np.int64)}
    err = {}
    if not october:
        oct_["oct1"], err["oct1"] = None, "OSError: planted"
    ck = {"base": tmp / "ckpt" / "base", "instruct": tmp / "ckpt" / "instruct-basecode",
          "instruct_owncode": tmp / "ckpt" / "instruct-owncode"}
    return ks.Sources(ckpt=ck, passages=passages, october=oct_, october_error=err)


class CountingBackend(FakeBackend):
    def __init__(self, crash_after=None, **kw):
        super().__init__(**kw)
        self.calls = {"full_read": 0, "prefill": 0, "continue_": 0}
        self.crash_after = crash_after

    def full_read(self, ids, start):
        self.calls["full_read"] += 1
        return super().full_read(ids, start)

    def prefill(self, ids):
        self.calls["prefill"] += 1
        return super().prefill(ids)

    def continue_(self, cache, ids):
        self.calls["continue_"] += 1
        if self.crash_after is not None and self.calls["continue_"] > self.crash_after:
            raise RuntimeError("planted crash")
        return super().continue_(cache, ids)


def inprocess_modelfile(ks, offset=0.0):
    def run(driver, s, ref_pid, out):
        rc = ks.modelfile_check(driver.cfg, FakeBackend(owncode_offset=offset), driver.src.ckpt["instruct_owncode"],
                                driver.pass_dir(ref_pid), driver.by_rank[1]["tokens"], out, driver.p)
        return {"status": "done" if rc == 0 else "failed"}
    return run


def make_driver(ks, cfg, out, src, session, backend=None, runner=None, stream=None, cls=None, ranks=None):
    pr = ks.Printer(stream=stream if stream is not None else io.StringIO())
    cls = cls or ks.Driver
    return cls(cfg, out, backend or FakeBackend(), src, session, pr,
               modelfile_runner=runner or inprocess_modelfile(ks), ranks=ranks)


# --- import discipline ----------------------------------------------------------------------------------------------

def test_tool_imports_no_torch_and_nothing_from_the_repo_at_import_time(ks):
    src = TOOL.read_text(encoding="utf-8")
    assert not re.search(r"^(from|import)\s+(torch|fla|transformers|kvt|lag_ladder)\b", src, re.M)
    assert "torch" not in sys.modules


# --- config and passages ----------------------------------------------------------------------------------------------

def test_the_committed_config_loads_with_the_registered_pins(ks):
    cfg = ks.load_config(CONFIG)
    assert cfg.registered_by == "0046"
    assert cfg.passages_sha256 == ks.REGISTERED_PASSAGES_SHA256
    assert cfg.page_sha256 == ks.REGISTERED_PAGE_SHA256
    assert cfg.attention == (3, 7, 11, 15, 19, 23, 26)
    assert cfg.set_a == (2, 6, 10, 14, 18, 22, 25) and cfg.set_b == (1, 5, 9, 13, 17, 21, 24)
    assert cfg.vocab_size == V and cfg.geometry == ks.Geometry()
    assert cfg.repair["spike_orig_pos"] == 963
    arms = cfg.arm_layers()
    assert len(arms["linear_layers_state"]) == 20 and len(arms["union_ab"]) == 14
    assert set(arms["attention_keys_values"]) | set(arms["linear_layers_state"]) == set(range(27))


def test_config_refuses_a_pending_pin_and_a_bad_registered_by(ks, tmp_path):
    with pytest.raises(ValueError, match="PENDING"):
        small_cfg(ks, tmp_path, **{'tokenizer_sha256 = "b6c497a7469b33ced9c38afb1ad6e47f03f5e5dc05f15930799210ec050c5103"':
                                   'tokenizer_sha256 = "TOKENIZER_PENDING"'})
    with pytest.raises(ValueError, match="four-digit"):
        small_cfg(ks, tmp_path, **{'registered_by = "0046"': 'registered_by = "46"'})


def test_the_frozen_passage_list_loads_and_each_token_hash_holds(ks):
    cfg = ks.load_config(CONFIG)
    ps = ks.load_passages(REPO / cfg.passages, cfg.passages_sha256, 1024)
    assert [p["rank"] for p in ps] == list(range(1, 21))
    assert all(p["tokens"].shape == (1024,) and p["tokens"].dtype == np.int64 for p in ps)
    assert max(int(p["tokens"].max()) for p in ps) < V


def test_passages_refuse_a_wrong_file_hash_and_a_tampered_token(ks, tmp_path):
    cfg = ks.load_config(CONFIG)
    with pytest.raises(ValueError, match="sha256"):
        ks.load_passages(REPO / cfg.passages, "0" * 64, 1024)
    d = json.loads((REPO / cfg.passages).read_text(encoding="utf-8"))
    d["passages"][3]["token_ids"][10] += 1
    p = tmp_path / "tampered.json"
    p.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(ValueError, match="rank 4"):
        ks.load_passages(p, ks.sha256_file(p), 1024)


def test_october_row_checks_the_file_and_the_row(ks, tmp_path):
    a = np.arange(2 * 16, dtype=np.int64).reshape(2, 16)
    f = tmp_path / "tokens.npy"
    np.save(f, a)
    row_sha = hashlib.sha256(np.asarray(a[1], dtype="<i8").tobytes()).hexdigest()
    cfg = small_cfg(ks, tmp_path, **{
        'tokens_npy_sha256 = "5466af61e283f1d9675dfeca21e9693e7e6db9befca06223529a87b55a1dbe2c"':
            f'tokens_npy_sha256 = "{ks.sha256_file(f)}"'})
    assert (ks.october_row(f, cfg, 1, row_sha) == a[1]).all()
    with pytest.raises(ValueError, match="row 1"):
        ks.october_row(f, cfg, 1, "0" * 64)
    np.save(f, a + 1)
    with pytest.raises(ValueError, match="October tokens file"):
        ks.october_row(f, cfg, 1, row_sha)


# --- indexing at the registered geometry --------------------------------------------------------------------------------

@pytest.mark.parametrize("cut", [768, 512, 256])
def test_fresh_indexing_at_each_cut(ks, cut):
    toks = np.arange(1024, dtype=np.int64) + 5
    i = ks.fresh_indexing(toks, cut, ks.Geometry())
    s = 768 - cut
    assert (i.prefix == toks[s:768]).all() and len(i.prefix) == cut
    assert (i.cont == toks[768:1024]).all()
    assert (i.full == toks[s:1024]).all() and i.full_start == cut
    assert (i.full[i.full_start:] == i.cont).all()           # the full read's scored rows feed the same tokens
    assert list(i.orig_pos) == list(range(768, 1024)) and list(i.local_pos) == list(range(cut, cut + 256))
    assert i.prefix_span == (s, 767)


def test_fresh_indexing_refuses_a_cut_that_does_not_fit(ks):
    with pytest.raises(ValueError):
        ks.fresh_indexing(np.zeros(1024, dtype=np.int64), 769, ks.Geometry())
    with pytest.raises(ValueError):
        ks.fresh_indexing(np.zeros(1000, dtype=np.int64), 768, ks.Geometry())


def test_october_indexing_keeps_octobers_rows_and_the_spike(ks):
    toks = np.arange(1024, dtype=np.int64)
    i = ks.october_indexing(toks, ks.Geometry())
    assert len(i.prefix) == 767 and (i.prefix == toks[:767]).all()
    assert (i.cont == toks[767:1023]).all() and len(i.full) == 1023 and i.full_start == 767
    assert (i.full[i.full_start:] == i.cont).all()
    assert int(i.orig_pos[196]) == 963                         # October's array index 196 feeds original token 963


# --- rows ----------------------------------------------------------------------------------------------------------------

def test_row_hash_is_the_sha256_of_the_rows_float32_bytes_and_one_ulp_moves_one_row(ks):
    rng = np.random.default_rng(0)
    a = rng.normal(size=(4, 11)).astype(np.float32)
    h = ks.row_hashes(a)
    assert h[2] == hashlib.sha256(a[2].astype("<f4").tobytes()).hexdigest()
    b = a.copy()
    b[2, 7] = np.nextafter(b[2, 7], np.float32(np.inf))
    h2 = ks.row_hashes(b)
    assert [x == y for x, y in zip(h, h2)] == [True, True, False, True]


def test_kl_is_natural_log_float64_and_top_token_takes_the_lowest_index_on_a_tie(ks):
    a = np.array([[1.0, 2.0, 2.0, 0.5]], dtype=np.float32)
    b = np.array([[1.5, 1.0, 2.0, 0.5]], dtype=np.float32)
    lp, lq = ks.log_softmax64(a), ks.log_softmax64(b)
    p, q = np.exp(lp), np.exp(lq)
    assert np.allclose(np.exp(lp).sum(-1), 1.0, atol=1e-15)
    assert ks.kl_rows(lp, lq)[0] == pytest.approx(float((p * np.log(p / q)).sum()), rel=1e-12)
    assert ks.kl_rows(lp, lp)[0] == 0.0
    assert ks.top_tokens(a) == [1]


def test_a_path_refuses_anything_but_float32_logits(ks):
    with pytest.raises(TypeError):
        ks.make_path(np.zeros((2, 3), dtype=np.float64), blind=False)
    p = ks.make_path(np.zeros((2, 3), dtype=np.float32), blind=True)
    assert p.top is None and p.finite and len(p.hashes) == 2


# --- per-layer composition on the 27-layer fake --------------------------------------------------------------------------

def _dumps(ks, tmp_path, prefix):
    be = FakeBackend()
    lt = list(fake_kimi.LAYER_TYPES)
    out = {}
    for name in ("base", "instruct-basecode"):
        be.load(Path(name))
        cache = be.prefill(prefix)
        arrays = ks.sh.arrays_from_lists(*be.lists_of(cache), lt, be.to_numpy, "float32")
        ks.sh.write_dump(tmp_path / name, arrays, lt, len(prefix), {})
        out[name] = ks.sh.read_dump(tmp_path / name)
    return be, out


def test_composition_takes_exactly_the_swapped_layers_from_the_donor(ks, tmp_path):
    rng = np.random.default_rng(1)
    _, d = _dumps(ks, tmp_path, rng.integers(0, fake_kimi.VOCAB, 10))
    own, donor = d["base"], d["instruct-basecode"]
    cfg = ks.load_config(CONFIG)
    swap = cfg.arm_layers()["set_a"]
    c = ks.compose_layers(own, donor, swap, list(fake_kimi.LAYER_TYPES))
    for i, t in enumerate(fake_kimi.LAYER_TYPES):
        src = donor if i in swap else own
        if t == fake_kimi.MLA:
            assert c.mla[i] is src.mla[i]
        else:
            assert c.kda[i] is src.kda[i]
    with pytest.raises(ValueError, match="outside"):
        ks.compose_layers(own, donor, (27,), list(fake_kimi.LAYER_TYPES))


def test_restored_own_state_continues_bit_for_bit_and_each_swap_set_moves_differently(ks, tmp_path):
    rng = np.random.default_rng(2)
    prefix, cont = rng.integers(0, fake_kimi.VOCAB, 10), rng.integers(0, fake_kimi.VOCAB, 4)
    be, d = _dumps(ks, tmp_path, prefix)
    be.load(Path("base"))
    live = be.continue_(be.prefill(prefix), cont)
    lt = list(fake_kimi.LAYER_TYPES)
    restored = be.continue_(ks.cache_from_dump(ks.compose_layers(d["base"], d["instruct-basecode"], (), lt), be), cont)
    assert ks.row_hashes(live) == ks.row_hashes(restored)
    arms = ks.load_config(CONFIG).arm_layers()
    outs = {a: be.continue_(ks.cache_from_dump(ks.compose_layers(d["base"], d["instruct-basecode"], arms[a], lt), be),
                            cont) for a in ("set_a", "set_b", "attention_keys_values", "whole_state")}
    for a, o in outs.items():
        assert ks.row_hashes(o) != ks.row_hashes(live), a
    assert ks.row_hashes(outs["set_a"]) != ks.row_hashes(outs["set_b"])
    # the one-pass read differs from the cached read by rounding only: the fake has a floor
    full = be.full_read(np.concatenate([prefix, cont]), len(prefix))
    assert np.abs(full - live).max() < 1e-4


# --- the plan (its line 108) -----------------------------------------------------------------------------------------------------

def test_plan_counts_are_plan_l108(ks):
    c = ks.plan_counts(ks.load_config(CONFIG).geometry)
    assert c["reference_passes"] == 89          # 40 in session 1, 48 at the two cuts, the October repair
    assert c["session2_writes"] == 24
    assert c["own_continuations"] == 200
    assert c["swaps"] == 440
    assert c["arrays"] == 114
    assert c["arrays"] * 256 * 4 == 116736      # bytes per vocabulary entry: 116,736V
    assert c["modelfile"] == 1 and c["loads"] == 23


def test_plan_command_prints_counts_and_no_float(ks, capsys):
    assert ks.main(["plan", "--config", str(CONFIG)]) == 0
    out = capsys.readouterr().out
    assert "KIMI PLAN_TOTAL name=swaps count=440" in out
    assert not re.search(r"=\-?\d+\.\d", out)


def test_session_blocks_cover_every_block_once_in_order(ks):
    flat = [b for s in ("smoke", "1", "2") for b in ks.SESSION_BLOCKS[s]]
    assert tuple(flat) == ks.BLOCKS


# --- check -------------------------------------------------------------------------------------------------------------------

def _repo(ks, tmp_path, entry="0046"):
    r = tmp_path / "repo"
    (r / "ledger").mkdir(parents=True)
    (r / "ledger" / "ledger.md").write_text(f"# Ledger\n\n### {entry} — 2026-12-16 — the sitting's build\n", encoding="utf-8")
    (r / "config").mkdir()
    (r / "docs").mkdir()
    cfg = ks.load_config(CONFIG)
    shutil.copyfile(REPO / cfg.passages, r / cfg.passages)
    shutil.copyfile(REPO / cfg.page, r / cfg.page)
    shutil.copyfile(CONFIG, r / "config" / "kimi_sitting.toml")
    return r


def _cfg_in(ks, repo, **over):
    t = CONFIG.read_text(encoding="utf-8")
    for a, b in over.items():
        assert t.count(a) == 1, a
        t = t.replace(a, b)
    p = repo / "config" / "kimi_sitting.toml"
    p.write_text(t, encoding="utf-8")
    return ks.load_config(p)


def clean(repo, paths):
    return []


def test_check_passes_on_the_committed_config_in_a_repo_with_its_entry(ks, tmp_path):
    repo = _repo(ks, tmp_path)
    assert ks.check(ks.load_config(repo / "config" / "kimi_sitting.toml"), repo, clean) == []


def test_check_against_this_repository(ks):
    problems = ks.check(ks.load_config(CONFIG), REPO, clean)
    assert problems == []


@pytest.mark.parametrize("over, needle", [
    ({'registered_by = "0046"': 'registered_by = ""'}, "UNREGISTERED"),
    ({'registered_by = "0046"': 'registered_by = "0047"'}, "no ledger entry 0047"),
    ({'passages_sha256 = "4df3c440099dbbf2a757bf203078595822cca91c4b686b1a486e27e7554fad49"':
      'passages_sha256 = "' + "1" * 64 + '"'}, "passages_sha256 is not the list 0045 registered"),
    ({'page_sha256 = "a1ffb4c57c40ace276c2339e6b45104fc80034b4a9242f1981cbf7386ad0b1f0"':
      'page_sha256 = "' + "2" * 64 + '"'}, "page_sha256 is not the page 0045 registered"),
    ({"attention = [3, 7, 11, 15, 19, 23, 26]": "attention = [3, 7, 11, 15, 19, 23, 25]"}, "0-based full_attn_layers"),
    ({"set_b = [1, 5, 9, 13, 17, 21, 24]": "set_b = [1, 5, 9, 13, 17, 21, 25]"}, "not disjoint"),
    ({"set_a = [2, 6, 10, 14, 18, 22, 25]": "set_a = [2, 6, 10, 14, 18, 22, 26]"}, "not all linear"),
    ({"set_a = [2, 6, 10, 14, 18, 22, 25]": "set_a = [2, 6, 10, 14, 18, 22]"}, "seven distinct"),
    ({"cut_session1 = 768": "cut_session1 = 512"}, "registered 1024"),
    ({"set_a = [2, 6, 10, 14, 18, 22, 25]": "set_a = [0, 6, 10, 14, 18, 22, 25]"},
     "not the layer one and two before each attention layer"),
])
def test_check_refuses(ks, tmp_path, over, needle):
    repo = _repo(ks, tmp_path)
    problems = ks.check(_cfg_in(ks, repo, **over), repo, clean)
    assert any(needle in p for p in problems), problems


def test_check_refuses_a_tree_that_differs_from_the_commit(ks, tmp_path):
    repo = _repo(ks, tmp_path)
    seen = {}

    def dirty(r, paths):
        seen["paths"] = list(paths)
        return ["config/kimi_sitting.toml"]
    problems = ks.check(ks.load_config(repo / "config" / "kimi_sitting.toml"), repo, dirty)
    assert problems == ["differs from the commit: config/kimi_sitting.toml"]
    assert set(seen["paths"]) >= {"config/kimi_sitting.toml", "ledger/ledger.md", "config/kimi_passages.json",
                                  "docs/2026-12-15-kimi-registration.md", "tools/kimi_sitting.py", "tools/score_hybrid.py"}


def test_check_refuses_a_page_whose_bytes_changed(ks, tmp_path):
    repo = _repo(ks, tmp_path)
    page = repo / "docs" / "2026-12-15-kimi-registration.md"
    page.write_text(page.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    problems = ks.check(ks.load_config(repo / "config" / "kimi_sitting.toml"), repo, clean)
    assert problems == ["docs/2026-12-15-kimi-registration.md does not hash to its configured sha256"]


def test_git_keeps_the_pinned_files_bytes_where_it_converts_line_endings(ks):
    cfg = ks.load_config(CONFIG)
    tables = "docs/2026-12-29-weight-change-by-tensor-step-"
    for path, sha in ((cfg.page, cfg.page_sha256), (cfg.passages, cfg.passages_sha256),
                      (f"{tables}1.csv", "217928ee2b4c1ec7"), (f"{tables}32.csv", "77b4ec36d84f418e")):  # as 0048 pins them
        # what a checkout would write with core.autocrlf on, `.gitattributes` applied
        out = subprocess.run(["git", "-c", "core.autocrlf=true", "cat-file", "--filters", f"HEAD:{path}"], cwd=REPO,
                             capture_output=True, check=True).stdout
        assert hashlib.sha256(out).hexdigest().startswith(sha), path


def _pod(ks, tmp_path, names=("base", "instruct-basecode", "instruct-owncode")):
    """Three checkpoint directories whose files hash to a config written for them."""
    kimi_cfg = {"num_hidden_layers": 27, "num_attention_heads": 32, "qk_nope_head_dim": 128, "qk_rope_head_dim": 64,
                "v_head_dim": 128, "vocab_size": V,
                "linear_attn_config": {"full_attn_layers": [4, 8, 12, 16, 20, 24, 27], "head_dim": 128, "num_heads": 32,
                                       "kda_layers": [i for i in range(1, 28) if i not in (4, 8, 12, 16, 20, 24, 27)],
                                       "short_conv_kernel_size": 4}}
    files = {"base_config": json.dumps(kimi_cfg | {"x": "base"}), "instruct_config": json.dumps(kimi_cfg | {"x": "ins"}),
             "base_code": "# base modeling\n", "instruct_code": "# instruct modeling\n", "tik": "AA== 0\n", "tokcfg": "{}"}
    layout = [(names[0], "base_config", "base_code"), (names[1], "instruct_config", "base_code"),
              (names[2], "instruct_config", "instruct_code")]
    dirs = []
    for i, (n, conf, code) in enumerate(layout):
        d = tmp_path / f"ck{i}" / n
        d.mkdir(parents=True)
        (d / "config.json").write_bytes(files[conf].encode())
        (d / "modeling_kimi.py").write_bytes(files[code].encode())
        (d / "tiktoken.model").write_bytes(files["tik"].encode())
        (d / "tokenizer_config.json").write_bytes(files["tokcfg"].encode())
        dirs.append(d)
    h = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in files.items()}
    repo = _repo(ks, tmp_path)
    cfg = _cfg_in(ks, repo, **{
        'base_config_sha256 = "732c453928a14df15ad7b7bf8c626a02236d10eee80ce63a36aa05df73bc17eb"':
            f'base_config_sha256 = "{h["base_config"]}"',
        'instruct_config_sha256 = "a6ac3c2c4b5aa72370f9727f49ffa4432715d20061889acdb37c688be853096e"':
            f'instruct_config_sha256 = "{h["instruct_config"]}"',
        'base_modeling_sha256 = "de8607248bb5fdcf1bc46bd5a7afc810bdb4bdadd3fa0198dcbb8598a1c5f9f5"':
            f'base_modeling_sha256 = "{h["base_code"]}"',
        'instruct_modeling_sha256 = "d79b365e37378881b9f1585007a56e236ca27a414920943cb85d1dacb75dda99"':
            f'instruct_modeling_sha256 = "{h["instruct_code"]}"',
        'tokenizer_sha256 = "b6c497a7469b33ced9c38afb1ad6e47f03f5e5dc05f15930799210ec050c5103"':
            f'tokenizer_sha256 = "{h["tik"]}"',
        'tokenizer_config_sha256 = "5ba77d5822137ac3cb9337d2b84561d10425562cf8b8f2c74c91a832516a778d"':
            f'tokenizer_config_sha256 = "{h["tokcfg"]}"'})
    rt = {"python": "3.12.13", "torch": "2.8.0+cu128", "transformers": "4.57.1", "fla": "0.4.0", "fla_core": "0.4.0",
          "triton": "3.4.0", "flash_attn": "2.8.3.post2", "numpy": "2.5.4"}
    pod = {"runtime": rt, "card": {"name": "NVIDIA H200", "count": 1},
           "ckpt": {"base": dirs[0], "instruct": dirs[1], "instruct_owncode": dirs[2]}}
    return cfg, pod


def test_check_pod_passes_the_right_stack_card_and_directories(ks, tmp_path):
    cfg, pod = _pod(ks, tmp_path)
    assert ks.check_pod(cfg, pod) == []


def test_check_pod_refuses_stack_card_swapped_code_and_shared_basenames(ks, tmp_path):
    cfg, pod = _pod(ks, tmp_path)
    pod["runtime"]["transformers"] = "4.57.2"
    pod["card"]["name"] = "NVIDIA H200 NVL"
    pod["ckpt"]["instruct"], pod["ckpt"]["instruct_owncode"] = pod["ckpt"]["instruct_owncode"], pod["ckpt"]["instruct"]
    p = ks.check_pod(cfg, pod)
    assert any(x.startswith("stack: transformers") for x in p)
    assert any(x.startswith("card:") for x in p)
    assert "instruct: modeling_kimi.py does not hash to its pin" in p
    assert "instruct_owncode: modeling_kimi.py does not hash to its pin" in p
    cfg2, pod2 = _pod(ks, tmp_path / "same", names=("m", "m", "m"))
    assert any("different basenames" in x for x in ks.check_pod(cfg2, pod2))


def test_check_pod_refuses_a_config_whose_attention_layers_are_not_the_registered_ones(ks, tmp_path):
    cfg, pod = _pod(ks, tmp_path)
    assert cfg.attention == (3, 7, 11, 15, 19, 23, 26)
    cj = Path(pod["ckpt"]["base"]) / "config.json"
    c = json.loads(cj.read_text(encoding="utf-8"))
    full = [4, 8, 12, 16, 20, 24, 26]                                  # the last attention layer moved, still a partition
    c["linear_attn_config"]["full_attn_layers"] = full
    c["linear_attn_config"]["kda_layers"] = [i for i in range(1, 28) if i not in full]
    cj.write_text(json.dumps(c), encoding="utf-8")
    cfg.config_sha256["base"] = hashlib.sha256(cj.read_bytes()).hexdigest()   # the pin follows the file: only the map refuses
    assert ks.check_pod(cfg, pod) == [
        "base: config.json's full_attention layers (3, 7, 11, 15, 19, 23, 25) are not (3, 7, 11, 15, 19, 23, 26)"]


# --- the printer (blinding) --------------------------------------------------------------------------------------------------

def test_printer_refuses_unknown_fields_floats_and_collections(ks):
    pr = ks.Printer(stream=io.StringIO())
    with pytest.raises(ValueError, match="field"):
        pr.event("X", kl=1)
    with pytest.raises(ValueError, match="float"):
        pr.event("X", count=0.5)
    with pytest.raises(ValueError, match="float"):
        pr.event("X", rows=np.float64(3.0))
    with pytest.raises(ValueError, match="collection"):
        pr.event("X", detail=[1.5])
    pr.event("X", seconds=1.234, count=3)
    assert pr.lines == ["KIMI X seconds=1.2 count=3"]


# --- the driver end to end on the fake (small geometry) ----------------------------------------------------------------------

@pytest.fixture(scope="module")
def sitting(ks, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sitting")
    cfg = small_cfg(ks, tmp)
    src = small_sources(ks, tmp)
    out = tmp / "results" / "kimi"
    stream = io.StringIO()
    be1, be2 = CountingBackend(), CountingBackend()
    rc1 = make_driver(ks, cfg, out, src, "1", be1, stream=stream, ranks=SMALL_RANKS).run(list(ks.SESSION_BLOCKS["1"]))
    rc2 = make_driver(ks, cfg, out, src, "2", be2, stream=stream, ranks=SMALL_RANKS).run(list(ks.SESSION_BLOCKS["2"]))
    return {"cfg": cfg, "src": src, "out": out, "rc": (rc1, rc2), "stdout": stream.getvalue(), "be": (be1, be2)}


def _passes(out: Path):
    return {p.parent.name: json.loads(p.read_text(encoding="utf-8")) for p in (out / "passes").glob("*/pass.json")}


def test_the_whole_sitting_runs_on_the_fake_and_every_planned_pass_is_done(ks, sitting):
    assert sitting["rc"] == (0, 0)
    recs = _passes(sitting["out"])
    planned = [s.pass_id for b in ks.BLOCKS[1:] for s in ks.plan_block(b, sitting["cfg"].geometry, SMALL_RANKS)
               if s.op != "load"]
    assert len(planned) == len(set(planned))
    assert set(recs) == set(planned)
    assert all(r["status"] == "done" for r in recs.values()), {k: r["status"] for k, r in recs.items()
                                                               if r["status"] != "done"}
    assert sorted(p.stem for p in (sitting["out"] / "blocks").glob("*.json")) == sorted(ks.BLOCKS[1:])
    assert not (sitting["out"] / "halt.json").exists()


def test_the_driver_runs_what_the_plan_counts(ks, sitting):
    c = ks.plan_counts(sitting["cfg"].geometry, ranks=SMALL_RANKS)
    be1, be2 = sitting["be"]
    calls = {k: be1.calls[k] + be2.calls[k] for k in be1.calls}
    assert calls["continue_"] == c["reference_passes"] + c["own_continuations"] + c["swaps"]
    assert calls["prefill"] == c["reference_passes"] + c["session2_writes"]
    assert calls["full_read"] == c["reference_passes"] + 2                     # one warm-up per process
    assert len(be1.loads) + len(be2.loads) == c["loads"]
    arrays = list((sitting["out"] / "passes").glob("*/*.npy"))
    assert len(arrays) == c["arrays"]


def test_every_restore_matches_exactly_and_the_frozen_replay_matches_on_the_same_stack(ks, sitting):
    recs = _passes(sitting["out"])
    S = SMALL["scored"]
    restores = [r["restore"] for r in recs.values() if r["kind"] in ("arms", "ab", "union", "s2arms")]
    assert len(restores) == ks.plan_counts(sitting["cfg"].geometry, ranks=SMALL_RANKS)["grouped_passes"] == 2 * (
        1 + 1 + 1 + 2 * 1 + 2 + 2 + 1 + 1)
    assert all(x["ok"] and x["equal"] == S for x in restores)
    reps = [r["replay"] for r in recs.values() if r["kind"] == "s2arms"]
    assert reps and all(x["own_hash_equal"] == S and x["swap_hash_equal"] == S for x in reps)


def test_cells_carry_orientations_top_tokens_and_the_record_fields(ks, sitting):
    out = sitting["out"]
    floor = json.loads((out / "passes" / "1.ref.instruct.r01.c12" / "floor.json").read_text(encoding="utf-8"))
    assert set(floor["rows"]["kl"]) == {"uninterrupted||cached", "cached||uninterrupted"}
    assert len(floor["rows"]["top_token_changed"]) == SMALL["scored"]
    assert floor["rows"]["orig_pos"] == list(range(12, 16)) and floor["rows"]["local_pos"] == list(range(12, 16))
    ctx = floor["context"]
    assert ctx["instruct_model_code_condition"] and ctx["model_code_sha256"] == fake_code_sha256("base")
    assert ctx["manifest_sha256"] == ks.REGISTERED_PASSAGES_SHA256 and ctx["session"] == "1"
    arm = json.loads((out / "passes" / "1.arms.base.r02.c12" / "arm-set_a.json").read_text(encoding="utf-8"))
    assert arm["layers"] == [2, 6, 10, 14, 18, 22, 25]
    assert arm["components"] == ["linear recurrent state", "linear convolution state"]
    anchor = json.loads((out / "passes" / "1.anchor.pair.r02.c12" / "anchor.json").read_text(encoding="utf-8"))
    assert set(anchor["rows"]["kl"]) == {"base||instruct", "instruct||base"}
    repair = _passes(out)["1.ref.instruct.oct1.c11"]
    assert repair["indexing"] == "october" and repair["scored_span"] == [11, 14]
    mf = json.loads((out / "passes" / "1.modelfile.instruct.r01.c12" / "modelfile.json").read_text(encoding="utf-8"))
    assert set(mf["rows"]["kl"]) == {"pinned||own_file"}
    assert mf["own_file_model_code_sha256"] == fake_code_sha256("instruct")
    assert mf["own_file_model_code_pinned"] == fake_code_sha256("instruct")
    # the loaded checkpoint's digest rides on every cell and in the block record's loads
    assert ctx["reader_checkpoint"] == {"fake": "instruct-basecode"}
    marker = json.loads((out / "blocks" / "rank1.json").read_text(encoding="utf-8"))
    assert [ld["checkpoint"] for ld in marker["loads"]] == [{"fake": "base"}, {"fake": "instruct-basecode"},
                                                            {"fake": "base"}]
    # an anchor reads stored arrays: whichever reader is loaded is not its own
    anchors = {pid: r["context"] for pid, r in _passes(out).items() if r["kind"] == "anchor"}
    assert "1.anchor.pair.r02.c12" in anchors and any(pid.startswith("2.") for pid in anchors)
    for a_ctx in anchors.values():
        assert (a_ctx["reader_checkpoint"], a_ctx["model_code_sha256"], a_ctx["model_code_file"]) == (None, None, None)
    # the model-file check's record carries the checkpoint its subprocess loaded
    assert _passes(out)["1.modelfile.instruct.r01.c12"]["checkpoint"] == {"fake": "instruct-owncode"}


def test_nothing_a_reader_should_not_see_reaches_stdout(ks, sitting):
    out = sitting["stdout"]
    assert out and all(line.startswith("KIMI ") for line in out.splitlines())
    for line in out.splitlines():
        for k, v in re.findall(r"(\w+)=(\S+)", line):
            assert k in ks.Printer.ALLOWED
            if re.fullmatch(r"-?\d+\.\d+(e-?\d+)?", v):
                assert k in ks.Printer.FLOATS, line
    planted = set()
    for f in (sitting["out"] / "passes").glob("*/*.json"):
        if f.name == "pass.json":
            continue
        rows = json.loads(f.read_text(encoding="utf-8"))["rows"]
        for vals in rows.get("kl", {}).values():
            for x in vals:
                if x > 0:
                    planted |= {repr(x), f"{x:.6g}", f"{x:.4e}"}
    assert planted
    assert not any(p in out for p in planted)
    assert "kl" not in out.lower().replace("kimi", "") and "top" not in out


def test_a_finished_session_skips_finished_blocks(ks, sitting):
    be = CountingBackend()
    d = make_driver(ks, sitting["cfg"], sitting["out"], sitting["src"], "1", be, ranks=SMALL_RANKS)
    assert d.run(list(ks.SESSION_BLOCKS["1"])) == 0
    assert be.calls == {"full_read": 0, "prefill": 0, "continue_": 0} and be.loads == []


# --- the smoke ---------------------------------------------------------------------------------------------------------------

def test_the_smoke_is_blind_and_passes_its_gates(ks, tmp_path):
    cfg, src = small_cfg(ks, tmp_path), small_sources(ks, tmp_path)
    out = tmp_path / "smoke"
    stream = io.StringIO()
    assert make_driver(ks, cfg, out, src, "smoke", stream=stream).run(["smoke"]) == 0
    recs = _passes(out)
    assert set(recs) == {"smoke.ref.base.oct0.c12", "smoke.ref.instruct.oct0.c12", "smoke.arms.instruct.oct0.c12",
                         "smoke.arms.base.oct0.c12"}
    for pid in recs:
        for f in (out / "passes" / pid).glob("*.json"):
            if f.name != "pass.json":
                rows = json.loads(f.read_text(encoding="utf-8"))["rows"]
                assert not {"kl", "top_p", "top_q", "top_token_changed"} & set(rows), f
    assert not list((out / "passes").glob("*/*.npy"))          # a blind pass stores no log-probs
    assert (out / "sessions").exists() and list((out / "sessions").glob("smoke-*-shapes.json"))


def test_run_refuses_the_smoke_under_results_and_a_sample_session_outside_it(ks, tmp_path):
    a = ["run", "--config", str(CONFIG), "--blocks", "smoke", "--october-tokens", "x", "--base", "b", "--instruct", "i",
         "--instruct-owncode", "o"]
    with pytest.raises(SystemExit, match="outside results"):
        ks.main(a + ["--session", "smoke", "--out", str(tmp_path / "results" / "smoke")])
    with pytest.raises(SystemExit, match="under results"):
        ks.main(a[:3] + ["--blocks", "rank1"] + a[5:] + ["--session", "1", "--out", str(tmp_path / "elsewhere")])


# --- order, halts, resume, reruns ----------------------------------------------------------------------------------------------

def test_blocks_run_in_session_order_after_their_predecessor(ks, tmp_path):
    cfg, src = small_cfg(ks, tmp_path), small_sources(ks, tmp_path)
    out = tmp_path / "results" / "o"
    assert make_driver(ks, cfg, out, src, "1").run(["ranks2-8"]) == 2
    assert make_driver(ks, cfg, out, src, "1").run(["ranks2-8", "rank1"]) == 2
    assert make_driver(ks, cfg, out, src, "1").run(["s2-768"]) == 2
    assert make_driver(ks, cfg, out, src, "2").run(["s2-768"]) == 2          # session 1's union has not finished
    assert not (out / "passes").exists()


def test_an_unreadable_october_file_is_recorded_missing_and_the_block_goes_on(ks, tmp_path):
    cfg, src = small_cfg(ks, tmp_path), small_sources(ks, tmp_path, october=False)
    out = tmp_path / "results" / "o"
    assert make_driver(ks, cfg, out, src, "1").run(["rank1"]) == 0
    rec = _passes(out)["1.ref.instruct.oct1.c11"]
    assert rec["status"] == "missing" and "planted" in rec["reason"]
    assert (out / "blocks" / "rank1.json").exists()


@pytest.mark.parametrize("runner_result", ["raise", "timeout"])
def test_a_model_file_failure_is_recorded_and_the_sitting_goes_on(ks, tmp_path, runner_result):
    cfg, src = small_cfg(ks, tmp_path), small_sources(ks, tmp_path)
    out = tmp_path / "results" / "o"
    own = src.ckpt["instruct_owncode"]
    own.mkdir(parents=True)
    (own / "config.json").write_bytes(b'{"planted": 1}')

    def runner(driver, s, ref_pid, o):
        if runner_result == "raise":
            raise RuntimeError("planted load failure")
        return {"status": "failed", "error": "timed out after 1800 s"}
    assert make_driver(ks, cfg, out, src, "1", runner=runner).run(["rank1"]) == 0
    rec = _passes(out)["1.modelfile.instruct.r01.c12"]
    assert rec["status"] == "failed_recorded" and rec["timeout_s"] == 1800
    # no load to report it: the folder's digest, read the way the pod's load reads it
    assert rec["checkpoint"] == {"config.json": hashlib.sha256(b'{"planted": 1}').hexdigest()}
    assert ("planted" in rec["error"]) if runner_result == "raise" else ("timed out" in rec["error"])
    assert (out / "blocks" / "rank1.json").exists()


def test_no_reader_is_resident_when_the_model_file_check_starts(ks, tmp_path):
    """The check loads a second copy of the 48B weights on the same card: the sitting's reader goes first, or an
    out-of-memory error would be recorded as the own file failing."""
    cfg, src = small_cfg(ks, tmp_path), small_sources(ks, tmp_path)
    out = tmp_path / "results" / "o"
    seen, inner = [], inprocess_modelfile(ks)

    def runner(driver, s, ref_pid, o):
        seen.append((driver.reader, driver.backend.model))
        return inner(driver, s, ref_pid, o)
    assert make_driver(ks, cfg, out, src, "1", runner=runner).run(["rank1"]) == 0
    assert seen == [(None, None)]


def test_the_modelfile_subprocess_records_a_timeout(ks, tmp_path, monkeypatch):
    cfg, src = small_cfg(ks, tmp_path), small_sources(ks, tmp_path)
    d = make_driver(ks, cfg, tmp_path / "o", src, "1")

    seen = {}

    def boom(*a, **k):
        seen.update(k)
        raise subprocess.TimeoutExpired(cmd="x", timeout=k.get("timeout"))
    monkeypatch.setattr(ks.subprocess, "run", boom)
    r = ks.run_modelfile_subprocess(d, None, "1.ref.instruct.r01.c12", tmp_path / "o" / "mf")
    assert r == {"status": "failed", "error": "timed out after 1800 s"}
    assert seen["timeout"] == cfg.modelfile_timeout_s == 1800


class PerturbingBackend(FakeBackend):
    """Writes every recurrent state one ulp off the live state: the snapshot is self-consistent, the restore is not."""

    def to_numpy(self, a, kind):
        a = np.array(a, copy=True)
        if kind == "state":
            a = np.nextafter(a, np.float32(np.inf)).astype(np.float32)
        return a


def test_a_one_ulp_state_change_trips_the_restore_gate_and_halts(ks, tmp_path):
    cfg, src = small_cfg(ks, tmp_path), small_sources(ks, tmp_path)
    out = tmp_path / "results" / "o"
    stream = io.StringIO()
    assert make_driver(ks, cfg, out, src, "1", PerturbingBackend(), stream=stream).run(["rank1"]) == 4
    halt = json.loads((out / "halt.json").read_text(encoding="utf-8"))
    assert halt["gate"] == "restore" and halt["pass_id"] == "1.arms.instruct.r01.c12"
    rec = _passes(out)["1.arms.instruct.r01.c12"]
    assert rec["status"] == "gate_failed" and rec["restore"]["equal"] < SMALL["scored"] and rec["cells"] == {}
    assert "KIMI HALT gate=restore" in stream.getvalue()
    # a halted sitting refuses to run on until a ruling and --rerun-all, before any load or read
    be, again = CountingBackend(), io.StringIO()
    assert make_driver(ks, cfg, out, src, "1", be, stream=again).run(["rank1"]) == 4
    assert be.loads == [] and be.calls == {"full_read": 0, "prefill": 0, "continue_": 0}
    assert again.getvalue().startswith("KIMI REFUSED")


def test_a_flipped_snapshot_byte_trips_the_state_file_gate(ks, tmp_path):
    cfg, src = small_cfg(ks, tmp_path), small_sources(ks, tmp_path)
    out = tmp_path / "results" / "o"

    class Flip(ks.Driver):
        def pass_arms(self, s, idx, timings):
            f = self.snap_dir(s.session, ks.DONOR[s.reader], s.passage, s.cut) / "kda_layer00.npz"
            b = bytearray(f.read_bytes())
            b[-20] ^= 0x01
            f.write_bytes(bytes(b))
            return super().pass_arms(s, idx, timings)
    assert make_driver(ks, cfg, out, src, "1", cls=Flip).run(["rank1"]) == 4
    halt = json.loads((out / "halt.json").read_text(encoding="utf-8"))
    assert halt["gate"] == "state_files" and halt["pass_id"] == "1.arms.instruct.r01.c12"


def test_a_snapshot_that_does_not_read_back_fails_its_reference_pass(ks, tmp_path, monkeypatch):
    cfg, src = small_cfg(ks, tmp_path), small_sources(ks, tmp_path)
    out = tmp_path / "results" / "o"
    real = ks.sh.write_dump

    def torn(d, *a, **kw):
        meta = real(d, *a, **kw)
        f = Path(d) / "mla_layer03.npz"
        f.write_bytes(f.read_bytes() + b"x")               # the file on disk no longer matches meta.json
        return meta
    monkeypatch.setattr(ks.sh, "write_dump", torn)
    assert make_driver(ks, cfg, out, src, "1").run(["rank1"]) == 4
    halt = json.loads((out / "halt.json").read_text(encoding="utf-8"))
    assert halt["gate"] == "state_files" and halt["pass_id"] == "1.ref.base.r01.c12"


def test_a_crashed_block_resumes_without_rerunning_finished_passes(ks, tmp_path):
    cfg, src = small_cfg(ks, tmp_path), small_sources(ks, tmp_path)
    out = tmp_path / "results" / "o"
    with pytest.raises(RuntimeError, match="planted crash"):
        make_driver(ks, cfg, out, src, "1", CountingBackend(crash_after=3)).run(["rank1"])
    before = {k: r["session_id"] for k, r in _passes(out).items() if r["status"] == "done"}
    assert set(before) == {"1.ref.base.r01.c12", "1.ref.instruct.r01.c12", "1.ref.instruct.oct1.c11",
                           "1.anchor.pair.r01.c12"}
    assert not (out / "blocks" / "rank1.json").exists()
    partial = out / "passes" / "1.arms.instruct.r01.c12"
    partial.mkdir(parents=True, exist_ok=True)
    (partial / "arm-whole_state.json").write_text("{}", encoding="utf-8")     # a pass torn before its pass.json
    be = CountingBackend()
    assert make_driver(ks, cfg, out, src, "1", be).run(["rank1"]) == 0
    recs = _passes(out)
    assert all(r["status"] == "done" for r in recs.values()) and (out / "blocks" / "rank1.json").exists()
    assert all(recs[pid]["session_id"] == sid for pid, sid in before.items())   # finished passes were not rerun
    assert be.calls["prefill"] == 0 and be.loads == ["instruct-basecode", "base"]
    assert list((out / "superseded").glob("partial-*/1.arms.instruct.r01.c12/arm-whole_state.json"))


def test_rerun_all_moves_every_record_aside_and_deletes_nothing(ks, tmp_path):
    cfg, src = small_cfg(ks, tmp_path), small_sources(ks, tmp_path)
    out = tmp_path / "results" / "o"
    assert make_driver(ks, cfg, out, src, "1", PerturbingBackend()).run(["rank1"]) == 4
    n_files = sum(1 for p in out.rglob("*") if p.is_file() and "sessions" not in p.parts)
    pr = ks.Printer(stream=io.StringIO())
    ks.move_all_aside(out, pr)
    assert not (out / "halt.json").exists() and not (out / "passes").exists()
    moved = list((out / "superseded").glob("rerun-*"))
    assert len(moved) == 1 and sum(1 for p in moved[0].rglob("*") if p.is_file()) == n_files
    assert make_driver(ks, cfg, out, src, "1").run(["rank1"]) == 0


def test_stop_appends_a_cause(ks, tmp_path, capsys):
    assert ks.main(["stop", "--out", str(tmp_path), "--cause", "time", "--detail", "cap reached"]) == 0
    assert ks.main(["stop", "--out", str(tmp_path), "--cause", "failure", "--detail", "second"]) == 0
    rec = json.loads((tmp_path / "stop.json").read_text(encoding="utf-8"))
    assert [s["cause"] for s in rec["stops"]] == ["time", "failure"]


# --- each gate, tripped on its own ---------------------------------------------------------------------------------------

def test_check_pod_refuses_a_second_card_any_pinned_package_and_an_absent_one(ks, tmp_path):
    cfg, pod = _pod(ks, tmp_path)
    pod["card"]["count"] = 2
    pod["runtime"]["numpy"] = "2.5.3"
    del pod["runtime"]["flash_attn"]
    p = ks.check_pod(cfg, pod)
    assert "card: 2 x NVIDIA H200, the sitting needs 1 x NVIDIA H200" in p
    assert "stack: numpy is 2.5.3, the sitting needs 2.5.4" in p
    assert "stack: flash_attn is None, the sitting needs 2.8.3.post2" in p
    assert len(p) == 3, p


def test_git_dirty_reports_each_changed_path_and_a_failed_status(ks, tmp_path, monkeypatch):
    seen = {"rc": 0}

    def fake(cmd, **kw):
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, seen["rc"], stdout=" M config/kimi_sitting.toml\n?? tools/x.py\n",
                                           stderr="fatal: planted\n")
    monkeypatch.setattr(ks.subprocess, "run", fake)
    assert ks.git_dirty(tmp_path, ["config/kimi_sitting.toml"]) == ["config/kimi_sitting.toml", "tools/x.py"]
    assert seen["cmd"] == ["git", "status", "--porcelain", "--", "config/kimi_sitting.toml"]
    seen["rc"] = 128
    assert ks.git_dirty(tmp_path, ["x"]) == ["git status failed: fatal: planted"]


def test_each_kl_orientation_is_the_one_its_label_names(ks):
    rng = np.random.default_rng(3)
    p = (rng.normal(size=(4, 9)) * 3).astype(np.float32)
    q = rng.normal(size=(4, 9)).astype(np.float32)
    idx = types.SimpleNamespace(orig_pos=np.arange(4), local_pos=np.arange(4), cont=np.arange(4))
    rows, fin = ks.comparison_rows(idx, ks.make_path(p, False), ks.make_path(q, False),
                                   [("p||q", "pq"), ("q||p", "qp")], False)

    def kl(a, b):
        la = a.astype(np.float64) - np.log(np.exp(a.astype(np.float64)).sum(axis=-1, keepdims=True))
        lb = b.astype(np.float64) - np.log(np.exp(b.astype(np.float64)).sum(axis=-1, keepdims=True))
        return (np.exp(la) * (la - lb)).sum(axis=-1)
    assert fin and np.allclose(rows["kl"]["p||q"], kl(p, q), rtol=1e-9, atol=0)
    assert np.allclose(rows["kl"]["q||p"], kl(q, p), rtol=1e-9, atol=0)
    assert not np.allclose(kl(p, q), kl(q, p), rtol=1e-3)


def test_stored_arrays_are_float32_log_probabilities(ks, sitting):
    arrays = list((sitting["out"] / "passes").glob("*/*.npy"))
    assert arrays
    for f in arrays:
        a = np.load(f)
        assert a.dtype == np.float32 and a.shape == (SMALL["scored"], fake_kimi.VOCAB), f
        assert np.allclose(np.exp(a.astype(np.float64)).sum(axis=-1), 1.0, atol=1e-5), f


def test_only_done_missing_and_recorded_failures_count_as_finished(ks, tmp_path):
    cfg, src = small_cfg(ks, tmp_path), small_sources(ks, tmp_path)
    d = make_driver(ks, cfg, tmp_path / "o", src, "1")
    for status, want in (("done", True), ("missing", True), ("failed_recorded", True), ("gate_failed", False),
                         ("running", False)):
        ks.write_json(d.pass_dir("x") / "pass.json", {"status": status})
        assert d.done("x") is want, status
    assert d.done("never-run") is False


class OtherCodeBackend(FakeBackend):
    """Every load reports Instruct's modeling file: the reader is not on Base's pinned code."""

    def load(self, ckpt):
        return super().load(ckpt) | {"model_code_sha256": fake_code_sha256("instruct")}


class OtherLayerMapBackend(FakeBackend):
    """Both checkpoints agree with each other on a layer map that is not the configured one."""

    def load(self, ckpt):
        info = super().load(ckpt)
        c = json.loads(json.dumps(info["config"]))
        full = [4, 8, 12, 16, 20, 24, 26]
        c["linear_attn_config"]["full_attn_layers"] = full
        c["linear_attn_config"]["kda_layers"] = [i for i in range(1, 28) if i not in full]
        return info | {"config": c}


class WrongStateDtypeBackend(FakeBackend):
    """The live cache reports a half-precision recurrent state on layer 0."""

    def observed_shapes(self, cache):
        o = super().observed_shapes(cache)
        o["recurrent"][0] = ("float16", o["recurrent"][0][1])
        return o


class NonFiniteBackend(FakeBackend):
    """Every cached continuation carries one NaN logit."""

    def continue_(self, cache, ids):
        a = super().continue_(cache, ids)
        a[-1, 0] = np.nan
        return a


class WideBackend(FakeBackend):
    """Every read returns one logit column too many: the rows no longer align with the vocabulary."""

    def full_read(self, ids, start):
        a = super().full_read(ids, start)
        return np.concatenate([a, a[:, :1]], axis=1)

    def continue_(self, cache, ids):
        a = super().continue_(cache, ids)
        return np.concatenate([a, a[:, :1]], axis=1)


@pytest.mark.parametrize("backend, gate, pass_id", [
    (OtherCodeBackend, "model_code", "load1"),
    (OtherLayerMapBackend, "layer_map", "load1"),
    (WrongStateDtypeBackend, "shapes", "1.ref.base.r01.c12"),
    (NonFiniteBackend, "finite", "1.ref.base.r01.c12"),
    (WideBackend, "alignment", "1.ref.base.r01.c12"),
])
def test_each_load_and_reference_gate_halts_at_its_first_failure(ks, tmp_path, backend, gate, pass_id):
    cfg, src = small_cfg(ks, tmp_path), small_sources(ks, tmp_path)
    out = tmp_path / "results" / "o"
    stream = io.StringIO()
    assert make_driver(ks, cfg, out, src, "1", backend(), stream=stream).run(["rank1"]) == 4
    halt = json.loads((out / "halt.json").read_text(encoding="utf-8"))
    assert (halt["gate"], halt["pass_id"]) == (gate, pass_id)
    assert f"KIMI HALT gate={gate} pass_id={pass_id}" in stream.getvalue()
    if pass_id.startswith("load"):
        assert not (out / "passes").exists()
    elif gate == "shapes":                                   # raised inside the pass, before its record
        assert pass_id not in _passes(out)
        rec = json.loads(next((out / "sessions").glob("1-*-shapes.json")).read_text(encoding="utf-8"))
        assert rec["ok"] is False and rec["problems"]
    else:
        assert _passes(out)[pass_id]["status"] == "gate_failed"


def test_a_non_finite_swap_halts_the_arms_pass(ks, tmp_path):
    cfg, src = small_cfg(ks, tmp_path), small_sources(ks, tmp_path)
    out = tmp_path / "results" / "o"

    class PoisonSwaps(FakeBackend):
        poison = False

        def continue_(self, cache, ids):
            a = super().continue_(cache, ids)
            if self.poison:
                a[-1, 0] = np.nan
            return a

    class RestoreClean(ks.Driver):
        def _restore_own(self, *a, **kw):
            self.backend.poison = False
            r = super()._restore_own(*a, **kw)
            self.backend.poison = True                   # every swap after the restore is poisoned
            return r
    assert make_driver(ks, cfg, out, src, "1", PoisonSwaps(), cls=RestoreClean).run(["rank1"]) == 4
    halt = json.loads((out / "halt.json").read_text(encoding="utf-8"))
    assert (halt["gate"], halt["pass_id"]) == ("finite", "1.arms.instruct.r01.c12")
    rec = _passes(out)["1.arms.instruct.r01.c12"]
    assert rec["restore"]["ok"] is True and rec["gates"]["finite"] is False


class LastRowOffAfterRestore(FakeBackend):
    """A cache built from files continues with its last row one ulp off; a live cache continues exactly."""

    def new_cache(self):
        c = super().new_cache()
        c.restored = True
        return c

    def continue_(self, cache, ids):
        a = super().continue_(cache, ids)
        if getattr(cache, "restored", False):
            a[-1] = np.nextafter(a[-1], np.float32(np.inf))
        return a


def test_one_row_of_256_off_fails_the_restore_gate(ks, tmp_path):
    cfg, src = small_cfg(ks, tmp_path), small_sources(ks, tmp_path)
    out = tmp_path / "results" / "o"
    assert make_driver(ks, cfg, out, src, "1", LastRowOffAfterRestore()).run(["rank1"]) == 4
    halt = json.loads((out / "halt.json").read_text(encoding="utf-8"))
    assert (halt["gate"], halt["pass_id"]) == ("restore", "1.arms.instruct.r01.c12")
    r = _passes(out)["1.arms.instruct.r01.c12"]["restore"]
    assert (r["ok"], r["equal"], r["rows"]) == (False, SMALL["scored"] - 1, SMALL["scored"])


def session1_only(ks, sitting, dest: Path) -> Path:
    """A copy of the fixture's results with every session-2 record removed: session 1 finished, session 2 not run."""
    shutil.copytree(sitting["out"], dest)
    for p in (dest / "passes").glob("2.*"):
        shutil.rmtree(p)
    for b in ks.SESSION_BLOCKS["2"]:
        (dest / "blocks" / f"{b}.json").unlink()
    shutil.rmtree(dest / "snapshots" / "2", ignore_errors=True)
    return dest


def test_one_row_off_fails_the_session_two_restore_gate(ks, sitting, tmp_path):
    out = session1_only(ks, sitting, tmp_path / "o")
    d = make_driver(ks, sitting["cfg"], out, sitting["src"], "2", LastRowOffAfterRestore(), ranks=SMALL_RANKS)
    assert d.run(list(ks.SESSION_BLOCKS["2"])) == 4
    halt = json.loads((out / "halt.json").read_text(encoding="utf-8"))
    assert halt["gate"] == "restore" and halt["pass_id"].startswith("2.s2arms.")
    r = _passes(out)[halt["pass_id"]]["restore"]
    assert (r["ok"], r["equal"]) == (False, SMALL["scored"] - 1)


class ShiftedStack(FakeBackend):
    """Every cached continuation one ulp up: another stack's rounding, consistent within itself."""

    def continue_(self, cache, ids):
        return np.nextafter(super().continue_(cache, ids), np.float32(np.inf)).astype(np.float32)


def test_a_frozen_replay_on_another_stack_records_every_row_unequal_and_goes_on(ks, sitting, tmp_path):
    out = session1_only(ks, sitting, tmp_path / "o")
    d = make_driver(ks, sitting["cfg"], out, sitting["src"], "2", ShiftedStack(), ranks=SMALL_RANKS)
    assert d.run(list(ks.SESSION_BLOCKS["2"])) == 0
    recs = [r for r in _passes(out).values() if r["kind"] == "s2arms"]
    assert recs and all(r["status"] == "done" and r["restore"]["ok"] for r in recs)
    assert all(r["replay"]["own_hash_equal"] == 0 and r["replay"]["swap_hash_equal"] == 0 for r in recs)
    for r in recs:
        cell = json.loads((out / "passes" / r["pass_id"] / "replay.json").read_text(encoding="utf-8"))
        assert cell["rows"]["own_hash_equal"] == [False] * SMALL["scored"]


def test_a_snapshot_left_by_a_crashed_pass_is_moved_aside_when_the_pass_reruns(ks, tmp_path):
    cfg, src = small_cfg(ks, tmp_path), small_sources(ks, tmp_path)
    out = tmp_path / "results" / "o"
    with pytest.raises(RuntimeError, match="planted crash"):
        make_driver(ks, cfg, out, src, "1", CountingBackend(crash_after=0)).run(["rank1"])
    old = (out / "snapshots" / "1" / "base" / "r01" / "c12" / "meta.json").read_bytes()
    assert not (out / "passes" / "1.ref.base.r01.c12" / "pass.json").exists()
    assert make_driver(ks, cfg, out, src, "1").run(["rank1"]) == 0
    moved = list((out / "superseded").glob("snap-*/snapshots/1/base/r01/c12/meta.json"))
    assert len(moved) == 1 and moved[0].read_bytes() == old
