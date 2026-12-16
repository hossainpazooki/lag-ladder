"""`lag_ladder.summarize_kimi` (design §16; 0045's page, 0046's build): stage 1 fixes the primary sample blind from
presence, checksums, alignment and finiteness; stage 2 refuses a changed record, then reads the sign tests (true
median, a tie a disagreement), the secondary log-ratio with its t interval, spikes, the session-2 replay flag and the
cuts. Planted trees in the pod tool's record format, then the tool's own output on the fake."""
from __future__ import annotations

import base64
import io
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from lag_ladder import REPO_ROOT, summarize_kimi as sk
from lag_ladder.hashing import sha256_file_bytes
from tests import fake_kimi
from tests.test_kimi_sitting import SMALL_RANKS, CountingBackend, ks, make_driver, small_cfg, small_sources  # noqa: F401

W, S, C1, V = 16, 4, 12, 37
ORIG = list(range(W - S, W))
CTX = {"device": "cuda", "runtime": {"torch": "t1"}, "card": {"name": "card"}}


# --- a tokenizer and a config ---------------------------------------------------------------------------------------

def write_tokenizer(d: Path) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    pieces = [bytes([97 + i]) for i in range(26)] + [b"\xe2\x82", b" \xc3\xa9", b"\n", b"\xff"]   # ids 0..29
    lines = [base64.b64encode(p) + b" " + str(i).encode() for i, p in enumerate(pieces)]
    (d / "tiktoken.model").write_bytes(b"\n".join(lines) + b"\n")
    added = {"30": {"content": "[BOS]", "special": True}, "31": {"content": "<|im_end|>", "special": True}}
    (d / "tokenizer_config.json").write_text(json.dumps({"added_tokens_decoder": added}), encoding="utf-8")
    return d


def write_config(tmp: Path, tok: Path, registered_by="0046", spike=13) -> Path:
    p = tmp / "kimi_sitting.toml"
    p.write_text(f"""[sitting]
registered_by = "{registered_by}"
results_dir = "results/kimi"
[checkpoints]
vocab_size = {V}
tokenizer_sha256 = "{sha256_file_bytes(tok / 'tiktoken.model')}"
tokenizer_config_sha256 = "{sha256_file_bytes(tok / 'tokenizer_config.json')}"
[geometry]
window = {W}
scored = {S}
cut_session1 = {C1}
cuts_session2 = [{C1}, 4, 8]
[repair]
spike_orig_pos = {spike}
""", encoding="utf-8", newline="\n")
    return p


@pytest.fixture
def env(tmp_path):
    tok = write_tokenizer(tmp_path / "tok")
    cfg = sk.load_config(write_config(tmp_path, tok))
    return {"tmp": tmp_path, "tok": tok, "cfg": cfg, "tree": Tree(tmp_path / "results")}


# --- a planted tree in the pod tool's record format -----------------------------------------------------------------

def med_vals(m: float) -> list[float]:
    """Four scored values whose true median is m (and whose lower median is not)."""
    return [m / 2, m, m, 4 * m] if m else [0.0, 0.0, 0.0, 0.0]


class Tree:
    def __init__(self, root: Path):
        self.root = root

    def write(self, p: Path, obj) -> str:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        return sha256_file_bytes(p)

    def put(self, pid, kind, session, reader, passage, rank, cut, cells: dict, arrays=(), status="done",
            restore_ok=None, indexing="fresh", ctx=None):
        d = self.root / "passes" / pid
        out_cells = {}
        for name, c in cells.items():
            c = {"schema": "kimi-cell-v1", "cell": name, "pass_id": pid, "session": session, "reader": reader,
                 "passage": passage, "rank": rank, "cut": cut, "indexing": indexing, "context": ctx or CTX, **c}
            out_cells[name] = {"file": f"{name}.json", "sha256": self.write(d / f"{name}.json", c)}
        out_arrays = {}
        for a in arrays:
            np.save(d / f"{a}.npy", np.zeros((S, V), dtype=np.float32))
            out_arrays[a] = {"file": f"{a}.npy", "sha256": sha256_file_bytes(d / f"{a}.npy"), "shape": [S, V],
                             "dtype": "float32"}
        restore = None if restore_ok is None else {"ok": restore_ok, "rows": S, "equal": S if restore_ok else S - 1}
        rec = {"schema": "kimi-pass-v1", "pass_id": pid, "kind": kind, "session": session, "reader": reader,
               "passage": passage, "rank": rank, "cut": cut, "status": status, "cells": out_cells,
               "arrays": out_arrays, "restore": restore, "gates": {}}
        self.write(d / "pass.json", rec)


def rows(kl: dict, orig=ORIG, changed=(False, True, False, False)) -> dict:
    return {"orig_pos": list(orig), "local_pos": list(range(S)), "input_token": [1] * S, "hash_p": ["h"] * S,
            "hash_q": ["g"] * S, "kl": kl, "top_p": [0, 1, 30, 35], "top_q": [0, 2, 30, 31],
            "top_token_changed": list(changed)}


def fin():
    return {"p": True, "q": True, "kl": True}


def plant_rank(t: Tree, r: int, att=1.0, sets=(0.5, 0.5), lin=2.0, whole=3.0, floor=0.01, session="1", cut=C1,
               kinds_ab=None, ctx=None, union=None):
    """Every pass a rank needs at 768 (both refs with arrays, the anchor, both arms passes, and the A/B passes for
    ranks 13-20); `att`, `sets`, `lin`, `whole`, `floor` may be dicts by reader."""
    p = f"r{r:02d}"
    by = lambda v, rd: v[rd] if isinstance(v, dict) else v           # noqa: E731
    ext = r >= 13 if kinds_ab is None else kinds_ab
    for rd in ("base", "instruct"):
        fv = med_vals(by(floor, rd))
        t.put(f"{session}.ref.{rd}.{p}.c{cut}", "ref", session, rd, p, r, cut,
              {"floor": {"kind": "floor", "rows": rows({"uninterrupted||cached": fv, "cached||uninterrupted": fv}),
                         "finite": fin()}}, arrays=("own_cached_logprobs",), ctx=ctx)
    t.put(f"{session}.anchor.pair.{p}.c{cut}", "anchor", session, None, p, r, cut,
          {"anchor": {"kind": "anchor", "rows": rows({"base||instruct": med_vals(5.0), "instruct||base": med_vals(6.0)}),
                      "finite": fin()}}, ctx=ctx)
    for rd in ("base", "instruct"):
        a, (sa, sb) = by(att, rd), by(sets, rd)
        arms = {"attention_keys_values": a, "linear_layers_state": by(lin, rd), "whole_state": by(whole, rd)}
        if not ext:
            arms.update({"set_a": sa, "set_b": sb})
        cells = {f"arm-{k}": {"kind": "arm", "arm": k, "rows": rows({"own||swapped": med_vals(v)}), "finite": fin()}
                 for k, v in arms.items()}
        t.put(f"{session}.arms.{rd}.{p}.c{cut}", "arms", session, rd, p, r, cut, cells, restore_ok=True, ctx=ctx)
        if ext:
            cells = {f"arm-{k}": {"kind": "arm", "arm": k, "rows": rows({"own||swapped": med_vals(v)}), "finite": fin()}
                     for k, v in (("set_a", sa), ("set_b", sb))}
            t.put(f"{session}.ab.{rd}.{p}.c{cut}", "ab", session, rd, p, r, cut, cells, restore_ok=True, ctx=ctx)
        if union is not None:
            t.put(f"1.union.{rd}.{p}.c{cut}", "union", "1", rd, p, r, cut,
                  {"arm-union_ab": {"kind": "arm", "arm": "union_ab", "rows": rows({"own||swapped": med_vals(union)}),
                                    "finite": fin()}}, restore_ok=True, ctx=ctx)


def plant(t: Tree, ranks, **kw):
    for r in ranks:
        plant_rank(t, r, **kw)


def complete(env, **kw):
    rec = sk.Records(env["tree"].root, env["cfg"])
    c = sk.completion(rec)
    p = env["tmp"] / "completion.json"
    sha = sk.write_record(p, c)
    return rec, c, p, sha


# --- the sign test and the t table ----------------------------------------------------------------------------------

def test_sign_thresholds_are_the_binomial_tail_15_of_20_and_10_of_12():
    k20, p20 = sk.sign_threshold(20)
    k12, p12 = sk.sign_threshold(12)
    assert (k20, k12) == (15, 10)
    assert p20 == 21700 / 2 ** 20 and round(p20, 4) == 0.0207
    assert p12 == 79 / 2 ** 12 and round(p12, 4) == 0.0193
    assert sk.binom_tail(20, 14) > 0.025 and sk.binom_tail(12, 9) > 0.025


def _t_cdf(t: float, df: int, n: int = 20000) -> float:
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    f = lambda x: c * (1 + x * x / df) ** (-(df + 1) / 2)                # noqa: E731
    h = t / n
    s = f(0) + f(t) + sum((4 if i % 2 else 2) * f(i * h) for i in range(1, n))
    return 0.5 + s * h / 3


@pytest.mark.parametrize("df", range(1, 20))
def test_the_t_table_is_the_0975_quantile_by_integration(df):
    assert abs(_t_cdf(sk.T975[df], df) - 0.975) < 1e-8


def test_the_t_table_at_df_1_is_the_cauchy_quantile():
    assert abs(sk.T975[1] - math.tan(0.475 * math.pi)) < 1e-8


def test_t_interval_by_hand():
    xs = [math.log(2), math.log(4), math.log(8)]
    r = sk.t_interval(xs)
    m = math.log(4)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / 2)
    assert r["n"] == 3 and r["df"] == 2 and abs(r["exp_mean"] - 4) < 1e-12
    assert abs(r["ci"][0] - math.exp(m - 4.302652730 * sd / math.sqrt(3))) < 1e-12
    assert sk.t_interval([])["exp_mean"] is None and sk.t_interval([0.0])["ci"] is None


# --- stage 1 --------------------------------------------------------------------------------------------------------

def test_the_config_refuses_an_empty_registered_by(env):
    with pytest.raises(sk.Refusal, match="UNREGISTERED"):
        sk.load_config(write_config(env["tmp"], env["tok"], registered_by=""))


def test_the_committed_config_loads():
    cfg = sk.load_config(REPO_ROOT / "config" / "kimi_sitting.toml")
    assert (cfg["window"], cfg["scored"], cfg["cut1"], cfg["cuts2"], cfg["vocab_size"], cfg["spike_orig_pos"]) == \
        (1024, 256, 768, (768, 256, 512), 163840, 963)


def test_all_twenty_complete_gives_the_twenty_sample(env):
    plant(env["tree"], range(1, 21))
    _, c, _, _ = complete(env)
    assert c["primary_sample"] == {"ranks": list(range(1, 21)), "n": 20, "threshold": 15, "tail_p": 21700 / 2 ** 20,
                                   "tested": True}
    assert c["mode"] == "primary" and c["fall_cause"] is None and c["descriptive_extension_ranks"] == []


def test_rank_20_missing_falls_to_twelve_with_the_stop_cause_and_13_19_descriptive(env):
    plant(env["tree"], range(1, 20))
    env["tree"].write(env["tree"].root / "stop.json", {"stops": [{"cause": "time", "detail": "d", "at": "x"}]})
    _, c, _, _ = complete(env)
    assert c["primary_sample"]["ranks"] == list(range(1, 13)) and c["primary_sample"]["threshold"] == 10
    assert c["descriptive_extension_ranks"] == list(range(13, 20))
    assert c["ranks"]["20"]["cause"]["cause"] == "time" and c["fall_cause"]["source"] == "stop.json"


def test_a_missing_core_rank_is_never_replaced_by_the_extension(env):
    plant(env["tree"], [r for r in range(1, 21) if r != 5])
    env["tree"].write(env["tree"].root / "halt.json", {"gate": "restore", "pass_id": "1.arms.base.r05.c12"})
    _, c, _, _ = complete(env)
    assert c["primary_sample"]["tested"] is False and c["mode"] == "descriptive" and c["complete_core"] == 11
    assert c["ranks"]["5"]["cause"] == {"cause": "failure", "source": "halt.json", "gate": "restore",
                                        "pass_id": "1.arms.base.r05.c12"}


def test_fewer_than_eight_core_ranks_is_a_shortfall_with_an_unrecorded_cause(env):
    plant(env["tree"], range(1, 8))
    _, c, _, _ = complete(env)
    assert c["mode"] == "shortfall" and c["complete_core"] == 7
    assert c["ranks"]["8"]["cause"]["cause"] == "unrecorded"


def _break(t: Tree, how: str):
    d = t.root / "passes"
    if how == "status":
        p = d / "1.arms.base.r03.c12" / "pass.json"
        rec = json.loads(p.read_text()); rec["status"] = "gate_failed"; t.write(p, rec)        # noqa: E702
    elif how == "restore":
        p = d / "1.arms.base.r03.c12" / "pass.json"
        rec = json.loads(p.read_text()); rec["restore"]["ok"] = False; t.write(p, rec)        # noqa: E702
    elif how == "checksum":
        f = d / "1.arms.base.r03.c12" / "arm-set_a.json"
        f.write_text(f.read_text().replace('"arm": "set_a"', '"arm": "set_b"'), newline="\n")
    elif how == "nan":
        p = d / "1.arms.base.r03.c12"
        rec = json.loads((p / "pass.json").read_text())
        c = json.loads((p / "arm-set_a.json").read_text())
        c["rows"]["kl"]["own||swapped"][2] = float("nan")
        rec["cells"]["arm-set_a"]["sha256"] = t.write(p / "arm-set_a.json", c)
        t.write(p / "pass.json", rec)
    elif how == "rows":
        p = d / "1.ref.instruct.r03.c12"
        rec = json.loads((p / "pass.json").read_text())
        c = json.loads((p / "floor.json").read_text())
        c["rows"]["orig_pos"] = [x - 1 for x in c["rows"]["orig_pos"]]
        rec["cells"]["floor"]["sha256"] = t.write(p / "floor.json", c)
        t.write(p / "pass.json", rec)
    elif how == "short":
        p = d / "1.anchor.pair.r03.c12"
        rec = json.loads((p / "pass.json").read_text())
        c = json.loads((p / "anchor.json").read_text())
        c["rows"]["top_p"] = c["rows"]["top_p"][:-1]
        rec["cells"]["anchor"]["sha256"] = t.write(p / "anchor.json", c)
        t.write(p / "pass.json", rec)
    elif how == "array":
        (d / "1.ref.base.r03.c12" / "own_cached_logprobs.npy").unlink()
    elif how == "absent":
        import shutil
        shutil.rmtree(d / "1.anchor.pair.r03.c12")


@pytest.mark.parametrize("how,cause", [("status", "failure"), ("restore", "failure"), ("checksum", "unrecorded"),
                                       ("nan", "unrecorded"), ("rows", "unrecorded"), ("short", "unrecorded"),
                                       ("array", "unrecorded"), ("absent", "unrecorded")])
def test_a_rank_is_incomplete_on_any_missing_or_unaligned_or_nonfinite_piece(env, how, cause):
    plant(env["tree"], range(1, 13))
    _break(env["tree"], how)
    _, c, _, _ = complete(env)
    assert c["ranks"]["3"]["complete"] is False and c["primary_sample"]["tested"] is False
    assert c["ranks"]["3"]["cause"]["cause"] == cause
    assert all(c["ranks"][str(r)]["complete"] for r in range(1, 13) if r != 3)


def test_an_extension_rank_needs_its_ab_passes(env):
    import shutil
    plant(env["tree"], range(1, 21))
    shutil.rmtree(env["tree"].root / "passes" / "1.ab.instruct.r13.c12")
    _, c, _, _ = complete(env)
    assert c["ranks"]["13"]["complete"] is False and c["primary_sample"]["n"] == 12
    assert c["descriptive_extension_ranks"] == list(range(14, 21))


def test_no_kl_magnitude_excludes_a_cell(env):
    plant(env["tree"], range(1, 13), att=1e9, floor=1e6)
    _, c, _, _ = complete(env)
    assert c["primary_sample"]["n"] == 12


def test_stage_one_prints_and_records_no_value(env, capsys):
    plant(env["tree"], range(1, 13), att=0.123456789, sets=(0.0234567891, 0.0345678912))
    cfgp = write_config(env["tmp"], env["tok"])
    out = env["tmp"] / "c.json"
    assert sk.main(["complete", "--config", str(cfgp), "--results", str(env["tree"].root), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert re.fullmatch(r"KIMI_COMPLETE complete_core=12 complete_extension=0 primary_tested=True primary_n=12 "
                        r"mode=primary fall_cause=unrecorded halt=False stops=0 incomplete=8 "
                        r"record_sha256=[0-9a-f]{64}\n", printed)
    text = out.read_text(encoding="utf-8")
    for planted in ("0.123456789", "0.0234567891", "0.0345678912", "median", '"kl"'):
        assert planted not in text
    assert printed.split("record_sha256=")[1].strip() == sha256_file_bytes(out)


# --- stage 2 --------------------------------------------------------------------------------------------------------

def test_stage_two_refuses_a_wrong_sha_and_a_changed_tree(env):
    plant(env["tree"], range(1, 13))
    rec, _, p, sha = complete(env)
    with pytest.raises(sk.Refusal, match="hashes to"):
        sk.results(rec, p, "0" * 64, env["tok"])
    plant_rank(env["tree"], 13)
    with pytest.raises(sk.Refusal, match="no longer give"):
        sk.results(sk.Records(env["tree"].root, env["cfg"]), p, sha, env["tok"])


def test_stage_two_refuses_an_unpinned_tokenizer_before_reading_anything(env):
    plant(env["tree"], range(1, 13))
    rec, _, p, _ = complete(env)
    (env["tok"] / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(sk.Refusal, match="tokenizer_config.json is absent or does not hash to its pin"):
        sk.results(rec, p, "0" * 64, env["tok"])


def test_a_halt_and_stops_are_recorded_even_when_all_twenty_are_complete(env):
    plant(env["tree"], range(1, 21))
    t = env["tree"]
    t.write(t.root / "halt.json", {"gate": "restore", "pass_id": "2.s2arms.base.r04.c12", "session_id": "s",
                                   "detail": "gates ['restore'] failed", "at": "x"})
    t.write(t.root / "stop.json", {"stops": [{"cause": "time", "detail": "d", "at": "y"}]})
    _, c, _, _ = complete(env)
    assert c["primary_sample"]["n"] == 20 and c["fall_cause"] is None
    assert c["halt"] == {"gate": "restore", "pass_id": "2.s2arms.base.r04.c12", "session_id": "s"}
    assert c["stops"] == [{"cause": "time", "detail": "d", "at": "y"}]


def test_stage_two_lists_every_gap_and_survives_a_bad_repair_cell(env):
    plant(env["tree"], range(1, 13))
    t = env["tree"]
    rp = f"1.ref.instruct.oct1.c{W - S - 1}"
    t.put(rp, "ref", "1", "instruct", "oct1", None, W - S - 1,
          {"floor": {"kind": "floor", "rows": rows({"uninterrupted||cached": med_vals(1.0),
                                                   "cached||uninterrupted": med_vals(1.0)},
                                                  orig=range(W - S - 1, W - 1)), "finite": fin()}},
          indexing="october")
    (t.root / "passes" / rp / "floor.json").write_text("{}", encoding="utf-8")
    t.put(f"1.modelfile.instruct.r01.c{C1}", "modelfile", "1", "instruct", "r01", 1, C1, {}, status="failed_recorded")
    t.put("1.union.base.r01.c12", "union", "1", "base", "r01", 1, C1,
          {"arm-union_ab": {"kind": "arm", "arm": "union_ab", "rows": rows({"own||swapped": med_vals(1.5)}),
                            "finite": fin()}}, restore_ok=True)
    (t.root / "passes" / "1.union.base.r01.c12" / "arm-union_ab.json").write_text("{}", encoding="utf-8")
    rec, _, p, sha = complete(env)
    r = sk.results(rec, p, sha, env["tok"])
    assert r["repair"] == {"pass_id": rp, "status": "done", "reason": "the floor cell is absent or fails its checksum"}
    assert r["modelfile"]["status"] == "failed_recorded"
    gaps = {(g["pass_id"], g.get("cell"), g["gap"]) for g in r["gaps"]}
    assert (rp, "floor", "absent or checksum mismatch") in gaps
    assert ("1.union.base.r01.c12", "arm-union_ab", "absent or checksum mismatch") in gaps
    assert (f"1.modelfile.instruct.r01.c{C1}", None, "status failed_recorded") in gaps
    assert ("1.union.base.r02.c12", None, "not run") in gaps and ("2.arms.instruct.r12.c8", None, "not run") in gaps
    assert r["incomplete_ranks"].keys() == {str(k) for k in range(13, 21)}
    assert "exp_mean" not in r["log_ratios_every_complete_passage"]["base"] and "exp_mean" in r["secondary"]["base"]


@pytest.mark.parametrize("gates", [{"alignment": False, "finite": True}, {"alignment": True, "finite": False}, {}])
def test_a_model_file_pass_done_with_a_failed_or_absent_gate_gives_no_value(env, gates):
    plant(env["tree"], range(1, 13))
    t = env["tree"]
    pid = f"1.modelfile.instruct.r01.c{C1}"
    t.put(pid, "modelfile", "1", "instruct", "r01", 1, C1,
          {"modelfile": {"kind": "modelfile", "rows": rows({"pinned||own_file": [float("nan")] * S}), "finite": fin()}})
    pj = t.root / "passes" / pid / "pass.json"
    r = json.loads(pj.read_text(encoding="utf-8"))
    r["gates"] = gates                                  # the tool writes `done` with the check's own gates as they fell
    pj.write_text(json.dumps(r), encoding="utf-8")
    rec, _, p, sha = complete(env)
    out = sk.results(rec, p, sha, env["tok"])
    assert out["modelfile"] == {"pass_id": pid, "status": "done", "gates": gates,
                                "reason": "its alignment or finite gate failed or is absent: no value is read"}
    assert {"pass_id": pid, "gap": "gates failed or absent", "gates": gates} in out["gaps"]
    assert all(c["pass_id"] != pid for c in out["cells"])
    json.dumps(out, allow_nan=False)                    # no NaN from the check's cell reaches the summary


def _primary(env, agree_by_rank):
    """Plant twelve ranks; agree_by_rank[r] in {'agree', 'tie', 'disagree'} for every reader and set."""
    for r in range(1, 13):
        a = 1.0
        s = {"agree": 0.5, "tie": 1.0, "disagree": 1.5}[agree_by_rank.get(r, "agree")]
        plant_rank(env["tree"], r, att=a, sets=(s, s))
    rec, _, p, sha = complete(env)
    return sk.results(rec, p, sha, env["tok"])


def test_ten_of_twelve_passes_and_a_tie_is_a_disagreement(env):
    r = _primary(env, {11: "disagree", 12: "disagree"})
    assert r["primary"]["all_four_pass"] is True
    assert {t["agree"] for t in r["primary"]["tests"].values()} == {10}


def test_a_tie_turns_ten_into_nine_and_fails(env):
    r = _primary(env, {11: "disagree", 12: "disagree", 3: "tie"})
    assert r["primary"]["all_four_pass"] is False
    assert all(t["agree"] == 9 and not t["passes"] for t in r["primary"]["tests"].values())
    assert [x for x in r["primary"]["tests"]["base_reads_instruct:set_a"]["passages"] if x["rank"] == 3][0]["agree"] \
        is False


def test_the_median_is_the_true_median_over_the_scored_positions(env):
    plant(env["tree"], range(1, 13), att=1.0, sets=(0.9, 0.9))
    rec, _, p, sha = complete(env)
    t = env["tree"]
    pdir = t.root / "passes" / "1.arms.base.r01.c12"
    rec1 = json.loads((pdir / "pass.json").read_text())
    for name, vals in (("arm-attention_keys_values", [0.0, 1.0, 4.0, 9.0]), ("arm-set_a", [0.0, 2.2, 2.6, 9.0])):
        c = json.loads((pdir / f"{name}.json").read_text())
        c["rows"]["kl"]["own||swapped"] = vals
        rec1["cells"][name]["sha256"] = t.write(pdir / f"{name}.json", c)
    t.write(pdir / "pass.json", rec1)
    rec, _, p, sha = complete(env)
    r = sk.results(rec, p, sha, env["tok"])
    row = r["primary"]["tests"]["base_reads_instruct:set_a"]["passages"][0]
    assert row["median_attention"] == 2.5 and row["median_set"] == (2.2 + 2.6) / 2 and row["agree"] is True   # lower: 1 < 2.2


def test_the_secondary_statistic_counts_undefined_passages_and_imputes_none(env):
    for r in range(1, 13):
        plant_rank(env["tree"], r, att=1.0, lin=0.0 if r == 12 else 2.0 ** (r % 3))
    rec, _, p, sha = complete(env)
    r = sk.results(rec, p, sha, env["tok"])
    s = r["secondary"]["base"]
    logs = [math.log(2.0 ** (k % 3)) for k in range(1, 12)]
    assert s["n_undefined"] == 1 and s["n"] == 11 and abs(s["mean"] - sum(logs) / 11) < 1e-12
    assert [x["defined"] for x in s["passages"]][-1] is False


def test_spikes_count_positions_strictly_above_the_matching_floor_max(env):
    plant(env["tree"], range(1, 13), floor=0.25)         # floor values [0.125, 0.25, 0.25, 1.0]: max 1.0
    t = env["tree"]
    pdir = t.root / "passes" / "1.arms.instruct.r02.c12"
    rec1 = json.loads((pdir / "pass.json").read_text())
    c = json.loads((pdir / "arm-whole_state.json").read_text())
    c["rows"]["kl"]["own||swapped"] = [0.5, 1.5, 1.0, 3.0]
    rec1["cells"]["arm-whole_state"]["sha256"] = t.write(pdir / "arm-whole_state.json", c)
    t.write(pdir / "pass.json", rec1)
    rec, _, p, sha = complete(env)
    r = sk.results(rec, p, sha, env["tok"])
    o = [c for c in r["cells"] if c["pass_id"] == "1.arms.instruct.r02.c12" and c["cell"] == "arm-whole_state"][0]
    o = o["orientations"]["own||swapped"]
    assert (o["floor_max_primary"], o["spikes"], o["spike_orig_pos"], o["retained"]) == (1.0, 2, [13, 15], 2)
    assert o["mean_without_spikes"] == 0.75 and o["max_orig_pos"] == [15] and o["matching_floor"] == "1.ref.instruct.r02.c12"
    an = [c for c in r["cells"] if c["pass_id"] == "1.anchor.pair.r02.c12"][0]["orientations"]
    assert an["base||instruct"]["matching_floor"] == "1.ref.base.r02.c12"
    assert an["instruct||base"]["matching_floor"] == "1.ref.instruct.r02.c12"


def test_spikes_read_the_floors_primary_orientation_only(env):
    plant(env["tree"], range(1, 13), floor=0.25)         # primary floor max 1.0
    t = env["tree"]
    fdir = t.root / "passes" / "1.ref.instruct.r02.c12"
    frec = json.loads((fdir / "pass.json").read_text())
    f = json.loads((fdir / "floor.json").read_text())
    f["rows"]["kl"]["cached||uninterrupted"] = [0.0, 0.0, 0.0, 10.0]     # the other orientation: max 10.0
    frec["cells"]["floor"]["sha256"] = t.write(fdir / "floor.json", f)
    t.write(fdir / "pass.json", frec)
    pdir = t.root / "passes" / "1.arms.instruct.r02.c12"
    rec1 = json.loads((pdir / "pass.json").read_text())
    c = json.loads((pdir / "arm-whole_state.json").read_text())
    c["rows"]["kl"]["own||swapped"] = [0.5, 1.5, 1.0, 3.0]
    rec1["cells"]["arm-whole_state"]["sha256"] = t.write(pdir / "arm-whole_state.json", c)
    t.write(pdir / "pass.json", rec1)
    rec, _, p, sha = complete(env)
    r = sk.results(rec, p, sha, env["tok"])
    o = [c for c in r["cells"] if c["pass_id"] == "1.arms.instruct.r02.c12" and c["cell"] == "arm-whole_state"][0]
    o = o["orientations"]["own||swapped"]
    assert (o["floor_max_primary"], o["spikes"], o["spike_orig_pos"]) == (1.0, 2, [13, 15])


def test_a_summary_with_every_position_flagged_is_marked_undefined(env):
    plant(env["tree"], range(1, 13), floor=1e-6, att=1.0)
    rec, _, p, sha = complete(env)
    r = sk.results(rec, p, sha, env["tok"])
    o = [c for c in r["cells"] if c["cell"] == "arm-attention_keys_values"][0]["orientations"]["own||swapped"]
    assert o["retained"] == 0 and o["mean_without_spikes"] is None and o["mean_without_spikes_undefined"] is True


def _session2(env, s2_ctx, replay_equal):
    plant(env["tree"], range(1, 13))
    t = env["tree"]
    for r in (1, 2):
        p = f"r{r:02d}"
        for rd in ("base", "instruct"):
            cells = {f"arm-{a}": {"kind": "arm", "arm": a, "rows": rows({"own||swapped": med_vals(m)}), "finite": fin()}
                     for a, m in (("attention_keys_values", 1.25), ("linear_layers_state", 2.0))}
            rr = rows({"own||swapped": med_vals(1.0)})
            for k in ("own_hash_equal", "swap_hash_equal", "own_top_equal", "swap_top_equal", "kl_equal"):
                rr[k] = [True] * S if replay_equal else [True, False, True, True]
            cells["replay"] = {"kind": "replay", "rows": rr, "finite": fin()}
            t.put(f"2.s2arms.{rd}.{p}.c{C1}", "s2arms", "2", rd, p, r, C1, cells, restore_ok=True, ctx=s2_ctx)
            for cut, m in ((4, 1.1), (8, 2.0)):
                t.put(f"2.ref.{rd}.{p}.c{cut}", "ref", "2", rd, p, r, cut,
                      {"floor": {"kind": "floor", "rows": rows({"uninterrupted||cached": med_vals(0.01),
                                                               "cached||uninterrupted": med_vals(0.01)}),
                                 "finite": fin()}}, arrays=("own_cached_logprobs",), ctx=s2_ctx)
                t.put(f"2.arms.{rd}.{p}.c{cut}", "arms", "2", rd, p, r, cut,
                      {f"arm-{a}": {"kind": "arm", "arm": a, "rows": rows({"own||swapped": med_vals(m)}),
                                    "finite": fin()} for a in ("attention_keys_values",)}, restore_ok=True, ctx=s2_ctx)
    rec, _, p, sha = complete(env)
    return sk.results(rec, p, sha, env["tok"])


def test_a_same_stack_replay_mismatch_flags_every_session_two_cell(env):
    r = _session2(env, CTX, replay_equal=False)
    assert r["session2"]["determinism_failure_flag"] is True
    s2 = [c for c in r["cells"] if c["session"] == "2"]
    assert s2 and all(c.get("determinism_failure_flag") for c in s2)
    assert not any(c.get("determinism_failure_flag") for c in r["cells"] if c["session"] == "1")
    assert r["cuts"] and all(row["determinism_failure_flag"] for row in r["cuts"])


def test_a_replay_difference_on_another_stack_is_recorded_not_flagged(env):
    other = {**CTX, "runtime": {"torch": "t2"}}
    r = _session2(env, other, replay_equal=False)
    assert r["session2"]["determinism_failure_flag"] is False
    assert all(x["mismatch"] and not x["same_stack"] for x in r["session2"]["replay"])


def test_a_replay_difference_on_another_card_is_recorded_not_flagged(env):
    other = {**CTX, "card": {"name": "another card"}}
    r = _session2(env, other, replay_equal=False)
    assert r["session2"]["determinism_failure_flag"] is False
    assert all(x["mismatch"] and not x["same_stack"] for x in r["session2"]["replay"])


def test_cuts_are_unresolved_within_the_paired_spread_and_s2_768_spikes_read_session_ones_floor(env):
    r = _session2(env, CTX, replay_equal=True)
    sp = {(x["rank"], x["reader"], x["arm"]): x for x in r["session2"]["spread"]}
    assert sp[(1, "base", "attention_keys_values")]["abs_difference"] == 0.25         # 1.25 against session 1's 1.0
    c4 = [x for x in r["cuts"] if x["cut"] == 4 and x["rank"] == 1 and x["reader"] == "base"][0]
    c8 = [x for x in r["cuts"] if x["cut"] == 8 and x["rank"] == 1 and x["reader"] == "base"][0]
    assert c4["unresolved_vs_session1"] and c4["unresolved_vs_session2"]               # 1.1: within 0.25 of both
    assert not c8["unresolved_vs_session1"] and not c8["unresolved_vs_session2"]       # 2.0: outside
    s2cell = [c for c in r["cells"] if c["pass_id"] == f"2.s2arms.base.r01.c{C1}" and c["cell"].startswith("arm-")][0]
    assert s2cell["orientations"]["own||swapped"]["matching_floor"] == f"1.ref.base.r01.c{C1}"


def test_the_decoding_table_reads_bytes_text_specials_and_unknown_ids(env):
    d = sk.decode_table({0, 26, 27, 29, 30, 35}, env["tok"], env["cfg"])
    assert d["0"] == {"hex": "61", "text": "a", "special": False}
    assert d["26"]["text"] == "\\xe2\\x82" and d["27"]["text"] == " é" and d["29"]["text"] == "\\xff"
    assert d["30"] == {"hex": None, "text": "[BOS]", "special": True}
    assert d["35"]["text"] == "<id:35>"
    (env["tok"] / "tiktoken.model").write_bytes(b"YQ== 0\n")
    with pytest.raises(sk.Refusal, match="pin"):
        sk.decode_table({0}, env["tok"], env["cfg"])


# --- the pod tool's own output on the fake --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def fake_sitting(ks, tmp_path_factory):  # noqa: F811
    tmp = tmp_path_factory.mktemp("fake")
    cfg = small_cfg(ks, tmp)
    src = small_sources(ks, tmp)
    out = tmp / "results" / "kimi"
    for session in ("1", "2"):
        rc = make_driver(ks, cfg, out, src, session, CountingBackend(), stream=io.StringIO(),
                         ranks=SMALL_RANKS).run(list(ks.SESSION_BLOCKS[session]))
        assert rc == 0
    scfg = sk.load_config(cfg.path)
    tok = write_tokenizer(tmp / "tok")
    scfg["tokenizer_sha256"] = sha256_file_bytes(tok / "tiktoken.model")
    scfg["tokenizer_config_sha256"] = sha256_file_bytes(tok / "tokenizer_config.json")
    rec = sk.Records(out, scfg)
    c = sk.completion(rec)
    p = tmp / "completion.json"
    sha = sk.write_record(p, c)
    return {"c": c, "r": sk.results(rec, p, sha, tok), "out": out}


def test_stage_one_on_the_tools_output(fake_sitting):
    c = fake_sitting["c"]
    assert sorted(int(r) for r, s in c["ranks"].items() if s["complete"]) == [1, 2, 3, 13]
    assert c["mode"] == "shortfall" and c["primary_sample"]["tested"] is False
    assert c["descriptive_extension_ranks"] == [13] and c["ranks"]["4"]["cause"]["cause"] == "unrecorded"
    assert c["repair_status"] == "done" and c["modelfile_status"] == "done"
    assert all(c["blocks_finished"].values())


def test_stage_two_on_the_tools_output(fake_sitting):
    r = fake_sitting["r"]
    assert r["primary"]["tested"] is False and r["secondary"] is None
    assert {x["rank"] for x in r["scale"]} == {1, 2, 3, 13}
    assert all(v["median"] is not None for x in r["scale"] for v in x["arms"].values())       # 13's sets from its A/B pass
    assert all(x["floor_median"] is not None and x["anchor_median"] is not None for x in r["scale"])
    assert {(x["rank"], x["reader"]) for x in r["union_growth"]} == {(1, "base"), (1, "instruct"), (2, "base"),
                                                                     (2, "instruct")}
    s2 = r["session2"]
    assert len(s2["spread"]) == 8 and len(s2["replay"]) == 4 and s2["determinism_failure_flag"] is False
    assert all(not x["mismatch"] and x["same_stack"] for x in s2["replay"])
    assert {(x["cut"], x["rank"]) for x in r["cuts"]} == {(4, 1), (8, 1)} and all("spread" in x for x in r["cuts"])
    assert r["repair"]["status"] == "done" and set(r["repair"]["orientations"]) == {"uninterrupted||cached",
                                                                                    "cached||uninterrupted"}
    assert r["modelfile"]["status"] == "done" and r["modelfile"]["median"] is not None
    assert r["modelfile"]["gates"] == {"alignment": True, "finite": True}
    assert any(c["kind"] == "modelfile" for c in r["cells"])
    assert r["decode"] and all(int(k) < fake_kimi.VOCAB for k in r["decode"])
    spiked = [c for c in r["cells"] if c["kind"] == "arm"]
    assert spiked and all("spikes" in o for c in spiked for o in c["orientations"].values())
    assert any(x["kind"] == "arm" and x["arm"] == "attention_keys_values" for x in r["across_passages"])
