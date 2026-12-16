"""The read-out of the Kimi Linear sitting (design §16; registered by 0045's page, built by 0046), at home, in two stages.

Stage 1, `complete`, is blind. It reads the pod's records only for presence, checksums, alignment across the scored rows,
finiteness and restore equality, and writes the completion record: which ranks hold all the 768 work of the plan's
line 38, the primary sample that line 40 fixes from them (ranks 1-20, else 1-12, else none), the sign-test threshold for
that sample, and for every incomplete rank the cause the sitting recorded (`halt.json`: a failed gate; `stop.json`: the
operator's stop for time or failure; else `unrecorded`). It prints booleans, counts and the record's sha256, and nothing
else. That sha256 is recorded before stage 2 runs.

Stage 2, `results`, takes the completion record and its sha256, recomputes stage 1 from disk and refuses on any
difference, then reads the values: the four one-sided sign tests (page choices 2 and 6: the true median over the scored
positions, attention greater than the linear set, a tie a disagreement), the secondary statistic of page choice 4, and
the descriptives of the plan's lines 43-51 and 117-123 (medians, top-token change rates, spikes against the reader's
matching floor in the primary orientation, means with and without them, the 14-layer growth, the between-session spread
and frozen replay, the cuts against that spread, the repaired October floor, the model-file check), with every top token
decoded from the pinned tokenizer files.

    python -m lag_ladder.summarize_kimi complete [--config config/kimi_sitting.toml] [--results DIR] [--out FILE]
    python -m lag_ladder.summarize_kimi results --completion FILE --completion-sha256 HEX --tokenizer-dir DIR [--out FILE]

Imports nothing from `tools/`; the record format it reads is `tools/kimi_sitting.py`'s, held together by the tests.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import sys
import tomllib
from pathlib import Path

import numpy as np

from lag_ladder import REPO_ROOT
from lag_ladder.hashing import sha256_file_bytes

SCHEMA_COMPLETION = "kimi-completion-v1"
SCHEMA_SUMMARY = "kimi-summary-v1"
READERS = ("base", "instruct")
DONOR = {"base": "instruct", "instruct": "base"}
ARMS3 = ("attention_keys_values", "linear_layers_state", "whole_state")
SETS = ("set_a", "set_b")
PARTIAL = ("attention_keys_values", "linear_layers_state")
CORE, EXTENSION = tuple(range(1, 13)), tuple(range(13, 21))
PRIMARY_FLOOR = "uninterrupted||cached"           # page choice 3
ALPHA = 0.025                                     # the plan's line 11: one-sided, per test
# two-sided 95% Student-t quantiles t(0.975, df), df = 1..19 (n <= 20); checked by numerical integration in the tests
T975 = {1: 12.706204736, 2: 4.302652730, 3: 3.182446305, 4: 2.776445105, 5: 2.570581836, 6: 2.446911851,
        7: 2.364624252, 8: 2.306004135, 9: 2.262157163, 10: 2.228138852, 11: 2.200985160, 12: 2.178812830,
        13: 2.160368656, 14: 2.144786688, 15: 2.131449546, 16: 2.119905299, 17: 2.109815578, 18: 2.100922040,
        19: 2.093024054}


class Refusal(Exception):
    pass


# --- config ---------------------------------------------------------------------------------------------------------

def load_config(path: Path) -> dict:
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    s, ck, geo = raw["sitting"], raw["checkpoints"], raw["geometry"]
    if not str(s.get("registered_by", "")):
        raise Refusal(f"{Path(path).name}: registered_by is empty: the config is UNREGISTERED")
    return {"path": Path(path), "results_dir": str(s["results_dir"]), "vocab_size": int(ck["vocab_size"]),
            "tokenizer_sha256": str(ck["tokenizer_sha256"]), "tokenizer_config_sha256": str(ck["tokenizer_config_sha256"]),
            "window": int(geo["window"]), "scored": int(geo["scored"]), "cut1": int(geo["cut_session1"]),
            "cuts2": tuple(int(c) for c in geo["cuts_session2"]), "spike_orig_pos": int(raw["repair"]["spike_orig_pos"])}


def pass_id(session: str, kind: str, reader: str | None, passage: str, cut: int) -> str:
    return f"{session}.{kind}.{reader or 'pair'}.{passage}.c{cut}"


def label(rank: int) -> str:
    return f"r{rank:02d}"


# --- the sign test and the t interval -------------------------------------------------------------------------------

def binom_tail(n: int, k: int) -> float:
    """P(X >= k) for X ~ Binomial(n, 1/2), exactly."""
    return sum(math.comb(n, j) for j in range(k, n + 1)) / 2 ** n


def sign_threshold(n: int, alpha: float = ALPHA) -> tuple[int, float]:
    """The smallest number of agreeing passages whose one-sided tail is at most alpha: 15 of 20, 10 of 12."""
    for k in range(n + 1):
        if binom_tail(n, k) <= alpha:
            return k, binom_tail(n, k)
    raise ValueError(f"no threshold at n = {n}")


def t_interval(xs) -> dict:
    """exp(mean) of the log-ratios with a two-sided 95% Student-t interval, df n - 1 (page choice 4)."""
    xs = [float(x) for x in xs]
    n = len(xs)
    if n == 0:
        return {"n": 0, "mean": None, "exp_mean": None, "ci": None}
    m = sum(xs) / n
    if n < 2:
        return {"n": n, "mean": m, "exp_mean": math.exp(m), "ci": None}
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    h = T975[n - 1] * sd / math.sqrt(n)
    return {"n": n, "mean": m, "exp_mean": math.exp(m), "ci": [math.exp(m - h), math.exp(m + h)], "df": n - 1,
            "t975": T975[n - 1]}


# --- reading the records --------------------------------------------------------------------------------------------

class Records:
    def __init__(self, results: Path, cfg: dict):
        self.root, self.cfg = Path(results), cfg
        self._cells: dict = {}

    def record(self, pid: str) -> dict | None:
        p = self.root / "passes" / pid / "pass.json"         # written last, by atomic rename: its presence is completion
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def record_sha256(self, pid: str) -> str | None:
        p = self.root / "passes" / pid / "pass.json"
        return sha256_file_bytes(p) if p.exists() else None

    def cell(self, pid: str, name: str) -> dict | None:
        """A cell whose file hashes to its pass record's sha256, else None."""
        key = (pid, name)
        if key not in self._cells:
            rec = self.record(pid)
            c = None
            if rec and name in rec.get("cells", {}):
                f = self.root / "passes" / pid / rec["cells"][name]["file"]
                if f.exists() and sha256_file_bytes(f) == rec["cells"][name]["sha256"]:
                    c = json.loads(f.read_text(encoding="utf-8"))
            self._cells[key] = c
        return self._cells[key]

    def expected_orig(self, indexing: str) -> list[int]:
        W, S = self.cfg["window"], self.cfg["scored"]
        return list(range(W - S - 1, W - 1)) if indexing == "october" else list(range(W - S, W))

    def cell_ok(self, pid: str, name: str) -> tuple[bool, str]:
        """Present with its checksum, aligned across the scored rows, finite. Values are read only for finiteness."""
        c = self.cell(pid, name)
        if c is None:
            return False, f"{pid}/{name}: absent or checksum mismatch"
        rows, S = c["rows"], self.cfg["scored"]
        if rows.get("orig_pos") != self.expected_orig(c.get("indexing", "fresh")):
            return False, f"{pid}/{name}: rows are not the scored positions"
        for k, v in rows.items():
            if k == "kl":
                if not v or any(len(x) != S for x in v.values()):
                    return False, f"{pid}/{name}: KL rows not aligned"
                if not all(bool(np.isfinite(np.asarray(x, dtype=np.float64)).all()) for x in v.values()):
                    return False, f"{pid}/{name}: a KL value is not finite"
            elif isinstance(v, list) and len(v) != S:
                return False, f"{pid}/{name}: {k} has {len(v)} rows, not {S}"
        fin = c.get("finite", {})
        if False in (fin.get("p"), fin.get("q"), fin.get("kl")):
            return False, f"{pid}/{name}: a path is not finite"
        return True, ""

    def arrays_ok(self, pid: str, names) -> tuple[bool, str]:
        rec = self.record(pid) or {}
        for n in names:
            a = rec.get("arrays", {}).get(n)
            f = self.root / "passes" / pid / a["file"] if a else None
            if a is None or not f.exists() or sha256_file_bytes(f) != a["sha256"]:
                return False, f"{pid}/{n}: array absent or checksum mismatch"
            if a.get("shape") != [self.cfg["scored"], self.cfg["vocab_size"]]:
                return False, f"{pid}/{n}: array shape {a.get('shape')}"
        return True, ""


# --- stage 1: the completion record ---------------------------------------------------------------------------------

def rank_requirements(rank: int, cut: int) -> list[tuple[str, list, list]]:
    """(pass_id, cells, arrays) a rank needs at 768 in session 1 (the plan's line 38; page choice 1)."""
    p = label(rank)
    arm_cells = [f"arm-{a}" for a in ARMS3] + ([f"arm-{s}" for s in SETS] if rank in CORE else [])
    req = [(pass_id("1", "ref", r, p, cut), ["floor"], ["own_cached_logprobs"]) for r in READERS]
    req.append((pass_id("1", "anchor", None, p, cut), ["anchor"], []))
    req += [(pass_id("1", "arms", r, p, cut), arm_cells, []) for r in READERS]
    if rank in EXTENSION:
        req += [(pass_id("1", "ab", r, p, cut), [f"arm-{s}" for s in SETS], []) for r in READERS]
    return req


def rank_status(rec: Records, rank: int) -> dict:
    problems, passes = [], []
    for pid, cells, arrays in rank_requirements(rank, rec.cfg["cut1"]):
        passes.append(pid)
        r = rec.record(pid)
        if r is None:
            problems.append(f"{pid}: not run")
            continue
        if r.get("status") != "done":
            problems.append(f"{pid}: status {r.get('status')}")
            continue
        restore = r.get("restore")
        if r.get("kind") in ("arms", "ab") and not (restore and restore.get("ok")):
            problems.append(f"{pid}: restore not equal")
            continue
        for name in cells:
            ok, why = rec.cell_ok(pid, name)
            if not ok:
                problems.append(why)
        ok, why = rec.arrays_ok(pid, arrays)
        if not ok:
            problems.append(why)
    return {"complete": not problems, "problems": problems, "passes": passes}


def halt_and_stops(rec: Records) -> tuple[dict | None, list]:
    """The halt record's gate and pass, and every stop's cause and note; never a value."""
    halt, stop = rec.root / "halt.json", rec.root / "stop.json"
    h = None
    if halt.exists():
        raw = json.loads(halt.read_text(encoding="utf-8"))
        h = {"gate": raw.get("gate"), "pass_id": raw.get("pass_id"), "session_id": raw.get("session_id")}
    stops = []
    if stop.exists():
        stops = [{"cause": s.get("cause"), "detail": s.get("detail"), "at": s.get("at")}
                 for s in json.loads(stop.read_text(encoding="utf-8"))["stops"]]
    return h, stops


def recorded_cause(rec: Records) -> dict:
    h, stops = halt_and_stops(rec)
    if h:
        return {"cause": "failure", "source": "halt.json", "gate": h["gate"], "pass_id": h["pass_id"]}
    if stops:
        return {"cause": stops[-1]["cause"], "source": "stop.json", "detail": stops[-1]["detail"]}
    return {"cause": "unrecorded", "source": None}


def completion(rec: Records) -> dict:
    ranks = {str(r): rank_status(rec, r) for r in CORE + EXTENSION}
    complete = {r for r in CORE + EXTENSION if ranks[str(r)]["complete"]}
    core_n = sum(r in complete for r in CORE)
    if complete >= set(CORE + EXTENSION):
        sample = list(CORE + EXTENSION)
    elif complete >= set(CORE):
        sample = list(CORE)                           # ranks 13-20 never replace a missing rank 1-12
    else:
        sample = []
    cause = recorded_cause(rec) if len(sample) < 20 else None
    for r in CORE + EXTENSION:
        st = ranks[str(r)]
        if not st["complete"]:
            failed = [p for p in st["problems"] if ": status " in p or "restore not equal" in p]
            st["cause"] = {"cause": "failure", "source": "pass record", "detail": failed[0]} if failed else dict(cause)
    if sample:
        k, p = sign_threshold(len(sample))
        primary = {"ranks": sample, "n": len(sample), "threshold": k, "tail_p": p, "tested": True}
    else:
        primary = {"ranks": [], "n": 0, "threshold": None, "tail_p": None, "tested": False}
    mode = "primary" if sample else ("descriptive" if core_n >= 8 else "shortfall")
    rep = rec.record(pass_id("1", "ref", "instruct", "oct1", rec.cfg["window"] - rec.cfg["scored"] - 1))
    mf = rec.record(pass_id("1", "modelfile", "instruct", "r01", rec.cfg["cut1"]))
    pdir = rec.root / "passes"
    pass_files = sorted(p.parent.name for p in pdir.glob("*/pass.json")) if pdir.exists() else []
    halt, stops = halt_and_stops(rec)
    return {"schema": SCHEMA_COMPLETION, "ranks": ranks, "complete_core": core_n,
            "complete_extension": sum(r in complete for r in EXTENSION),
            "descriptive_extension_ranks": sorted(r for r in complete if r in EXTENSION) if len(sample) < 20 else [],
            "primary_sample": primary, "mode": mode, "fall_cause": cause, "halt": halt, "stops": stops,
            "blocks_finished": {b: (rec.root / "blocks" / f"{b}.json").exists()
                                for b in ("rank1", "ranks2-8", "ranks9-12", "ranks13-20", "union", "s2-768",
                                          "cut256", "cut512")},
            "repair_status": rep.get("status") if rep else None, "modelfile_status": mf.get("status") if mf else None,
            "pass_records_sha256": {pid: rec.record_sha256(pid) for pid in pass_files}}


def write_record(path: Path, obj: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    return sha256_file_bytes(path)


# --- stage 2: the values --------------------------------------------------------------------------------------------

def kl(cell: dict, orient: str) -> np.ndarray:
    return np.asarray(cell["rows"]["kl"][orient], dtype=np.float64)


def median(cell: dict | None, orient: str) -> float | None:
    return None if cell is None else float(np.median(kl(cell, orient)))      # the true median (page choice 6)


class Reader:
    """Stage 2's view of the records."""

    def __init__(self, rec: Records):
        self.rec = rec

    def arm(self, session, kind, reader, rank, cut, arm) -> dict | None:
        return self.rec.cell(pass_id(session, kind, reader, label(rank), cut), f"arm-{arm}")

    def s1(self, reader, rank, cut, arm) -> dict | None:
        """Session 1 at 768: the sets of ranks 13-20 live in their own A/B pass."""
        kind = "ab" if (arm in SETS and rank in EXTENSION) else "arms"
        return self.arm("1", kind, reader, rank, cut, arm)

    def floor(self, session, reader, passage, cut) -> tuple[dict | None, str]:
        pid = pass_id(session, "ref", reader, passage, cut)
        return self.rec.cell(pid, "floor"), pid

    def matching_floor(self, cell: dict, orient: str) -> tuple[dict | None, str | None]:
        """The reader's floor for the same passage and cut; session 2 at 768 has none and reads session 1's."""
        kind, s, p, c = cell["kind"], cell["session"], cell["passage"], cell["cut"]
        if kind == "floor":
            return None, None
        reader = orient.split("||")[0] if kind == "anchor" else cell.get("reader")
        session = "1" if (s == "2" and c == self.rec.cfg["cut1"]) else s
        f, pid = self.floor(session, reader, p, c)
        return (f, pid) if f is not None else (None, None)


def cell_summary(rd: Reader, pid: str, name: str, cell: dict, decode_ids: set) -> dict:
    rows = cell["rows"]
    out = {"pass_id": pid, "cell": name, "kind": cell["kind"], "session": cell["session"], "reader": cell.get("reader"),
           "passage": cell["passage"], "rank": cell.get("rank"), "cut": cell["cut"], "arm": cell.get("arm"),
           "layers": cell.get("layers"), "components": cell.get("components"), "orientations": {}}
    orig = rows["orig_pos"]
    for orient in rows.get("kl", {}):
        v = kl(cell, orient)
        mx = float(v.max())
        o = {"median": float(np.median(v)), "mean": float(v.mean()), "max": mx,
             "max_orig_pos": [int(orig[i]) for i in np.flatnonzero(v == mx)]}
        f, fpid = rd.matching_floor(cell, orient)
        if f is None:
            o["matching_floor"] = None
        else:
            fmax = float(kl(f, PRIMARY_FLOOR).max())
            keep = v <= fmax                                  # flagged: strictly above the floor's maximum
            o.update({"matching_floor": fpid, "floor_max_primary": fmax, "spikes": int((~keep).sum()),
                      "spike_orig_pos": [int(orig[i]) for i in np.flatnonzero(~keep)], "retained": int(keep.sum()),
                      "mean_without_spikes": float(v[keep].mean()) if keep.any() else None,
                      "mean_without_spikes_undefined": not bool(keep.any())})
        out["orientations"][orient] = o
    if "top_token_changed" in rows:
        out["top_token_changed_fraction"] = float(np.mean(rows["top_token_changed"]))
    for k in ("top_p", "top_q"):
        if rows.get(k):
            decode_ids.update(int(t) for t in rows[k])
    return out


def primary_tests(rd: Reader, ranks: list, cut: int, k: int) -> dict:
    out = {}
    for reader in READERS:
        for s in SETS:
            rows = []
            for r in ranks:
                a = median(rd.s1(reader, r, cut, "attention_keys_values"), "own||swapped")
                b = median(rd.s1(reader, r, cut, s), "own||swapped")
                rows.append({"rank": r, "median_attention": a, "median_set": b, "agree": bool(a > b)})   # tie: disagree
            agree = sum(x["agree"] for x in rows)
            out[f"{reader}_reads_{DONOR[reader]}:{s}"] = {"reader": reader, "set": s, "passages": rows, "agree": agree,
                                                          "n": len(ranks), "threshold": k, "passes": agree >= k}
    return out


def secondary(rd: Reader, ranks: list, cut: int, interval: bool = True) -> dict:
    """Page choice 4 on the primary sample; with interval=False, the per-passage log-ratios alone (no pooled
    interval off the primary sample)."""
    out = {}
    for reader in READERS:
        rows, defined = [], []
        for r in ranks:
            lin = median(rd.s1(reader, r, cut, "linear_layers_state"), "own||swapped")
            att = median(rd.s1(reader, r, cut, "attention_keys_values"), "own||swapped")
            ok = all(x is not None and math.isfinite(x) and x > 0 for x in (lin, att))
            rr = math.log(lin / att) if ok else None
            rows.append({"rank": r, "median_linear": lin, "median_attention": att, "log_ratio": rr, "defined": ok})
            if ok:
                defined.append(rr)
        out[reader] = {"passages": rows, "n_undefined": len(ranks) - len(defined)}
        if interval:
            out[reader].update(t_interval(defined))
    return out


def scale_rows(rd: Reader, ranks, cut) -> list:
    """Each swap beside the reader's floor and the Base-Instruct anchor (the plan's lines 38 and 121)."""
    out = []
    for r in ranks:
        anchor = rd.rec.cell(pass_id("1", "anchor", None, label(r), cut), "anchor")
        for reader in READERS:
            f, _ = rd.floor("1", reader, label(r), cut)
            fm = median(f, PRIMARY_FLOOR)
            am = median(anchor, f"{reader}||{DONOR[reader]}")
            row = {"rank": r, "reader": reader, "floor_median": fm, "anchor_median": am, "arms": {}}
            for arm in ARMS3 + SETS:
                c = rd.s1(reader, r, cut, arm)
                m = median(c, "own||swapped")
                row["arms"][arm] = {"median": m, "over_floor": (m / fm) if (m is not None and fm) else None,
                                    "over_anchor": (m / am) if (m is not None and am) else None,
                                    "top_token_changed_fraction": None if c is None else
                                    float(np.mean(c["rows"]["top_token_changed"]))}
            out.append(row)
    return out


PAIRS = {"attention-set_a": ("attention_keys_values", "set_a"), "attention-set_b": ("attention_keys_values", "set_b"),
         "linear-attention": ("linear_layers_state", "attention_keys_values"),
         "whole-attention": ("whole_state", "attention_keys_values"), "whole-linear": ("whole_state", "linear_layers_state")}


def paired(rd: Reader, ranks, cut) -> dict:
    """Paired differences of per-passage medians between arms, session 1 at 768."""
    out = {}
    for reader in READERS:
        for name, (x, y) in PAIRS.items():
            vals = []
            for r in ranks:
                mx = median(rd.s1(reader, r, cut, x), "own||swapped")
                my = median(rd.s1(reader, r, cut, y), "own||swapped")
                if mx is not None and my is not None:
                    vals.append({"rank": r, "difference": mx - my})
            d = [v["difference"] for v in vals]
            out[f"{reader}:{name}"] = {"passages": vals, "n": len(d), "mean": float(np.mean(d)) if d else None,
                                       "median": float(np.median(d)) if d else None}
    return out


def union_growth(rd: Reader, cut) -> list:
    """A -> 14 -> 20 and B -> 14 -> 20 per passage and reader (the plan's line 43)."""
    out = []
    for r in CORE:
        for reader in READERS:
            u = median(rd.arm("1", "union", reader, r, cut, "union_ab"), "own||swapped")
            if u is None:
                continue
            a = median(rd.s1(reader, r, cut, "set_a"), "own||swapped")
            b = median(rd.s1(reader, r, cut, "set_b"), "own||swapped")
            lin = median(rd.s1(reader, r, cut, "linear_layers_state"), "own||swapped")
            out.append({"rank": r, "reader": reader, "set_a": a, "set_b": b, "union_14": u, "linear_20": lin,
                        "a_14_20_increasing": None if None in (a, lin) else bool(a < u < lin),
                        "b_14_20_increasing": None if None in (b, lin) else bool(b < u < lin)})
    return out


def stack_of(cell: dict) -> dict:
    """Device type, runtime versions and card name: a replay is expected exact only within one (the plan's line 46)."""
    ctx = cell.get("context", {})
    return {"device": ctx.get("device"), "runtime": ctx.get("runtime"), "card": (ctx.get("card") or {}).get("name")}


def session2(rd: Reader, cut) -> dict:
    spread, replay = [], []
    flag = False
    for r in CORE:
        for reader in READERS:
            for arm in PARTIAL:
                c1 = rd.s1(reader, r, cut, arm)
                c2 = rd.arm("2", "s2arms", reader, r, cut, arm)
                if c1 is None or c2 is None:
                    continue
                m1, m2 = median(c1, "own||swapped"), median(c2, "own||swapped")
                spread.append({"rank": r, "reader": reader, "arm": arm, "session1": m1, "session2": m2,
                               "abs_difference": abs(m1 - m2), "stack_session1": stack_of(c1),
                               "stack_session2": stack_of(c2)})
            rc = rd.rec.cell(pass_id("2", "s2arms", reader, label(r), cut), "replay")
            c1 = rd.s1(reader, r, cut, "attention_keys_values")
            if rc is None or c1 is None:
                continue
            rows = rc["rows"]
            same = stack_of(rc) == stack_of(c1)
            eq = {k: int(sum(rows[k])) for k in ("own_hash_equal", "swap_hash_equal", "own_top_equal", "swap_top_equal",
                                                  "kl_equal") if k in rows}
            mismatch = any(v != len(rows["orig_pos"]) for v in eq.values())
            flag |= same and mismatch
            replay.append({"rank": r, "reader": reader, "same_stack": same, "rows": len(rows["orig_pos"]), **eq,
                           "mismatch": mismatch, "stack_session1": stack_of(c1), "stack_session2": stack_of(rc)})
    return {"spread": spread, "replay": replay, "determinism_failure_flag": flag,
            "flag_applies_to": "every session-2 cell, later cuts included" if flag else None}


def cuts(rd: Reader, s2: dict, cut1: int, cuts2) -> list:
    """Each shorter cut's partial arms against both 768 readings, unresolved within the paired spread (line 51)."""
    sp = {(x["rank"], x["reader"], x["arm"]): x for x in s2["spread"]}
    out = []
    for c in cuts2:
        if c == cut1:
            continue
        for r in CORE:
            for reader in READERS:
                for arm in PARTIAL:
                    cc = rd.arm("2", "arms", reader, r, c, arm)
                    if cc is None:
                        continue
                    m = median(cc, "own||swapped")
                    ref = sp.get((r, reader, arm))
                    row = {"cut": c, "rank": r, "reader": reader, "arm": arm, "median": m, "stack": stack_of(cc)}
                    if ref:
                        d1, d2 = m - ref["session1"], m - ref["session2"]
                        row.update({"minus_session1_768": d1, "minus_session2_768": d2, "spread": ref["abs_difference"],
                                    "unresolved_vs_session1": abs(d1) <= ref["abs_difference"],
                                    "unresolved_vs_session2": abs(d2) <= ref["abs_difference"]})
                    out.append(row)
    return out


def repair(rd: Reader, cfg) -> dict:
    """The October floor repaired: both orientations at the original spike position (the plan's line 35)."""
    pid = pass_id("1", "ref", "instruct", "oct1", cfg["window"] - cfg["scored"] - 1)
    r = rd.rec.record(pid)
    if not r or r.get("status") != "done":
        return {"pass_id": pid, "status": r.get("status") if r else None, "reason": r.get("reason") if r else "not run"}
    c = rd.rec.cell(pid, "floor")
    if c is None:
        return {"pass_id": pid, "status": "done", "reason": "the floor cell is absent or fails its checksum"}
    orig = c["rows"]["orig_pos"]
    i = orig.index(cfg["spike_orig_pos"]) if cfg["spike_orig_pos"] in orig else None
    out = {"status": "done", "pass_id": pid, "spike_orig_pos": cfg["spike_orig_pos"], "orientations": {},
           "matching_floor": None}
    for orient in c["rows"]["kl"]:
        v = kl(c, orient)
        mx = float(v.max())
        out["orientations"][orient] = {"median": float(np.median(v)), "mean": float(v.mean()), "max": mx,
                                       "max_orig_pos": [int(orig[j]) for j in np.flatnonzero(v == mx)],
                                       "at_spike_orig_pos": None if i is None else float(v[i])}
    return out


def modelfile_gates_hold(r: dict) -> bool:
    """The tool writes the model-file pass `done` whatever its own gates say (a failed check is recorded, never a halt):
    its values are read only when both its alignment and finite gates are true."""
    g = r.get("gates") or {}
    return g.get("alignment") is True and g.get("finite") is True


def modelfile(rd: Reader, cut) -> dict:
    pid = pass_id("1", "modelfile", "instruct", "r01", cut)
    r = rd.rec.record(pid)
    if not r:
        return {"pass_id": pid, "status": None}
    if r.get("status") != "done":
        return {"pass_id": pid, "status": r.get("status"), "error": r.get("error"), "elapsed_s": r.get("elapsed_s")}
    gates = r.get("gates") or {}
    if not modelfile_gates_hold(r):
        return {"pass_id": pid, "status": "done", "gates": gates,
                "reason": "its alignment or finite gate failed or is absent: no value is read"}
    c = rd.rec.cell(pid, "modelfile")
    if c is None:
        return {"pass_id": pid, "status": "done", "gates": gates, "reason": "the cell is absent or fails its checksum"}
    v = kl(c, "pinned||own_file")
    return {"pass_id": pid, "status": "done", "gates": gates, "median": float(np.median(v)), "max": float(v.max()),
            "top_token_changed_fraction": float(np.mean(c["rows"]["top_token_changed"])), "timings": r.get("timings"),
            "own_file_model_code_sha256": c.get("own_file_model_code_sha256"),
            "own_file_model_code_pinned": c.get("own_file_model_code_pinned")}


def load_tokenizer(tokenizer_dir: Path, cfg) -> tuple[dict, dict]:
    """The pinned `tiktoken.model` (one "base64 rank" per line) and `tokenizer_config.json`, refused off their pins."""
    tik, tcfg = Path(tokenizer_dir) / "tiktoken.model", Path(tokenizer_dir) / "tokenizer_config.json"
    for f, want in ((tik, cfg["tokenizer_sha256"]), (tcfg, cfg["tokenizer_config_sha256"])):
        if not f.exists() or sha256_file_bytes(f) != want:
            raise Refusal(f"{f.name} is absent or does not hash to its pin")
    ranks = {}
    for line in tik.read_bytes().splitlines():
        if line.strip():
            tok, rank = line.split()
            ranks[int(rank)] = base64.b64decode(tok)
    return ranks, json.loads(tcfg.read_text(encoding="utf-8")).get("added_tokens_decoder", {})


def decode_table(ids, tokenizer_dir: Path, cfg, tokenizer=None) -> dict:
    """Each ID alone to its bytes (hex) and their UTF-8 text with escapes; a special ID to its name or `<id:N>`."""
    ranks, added = tokenizer or load_tokenizer(tokenizer_dir, cfg)
    out = {}
    for i in sorted(ids):
        if i in ranks:
            b = ranks[i]
            out[str(i)] = {"hex": b.hex(), "text": b.decode("utf-8", errors="backslashreplace"), "special": False}
        else:
            out[str(i)] = {"hex": None, "text": added.get(str(i), {}).get("content", f"<id:{i}>"), "special": True}
    return out


def across(cells: list) -> list:
    """Equal passage weight: per (session, cut, kind, arm, reader, orientation), the per-passage medians."""
    groups: dict = {}
    for c in cells:
        if c["passage"] in ("oct0", "oct1") or c["kind"] in ("modelfile", "replay"):
            continue
        for o, v in c["orientations"].items():
            key = (c["session"], c["cut"], c["kind"], c.get("arm") or "", c.get("reader") or "", o)
            groups.setdefault(key, []).append((c["passage"], v["median"]))
    out = []
    for (s, cut, kind, arm, reader, o), vals in sorted(groups.items()):
        m = [v for _, v in vals]
        out.append({"session": s, "cut": cut, "kind": kind, "arm": arm or None, "reader": reader or None,
                    "orientation": o, "n_passages": len(m), "mean_of_medians": float(np.mean(m)),
                    "median_of_medians": float(np.median(m)), "per_passage": dict(vals)})
    return out


def expected_after_768(cfg) -> list[str]:
    """The passes the plan runs beyond the 768 ranks (whose gaps the completion record lists): the repair and the
    model-file check, the union, session 2 at 768 and the two cuts, on ranks 1-12."""
    c1 = cfg["cut1"]
    out = [pass_id("1", "ref", "instruct", "oct1", cfg["window"] - cfg["scored"] - 1),
           pass_id("1", "modelfile", "instruct", "r01", c1)]
    for r in CORE:
        p = label(r)
        out += [pass_id("1", "union", rd, p, c1) for rd in READERS]
        out += [pass_id("2", "s2write", rd, p, c1) for rd in READERS] + [pass_id("2", "anchor", None, p, c1)]
        out += [pass_id("2", "s2arms", rd, p, c1) for rd in READERS]
        for c in cfg["cuts2"]:
            if c != c1:
                out += [pass_id("2", "ref", rd, p, c) for rd in READERS] + [pass_id("2", "anchor", None, p, c)]
                out += [pass_id("2", "arms", rd, p, c) for rd in READERS]
    return out


def results(rec: Records, completion_path: Path, completion_sha256: str, tokenizer_dir: Path) -> dict:
    tokenizer = load_tokenizer(tokenizer_dir, rec.cfg)            # a wrong directory is refused before anything else
    got = sha256_file_bytes(completion_path)
    if got != completion_sha256:
        raise Refusal(f"the completion record hashes to {got}, not the {completion_sha256} given")
    stored = json.loads(Path(completion_path).read_text(encoding="utf-8"))
    if stored != json.loads(json.dumps(completion(rec))):
        raise Refusal("the records on disk no longer give the stored completion record")
    cfg, rd, cut = rec.cfg, Reader(rec), rec.cfg["cut1"]
    prim = stored["primary_sample"]
    complete = sorted(int(r) for r, st in stored["ranks"].items() if st["complete"])
    decode_ids: set = set()
    cells, gaps = [], []
    for pid in expected_after_768(cfg):
        if pid not in stored["pass_records_sha256"]:
            gaps.append({"pass_id": pid, "gap": "not run"})
    for pid in sorted(stored["pass_records_sha256"]):
        r = rec.record(pid)
        if r.get("status") != "done":
            why = r.get("reason") or r.get("error")
            gaps.append({"pass_id": pid, "gap": f"status {r.get('status')}", "reason": why[:300] if why else None})
            continue
        if r.get("kind") == "modelfile" and not modelfile_gates_hold(r):
            gaps.append({"pass_id": pid, "gap": "gates failed or absent", "gates": r.get("gates") or {}})
            continue
        for name in sorted(r.get("cells", {})):
            c = rec.cell(pid, name)
            if c is None:
                gaps.append({"pass_id": pid, "cell": name, "gap": "absent or checksum mismatch"})
            else:
                cells.append(cell_summary(rd, pid, name, c, decode_ids))
    out = {"schema": SCHEMA_SUMMARY, "completion_sha256": completion_sha256, "config_sha256": sha256_file_bytes(cfg["path"]),
           "mode": stored["mode"], "primary_sample": prim, "primary_floor_orientation": PRIMARY_FLOOR,
           "incomplete_ranks": {r: st["problems"] for r, st in stored["ranks"].items() if not st["complete"]},
           "gaps": gaps}
    if prim["tested"]:
        tests = primary_tests(rd, prim["ranks"], cut, prim["threshold"])
        out["primary"] = {"tested": True, "tests": tests, "all_four_pass": all(t["passes"] for t in tests.values()),
                          "direction": "median KL with the attention layers swapped > median KL with the set swapped; "
                                       "a tie is a disagreement"}
        out["secondary"] = secondary(rd, prim["ranks"], cut)
    else:
        out["primary"] = {"tested": False, "reason": "ranks 1-12 are not all complete (the plan's line 40)"}
        out["secondary"] = None
    out["log_ratios_every_complete_passage"] = secondary(rd, complete, cut, interval=False)
    out["scale"] = scale_rows(rd, complete, cut)
    out["paired"] = paired(rd, complete, cut)
    out["union_growth"] = union_growth(rd, cut)
    s2 = session2(rd, cut)
    out["session2"] = s2
    out["cuts"] = cuts(rd, s2, cut, cfg["cuts2"])
    if s2["determinism_failure_flag"]:                # the plan's line 46: every session-2 cell, later cuts included
        for c in cells:
            if c["session"] == "2":
                c["determinism_failure_flag"] = True
        for row in out["cuts"]:
            row["determinism_failure_flag"] = True
    out["repair"] = repair(rd, cfg)
    out["modelfile"] = modelfile(rd, cut)
    out["cells"] = cells
    out["across_passages"] = across(cells)
    out["decode"] = decode_table(decode_ids, tokenizer_dir, cfg, tokenizer)
    return out


# --- commands -------------------------------------------------------------------------------------------------------

def _results_dir(cfg, a) -> Path:
    return Path(a.results) if a.results else REPO_ROOT / cfg["results_dir"]


def cmd_complete(a) -> int:
    cfg = load_config(Path(a.config))
    rec = Records(_results_dir(cfg, a), cfg)
    c = completion(rec)
    out = Path(a.out) if a.out else rec.root / "completion.json"
    sha = write_record(out, c)
    p = c["primary_sample"]
    fall = c["fall_cause"]["cause"] if c["fall_cause"] else "none"
    print(f"KIMI_COMPLETE complete_core={c['complete_core']} complete_extension={c['complete_extension']} "
          f"primary_tested={p['tested']} primary_n={p['n']} mode={c['mode']} fall_cause={fall} "
          f"halt={c['halt'] is not None} stops={len(c['stops'])} "
          f"incomplete={sum(not s['complete'] for s in c['ranks'].values())} record_sha256={sha}")
    return 0


def cmd_results(a) -> int:
    cfg = load_config(Path(a.config))
    rec = Records(_results_dir(cfg, a), cfg)
    r = results(rec, Path(a.completion), a.completion_sha256, Path(a.tokenizer_dir))
    out = Path(a.out) if a.out else rec.root / "summary.json"
    sha = write_record(out, r)
    if r["primary"]["tested"]:
        for name, t in r["primary"]["tests"].items():
            print(f"{name}: {t['agree']} of {t['n']} agree, threshold {t['threshold']}: {'PASS' if t['passes'] else 'FAIL'}")
        print(f"all four pass: {r['primary']['all_four_pass']}")
    else:
        print("no primary test:", r["primary"]["reason"])
    print(f"wrote {out} sha256 {sha}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="the Kimi Linear sitting's read-out: complete, then results")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("complete", cmd_complete), ("results", cmd_results)):
        p = sub.add_parser(name)
        p.add_argument("--config", default=str(REPO_ROOT / "config" / "kimi_sitting.toml"))
        p.add_argument("--results", default=None)
        p.add_argument("--out", default=None)
        if name == "results":
            p.add_argument("--completion", required=True)
            p.add_argument("--completion-sha256", required=True)
            p.add_argument("--tokenizer-dir", required=True)
        p.set_defaults(fn=fn)
    a = ap.parse_args(argv)
    try:
        return a.fn(a)
    except Refusal as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
