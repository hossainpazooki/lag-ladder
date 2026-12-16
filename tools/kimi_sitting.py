"""The Kimi Linear sitting (design §16; registered by 0045's page, built by 0046): reference passes, per-layer state
swaps, the restore gate and the blinded records, on one GPU.

Run with the pod's interpreter (torch 2.8.0+cu128, transformers 4.57.1, flash-linear-attention 0.4.0, flash-attn
2.8.3.post2, numpy). Imports nothing from `lag_ladder` or the instrument. It reuses `tools/score_hybrid.py`, unchanged,
for the model load, the cache class, the `hybrid-dump-v1` snapshot layout and its checksums; torch, transformers and
fla are imported inside the functions that need them, so everything here but the model runs offline against
`tests/fake_kimi.py` through the same backend seam (`TorchBackend` here, `FakeBackend` in the tests).

    python tools/kimi_sitting.py check --config config/kimi_sitting.toml [--pod --base DIR --instruct DIR --instruct-owncode DIR]
    python tools/kimi_sitting.py plan  --config config/kimi_sitting.toml
    python tools/kimi_sitting.py run   --config config/kimi_sitting.toml --session {smoke,1,2} --blocks B[,B...] --out DIR \
        --base DIR --instruct DIR --instruct-owncode DIR --october-tokens FILE.npy [--rerun-all]
    python tools/kimi_sitting.py stop  --out DIR --cause {time,failure} --detail TEXT
    python tools/kimi_sitting.py modelfile ...   # the model-file check's subprocess; the driver calls it

Indexing (0046). A fresh passage is 1,024 manifest tokens, numbered 0..1023. At cut c the prefix is tokens
768-c..767 (local 0..c-1), prefilled into a fresh empty cache; the continuation input is tokens 768..1023 (row j feeds
768+j and predicts 769+j); the full read is one forward over 768-c..1023 with no cache, rows local c..c+255. The
October repair keeps October's indexing: 767 cached tokens, continuation input 767..1022, one forward over 0..1022.

Predictions are the float32 logits the model returns. A row's hash is the sha256 of its 4V bytes (C order,
little-endian). KL is natural-log, in float64, KL(P || Q) = sum softmax(P) (log softmax P - log softmax Q). The top
token is the argmax of the float32 logits, the lowest index on a tie. Stored arrays are float32 log-probabilities
computed in float64.

Blinding (the plan's line 3): every event line this tool prints goes through `Printer`, which accepts only presence, alignment,
finiteness, restore equality, checksums, counts, elapsed time and peak memory. KL values and top tokens are written
to the cell files and never printed.

Records, under --out: `sessions/<session>-<id>.json` per process; `passes/<pass_id>/` with `pass.json` written last
by an atomic rename (its presence is the pass's completion), the cell files and the arrays it names;
`snapshots/<session>/<reader>/<passage>/c<cut>/` in `hybrid-dump-v1`; `blocks/<block>.json` when a block finishes;
`halt.json` when a gate fails; `stop.json` when the operator stops the sitting.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
import tomllib
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def _load_score_hybrid():
    if "score_hybrid" in sys.modules:
        return sys.modules["score_hybrid"]
    spec = importlib.util.spec_from_file_location("score_hybrid", HERE / "score_hybrid.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["score_hybrid"] = mod          # its dataclass resolves annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


sh = _load_score_hybrid()

SCHEMA_PASS, SCHEMA_CELL, SCHEMA_SESSION = "kimi-pass-v1", "kimi-cell-v1", "kimi-session-v1"
READERS = ("base", "instruct")
DONOR = {"base": "instruct", "instruct": "base"}
MLA, KDA = sh.MLA, sh.KDA

# what 0045 registered; `check` refuses anything else
REGISTERED_PASSAGES_SHA256 = "4df3c440099dbbf2a757bf203078595822cca91c4b686b1a486e27e7554fad49"
REGISTERED_PAGE_SHA256 = "a1ffb4c57c40ace276c2339e6b45104fc80034b4a9242f1981cbf7386ad0b1f0"
REGISTERED_GEOMETRY = {"window": 1024, "scored": 256, "cut_session1": 768, "cuts_session2": (768, 256, 512)}

ARMS3 = ("attention_keys_values", "linear_layers_state", "whole_state")
ARMS5 = ARMS3 + ("set_a", "set_b")
AB = ("set_a", "set_b")
WHOLE_VS = ("attention_keys_values", "linear_layers_state")

# the stop boundaries of the plan's line 82, in order, with the session each belongs to
BLOCKS = ("smoke", "rank1", "ranks2-8", "ranks9-12", "ranks13-20", "union", "s2-768", "cut256", "cut512")
SESSION_BLOCKS = {"smoke": ("smoke",), "1": ("rank1", "ranks2-8", "ranks9-12", "ranks13-20", "union"),
                  "2": ("s2-768", "cut256", "cut512")}
BLOCK_RANKS = {"rank1": (1,), "ranks2-8": tuple(range(2, 9)), "ranks9-12": tuple(range(9, 13)),
               "ranks13-20": tuple(range(13, 21)), "union": tuple(range(1, 13)), "s2-768": tuple(range(1, 13)),
               "cut256": tuple(range(1, 13)), "cut512": tuple(range(1, 13))}


class GateFailure(Exception):
    def __init__(self, gate: str, pass_id: str, detail: str):
        super().__init__(f"{gate} gate failed in {pass_id}: {detail}")
        self.gate, self.pass_id, self.detail = gate, pass_id, detail


# --- printing (blinded) -----------------------------------------------------------------------------------------

class Printer:
    """The only way this tool writes a line. Fields outside the allow-list, and floats anywhere but elapsed time,
    are refused: no KL value, top token or arm comparison reaches stdout or a log."""
    ALLOWED = {"pass_id", "kind", "reader", "donor", "passage", "rank", "cut", "session", "session_id", "block",
               "blocks", "ok", "gate", "rows", "equal", "files", "sha256", "seconds", "elapsed_s", "peak_gpu_bytes",
               "load_id", "ckpt", "path", "count", "status", "error", "detail", "loads", "n", "problems", "cause",
               "finite", "aligned", "state_files", "restore", "model_code_sha256", "name"}
    FLOATS = {"seconds", "elapsed_s"}

    def __init__(self, stream=None):
        self.stream = stream if stream is not None else sys.stdout
        self.lines: list[str] = []

    def event(self, name: str, /, **fields) -> None:
        parts = [f"KIMI {name}"]
        for k, v in fields.items():
            if k not in self.ALLOWED:
                raise ValueError(f"Printer refuses field {k!r}")
            if isinstance(v, (float, np.floating)) and k not in self.FLOATS:
                raise ValueError(f"Printer refuses a float in {k!r}")
            if isinstance(v, (list, tuple, dict)) and k not in ("blocks", "problems", "files"):
                raise ValueError(f"Printer refuses a collection in {k!r}")
            if isinstance(v, (float, np.floating)):
                v = f"{float(v):.1f}"
            parts.append(f"{k}={v}")
        line = " ".join(parts)
        self.lines.append(line)
        print(line, file=self.stream, flush=True)


# --- config and passages ----------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Geometry:
    window: int = 1024
    scored: int = 256
    cut_session1: int = 768
    cuts_session2: tuple = (768, 256, 512)

    def cut_for(self, block: str) -> int:
        if block in SESSION_BLOCKS["smoke"] + SESSION_BLOCKS["1"]:
            return self.cut_session1
        return self.cuts_session2[SESSION_BLOCKS["2"].index(block)]


@dataclass(frozen=True)
class SittingConfig:
    path: Path
    raw: dict
    registered_by: str
    page: str
    page_sha256: str
    passages: str
    passages_sha256: str
    plan_sha256: str
    revisions: dict
    config_sha256: dict
    modeling_sha256: dict
    tokenizer_sha256: str
    tokenizer_config_sha256: str
    vocab_size: int
    stack: dict
    card_name: str
    card_count: int
    full_attn_layers_1based: tuple
    attention: tuple
    set_a: tuple
    set_b: tuple
    geometry: Geometry
    repair: dict
    smoke: dict
    modelfile_timeout_s: int

    @property
    def linear(self) -> tuple:
        n = self.geometry_layers
        return tuple(i for i in range(n) if i not in self.attention)

    @property
    def geometry_layers(self) -> int:
        return int(self.raw["layers"]["num_hidden_layers"])

    def arm_layers(self) -> dict:
        n = self.geometry_layers
        union = tuple(sorted(set(self.set_a) | set(self.set_b)))
        return {"attention_keys_values": self.attention, "linear_layers_state": self.linear,
                "whole_state": tuple(range(n)), "set_a": self.set_a, "set_b": self.set_b, "union_ab": union}


def _hex64(s, where: str) -> str:
    s = str(s)
    if len(s) != 64 or any(c not in "0123456789abcdef" for c in s):
        raise ValueError(f"{where} must be a 64-hex sha256 (a *_PENDING pin is refused): {s!r}")
    return s


def load_config(path: Path) -> SittingConfig:
    path = Path(path)
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    s, ck, st, ly, geo, rp, sm = (raw[k] for k in ("sitting", "checkpoints", "stack", "layers", "geometry",
                                                   "repair", "smoke"))
    reg = str(s.get("registered_by", ""))
    if reg and not (len(reg) == 4 and reg.isdigit()):
        raise ValueError(f"{path.name} [sitting] registered_by must be a four-digit ledger entry or empty")
    return SittingConfig(
        path=path, raw=raw, registered_by=reg,
        page=str(s["page"]), page_sha256=_hex64(s["page_sha256"], "page_sha256"),
        passages=str(s["passages"]), passages_sha256=_hex64(s["passages_sha256"], "passages_sha256"),
        plan_sha256=_hex64(s["plan_sha256"], "plan_sha256"),
        revisions={"base": str(ck["base_revision"]), "instruct": str(ck["instruct_revision"])},
        config_sha256={"base": _hex64(ck["base_config_sha256"], "base_config_sha256"),
                       "instruct": _hex64(ck["instruct_config_sha256"], "instruct_config_sha256")},
        modeling_sha256={"base": _hex64(ck["base_modeling_sha256"], "base_modeling_sha256"),
                         "instruct": _hex64(ck["instruct_modeling_sha256"], "instruct_modeling_sha256")},
        tokenizer_sha256=_hex64(ck["tokenizer_sha256"], "tokenizer_sha256"),
        tokenizer_config_sha256=_hex64(ck["tokenizer_config_sha256"], "tokenizer_config_sha256"),
        vocab_size=int(ck["vocab_size"]),
        stack={k: str(v) for k, v in st.items() if k not in ("card_name", "card_count")},
        card_name=str(st["card_name"]), card_count=int(st["card_count"]),
        full_attn_layers_1based=tuple(int(i) for i in ly["full_attn_layers_1based"]),
        attention=tuple(int(i) for i in ly["attention"]), set_a=tuple(int(i) for i in ly["set_a"]),
        set_b=tuple(int(i) for i in ly["set_b"]),
        geometry=Geometry(int(geo["window"]), int(geo["scored"]), int(geo["cut_session1"]),
                          tuple(int(c) for c in geo["cuts_session2"])),
        repair={"tokens_npy_sha256": _hex64(rp["tokens_npy_sha256"], "repair tokens_npy_sha256"),
                "row": int(rp["row"]), "row_sha256": _hex64(rp["row_sha256"], "repair row_sha256"),
                "spike_orig_pos": int(rp["spike_orig_pos"])},
        smoke={"row": int(sm["row"]), "row_sha256": _hex64(sm["row_sha256"], "smoke row_sha256")},
        modelfile_timeout_s=int(raw["modelfile"]["timeout_s"]),
    )


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    """The same digest as `score_hybrid.sha256_file`, without its 16 MiB read per call (cells are small)."""
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_passages(path: Path, want_sha256: str, window: int) -> list[dict]:
    """The frozen list, checked by its file sha256 and each passage's token hash (int32 little-endian bytes)."""
    path = Path(path)
    got = sha256_file(path)
    if got != want_sha256:
        raise ValueError(f"{path.name}: sha256 {got[:12]} is not the configured {want_sha256[:12]}")
    d = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for p in d["passages"]:
        ids = np.asarray(p["token_ids"], dtype=np.int64)
        if ids.shape != (window,):
            raise ValueError(f"rank {p['rank']}: {ids.shape[0]} tokens, not {window}")
        if sha256_bytes(np.asarray(ids, dtype="<i4").tobytes()) != p["token_ids_sha256"]:
            raise ValueError(f"rank {p['rank']}: token ids do not hash to token_ids_sha256")
        out.append({"rank": int(p["rank"]), "id": str(p["id"]), "label": f"r{int(p['rank']):02d}", "tokens": ids})
    if [p["rank"] for p in out] != list(range(1, len(out) + 1)):
        raise ValueError("passage ranks are not 1..N in order")
    return out


def october_row(path: Path, cfg: SittingConfig, row: int, row_sha256: str) -> np.ndarray:
    """One row of October's tokens.npy, checked by the file's sha256 and the row's (int64 little-endian)."""
    path = Path(path)
    if sha256_file(path) != cfg.repair["tokens_npy_sha256"]:
        raise ValueError(f"{path.name}: sha256 is not the configured October tokens file")
    a = np.load(path)
    if a.ndim != 2 or a.shape[1] < cfg.geometry.window or not (0 <= row < a.shape[0]):
        raise ValueError(f"{path.name}: shape {a.shape} has no row {row} of {cfg.geometry.window}")
    r = np.asarray(a[row], dtype="<i8")
    if sha256_bytes(r.tobytes()) != row_sha256:
        raise ValueError(f"{path.name}: row {row} does not hash to the configured sha256")
    return r[: cfg.geometry.window].astype(np.int64)


# --- indexing ---------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Idx:
    kind: str                 # "fresh" | "october"
    cut: int
    prefix: np.ndarray
    cont: np.ndarray
    full: np.ndarray
    full_start: int
    orig_pos: np.ndarray      # the original position of the token each scored row feeds
    local_pos: np.ndarray
    prefix_span: tuple        # original positions, inclusive


def fresh_indexing(tokens, cut: int, geo: Geometry) -> Idx:
    tokens = np.asarray(tokens, dtype=np.int64)
    W, S = geo.window, geo.scored
    end = W - S                                   # 768: the last prefix token is end-1
    if tokens.shape != (W,) or not (0 < cut <= end):
        raise ValueError(f"cut {cut} on {tokens.shape} tokens does not fit window {W}, scored {S}")
    start = end - cut
    return Idx(kind="fresh", cut=cut, prefix=tokens[start:end], cont=tokens[end:W], full=tokens[start:W],
               full_start=cut, orig_pos=np.arange(end, W), local_pos=np.arange(cut, cut + S),
               prefix_span=(start, end - 1))


def october_indexing(tokens, geo: Geometry) -> Idx:
    tokens = np.asarray(tokens, dtype=np.int64)
    W, S = geo.window, geo.scored
    cached = W - S - 1                            # 767
    if tokens.shape != (W,):
        raise ValueError(f"October row has {tokens.shape} tokens, not {W}")
    return Idx(kind="october", cut=cached, prefix=tokens[:cached], cont=tokens[cached:W - 1], full=tokens[:W - 1],
               full_start=cached, orig_pos=np.arange(cached, W - 1), local_pos=np.arange(cached, W - 1),
               prefix_span=(0, cached - 1))


# --- rows -------------------------------------------------------------------------------------------------------

def row_hashes(logits32: np.ndarray) -> list[str]:
    a = np.ascontiguousarray(np.asarray(logits32), dtype="<f4")
    return [sha256_bytes(a[i].tobytes()) for i in range(a.shape[0])]


def log_softmax64(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))


def kl_rows(lp_p: np.ndarray, lp_q: np.ndarray) -> np.ndarray:
    return (np.exp(lp_p) * (lp_p - lp_q)).sum(axis=-1)


def top_tokens(logits32) -> list[int]:
    return [int(t) for t in np.asarray(logits32).argmax(axis=-1)]      # argmax returns the lowest index on a tie


@dataclass
class PathOut:
    """One path's predictions over the scored rows: hashes always; log-probs and top tokens unless blind."""
    hashes: list
    finite: bool
    shape: tuple
    lp: np.ndarray | None = None
    top: list | None = None


def make_path(logits32, blind: bool) -> PathOut:
    a = np.asarray(logits32)
    if a.dtype != np.float32:
        raise TypeError(f"predictions must be the float32 logits, got {a.dtype}")
    fin = bool(np.isfinite(a).all())
    return PathOut(hashes=row_hashes(a), finite=fin, shape=tuple(a.shape), lp=log_softmax64(a),
                   top=None if blind else top_tokens(a))


def path_from_logprobs(lp32: np.ndarray, top: list | None, hashes: list | None) -> PathOut:
    """A path read back from a stored float32 log-prob array, renormalized in float64."""
    a = np.asarray(lp32)
    return PathOut(hashes=list(hashes or []), finite=bool(np.isfinite(a).all()), shape=tuple(a.shape),
                   lp=log_softmax64(a), top=top)


def comparison_rows(idx: Idx, p: PathOut, q: PathOut, orientations, blind: bool) -> tuple[dict, bool]:
    """Rows of one comparison; `orientations` is [(label, "pq"|"qp"), ...]. Returns (rows, kl_finite)."""
    rows = {"orig_pos": [int(i) for i in idx.orig_pos], "local_pos": [int(i) for i in idx.local_pos],
            "input_token": [int(t) for t in idx.cont], "hash_p": p.hashes, "hash_q": q.hashes}
    kl_fin = True
    if not blind:
        kl = {}
        for label, order in orientations:
            a, b = (p, q) if order == "pq" else (q, p)
            v = kl_rows(a.lp, b.lp)
            kl_fin &= bool(np.isfinite(v).all())
            kl[label] = [float(x) for x in v]
        rows["kl"] = kl
        rows["top_p"], rows["top_q"] = p.top, q.top
        rows["top_token_changed"] = [bool(a != b) for a, b in zip(p.top, q.top)]
    return rows, kl_fin


# --- per-layer composition --------------------------------------------------------------------------------------

def compose_layers(own, donor, swap_layers, layer_types):
    """A Dump whose layer i comes from `donor` when i is in `swap_layers` and from `own` otherwise: K/V on an
    attention layer, the recurrent state and the three conv windows together on a linear layer."""
    swap = set(int(i) for i in swap_layers)
    if own.meta["prefix_len"] != donor.meta["prefix_len"] or own.meta["layer_types"] != donor.meta["layer_types"]:
        raise ValueError("own and donor snapshots differ in prefix_len or layer_types")
    for key in ("mla", "kda"):
        a = {k: v for k, v in own.meta[key].items() if k != "layers"}
        b = {k: v for k, v in donor.meta[key].items() if k != "layers"}
        if a != b:
            raise ValueError(f"own and donor {key} shapes differ: {a} vs {b}")
    if not swap <= set(range(len(layer_types))):
        raise ValueError(f"swap layers {sorted(swap)} outside 0..{len(layer_types) - 1}")
    out = sh.Dump(meta=own.meta)
    for i, t in enumerate(layer_types):
        src = donor if i in swap else own
        if t == MLA:
            out.mla[i] = src.mla[i]
        else:
            out.kda[i] = src.kda[i]
    return out


def cache_from_dump(dump, backend):
    lists = sh.lists_from_arrays(dump, backend.from_numpy)
    return sh._fill(backend.new_cache(), lists)


# --- the plan ---------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Step:
    op: str                   # "load" | "pass" | "modelfile"
    reader: str | None = None
    kind: str | None = None   # ref | arms | ab | union | s2write | s2arms | anchor | modelfile
    passage: str | None = None
    rank: int | None = None
    cut: int | None = None
    session: str | None = None
    block: str | None = None
    indexing: str = "fresh"
    arms: tuple = ()
    blind: bool = False
    store_full_read: bool = False
    snapshot: bool = True

    @property
    def pass_id(self) -> str:
        who = self.reader or "pair"
        return f"{self.session}.{self.kind}.{who}.{self.passage}.c{self.cut}"


def plan_block(block: str, geo: Geometry, ranks: dict | None = None) -> list[Step]:
    """The steps of one block. `ranks` overrides BLOCK_RANKS (tests only; the sitting runs the registered ranks)."""
    if block not in BLOCKS:
        raise ValueError(f"unknown block {block!r}")
    cut = geo.cut_for(block)
    if block == "smoke":
        s, p = "smoke", dict(passage="oct0", rank=None, cut=cut, session="smoke", block=block, blind=True)
        return [Step("load", "base"), Step("pass", "base", "ref", **p),
                Step("load", "instruct"), Step("pass", "instruct", "ref", **p),
                Step("pass", "instruct", "arms", arms=ARMS5, **p),
                Step("load", "base"), Step("pass", "base", "arms", arms=ARMS5, **p)]
    ranks = (ranks or BLOCK_RANKS)[block]
    session = "1" if block in SESSION_BLOCKS["1"] else "2"

    def P(r):
        return dict(passage=f"r{r:02d}", rank=r, cut=cut, session=session, block=block)

    steps: list[Step] = []
    if block == "union":
        for rd in ("base", "instruct"):
            steps.append(Step("load", rd))
            steps += [Step("pass", rd, "union", arms=("union_ab",), **P(r)) for r in ranks]
        return steps
    if block == "s2-768":
        steps.append(Step("load", "base"))
        steps += [Step("pass", "base", "s2write", **P(r)) for r in ranks]
        steps.append(Step("load", "instruct"))
        steps += [Step("pass", "instruct", "s2write", **P(r)) for r in ranks]
        steps += [Step("pass", None, "anchor", snapshot=False, **P(r)) for r in ranks]
        steps += [Step("pass", "instruct", "s2arms", arms=WHOLE_VS, **P(r)) for r in ranks]
        steps.append(Step("load", "base"))
        steps += [Step("pass", "base", "s2arms", arms=WHOLE_VS, **P(r)) for r in ranks]
        return steps
    # a reference-and-arms block: rank1, ranks2-8, ranks9-12, ranks13-20, cut256, cut512
    if block in ("rank1", "ranks2-8", "ranks9-12"):
        arms, ab = ARMS5, False
    elif block == "ranks13-20":
        arms, ab = ARMS3, True
    else:
        arms, ab = ARMS3, False
    steps.append(Step("load", "base"))
    steps += [Step("pass", "base", "ref", **P(r)) for r in ranks]
    steps.append(Step("load", "instruct"))
    steps += [Step("pass", "instruct", "ref", store_full_read=(block == "rank1" and r == 1), **P(r)) for r in ranks]
    if block == "rank1":
        steps.append(Step("pass", "instruct", "ref", passage="oct1", rank=None, cut=geo.window - geo.scored - 1,
                          session=session, block=block, indexing="october", snapshot=False))
    steps += [Step("pass", None, "anchor", snapshot=False, **P(r)) for r in ranks]
    for rd in ("instruct", "base"):
        if rd == "base":
            steps.append(Step("load", "base"))
        steps += [Step("pass", rd, "arms", arms=arms, **P(r)) for r in ranks]
        if ab:
            steps += [Step("pass", rd, "ab", arms=AB, **P(r)) for r in ranks]
    if block == "rank1":
        steps.append(Step("modelfile", "instruct", "modelfile", passage="r01", rank=1, cut=cut, session=session,
                          block=block, snapshot=False))
    return steps


def plan_counts(geo: Geometry, blocks=BLOCKS, ranks: dict | None = None) -> dict:
    """Counted from the same steps the driver runs. Floors count the October repair; arrays count the stored
    own-path log-probs, the repair's and the model-file reference (the plan's line 118)."""
    c = {"loads": 0, "reference_passes": 0, "session2_writes": 0, "grouped_passes": 0, "own_continuations": 0,
         "swaps": 0, "arrays": 0, "anchors": 0, "modelfile": 0}
    for b in blocks:
        if b == "smoke":
            continue
        for s in plan_block(b, geo, ranks):
            if s.op == "load":
                c["loads"] += 1
            elif s.op == "modelfile":
                c["modelfile"] += 1
            elif s.kind == "ref":
                c["reference_passes"] += 1
                c["arrays"] += 1 + int(s.store_full_read)
            elif s.kind == "s2write":
                c["session2_writes"] += 1
                c["own_continuations"] += 1
                c["arrays"] += 1
            elif s.kind == "anchor":
                c["anchors"] += 1
            else:
                c["grouped_passes"] += 1
                c["own_continuations"] += 1 + int(s.kind == "s2arms")      # s2arms also runs the frozen own
                c["swaps"] += len(s.arms) + int(s.kind == "s2arms")         # ... and the frozen attention swap
    return c


# --- backends ---------------------------------------------------------------------------------------------------

class TorchBackend:
    """The pod side of the seam: thin wrappers over `score_hybrid.py`, bf16 as served, one card."""
    activation_dtype = "bfloat16"

    def __init__(self, device: str = "cuda"):
        import torch
        self.torch = torch
        self.device = torch.device(device)
        self.device_type = self.device.type
        self.model = None

    def load(self, ckpt: Path) -> dict:
        import inspect
        model, cfg, load_s = sh.load_model(Path(ckpt), self.device, "bfloat16", "model", None)
        self.model = model
        code_file = Path(inspect.getsourcefile(type(model)))
        conf_file = Path(inspect.getsourcefile(type(model.config)))
        return {"load_s": load_s, "config": cfg, "model_code_sha256": sha256_file(code_file),
                "model_code_file": code_file.as_posix(), "config_code_sha256": sha256_file(conf_file),
                "attn_implementation": getattr(model.config, "_attn_implementation", None),
                "checkpoint": sh.checkpoint_digest(Path(ckpt))}

    def unload(self) -> None:
        import gc
        self.model = None
        gc.collect()
        self.torch.cuda.empty_cache()

    def full_read(self, ids, start: int) -> np.ndarray:
        return sh.one_pass_logits(self.model, ids, start, self.device)[0]

    def prefill(self, ids):
        return sh.prefix_cache(self.model, ids, self.device)[0]

    def continue_(self, cache, ids) -> np.ndarray:
        return sh.continue_logits(self.model, cache, ids, self.device)[0]

    def lists_of(self, cache):
        return sh._lists_of(cache)

    def to_numpy(self, t, kind):
        return sh.torch_to_numpy(t, kind)

    def from_numpy(self, a, kind):
        return sh.torch_from_numpy(self.device, "bfloat16")(a, kind)

    def new_cache(self):
        return sh.cache_class(self.model)(self.model.config)

    def observed_shapes(self, cache) -> dict:
        key, val, rec, conv = self.lists_of(cache)
        return sh.observed_shapes_from_lists(
            [None if k is None else tuple(k.shape) for k in key],
            [None if v is None else tuple(v.shape) for v in val],
            [None if r is None else (str(r.dtype).replace("torch.", ""), tuple(r.shape)) for r in rec],
            [None if c is None else [tuple(x.shape) for x in c] for c in conv])

    def reset_peak(self) -> None:
        self.torch.cuda.reset_peak_memory_stats()

    def peak_bytes(self):
        return int(self.torch.cuda.max_memory_allocated())

    def runtime(self) -> dict:
        return runtime_versions()

    def kernel_settings(self) -> dict:
        t = self.torch
        env = {k: v for k, v in sorted(os.environ.items())
               if k.startswith(("TRITON_", "CUDA_", "PYTORCH_", "FLA_", "CUBLAS", "NVIDIA_TF32", "TORCHINDUCTOR_"))}
        return {"env": env, "cudnn_benchmark": bool(t.backends.cudnn.benchmark),
                "cudnn_deterministic": bool(t.backends.cudnn.deterministic),
                "deterministic_algorithms": bool(t.are_deterministic_algorithms_enabled()),
                **sh.f32_precision()}

    def card(self) -> dict:
        t = self.torch
        n = t.cuda.device_count()
        return {"name": t.cuda.get_device_name(0) if n else None, "count": n,
                "total_memory": int(t.cuda.get_device_properties(0).total_memory) if n else None}


def runtime_versions() -> dict:
    from importlib import metadata
    out = {"python": sys.version.split()[0]}
    for name, dist in (("torch", "torch"), ("transformers", "transformers"), ("fla", "flash-linear-attention"),
                       ("fla_core", "fla-core"), ("triton", "triton"), ("flash_attn", "flash-attn"),
                       ("numpy", "numpy")):
        try:
            out[name] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


# --- writing ----------------------------------------------------------------------------------------------------

def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(p: Path, obj: dict) -> str:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, p)
    return sha256_file(p)


def save_array(p: Path, a: np.ndarray) -> dict:
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, np.ascontiguousarray(a, dtype=np.float32))
    return {"file": p.name, "sha256": sha256_file(p), "shape": list(a.shape), "dtype": "float32"}


# --- the driver -------------------------------------------------------------------------------------------------

@dataclass
class Sources:
    ckpt: dict                       # base / instruct / instruct_owncode -> Path
    passages: list                   # load_passages
    october: dict                    # row label -> tokens or None (unreadable)
    october_error: dict = field(default_factory=dict)


class Driver:
    def __init__(self, cfg: SittingConfig, out: Path, backend, sources: Sources, session: str,
                 printer: Printer | None = None, modelfile_runner=None, layer_types=None, ranks: dict | None = None):
        self.cfg, self.out, self.backend, self.src, self.session = cfg, Path(out), backend, sources, session
        self.geo = cfg.geometry
        self.p = printer or Printer()
        self.modelfile_runner = modelfile_runner or run_modelfile_subprocess
        self.session_id = uuid.uuid4().hex[:12]
        self.layer_types = list(layer_types) if layer_types else None
        self.arm_layers = cfg.arm_layers()
        self.reader = None
        self.load_info = None
        self.load_id = 0
        self.loads: list[dict] = []
        self.shape_checked = False
        self.warmed = False
        self.shapes_seen: set = set()
        self.by_rank = {p["rank"]: p for p in sources.passages}
        self.ranks = ranks

    # -- paths
    def pass_dir(self, pid: str) -> Path:
        return self.out / "passes" / pid

    def snap_dir(self, session: str, reader: str, passage: str, cut: int) -> Path:
        return self.out / "snapshots" / session / reader / passage / f"c{cut}"

    def pass_record(self, pid: str) -> dict | None:
        p = self.pass_dir(pid) / "pass.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def done(self, pid: str) -> bool:
        r = self.pass_record(pid)
        return bool(r) and r.get("status") in ("done", "missing", "failed_recorded")

    # -- context recorded on every pass and cell (the plan's line 119)
    def context(self, step: Step) -> dict:
        li = (self.load_info or {}) if step.reader else {}    # an anchor reads stored arrays, not the loaded reader
        return {"manifest_sha256": self.cfg.passages_sha256, "page_sha256": self.cfg.page_sha256,
                "plan_sha256": self.cfg.plan_sha256, "config_sha256": sha256_file(self.cfg.path),
                "reader_revision": self.cfg.revisions.get(step.reader) if step.reader else None,
                "donor_revision": self.cfg.revisions.get(DONOR[step.reader]) if step.reader else None,
                "revisions": self.cfg.revisions, "tokenizer_sha256": self.cfg.tokenizer_sha256,
                "model_code_sha256": li.get("model_code_sha256"), "model_code_file": li.get("model_code_file"),
                "reader_checkpoint": li.get("checkpoint"),
                "model_code_pinned": self.cfg.modeling_sha256["base"],
                "instruct_model_code_condition": "Instruct weights read with Base's modeling_kimi.py (the plan's line 127)"
                if step.reader == "instruct" else None,
                "dtype": "bfloat16" if self.backend.activation_dtype == "bfloat16" else self.backend.activation_dtype,
                "device": self.backend.device_type, "runtime": self.backend.runtime(),
                "kernel_settings": self.backend.kernel_settings(), "card": self.backend.card(),
                "session": self.session, "session_id": self.session_id, "load_id": li.get("load_id")}

    # -- one process: a session's blocks in order
    def run(self, blocks) -> int:
        if (self.out / "halt.json").exists():
            self.p.event("REFUSED", detail="halt.json present: a gate failed; a ruling and --rerun-all come first")
            return 4
        allowed = SESSION_BLOCKS[self.session]
        if any(b not in allowed for b in blocks) or list(blocks) != [b for b in allowed if b in blocks]:
            self.p.event("REFUSED", detail=f"session {self.session} runs {','.join(allowed)} in that order")
            return 2
        for b in blocks:
            i = BLOCKS.index(b)
            prev = BLOCKS[i - 1]
            if (b != "smoke" and i > 1 and prev not in blocks
                    and not (self.out / "blocks" / f"{prev}.json").exists()):
                self.p.event("REFUSED", block=b, detail=f"block {BLOCKS[i - 1]} has not finished")
                return 2
        rec = {"schema": SCHEMA_SESSION, "session": self.session, "session_id": self.session_id, "pid": os.getpid(),
               "started": _now(), "blocks": list(blocks), "runtime": self.backend.runtime(),
               "card": self.backend.card(), "kernel_settings": self.backend.kernel_settings(),
               "tool_sha256": {"kimi_sitting.py": sha256_file(HERE / "kimi_sitting.py"),
                               "score_hybrid.py": sha256_file(HERE / "score_hybrid.py")},
               "config_sha256": sha256_file(self.cfg.path), "argv": sys.argv}
        write_json(self.out / "sessions" / f"{self.session}-{self.session_id}.json", rec)
        self.p.event("SESSION", session=self.session, session_id=self.session_id, blocks=list(blocks))
        try:
            for b in blocks:
                self.run_block(b)
        except GateFailure as g:
            write_json(self.out / "halt.json", {"gate": g.gate, "pass_id": g.pass_id, "detail": g.detail,
                                                "session_id": self.session_id, "at": _now()})
            self.p.event("HALT", gate=g.gate, pass_id=g.pass_id, detail=g.detail)
            return 4
        finally:
            if self.reader is not None:
                self.backend.unload()
                self.reader = None
        self.p.event("SESSION_DONE", session=self.session, session_id=self.session_id, loads=len(self.loads))
        return 0

    def run_block(self, block: str) -> None:
        marker = self.out / "blocks" / f"{block}.json"
        if marker.exists():
            self.p.event("BLOCK_SKIP", block=block, status="already finished")
            return
        t0 = time.time()
        steps = plan_block(block, self.geo, self.ranks)
        block_loads = []
        for i, s in enumerate(steps):
            if s.op == "load":
                # load only when a pass of this reader before the next load is still to run
                seg = []
                for t in steps[i + 1:]:
                    if t.op == "load":
                        break
                    seg.append(t)
                if any(t.op == "pass" and t.reader == s.reader and not self.done(t.pass_id) for t in seg):
                    block_loads.append(self.load(s.reader))
                continue
            if self.done(s.pass_id):
                continue
            self.move_aside_partial(s.pass_id)
            if s.op == "modelfile":
                if self.reader is not None:
                    self.backend.unload()
                    self.reader = None
                self.modelfile(s)
            else:
                self.run_pass(s)
        if self.reader is not None:
            self.backend.unload()
            self.reader = None
        write_json(marker, {"block": block, "session": self.session, "session_id": self.session_id,
                            "loads": block_loads, "passes": [s.pass_id for s in steps if s.op != "load"],
                            "seconds": time.time() - t0, "finished": _now()})
        self.p.event("BLOCK_DONE", block=block, loads=len(block_loads), elapsed_s=time.time() - t0)

    def move_aside_partial(self, pid: str) -> None:
        d = self.pass_dir(pid)
        if d.exists():
            dest = self.out / "superseded" / f"partial-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}" / pid
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(d, dest)

    def ckpt_for(self, reader: str) -> Path:
        return Path(self.src.ckpt["base" if reader == "base" else "instruct"])

    def load(self, reader: str) -> dict:
        if self.reader is not None:
            self.backend.unload()
            self.reader = None
        self.load_id += 1
        t0 = time.time()
        info = self.backend.load(self.ckpt_for(reader))
        self._cfg_json = info["config"]
        lt = sh.expected_shapes(info["config"])["layer_types"]
        if self.layer_types is None:
            self.layer_types = lt
        if lt != self.layer_types:
            raise GateFailure("layer_map", f"load{self.load_id}", "the two checkpoints' layer types differ")
        att = tuple(i for i, t in enumerate(lt) if t == MLA)
        if att != self.cfg.attention:
            raise GateFailure("layer_map", f"load{self.load_id}", f"attention layers {att} are not the configured")
        if info["model_code_sha256"] != self.cfg.modeling_sha256["base"]:
            raise GateFailure("model_code", f"load{self.load_id}",
                              "the loaded modeling file is not Base's pinned modeling_kimi.py")
        self.reader = reader
        self.load_info = {"load_id": self.load_id, "reader": reader, "ckpt": self.ckpt_for(reader).as_posix(),
                          "load_s": info["load_s"], "wall_s": time.time() - t0,
                          "model_code_sha256": info["model_code_sha256"], "model_code_file": info["model_code_file"],
                          "attn_implementation": info.get("attn_implementation"),
                          "checkpoint": info.get("checkpoint")}
        self.loads.append(self.load_info)
        self.p.event("LOAD", load_id=self.load_id, reader=reader, seconds=info["load_s"],
                     model_code_sha256=info["model_code_sha256"][:16])
        return self.load_info

    def tokens_for(self, step: Step):
        if step.passage.startswith("r"):
            return self.by_rank[step.rank]["tokens"]
        return self.src.october.get(step.passage)

    def idx_for(self, step: Step) -> Idx | None:
        toks = self.tokens_for(step)
        if toks is None:
            return None
        if step.indexing == "october":
            return october_indexing(toks, self.geo)
        return fresh_indexing(toks, step.cut, self.geo)

    # -- passes
    def run_pass(self, s: Step) -> None:
        pid = s.pass_id
        idx = self.idx_for(s)
        if idx is None:
            if s.passage == "oct1":
                self.record_missing(s, self.src.october_error.get("oct1", "October tokens unreadable"))
                return
            raise GateFailure("inputs", pid, f"no tokens for {s.passage}")
        if s.reader is not None and s.reader != self.reader:
            raise ValueError(f"{pid}: reader {s.reader} is not loaded ({self.reader})")
        self.backend.reset_peak()
        t0 = time.time()
        timings: dict = {}
        if not self.warmed and s.reader is not None:
            t = time.time()
            self.backend.full_read(idx.full, idx.full_start)
            timings["warmup"] = time.time() - t
            self.warmed = True
        fn = {"ref": self.pass_ref, "arms": self.pass_arms, "ab": self.pass_arms, "union": self.pass_arms,
              "s2write": self.pass_s2write, "s2arms": self.pass_s2arms, "anchor": self.pass_anchor}[s.kind]
        rec = fn(s, idx, timings)
        timings["total"] = time.time() - t0
        shape = (s.kind, len(idx.prefix), len(idx.cont), len(idx.full))
        rec["first_at_shape"] = shape not in self.shapes_seen       # the plan's line 129: the first run at a new input shape
        self.shapes_seen.add(shape)
        rec.update({"schema": SCHEMA_PASS, "pass_id": pid, "kind": s.kind, "session": s.session,
                    "session_id": self.session_id, "block": s.block, "load_id": self.load_id if s.reader else None,
                    "reader": s.reader, "donor": DONOR.get(s.reader) if s.reader else None, "passage": s.passage,
                    "rank": s.rank, "cut": s.cut, "indexing": idx.kind, "prefix_span": list(idx.prefix_span),
                    "scored_span": [int(idx.orig_pos[0]), int(idx.orig_pos[-1])], "blind": s.blind,
                    "context": self.context(s), "timings": timings, "peak_gpu_bytes": self.backend.peak_bytes(),
                    "finished": _now()})
        gates = rec["gates"]
        rec["status"] = "done" if all(v is not False for v in gates.values()) else "gate_failed"
        sha = write_json(self.pass_dir(pid) / "pass.json", rec)
        self.p.event("PASS", pass_id=pid, status=rec["status"], aligned=gates.get("alignment"),
                     finite=gates.get("finite"), state_files=gates.get("state_files"), restore=gates.get("restore"),
                     seconds=timings["total"], peak_gpu_bytes=rec["peak_gpu_bytes"], sha256=sha[:16])
        failed = [k for k, v in gates.items() if v is False]
        if failed:
            raise GateFailure(failed[0], pid, f"gates {failed} failed")

    def record_missing(self, s: Step, why: str) -> None:
        rec = {"schema": SCHEMA_PASS, "pass_id": s.pass_id, "kind": s.kind, "session": s.session,
               "session_id": self.session_id, "block": s.block, "reader": s.reader, "passage": s.passage,
               "status": "missing", "reason": why, "gates": {}, "cells": {}, "arrays": {}, "finished": _now()}
        write_json(self.pass_dir(s.pass_id) / "pass.json", rec)
        self.p.event("PASS", pass_id=s.pass_id, status="missing", detail="October tokens unreadable (the plan's line 131)")

    def _cell(self, s: Step, name: str, kind: str, idx: Idx, p: PathOut, q: PathOut | None, orientations, extra=None):
        if q is None:
            rows = {"orig_pos": [int(i) for i in idx.orig_pos], "local_pos": [int(i) for i in idx.local_pos],
                    "input_token": [int(t) for t in idx.cont], "hash_p": p.hashes}
            if not s.blind:
                rows["top_p"] = p.top
            kl_fin = True
        else:
            rows, kl_fin = comparison_rows(idx, p, q, orientations, s.blind)
        cell = {"schema": SCHEMA_CELL, "cell": name, "kind": kind, "pass_id": s.pass_id, "session": s.session,
                "reader": s.reader, "donor": DONOR.get(s.reader) if s.reader else None, "passage": s.passage,
                "rank": s.rank, "cut": s.cut, "indexing": idx.kind, "rows": rows,
                "finite": {"p": p.finite, "q": None if q is None else q.finite, "kl": kl_fin}}
        cell.update(extra or {})
        return cell

    def _write_cells(self, s: Step, cells: list, arrays: dict) -> tuple[dict, dict, float]:
        t = time.time()
        d = self.pass_dir(s.pass_id)
        ctx = self.context(s)
        out_cells = {}
        for c in cells:
            c["context"] = ctx
            out_cells[c["cell"]] = {"file": f"{c['cell']}.json", "sha256": write_json(d / f"{c['cell']}.json", c)}
        out_arrays = {name: save_array(d / f"{name}.npy", a) for name, a in arrays.items()}
        return out_cells, out_arrays, time.time() - t

    def _aligned(self, idx: Idx, *paths: PathOut) -> bool:
        want = (self.geo.scored, self.cfg.vocab_size)
        return len(idx.orig_pos) == self.geo.scored and all(p.shape == want for p in paths)

    def _shape_gate(self, s: Step, cache, T: int) -> None:
        if self.shape_checked:
            return
        exp = sh.expected_shapes(self._cfg_json)
        problems = sh.check_shapes(self.backend.observed_shapes(cache), exp, T)
        self.shape_checked = True
        write_json(self.out / "sessions" / f"{self.session}-{self.session_id}-shapes.json",
                   {"pass_id": s.pass_id, "T": T, "problems": problems, "ok": not problems})
        self.p.event("SHAPES", pass_id=s.pass_id, ok=not problems, count=len(problems))
        if problems:
            raise GateFailure("shapes", s.pass_id, f"{len(problems)} shape problems")

    def pass_ref(self, s: Step, idx: Idx, timings: dict) -> dict:
        b = self.backend
        t = time.time()
        full = b.full_read(idx.full, idx.full_start)
        timings["full_read"] = time.time() - t
        t = time.time()
        cache = b.prefill(idx.prefix)
        timings["prefill"] = time.time() - t
        self._shape_gate(s, cache, len(idx.prefix))
        snap, state_ok = None, True
        if s.snapshot:
            t = time.time()
            snap, state_ok = self.write_snapshot(s, cache, len(idx.prefix))
            timings["state_write"] = time.time() - t
        t = time.time()
        cached = b.continue_(cache, idx.cont)
        timings["own"] = time.time() - t
        del cache
        P, Q = make_path(full, s.blind), make_path(cached, s.blind)
        cells = [self._cell(s, "floor", "floor", idx, P, Q,
                            [("uninterrupted||cached", "pq"), ("cached||uninterrupted", "qp")])]
        arrays = {} if s.blind else {"own_cached_logprobs": Q.lp.astype(np.float32)}     # the smoke stores none
        if s.store_full_read and not s.blind:
            arrays["full_read_logprobs"] = P.lp.astype(np.float32)
        cells_out, arrays_out, timings["reporting"] = self._write_cells(s, cells, arrays)
        return {"cells": cells_out, "arrays": arrays_out, "snapshots": {"own": snap} if snap else {},
                "restore": None, "own_hashes_sha256": sha256_bytes("".join(Q.hashes).encode()),
                "gates": {"state_files": state_ok, "alignment": self._aligned(idx, P, Q),
                          "finite": P.finite and Q.finite and cells[0]["finite"]["kl"], "restore": None}}

    def write_snapshot(self, s: Step, cache, cached_rows: int):
        d = self.snap_dir(s.session, s.reader, s.passage, s.cut)
        if d.exists():
            dest = self.out / "superseded" / f"snap-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}" / d.relative_to(self.out)
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(d, dest)
        arrays = sh.arrays_from_lists(*self.backend.lists_of(cache), self.layer_types, self.backend.to_numpy,
                                      self.backend.activation_dtype)
        meta = sh.write_dump(d, arrays, self.layer_types, cached_rows,
                             extra={"pass_id": s.pass_id, "session": s.session, "session_id": self.session_id,
                                    "reader": s.reader, "passage": s.passage, "cut": s.cut})
        ok = True
        try:
            sh.read_dump(d)
        except (ValueError, OSError):
            ok = False
        return {"dir": d.relative_to(self.out).as_posix(), "meta_sha256": sha256_file(d / "meta.json"),
                "files": meta["files"]}, ok

    def read_snapshot(self, session: str, reader: str, passage: str, cut: int):
        d = self.snap_dir(session, reader, passage, cut)
        try:
            dump = sh.read_dump(d)
        except (ValueError, OSError, KeyError) as e:
            return None, {"dir": d.relative_to(self.out).as_posix(), "error": type(e).__name__}
        return dump, {"dir": d.relative_to(self.out).as_posix(), "meta_sha256": sha256_file(d / "meta.json"),
                      "files": dump.meta["files"]}

    def reference_hashes(self, session: str, kind: str, reader: str, passage: str, cut: int) -> list[str]:
        pid = f"{session}.{kind}.{reader}.{passage}.c{cut}"
        rec = self.pass_record(pid)
        if not rec or rec.get("status") != "done":
            raise GateFailure("state_files", pid, "the reference pass this restore needs is not done")
        name = "floor" if kind == "ref" else "own"
        cell = json.loads((self.pass_dir(pid) / rec["cells"][name]["file"]).read_text(encoding="utf-8"))
        return cell["rows"]["hash_q" if kind == "ref" else "hash_p"], pid

    def _restore_own(self, s: Step, idx: Idx, own, donor, ref_hashes, timings, label="own"):
        t = time.time()
        logits = self.backend.continue_(cache_from_dump(compose_layers(own, donor, (), self.layer_types),
                                                        self.backend), idx.cont)
        timings[label] = time.time() - t
        P = make_path(logits, s.blind)
        equal = sum(1 for a, b in zip(P.hashes, ref_hashes) if a == b)
        return P, equal

    def pass_arms(self, s: Step, idx: Idx, timings: dict) -> dict:
        t = time.time()
        own, own_rec = self.read_snapshot(s.session, s.reader, s.passage, s.cut)
        donor, donor_rec = self.read_snapshot(s.session, DONOR[s.reader], s.passage, s.cut)
        timings["state_read"] = time.time() - t
        snaps = {"own": own_rec, "donor": donor_rec}
        if own is None or donor is None:
            return {"cells": {}, "arrays": {}, "snapshots": snaps, "restore": None,
                    "gates": {"state_files": False, "alignment": None, "finite": None, "restore": None}}
        ref_hashes, ref_pid = self.reference_hashes(s.session, "ref", s.reader, s.passage, s.cut)
        P, equal = self._restore_own(s, idx, own, donor, ref_hashes, timings)
        restore = {"reference_pass": ref_pid, "rows": len(ref_hashes), "equal": equal,
                   "ok": equal == len(ref_hashes) == self.geo.scored}
        if not restore["ok"]:
            return {"cells": {}, "arrays": {}, "snapshots": snaps, "restore": restore,
                    "gates": {"state_files": True, "alignment": None, "finite": P.finite, "restore": False}}
        cells, swapped = [], {}
        for arm in s.arms:
            t = time.time()
            logits = self.backend.continue_(
                cache_from_dump(compose_layers(own, donor, self.arm_layers[arm], self.layer_types), self.backend),
                idx.cont)
            timings[f"swap:{arm}"] = time.time() - t
            Q = make_path(logits, s.blind)
            del logits
            swapped[arm] = Q
            cells.append(self._cell(s, f"arm-{arm}", "arm", idx, P, Q, [("own||swapped", "pq")],
                                    {"arm": arm, "layers": list(self.arm_layers[arm]),
                                     "components": self.components(arm)}))
        if "whole_state" in swapped:
            for part in WHOLE_VS:
                if part in swapped:
                    cells.append(self._cell(s, f"whole_vs-{part}", "whole_vs", idx, swapped["whole_state"],
                                            swapped[part], [("whole||partial", "pq")], {"arm": part}))
        cells_out, arrays_out, timings["reporting"] = self._write_cells(s, cells, {})
        fin = P.finite and all(q.finite for q in swapped.values()) and all(c["finite"]["kl"] for c in cells)
        return {"cells": cells_out, "arrays": arrays_out, "snapshots": snaps, "restore": restore,
                "gates": {"state_files": True, "alignment": self._aligned(idx, P, *swapped.values()),
                          "finite": fin, "restore": True}}

    def components(self, arm: str) -> list[str]:
        kinds = {self.layer_types[i] for i in self.arm_layers[arm]}
        out = []
        if MLA in kinds:
            out.append("attention keys and values")
        if KDA in kinds:
            out += ["linear recurrent state", "linear convolution state"]
        return out

    def pass_s2write(self, s: Step, idx: Idx, timings: dict) -> dict:
        t = time.time()
        cache = self.backend.prefill(idx.prefix)
        timings["prefill"] = time.time() - t
        self._shape_gate(s, cache, len(idx.prefix))
        t = time.time()
        snap, state_ok = self.write_snapshot(s, cache, len(idx.prefix))
        timings["state_write"] = time.time() - t
        t = time.time()
        logits = self.backend.continue_(cache, idx.cont)
        timings["own"] = time.time() - t
        P = make_path(logits, s.blind)
        cell = self._cell(s, "own", "own", idx, P, None, [])
        cells_out, arrays_out, timings["reporting"] = self._write_cells(
            s, [cell], {"own_cached_logprobs": P.lp.astype(np.float32)})
        return {"cells": cells_out, "arrays": arrays_out, "snapshots": {"own": snap}, "restore": None,
                "gates": {"state_files": state_ok, "alignment": self._aligned(idx, P), "finite": P.finite,
                          "restore": None}}

    def pass_s2arms(self, s: Step, idx: Idx, timings: dict) -> dict:
        """Session 2 at 768: restore the new own state (the restore gate against the session-2 write), the two
        partial arms from the new states in the original order, then the frozen replay of session 1's own path
        and attention swap. A replay mismatch is recorded, never a halt (the plan's line 46)."""
        t = time.time()
        own, own_rec = self.read_snapshot("2", s.reader, s.passage, s.cut)
        donor, donor_rec = self.read_snapshot("2", DONOR[s.reader], s.passage, s.cut)
        own1, own1_rec = self.read_snapshot("1", s.reader, s.passage, s.cut)
        donor1, donor1_rec = self.read_snapshot("1", DONOR[s.reader], s.passage, s.cut)
        timings["state_read"] = time.time() - t
        snaps = {"own": own_rec, "donor": donor_rec, "own_session1": own1_rec, "donor_session1": donor1_rec}
        if None in (own, donor, own1, donor1):
            return {"cells": {}, "arrays": {}, "snapshots": snaps, "restore": None,
                    "gates": {"state_files": False, "alignment": None, "finite": None, "restore": None}}
        ref_hashes, ref_pid = self.reference_hashes("2", "s2write", s.reader, s.passage, s.cut)
        P, equal = self._restore_own(s, idx, own, donor, ref_hashes, timings)
        restore = {"reference_pass": ref_pid, "rows": len(ref_hashes), "equal": equal,
                   "ok": equal == len(ref_hashes) == self.geo.scored}
        if not restore["ok"]:
            return {"cells": {}, "arrays": {}, "snapshots": snaps, "restore": restore,
                    "gates": {"state_files": True, "alignment": None, "finite": P.finite, "restore": False}}
        cells, paths = [], [P]
        for arm in s.arms:
            t = time.time()
            logits = self.backend.continue_(
                cache_from_dump(compose_layers(own, donor, self.arm_layers[arm], self.layer_types), self.backend),
                idx.cont)
            timings[f"swap:{arm}"] = time.time() - t
            Q = make_path(logits, s.blind)
            paths.append(Q)
            cells.append(self._cell(s, f"arm-{arm}", "arm", idx, P, Q, [("own||swapped", "pq")],
                                    {"arm": arm, "layers": list(self.arm_layers[arm]),
                                     "components": self.components(arm)}))
        # the frozen replay
        s1_hashes, s1_ref = self.reference_hashes("1", "ref", s.reader, s.passage, s.cut)
        F, _ = self._restore_own(s, idx, own1, donor1, s1_hashes, timings, label="frozen_own")
        t = time.time()
        logits = self.backend.continue_(cache_from_dump(
            compose_layers(own1, donor1, self.arm_layers["attention_keys_values"], self.layer_types), self.backend),
            idx.cont)
        timings["frozen_swap:attention_keys_values"] = time.time() - t
        FA = make_path(logits, s.blind)
        paths += [F, FA]
        s1_arm_pid = f"1.arms.{s.reader}.{s.passage}.c{s.cut}"
        s1_arm_rec = self.pass_record(s1_arm_pid)
        if not s1_arm_rec or s1_arm_rec.get("status") != "done":
            raise GateFailure("state_files", s1_arm_pid, "the frozen replay needs session 1's arm records")
        s1_cell = json.loads((self.pass_dir(s1_arm_pid) / s1_arm_rec["cells"]["arm-attention_keys_values"]["file"])
                             .read_text(encoding="utf-8"))
        replay = self._cell(s, "replay", "replay", idx, F, FA, [("own||swapped", "pq")],
                            {"session1_reference_pass": s1_ref, "session1_arm_pass": s1_arm_pid})
        rr = replay["rows"]
        rr["own_hash_equal"] = [a == b for a, b in zip(F.hashes, s1_hashes)]
        rr["swap_hash_equal"] = [a == b for a, b in zip(FA.hashes, s1_cell["rows"]["hash_q"])]
        if not s.blind:
            rr["own_top_equal"] = [a == b for a, b in zip(F.top, s1_cell["rows"]["top_p"])]
            rr["swap_top_equal"] = [a == b for a, b in zip(FA.top, s1_cell["rows"]["top_q"])]
            rr["kl_equal"] = [a == b for a, b in zip(rr["kl"]["own||swapped"], s1_cell["rows"]["kl"]["own||swapped"])]
        cells.append(replay)
        cells_out, arrays_out, timings["reporting"] = self._write_cells(s, cells, {})
        fin = all(p.finite for p in paths) and all(c["finite"]["kl"] for c in cells)
        return {"cells": cells_out, "arrays": arrays_out, "snapshots": snaps, "restore": restore,
                "replay": {"own_hash_equal": sum(rr["own_hash_equal"]), "swap_hash_equal": sum(rr["swap_hash_equal"]),
                           "rows": len(rr["own_hash_equal"])},
                "gates": {"state_files": True, "alignment": self._aligned(idx, *paths), "finite": fin, "restore": True}}

    def pass_anchor(self, s: Step, idx: Idx, timings: dict) -> dict:
        """Base's own cached path against Instruct's, from the stored float32 log-probs (no load)."""
        kind = "s2write" if s.block == "s2-768" else "ref"
        name = "own" if kind == "s2write" else "floor"
        paths = {}
        for rd in READERS:
            pid = f"{s.session}.{kind}.{rd}.{s.passage}.c{s.cut}"
            rec = self.pass_record(pid)
            if not rec or rec.get("status") != "done":
                raise GateFailure("state_files", pid, "an anchor needs both readers' own arrays")
            a = rec["arrays"]["own_cached_logprobs"]
            f = self.pass_dir(pid) / a["file"]
            if sha256_file(f) != a["sha256"]:
                raise GateFailure("state_files", pid, "own-path array checksum mismatch")
            cell = json.loads((self.pass_dir(pid) / rec["cells"][name]["file"]).read_text(encoding="utf-8"))
            r = cell["rows"]
            top = r.get("top_q" if kind == "ref" else "top_p")
            paths[rd] = path_from_logprobs(np.load(f), top, r["hash_q" if kind == "ref" else "hash_p"])
        t = time.time()
        cell = self._cell(s, "anchor", "anchor", idx, paths["base"], paths["instruct"],
                          [("base||instruct", "pq"), ("instruct||base", "qp")])
        timings["anchor"] = time.time() - t
        cells_out, arrays_out, timings["reporting"] = self._write_cells(s, [cell], {})
        return {"cells": cells_out, "arrays": arrays_out, "snapshots": {}, "restore": None,
                "gates": {"state_files": True, "alignment": self._aligned(idx, *paths.values()),
                          "finite": paths["base"].finite and paths["instruct"].finite and cell["finite"]["kl"],
                          "restore": None}}

    def modelfile(self, s: Step) -> None:
        """Instruct's own modeling file, once, outside the sample (the plan's line 37). Recorded either way; never halts."""
        ref_pid = f"{s.session}.ref.instruct.{s.passage}.c{s.cut}"
        out = self.pass_dir(s.pass_id)
        t0 = time.time()
        try:
            result = self.modelfile_runner(self, s, ref_pid, out)
        except Exception as e:                      # noqa: BLE001 -- any failure is the recorded result
            result = {"status": "failed", "error": f"{type(e).__name__}: {e}"[:2000]}
        elapsed = time.time() - t0
        rec = self.pass_record(s.pass_id) or {}
        if rec.get("status") != "done":
            try:                                # no load to report it: the folder's digest, read as the load reads it
                ckpt = sh.checkpoint_digest(Path(self.src.ckpt["instruct_owncode"]))
            except Exception as e:              # noqa: BLE001 -- recorded, never a halt
                ckpt = {"error": f"{type(e).__name__}: {e}"[:500]}
            rec = {"schema": SCHEMA_PASS, "pass_id": s.pass_id, "kind": "modelfile", "session": s.session,
                   "session_id": self.session_id, "block": s.block, "reader": "instruct", "passage": s.passage,
                   "rank": s.rank, "cut": s.cut, "status": "failed_recorded", "reference_pass": ref_pid,
                   "error": result.get("error", "the check wrote no record"), "elapsed_s": elapsed, "checkpoint": ckpt,
                   "timeout_s": self.cfg.modelfile_timeout_s, "gates": {}, "cells": {}, "arrays": {},
                   "finished": _now()}
            write_json(out / "pass.json", rec)
        self.p.event("MODELFILE", pass_id=s.pass_id, status=rec["status"], elapsed_s=elapsed)


def modelfile_check(cfg: SittingConfig, backend, ckpt: Path, ref_dir: Path, tokens, out: Path, printer: Printer,
                    blind: bool = False) -> int:
    """The body of `modelfile`: load Instruct's weights with its own modeling file, one full read of the rank-1
    passage at 768, and KL(pinned || own-file) against the pinned reference's stored full-read log-probs."""
    t0 = time.time()
    ref = json.loads((ref_dir / "pass.json").read_text(encoding="utf-8"))
    a = ref["arrays"]["full_read_logprobs"]
    if sha256_file(ref_dir / a["file"]) != a["sha256"]:
        raise ValueError("the pinned full-read array does not match its recorded checksum")
    floor = json.loads((ref_dir / ref["cells"]["floor"]["file"]).read_text(encoding="utf-8"))
    idx = fresh_indexing(tokens, cfg.geometry.cut_session1, cfg.geometry)
    info = backend.load(ckpt)
    t = time.time()
    logits = backend.full_read(idx.full, idx.full_start)
    read_s = time.time() - t
    P = path_from_logprobs(np.load(ref_dir / a["file"]), floor["rows"].get("top_p"), floor["rows"]["hash_p"])
    Q = make_path(logits, blind)
    rows, kl_fin = comparison_rows(idx, P, Q, [("pinned||own_file", "pq")], blind)
    cell = {"schema": SCHEMA_CELL, "cell": "modelfile", "kind": "modelfile", "pass_id": out.name, "session": "1",
            "reader": "instruct", "donor": None, "passage": "r01", "rank": 1, "cut": idx.cut, "indexing": idx.kind,
            "rows": rows, "finite": {"p": P.finite, "q": Q.finite, "kl": kl_fin},
            "own_file_model_code_sha256": info["model_code_sha256"],
            "own_file_model_code_pinned": cfg.modeling_sha256["instruct"]}
    cells = {"modelfile": {"file": "modelfile.json", "sha256": write_json(out / "modelfile.json", cell)}}
    rec = {"schema": SCHEMA_PASS, "pass_id": out.name, "kind": "modelfile", "session": "1", "reader": "instruct",
           "passage": "r01", "rank": 1, "cut": idx.cut, "status": "done", "reference_pass": ref_dir.name,
           "model_code_sha256": info["model_code_sha256"], "model_code_file": info.get("model_code_file"),
           "checkpoint": info.get("checkpoint"),
           "timings": {"load": info["load_s"], "full_read": read_s, "total": time.time() - t0},
           "peak_gpu_bytes": backend.peak_bytes(), "cells": cells, "arrays": {},
           "gates": {"alignment": rows and len(rows["orig_pos"]) == cfg.geometry.scored, "finite": P.finite and Q.finite},
           "finished": _now()}
    write_json(out / "pass.json", rec)
    printer.event("MODELFILE_DONE", pass_id=out.name, finite=Q.finite, seconds=read_s)
    return 0


def run_modelfile_subprocess(driver: Driver, s: Step, ref_pid: str, out: Path) -> dict:
    cmd = [sys.executable, "-u", str(HERE / "kimi_sitting.py"), "modelfile", "--config", str(driver.cfg.path),
           "--ckpt", str(driver.src.ckpt["instruct_owncode"]), "--reference", str(driver.pass_dir(ref_pid)),
           "--out", str(out)]
    try:
        r = subprocess.run(cmd, timeout=driver.cfg.modelfile_timeout_s, capture_output=True, text=True)
    except subprocess.TimeoutExpired:
        return {"status": "failed", "error": f"timed out after {driver.cfg.modelfile_timeout_s} s"}
    if r.returncode != 0:
        return {"status": "failed", "error": (r.stderr or r.stdout)[-2000:]}
    return {"status": "done"}


# --- check ------------------------------------------------------------------------------------------------------

def git_dirty(repo: Path, paths) -> list[str]:
    r = subprocess.run(["git", "status", "--porcelain", "--", *paths], cwd=repo, capture_output=True, text=True)
    if r.returncode != 0:
        return [f"git status failed: {r.stderr.strip()}"]
    return [line[3:] for line in r.stdout.splitlines() if line.strip()]


def check(cfg: SittingConfig, repo: Path = REPO, dirty=git_dirty, pod: dict | None = None) -> list[str]:
    """Every refusal before a run (0046 item 18). `pod` (when given) holds the checkpoint directories and the
    runtime/card the pod reports."""
    problems = []
    if not cfg.registered_by:
        problems.append("registered_by is empty: the config is UNREGISTERED")
    else:
        ledger = (repo / "ledger" / "ledger.md").read_text(encoding="utf-8")
        if f"### {cfg.registered_by} " not in ledger:
            problems.append(f"no ledger entry {cfg.registered_by}")
    rel_cfg = cfg.path.resolve().relative_to(repo.resolve()).as_posix() if cfg.path.resolve().is_relative_to(repo.resolve()) else str(cfg.path)
    pinned = [rel_cfg, "ledger/ledger.md", cfg.passages, cfg.page, "tools/kimi_sitting.py", "tools/score_hybrid.py"]
    for p in dirty(repo, pinned):
        problems.append(f"differs from the commit: {p}")
    if cfg.passages_sha256 != REGISTERED_PASSAGES_SHA256:
        problems.append("passages_sha256 is not the list 0045 registered")
    if cfg.page_sha256 != REGISTERED_PAGE_SHA256:
        problems.append("page_sha256 is not the page 0045 registered")
    for rel, want in ((cfg.passages, cfg.passages_sha256), (cfg.page, cfg.page_sha256)):
        f = repo / rel
        if not f.exists() or sha256_file(f) != want:
            problems.append(f"{rel} does not hash to its configured sha256")
    g = cfg.geometry
    if (g.window, g.scored, g.cut_session1, tuple(g.cuts_session2)) != tuple(REGISTERED_GEOMETRY.values()):
        problems.append(f"geometry {g} is not the registered 1024 / 256 / 768 / (768, 256, 512)")
    n = cfg.geometry_layers
    att = tuple(i - 1 for i in cfg.full_attn_layers_1based)
    if cfg.attention != att:
        problems.append(f"attention {cfg.attention} is not the 0-based full_attn_layers {att}")
    for name, s in (("set_a", cfg.set_a), ("set_b", cfg.set_b)):
        if len(s) != 7 or len(set(s)) != 7:
            problems.append(f"{name} does not hold seven distinct layers")
        if set(s) & set(att) or not set(s) <= set(range(n)):
            problems.append(f"{name} is not all linear layers")
    if set(cfg.set_a) & set(cfg.set_b):
        problems.append("set_a and set_b are not disjoint")
    if cfg.set_a != tuple(i - 1 for i in att) or cfg.set_b != tuple(i - 2 for i in att):
        problems.append("set_a / set_b are not the layer one and two before each attention layer")
    if pod is not None:
        problems += check_pod(cfg, pod)
    return problems


def check_pod(cfg: SittingConfig, pod: dict) -> list[str]:
    problems = []
    rt, card = pod["runtime"], pod["card"]
    for k, want in cfg.stack.items():
        if str(rt.get(k)) != want:
            problems.append(f"stack: {k} is {rt.get(k)}, the sitting needs {want}")
    if card.get("name") != cfg.card_name or card.get("count") != cfg.card_count:
        problems.append(f"card: {card.get('count')} x {card.get('name')}, the sitting needs "
                        f"{cfg.card_count} x {cfg.card_name}")
    want = {"base": ("base", "base"), "instruct": ("instruct", "base"), "instruct_owncode": ("instruct", "instruct")}
    names = set()
    for key, (conf_of, code_of) in want.items():
        d = Path(pod["ckpt"][key])
        names.add(d.name)
        for fname, pins in (("config.json", cfg.config_sha256[conf_of]), ("modeling_kimi.py", cfg.modeling_sha256[code_of]),
                            ("tiktoken.model", cfg.tokenizer_sha256),
                            ("tokenizer_config.json", cfg.tokenizer_config_sha256)):
            f = d / fname
            if not f.exists() or sha256_file(f) != pins:
                problems.append(f"{key}: {fname} does not hash to its pin")
        cj = d / "config.json"
        if cj.exists():
            lt = sh.expected_shapes(json.loads(cj.read_text(encoding="utf-8")))["layer_types"]
            att = tuple(i for i, t in enumerate(lt) if t == MLA)
            if att != cfg.attention:
                problems.append(f"{key}: config.json's full_attention layers {att} are not {cfg.attention}")
    if len(names) != 3:
        problems.append("the three checkpoint directories must have different basenames (the remote-code cache)")
    return problems


# --- commands ---------------------------------------------------------------------------------------------------

def _sources(cfg: SittingConfig, a, need_october: bool) -> Sources:
    passages = load_passages(REPO / cfg.passages, cfg.passages_sha256, cfg.geometry.window)
    october, err = {}, {}
    for label, row, sha in (("oct0", cfg.smoke["row"], cfg.smoke["row_sha256"]),
                            ("oct1", cfg.repair["row"], cfg.repair["row_sha256"])):
        try:
            october[label] = october_row(Path(a.october_tokens), cfg, row, sha)
        except (OSError, ValueError, TypeError) as e:
            october[label], err[label] = None, f"{type(e).__name__}: {e}"
    if need_october and october.get("oct0") is None:
        raise SystemExit(f"the smoke needs October row 0: {err.get('oct0')}")
    return Sources(ckpt={"base": Path(a.base), "instruct": Path(a.instruct),
                         "instruct_owncode": Path(a.instruct_owncode)}, passages=passages, october=october,
                   october_error=err)


def cmd_check(a) -> int:
    cfg = load_config(Path(a.config))
    pod = None
    if a.pod:
        b = TorchBackend()
        pod = {"runtime": b.runtime(), "card": b.card(),
               "ckpt": {"base": a.base, "instruct": a.instruct, "instruct_owncode": a.instruct_owncode}}
    problems = check(cfg, REPO, git_dirty, pod)
    pr = Printer()
    pr.event("CHECK", ok=not problems, count=len(problems))
    for p in problems:
        pr.event("PROBLEM", detail=p)
    return 0 if not problems else 3


def cmd_plan(a) -> int:
    cfg = load_config(Path(a.config))
    pr = Printer()
    for b in BLOCKS:
        steps = plan_block(b, cfg.geometry)
        pr.event("PLAN_BLOCK", block=b, loads=sum(s.op == "load" for s in steps),
                 n=sum(s.op != "load" for s in steps))
    for k, v in plan_counts(cfg.geometry).items():
        pr.event("PLAN_TOTAL", name=k, count=v)
    return 0


def cmd_run(a) -> int:
    cfg = load_config(Path(a.config))
    out = Path(a.out).resolve()
    if a.session == "smoke" and "results" in out.parts:
        raise SystemExit(f"the smoke writes outside results/: {out}")
    if a.session != "smoke" and "results" not in out.parts:
        raise SystemExit(f"a sample session writes under results/: {out}")
    backend = TorchBackend()
    pod = {"runtime": backend.runtime(), "card": backend.card(),
           "ckpt": {"base": a.base, "instruct": a.instruct, "instruct_owncode": a.instruct_owncode}}
    problems = check(cfg, REPO, git_dirty, pod)
    pr = Printer()
    if problems:
        pr.event("CHECK", ok=False, count=len(problems))
        for p in problems:
            pr.event("PROBLEM", detail=p)
        return 3
    if a.rerun_all:
        move_all_aside(out, pr)
    src = _sources(cfg, a, need_october=(a.session == "smoke"))
    blocks = [b for b in a.blocks.split(",") if b]
    return Driver(cfg, out, backend, src, a.session, pr).run(blocks)


def move_all_aside(out: Path, pr: Printer) -> None:
    """A pipeline change reruns every processed passage (the plan's line 33): the old records are moved, never deleted."""
    dest = out / "superseded" / f"rerun-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    moved = 0
    for name in ("passes", "snapshots", "blocks", "halt.json"):
        p = out / name
        if p.exists():
            dest.mkdir(parents=True, exist_ok=True)
            os.replace(p, dest / name)
            moved += 1
    pr.event("RERUN_ALL", path=dest.as_posix(), count=moved)


def cmd_stop(a) -> int:
    out = Path(a.out)
    p = out / "stop.json"
    rec = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"stops": []}
    rec["stops"].append({"cause": a.cause, "detail": a.detail, "at": _now()})
    write_json(p, rec)
    Printer().event("STOP", cause=a.cause, path=p.as_posix())
    return 0


def cmd_modelfile(a) -> int:
    cfg = load_config(Path(a.config))
    passages = load_passages(REPO / cfg.passages, cfg.passages_sha256, cfg.geometry.window)
    return modelfile_check(cfg, TorchBackend(), Path(a.ckpt), Path(a.reference), passages[0]["tokens"], Path(a.out),
                           Printer())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    cfg_default = str(REPO / "config" / "kimi_sitting.toml")

    def ckpts(p, required):
        p.add_argument("--base", required=required)
        p.add_argument("--instruct", required=required, help="Instruct weights with Base's modeling_kimi.py")
        p.add_argument("--instruct-owncode", required=required, help="Instruct weights with its own modeling_kimi.py")

    p = sub.add_parser("check")
    p.add_argument("--config", default=cfg_default)
    p.add_argument("--pod", action="store_true")
    ckpts(p, False)
    p.set_defaults(fn=cmd_check)
    p = sub.add_parser("plan")
    p.add_argument("--config", default=cfg_default)
    p.set_defaults(fn=cmd_plan)
    p = sub.add_parser("run")
    p.add_argument("--config", default=cfg_default)
    p.add_argument("--session", required=True, choices=tuple(SESSION_BLOCKS))
    p.add_argument("--blocks", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--october-tokens", required=True)
    p.add_argument("--rerun-all", action="store_true")
    ckpts(p, True)
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("stop")
    p.add_argument("--out", required=True)
    p.add_argument("--cause", required=True, choices=("time", "failure"))
    p.add_argument("--detail", required=True)
    p.set_defaults(fn=cmd_stop)
    p = sub.add_parser("modelfile")
    p.add_argument("--config", default=cfg_default)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_modelfile)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
