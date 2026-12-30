"""Controls on the own run's weight change, read on caches that stay in float32 (ledger 0050, amended by 0051).

Run with the instrument's interpreter (torch, transformers, safetensors, numpy); imports nothing from the instrument and
nothing from lag_ladder. The scorer beside this file, `score_continuation.py`, supplies the forward.

    python tools/weight_controls.py plan
    python tools/weight_controls.py check --checkpoints DIR --tokens DIR
    python tools/weight_controls.py run   --checkpoints DIR --tokens DIR [--smoke]

The checkpoints' DIR holds step_<g>/model.safetensors for step 0 and every kept step, in float32, and step_0/config.json.
For a kept step g let D be the change of one tensor, step g minus step 0. A reader is step 0 plus X, tensor by tensor:

    trained   X = D: step g itself
    equal     X = c sign(D), c such that X has D's norm; a weight that did not change gets 0
    signs     X = D times a random sign per weight
    rotation  X = U D V^T with U and V independent and uniform over the orthogonal matrices, so X has D's singular values.
              A vector is a one-column matrix: a uniform direction at D's norm
    gauss     X = Gaussian noise scaled to D's norm in every tensor
    whole     0042's own noise readers: Gaussian, one scale for all tensors, matched to the norm of the whole change
              (`perturb_checkpoint.py`'s rule and seeds). The weights must have the digest 0042 recorded, or it refuses

Every reader reads step 0's cache (stale) against its own (fresh), as (B1) does, but both caches stay in memory in float32.
The instrument's dumps are float16; only the trained readers are also read that way, against 0044. KL is summed in float64.
There is no float64 forward: the model's norms and rotary angles are float32 inside whatever the dtype of its weights, so its
floor would look lower than it is. A run resumes: a reader on record is not made again, if the run's files are the same.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import statistics
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "config/ownrun_weight_controls.toml"
TOOL = "tools/weight_controls.py"
SCORER = "tools/score_continuation.py"
ARMS = ("trained", "whole", "equal", "gauss", "signs", "rotation")
SCHEMA = "weight-controls-v1"
CHUNK = 1 << 24                      # elements widened to float64 at a time
RESCALES = 5                         # a vector is rescaled at most this often after rounding


class Refusal(RuntimeError):
    pass


def _refuse(msg):
    return Refusal(f"weight_controls REFUSED: {msg}")


def load_scorer():
    spec = importlib.util.spec_from_file_location("score_continuation", ROOT / SCORER)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(16 << 20), b""):
            h.update(b)
    return h.hexdigest()


# --- the plan ------------------------------------------------------------------------------------------------

def readers(cfg):
    """[(name, arm, step, draw)] in run order: the trained readers of every step first, then arm by arm."""
    out = []
    for arm in ARMS:
        for g, n in sorted((int(g), n) for g, n in cfg["draws"][arm].items()):
            for i in range(n):
                out.append((f"{arm}-{g}" if arm in ("trained", "equal") else f"{arm}-{g}-{i}", arm, g, i))
    return out


def seed_of(arm, step, draw, key):
    """`whole` takes 0042's seeds, which are the draw's number. Every other stream has its own, from the config's key."""
    if arm == "whole":
        return draw
    return int.from_bytes(hashlib.sha256(f"{key}/{arm}/{step}/{draw}".encode()).digest()[:8], "big") >> 1


def units(cfg, tokens_dir):
    """[(text, sequence, token row, prefix length, end)]."""
    out = []
    for t in cfg["texts"]:
        rows = np.load(Path(tokens_dir) / t["tokens"]).astype(np.int64)
        sp = json.loads((Path(tokens_dir) / t["spans"]).read_text(encoding="utf-8")) if "spans" in t else None
        for i in range(*t["rows"]):
            n, e = (sp["prefix_len"][i], sp["length"][i]) if sp else (t["prefix_len"], t["length"])
            if not 1 < n < e <= rows.shape[1]:
                raise _refuse(f"{t['name']} row {i}: prefix {n} and end {e} do not fit a row of {rows.shape[1]}")
            out.append((t["name"], i, rows[i], int(n), int(e)))
    return out


# --- arithmetic on one tensor --------------------------------------------------------------------------------

def dot(x, y):
    x, y = x.reshape(-1), y.reshape(-1)
    return sum(float(x[i:i + CHUNK].double() @ y[i:i + CHUNK].double()) for i in range(0, x.numel(), CHUNK))


def norm(x):
    return math.sqrt(dot(x, x))


def gram(x, step=16384):
    """x^T x in float64."""
    g = torch.zeros(x.shape[1], x.shape[1], dtype=torch.float64)
    for i in range(0, x.shape[0], step):
        b = x[i:i + step].double()
        g += b.T @ b
    return g


def tall(d):
    return d if d.shape[0] >= d.shape[1] else d.T


def singular_values(d):
    """Descending, in float64, from the smaller of the two Gram matrices."""
    return torch.linalg.eigvalsh(gram(tall(d))).clamp_min(0).sqrt().flip(0)


def times(x, v, step=16384):
    return torch.cat([x[i:i + step].double() @ v for i in range(0, x.shape[0], step)])


def spectrum_of(d):
    """(singular values, the greatest one's direction on the short side, and on the long side)."""
    x = tall(d)
    e, q = torch.linalg.eigh(gram(x))
    s = e.clamp_min(0).sqrt().flip(0)
    v = q[:, -1].clone()             # a view would keep all of q, for every matrix of a step
    u = times(x, v)
    return s, v, u / u.norm().clamp_min(1e-300)


def lean(x, spec):
    """How much of x lies on D's strongest direction, on the worse of the two sides, over the share D has there: about 1 for a
    matrix that was not turned on one side, and near (stable rank of D) / (the side's length) for one turned on both."""
    s, v, u = spec
    y = tall(x)
    long_side = sum(y[i:i + 16384].double().T @ u[i:i + 16384] for i in range(0, y.shape[0], 16384))
    return max(float(times(y, v).pow(2).sum()), float(long_side.pow(2).sum())) / float(s[0]) ** 2


def haar(n, gen):
    """A uniform orthogonal matrix: QR of a Gaussian one, with the signs of R's diagonal moved into Q."""
    q, r = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=torch.float64))
    return q * torch.sign(torch.diagonal(r))


def rotated(shape, s, gen, step=16384):
    """A draw of U D V^T for any D of this shape with singular values s, U and V uniform and independent.

    For m >= n it has the law of F diag(s) V^T, F a uniform m x n orthonormal frame: with D = Q0 diag(s) Q1^T, U Q0 is such
    a frame and V Q1 is uniform. F = G L^-T for a Gaussian G with G^T G = L L^T. A wide matrix is the transpose of a tall one."""
    m, n = shape
    if m < n:
        return rotated((n, m), s, gen, step).T.contiguous()
    g = torch.randn(m, n, generator=gen, dtype=torch.float32)
    low = torch.linalg.cholesky(gram(g))
    right = torch.linalg.solve_triangular(low.T, torch.diag(s) @ haar(n, gen).T, upper=True)
    return torch.cat([(g[i:i + step].double() @ right).float() for i in range(0, m, step)])


def raw_change(arm, d, gen, spectrum=None):
    """X before rounding, for every arm but `trained` and `whole`."""
    size = norm(d)
    if arm == "equal":
        moved = int(torch.count_nonzero(d))
        return torch.sign(d) * (size / math.sqrt(moved)) if moved else torch.zeros_like(d)
    if arm == "signs":
        return d * (torch.randint(0, 2, d.shape, generator=gen, dtype=torch.int8) * 2 - 1)
    if arm == "rotation" and d.ndim == 2:
        return rotated(tuple(d.shape), spectrum[0], gen)
    if arm in ("rotation", "gauss"):            # a rotated vector is a uniform direction at the vector's norm
        z = torch.randn(d.shape, generator=gen, dtype=torch.float32)
        return z * (size / norm(z))
    raise _refuse(f"no arm {arm!r}")


def place(w, x, size, rescale):
    """(w + x) in float32 and its realized change. A vector is rescaled after rounding while that brings it nearer."""
    y = w + x
    got = y - w
    if rescale and size > 0:
        best, c = abs(norm(got) / size - 1), 1.0
        for _ in range(RESCALES):
            n = norm(got)
            if n == 0:
                break
            c *= size / n
            y2 = w + x * c
            got = y2 - w
            miss = abs(norm(got) / size - 1)
            if miss < best:
                best, y = miss, y2
    return y, y - w


# --- a reader ------------------------------------------------------------------------------------------------

class Weights:
    """One checkpoint folder, read tensor by tensor."""

    def __init__(self, folder):
        p = Path(folder) / "model.safetensors"
        self.f = safe_open(str(p), framework="pt")
        self.names = list(self.f.keys())
        with open(p, "rb") as f:                 # the file's head, so that a reader's digest is that of its file
            n = f.read(8)
            self.head = n + f.read(int.from_bytes(n, "little"))
        at = {k: v["data_offsets"][0] for k, v in json.loads(self.head[8:]).items() if k != "__metadata__"}
        if sorted(at, key=at.get) != self.names:
            raise _refuse(f"{p}: the tensors do not lie in the order of their names")

    def get(self, k):
        t = self.f.get_tensor(k)
        if t.dtype != torch.float32:
            raise _refuse(f"{k} is {t.dtype}, not float32")
        return t


def whole_scale(base, draw, rel_norm):
    """0042's one scale, computed as perturb_checkpoint.py computes it, so that the bytes can be the same."""
    gen = torch.Generator(device="cpu").manual_seed(draw)
    theta2 = noise2 = 0.0
    for k in base.names:
        w = base.get(k)
        theta2 += float(w.double().pow(2).sum())
        noise2 += float(torch.randn(w.shape, generator=gen, dtype=torch.float32).double().pow(2).sum())
    return rel_norm * (theta2 ** 0.5) / (noise2 ** 0.5)


def size_limit(arm, kind):
    """The limit on a tensor's size. 0051: `equal` rounds a matrix one way, and noise cannot always be placed at a small vector's size."""
    return {("equal", "matrix"): "equal_matrix_size", ("gauss", "vector"): "drawn_vector_size",
            ("rotation", "vector"): "drawn_vector_size"}.get((arm, kind), f"{kind}_size")


def install(model, k, y):
    """Put y into the model and read it back: what is scored is what was checked."""
    p = dict(model.named_parameters())[k]
    p.data.copy_(y)
    back = p.detach().cpu()
    if back.dtype != torch.float32 or not torch.equal(back, y):
        raise _refuse(f"{k} did not reach the model as it was made")
    return back


def make(arm, step, draw, base, trained, model, cfg, spectra):
    """Write the reader into the model and return its record. Refuses a reader that misses a limit or a digest."""
    limits = cfg["limits"]
    seed = seed_of(arm, step, draw, cfg["seed_key"])
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if set(base.names) != set(trained.names) or set(base.names) != set(dict(model.named_parameters())):
        raise _refuse(f"step 0, step {step} and the model do not hold the same tensors")
    whole = whole_scale(base, draw, cfg["rel_norm"][str(step)]) if arm == "whole" else None
    digest = hashlib.sha256(base.head)
    worst = {k: [0.0, None, 0] for k in ("matrix", "vector", "spectrum", "lean", "cosine", "vector_cosine", "single", "vector_single")}

    def hold(kind, value, limit, what):
        worst[kind][2] += 1                      # how many tensors were held to it
        if not value <= worst[kind][0]:
            worst[kind][:2] = [value, k]
        if not value <= limits[limit]:           # so that a nan is refused
            raise _refuse(f"{arm} step {step} draw {draw}: {k} {what} {value:.2e}, limit {limits[limit]:.0e}")

    want2 = got2 = cross = 0.0
    zeros = total = kept_zero = 0
    for k in base.names:
        w, t = base.get(k), trained.get(k)
        d = t - w
        size = norm(d)
        if arm == "trained":
            y, got = t, d
        elif arm == "whole":
            y = w + torch.randn(w.shape, generator=gen, dtype=torch.float32) * whole
            got = y - w
        else:
            s = None
            if arm != "equal" and d.ndim == 2:
                if (step, k) not in spectra:
                    spectra[(step, k)] = spectrum_of(d)
                s = spectra[(step, k)]
            y, got = place(w, raw_change(arm, d, gen, s), size, rescale=d.ndim == 1 and arm != "signs")
            kind = "matrix" if d.ndim == 2 else "vector"
            hold(kind, abs(norm(got) / size - 1) if size > 0 else float(norm(got) > 0),
                 size_limit(arm, kind), "misses its size by")
            if s is not None and size > 0:
                if arm == "rotation":
                    hold("spectrum", float((singular_values(got) - s[0]).abs().max() / s[0].max()), "spectrum", "misses its spectrum by")
                hold("lean", lean(got, s), "lean_max", "leans on the change's strongest direction by")
            if arm == "signs" and size > 0:
                single = ("single", "single_size") if d.ndim == 2 else ("vector_single", "vector_size")
                hold(single[0], norm(got.abs() - d.abs()) / size, single[1], "misses the size of its single weights by")
        if arm not in ("trained", "equal") and size > 0:
            kind, limit = ("cosine", "matrix_cosine_max") if d.ndim == 2 else ("vector_cosine", "vector_cosine_max")
            hold(kind, abs(dot(got, d)) / (norm(got) * size), limit, "has a cosine with the trained change of")
        want2, got2, cross = want2 + size * size, got2 + dot(got, got), cross + dot(got, d)
        still = d == 0
        zeros, total = zeros + int(still.sum()), total + d.numel()
        kept_zero += int((got[still] == 0).sum())
        digest.update(install(model, k, y.contiguous()).numpy().tobytes())
    whole_miss = abs(math.sqrt(got2 / want2) - 1)
    if not whole_miss <= limits["whole_size"]:
        raise _refuse(f"{arm} step {step} draw {draw}: the whole change misses its size by {whole_miss:.2e}")
    cosine = cross / math.sqrt(want2 * got2)
    if arm not in ("trained", "equal") and not abs(cosine) <= limits["cosine_max"]:
        raise _refuse(f"{arm} step {step} draw {draw}: its cosine with the trained change is {cosine:.2e}; a control has none")
    if arm == "equal" and not abs(cosine - limits["equal_cosine"][str(step)]) <= limits["equal_cosine_off"]:
        raise _refuse(f"equal step {step}: its cosine with the trained change is {cosine:.4f}, not {limits['equal_cosine'][str(step)]}")
    known = {"trained": cfg["weights_sha256"].get(str(step)), "whole": cfg["noise_sha256"].get(f"{step}-{draw}")}
    if arm in known and digest.hexdigest() != known[arm]:
        raise _refuse(f"{arm} step {step} draw {draw}: the weights' digest {digest.hexdigest()[:12]} is not the recorded {str(known[arm])[:12]}")
    return {"arm": arm, "step": step, "draw": draw, "seed": None if arm in ("trained", "equal") else seed,
            "tensors": len(base.names), "weights": total, "unchanged": zeros, "unchanged_kept": kept_zero,
            "trained_norm": math.sqrt(want2), "change_norm": math.sqrt(got2), "whole_size_miss": whole_miss, "worst": worst,
            "cosine_with_trained": cosine, "weights_sha256": digest.hexdigest()}


# --- scoring -------------------------------------------------------------------------------------------------

class Bench:
    """The model on its device, and the four things done with it."""

    def __init__(self, model, scorer, device):
        self.model, self.sc, self.device = model, scorer, device

    @torch.no_grad()
    def cache(self, u, cut=None):
        """The prefix's cache, rows 0 .. prefix-2, from one forward, or from two with a cut."""
        _, _, x, n, _ = u
        ids = torch.from_numpy(x[:n])[None].to(self.device)
        past = None
        for a, b in ([(0, n)] if cut is None else [(0, cut), (cut, n)]):
            pos = torch.arange(a, b, device=self.device)
            past = self.model(input_ids=ids[:, a:b], past_key_values=past, attention_mask=torch.ones(1, b, dtype=torch.long, device=self.device),
                              position_ids=pos[None], cache_position=pos, use_cache=True).past_key_values
        return [(past.layers[i].keys[0, :, :n - 1].permute(1, 0, 2).cpu().clone(),
                 past.layers[i].values[0, :, :n - 1].permute(1, 0, 2).cpu().clone()) for i in range(len(past.layers))]

    @torch.no_grad()
    def logits(self, u, layers):
        """The scorer's own injection and positions."""
        _, _, x, n, e = u
        c = e - n
        cache = self.sc.build_cache(layers, self.device)
        pos = torch.arange(n - 1, n - 1 + c, device=self.device)
        out = self.model(input_ids=torch.from_numpy(x[n - 1:e - 1])[None].to(self.device), past_key_values=cache,
                         attention_mask=torch.ones(1, n - 1 + c, dtype=torch.long, device=self.device),
                         position_ids=pos[None], cache_position=pos, use_cache=True)
        return out.logits[0]


def kl_per_token(a, b, step=64):
    """KL(a || b) per row, natural log, full vocabulary, in float64."""
    out = []
    for i in range(0, a.shape[0], step):
        p, q = torch.log_softmax(a[i:i + step].double(), -1), torch.log_softmax(b[i:i + step].double(), -1)
        out += (p.exp() * (p - q)).sum(-1).tolist()
    return out


def half(layers):
    return [(k.half().float(), v.half().float()) for k, v in layers]


def median_of_means(rows):
    return statistics.median(sum(r) / len(r) for r in rows)


def score(bench, us, stale, arm):
    """One record per unit. The trained readers also carry the float16 path, identity and scrambled."""
    out = []
    for j, u in enumerate(us):
        own = bench.cache(u)
        fresh = bench.logits(u, own)
        r = {"text": u[0], "seq": u[1], "prefix_len": u[3], "tokens": u[4] - u[3], "row_sha256": hashlib.sha256(u[2][:u[4]].tobytes()).hexdigest(),
             "kl": kl_per_token(fresh, bench.logits(u, stale[j])),
             "floor": kl_per_token(fresh, bench.logits(u, bench.cache(u, cut=u[3] // 2)))}
        if arm == "trained":
            h = bench.logits(u, half(own))
            r["kl16"] = kl_per_token(h, bench.logits(u, half(stale[j])))
            r["floor16"] = kl_per_token(fresh, h)
            r["identity"] = float((fresh - bench.logits(u, own)).abs().max())
            same = [i for i, v in enumerate(us) if v[0] == u[0]]
            other = us[same[(same.index(j) + 1) % len(same)]]
            n = u[3]                                 # the next sequence's tokens at this one's prefix length
            r["scrambled"] = kl_per_token(fresh, bench.logits(u, bench.cache((u[0], other[1], other[2], n, n))))
        out.append(r)
    return out


def judge_trained(rows, step, limits):
    """The halts on a trained reader: the path against 0044, identity, scrambled."""
    roll = [r for r in rows if r["text"] == "rollout"]
    want = limits["path"][str(step)]
    got = median_of_means([r["kl16"] for r in roll])
    if not abs(got / want - 1) <= limits["path_rel"]:
        raise _refuse(f"trained step {step} reads {got:.4e} on the float16 path; 0044 has {want:.4e}")
    if max(r["identity"] for r in rows) != 0:
        raise _refuse(f"trained step {step}: the same cache read twice gives different logits")
    for t in sorted({r["text"] for r in rows}):
        m = median_of_means([r["scrambled"] for r in rows if r["text"] == t])
        if not m >= limits["scrambled_min"]:
            raise _refuse(f"trained step {step}: the scrambled cache reads {m:.3f} on {t}, under {limits['scrambled_min']}")


# --- the gate and the run --------------------------------------------------------------------------------------

def load_config(path=None):
    p = Path(path) if path else ROOT / CONFIG
    return tomllib.loads(p.read_text(encoding="utf-8"))["weight_controls"]


def _git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")


def check(cfg, checkpoints, tokens_dir):
    """The entry and the four files it runs on are committed as they stand; every input has its registered digest."""
    head = _git("show", "HEAD:ledger/ledger.md")
    if head.returncode != 0 or f"\n### {cfg['registered_by']} " not in head.stdout:
        raise _refuse(f"no entry {cfg['registered_by']} in the committed ledger")
    for p in ("ledger/ledger.md", CONFIG, TOOL, SCORER):
        if _git("ls-files", "--error-unmatch", p).returncode != 0 or _git("diff", "--quiet", "HEAD", "--", p).returncode != 0:
            raise _refuse(f"{p} is not committed as it stands")
    for g, want in cfg["weights_sha256"].items():
        f = Path(checkpoints) / f"step_{g}" / "model.safetensors"
        if not f.exists() or sha256_file(f) != want:
            raise _refuse(f"{f} is missing or is not the registered file")
    for t in cfg["texts"]:
        for k in ("tokens", "spans"):
            if k in t and (not (Path(tokens_dir) / t[k]).exists() or sha256_file(Path(tokens_dir) / t[k]) != t[f"{k}_sha256"]):
                raise _refuse(f"{t[k]} is missing or is not the registered file")


def _write(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".part")
    tmp.write_text(json.dumps(obj) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(p)


def fingerprint(checkpoints):
    """What a run is made with; a run is finished with the same or not at all."""
    import transformers
    return {"torch": torch.__version__, "transformers": transformers.__version__, "numpy": np.__version__,
            "files": {p: sha256_file(ROOT / p) for p in (CONFIG, TOOL, SCORER)},
            "model_config": sha256_file(Path(checkpoints) / "step_0" / "config.json")}


def step_0(cfg, bench, us, base):
    """(step 0's caches, its floors by text). Two readings of the floor, and the larger one counts:
    `passes`  step 0's own cache from one forward against the same from two;
    `jitter`  step 0 plus 0042's kind of noise at `jitter` times the distance of g = 1, read as a reader is. By the square law
              its true reading is far below any reader's, so what it reads is rounding, on both caches."""
    gen, scale = torch.Generator(device="cpu").manual_seed(seed_of("jitter", 0, 0, cfg["seed_key"])), whole_scale(base, 0, cfg["rel_norm"]["1"])
    for k in base.names:
        install(bench.model, k, base.get(k))
    stale = [bench.cache(u) for u in us]
    passes = [kl_per_token(bench.logits(u, c), bench.logits(u, bench.cache(u, cut=u[3] // 2))) for u, c in zip(us, stale)]
    for k in base.names:
        w = base.get(k)
        install(bench.model, k, w + torch.randn(w.shape, generator=gen, dtype=torch.float32) * (scale * cfg["limits"]["jitter"]))
    jitter = [kl_per_token(bench.logits(u, bench.cache(u)), bench.logits(u, c)) for u, c in zip(us, stale)]
    by = lambda rows, t: median_of_means([r for u, r in zip(us, rows) if u[0] == t])      # noqa: E731
    return stale, {t["name"]: {"passes": by(passes, t["name"]), "jitter": by(jitter, t["name"])} for t in cfg["texts"]}


def run(cfg, checkpoints, tokens_dir, out, model, device, smoke=False, log=print):
    """Step 0's floor, then every reader of the plan. `model` is built from step 0's config. A smoke reads the
    trained readers, and makes the first draw of every other arm at the first and the last kept step without reading it, so that a
    limit or a digest that cannot hold stops it and not the run."""
    out, us = Path(out), units(cfg, tokens_dir)
    limits = cfg["limits"]
    base = Weights(Path(checkpoints) / "step_0")
    if set(base.names) != set(dict(model.named_parameters())):
        raise _refuse("step 0 and the model do not hold the same tensors")
    model.to(torch.float32).to(device).eval()
    bench = Bench(model, load_scorer(), device)
    env = {"schema": SCHEMA, "registered_by": cfg["registered_by"], "device": device.type,
           "card": torch.cuda.get_device_name(device) if device.type == "cuda" else None, **fingerprint(checkpoints)}
    stale, floors = step_0(cfg, bench, us, base)
    f = out / "run.json"
    if f.exists():
        old = json.loads(f.read_text(encoding="utf-8"))
        if {k: v for k, v in old.items() if k != "step_0_floor"} != env:
            raise _refuse(f"{f} is from other files or another machine; a run finishes as it started")
    elif any((out / "readers").glob("*.json")):
        raise _refuse(f"{out} holds readers and no run.json")
    else:
        _write(f, {**env, "step_0_floor": floors})
    log(f"step 0 floor {floors}")
    high = [t for t, v in floors.items() if not max(v.values()) <= limits["floor_max"]]
    if high:
        raise _refuse(f"step 0's float32 floor is over {limits['floor_max']:.0e} on {', '.join(high)}")
    trained, spectra = {}, {}
    ends = {f(int(g) for g in cfg["draws"]["trained"]) for f in (min, max)}
    for name, arm, step, draw in readers(cfg):
        if smoke and arm != "trained" and (draw or step not in ends):
            continue
        rec = out / "readers" / f"{name}.json"
        if rec.exists():
            old = json.loads(rec.read_text(encoding="utf-8"))
            if old["reader"] != name or (old["made"]["arm"], old["made"]["step"], old["made"]["draw"]) != (arm, step, draw):
                raise _refuse(f"{rec} is another reader's record")
            log(f"{name}: on record")
            continue
        if step not in trained:
            trained[step] = Weights(Path(checkpoints) / f"step_{step}")
        with torch.no_grad():
            made = make(arm, step, draw, base, trained[step], model, cfg, spectra)
        if smoke and arm != "trained":
            log(f"{name}: made and not read; its weights are {made['weights_sha256'][:12]}{', as recorded' if arm == 'whole' else ''}")
            continue
        rows = score(bench, us, stale, arm)
        if arm == "trained":
            judge_trained(rows, step, limits)
        _write(rec, {"schema": SCHEMA, "reader": name, "made": made, "rows": rows})
        log(f"{name}: made and scored, {len(rows)} sequences")


def main(argv=None):
    ap = argparse.ArgumentParser(description="controls on the own run's weight change (ledger 0050)")
    ap.add_argument("command", choices=("plan", "check", "run"))
    ap.add_argument("--checkpoints")
    ap.add_argument("--tokens")
    ap.add_argument("--smoke", action="store_true", help="read the trained readers and only make one of every other arm at the first and last step")
    a = ap.parse_args(argv)
    cfg = load_config()
    if a.command == "plan":
        rs = readers(cfg)
        n = sum(t["rows"][1] - t["rows"][0] for t in cfg["texts"])
        print("\n".join(r[0] for r in rs))
        print(f"{len(rs)} readers, {n} sequences each")
        return 0
    if not a.checkpoints or not a.tokens:
        ap.error("check and run need --checkpoints and --tokens")
    try:
        check(cfg, a.checkpoints, a.tokens)
        if a.command == "check":
            print("weight_controls gate ok")
            return 0
        from transformers import AutoConfig, AutoModelForCausalLM
        sc = load_scorer()
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(str(Path(a.checkpoints) / "step_0")), dtype=torch.float32)
        run(cfg, a.checkpoints, a.tokens, ROOT / cfg["results_dir"], model, sc.pick_device("auto"), a.smoke)
    except Refusal as e:
        print(str(e), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
