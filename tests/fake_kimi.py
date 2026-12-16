"""A 27-layer stand-in for Kimi Linear 48B-A3B with the real layer partition, for tests of `tools/kimi_sitting.py`
(numpy only; no torch, no fla).

The layer kinds come from the 1-based `full_attn_layers` of the Kimi config, so the 0-based attention layers are
{3, 7, 11, 15, 19, 23, 26} and the other 20 are linear. Every layer has its own weights, so swapping one layer's
state moves the output and swapping a different layer moves it differently: the per-layer composition the sitting
needs is testable here, where `fake_hybrid.py` (two layers) can only tell the two kinds apart.

The cache mirrors `KimiDynamicCache` field for field and holds its state in the storage dtype, float32, with the
model's layouts: K/V [1, H, T, d], recurrent state [1, H, K, V], conv windows a (q, k, v) triple of [1, D, W]. The
forward computes in float64 from that float32 state and stores float32 back, so a state written to disk and read
back continues bit for bit like the live cache: the restore gate holds on this fake for the reason it should hold
on the pod. A one-pass read and a cached read differ by rounding: the fake's floor.

`FakeBackend` is the test side of the backend seam (`kimi_sitting.TorchBackend` on the pod): it loads a fake by the checkpoint directory's
basename (`base`, `instruct-basecode`, `instruct-owncode`, or anything containing `broken` to fail the load).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

VOCAB, EMB = 37, 8
MLA_HEADS, MLA_DK, MLA_DV = 2, 6, 4
KDA_HEADS, KDA_D = 2, 3
CONV_W = 4
N_LAYERS = 27
FULL_ATTN_1BASED = (4, 8, 12, 16, 20, 24, 27)
MLA, KDA = "full_attention", "linear_attention"
LAYER_TYPES = tuple(MLA if (i + 1) in FULL_ATTN_1BASED else KDA for i in range(N_LAYERS))

# the config.json fields `score_hybrid.expected_shapes` reads, at the fake's sizes
FAKE_CFG = {
    "num_hidden_layers": N_LAYERS, "num_attention_heads": MLA_HEADS, "qk_nope_head_dim": MLA_DK,
    "qk_rope_head_dim": 0, "v_head_dim": MLA_DV, "mla_use_nope": True, "vocab_size": VOCAB,
    "linear_attn_config": {"full_attn_layers": list(FULL_ATTN_1BASED),
                           "kda_layers": [i + 1 for i in range(N_LAYERS) if (i + 1) not in FULL_ATTN_1BASED],
                           "head_dim": KDA_D, "num_heads": KDA_HEADS, "short_conv_kernel_size": CONV_W},
}


class FakeKimiCache:
    def __init__(self, n_layers: int = N_LAYERS):
        self.key_cache = [None] * n_layers
        self.value_cache = [None] * n_layers
        self.recurrent_states = [None] * n_layers
        self.conv_states = [None] * n_layers

    def get_seq_length(self) -> int:
        k = self.key_cache[LAYER_TYPES.index(MLA)]
        return 0 if k is None else int(k.shape[2])


class FakeKimi:
    """Weights from `seed`, plus `delta` times a second draw from `delta_seed` (an 'Instruct' near the 'Base')."""

    def __init__(self, seed: int = 0, delta: float = 0.0, delta_seed: int = 1):
        base, pert = np.random.default_rng(seed), np.random.default_rng(delta_seed)

        def w(*shape, scale=0.3):
            return base.normal(size=shape) * scale + delta * pert.normal(size=shape) * scale

        self.emb = w(VOCAB, EMB, scale=0.5)
        self.layers = []
        D = KDA_HEADS * KDA_D
        for t in LAYER_TYPES:
            if t == MLA:
                self.layers.append({"wq": w(EMB, MLA_HEADS * MLA_DK), "wk": w(EMB, MLA_HEADS * MLA_DK),
                                    "wv": w(EMB, MLA_HEADS * MLA_DV), "wo": w(MLA_HEADS * MLA_DV, EMB, scale=0.2)})
            else:
                self.layers.append({"pq": w(EMB, D), "pk": w(EMB, D), "pv": w(EMB, D), "conv": w(3, D, CONV_W),
                                    "pg": w(EMB, KDA_HEADS), "pb": w(EMB, KDA_HEADS), "po": w(D, EMB, scale=0.2)})
        self.unemb = w(EMB, VOCAB, scale=0.5)

    def _mla(self, x, cache, i):
        p, T = self.layers[i], x.shape[0]
        q = (x @ p["wq"]).reshape(T, MLA_HEADS, MLA_DK).transpose(1, 0, 2)
        k = (x @ p["wk"]).reshape(T, MLA_HEADS, MLA_DK).transpose(1, 0, 2).astype(np.float32)
        v = (x @ p["wv"]).reshape(T, MLA_HEADS, MLA_DV).transpose(1, 0, 2).astype(np.float32)
        if cache.key_cache[i] is not None:
            k = np.concatenate([cache.key_cache[i][0], k], axis=1)
            v = np.concatenate([cache.value_cache[i][0], v], axis=1)
        cache.key_cache[i], cache.value_cache[i] = k[None], v[None]
        k, v = k.astype(np.float64), v.astype(np.float64)
        past = k.shape[1] - T
        out = np.zeros((T, MLA_HEADS, MLA_DV))
        mask = np.tril(np.ones((T, past + T), dtype=bool), k=past)
        for h in range(MLA_HEADS):
            s = np.where(mask, q[h] @ k[h].T / np.sqrt(MLA_DK), -np.inf)
            e = np.exp(s - s.max(axis=1, keepdims=True))
            out[:, h] = (e / e.sum(axis=1, keepdims=True)) @ v[h]
        return out.reshape(T, -1) @ p["wo"]

    @staticmethod
    def _conv(u, w, state):
        """A causal width-W convolution over [state window; u]; every window value is held in float32."""
        T, D = u.shape
        past = np.zeros((D, CONV_W), dtype=np.float32) if state is None else state[0].astype(np.float32)
        seq = np.concatenate([past, u.T.astype(np.float32)], axis=1).astype(np.float64)     # [D, W + T]
        win = np.lib.stride_tricks.sliding_window_view(seq, CONV_W, axis=1)[:, 1:T + 1]      # [D, T, W]
        y = (win * w[:, None, :]).sum(axis=2).T
        return np.tanh(y), np.ascontiguousarray(seq[:, -CONV_W:].astype(np.float32))[None]

    def _kda(self, x, cache, i):
        p, T = self.layers[i], x.shape[0]
        cs = cache.conv_states[i] or (None, None, None)
        q, cq = self._conv(x @ p["pq"], p["conv"][0], cs[0])
        k, ck = self._conv(x @ p["pk"], p["conv"][1], cs[1])
        v, cv = self._conv(x @ p["pv"], p["conv"][2], cs[2])
        q = q.reshape(T, KDA_HEADS, KDA_D)
        k = k.reshape(T, KDA_HEADS, KDA_D)
        v = v.reshape(T, KDA_HEADS, KDA_D)
        q = q / np.linalg.norm(q, axis=-1, keepdims=True).clip(1e-9)
        k = k / np.linalg.norm(k, axis=-1, keepdims=True).clip(1e-9)
        decay = np.exp(-np.log1p(np.exp(x @ p["pg"])))
        beta = 1.0 / (1.0 + np.exp(-(x @ p["pb"])))
        S = cache.recurrent_states[i]
        if S is not None and S.dtype != np.float32:
            raise TypeError("recurrent state must be float32 (the fused kernel asserts it)")
        S = np.zeros((KDA_HEADS, KDA_D, KDA_D)) if S is None else S[0].astype(np.float64)
        out = np.empty((T, KDA_HEADS, KDA_D))
        for t in range(T):                                    # all heads at once; the recurrence is sequential in t
            S = S * decay[t][:, None, None]
            err = v[t] - np.einsum("hkv,hk->hv", S, k[t])
            S = S + beta[t][:, None, None] * k[t][:, :, None] * err[:, None, :]
            out[t] = np.einsum("hkv,hk->hv", S, q[t])
        cache.recurrent_states[i] = S.astype(np.float32)[None]
        cache.conv_states[i] = (cq, ck, cv)
        return out.reshape(T, -1) @ p["po"]

    def forward(self, tokens, cache: FakeKimiCache) -> np.ndarray:
        """float32 logits [T, VOCAB] for `tokens` continuing `cache`, which is updated in place."""
        x = self.emb[np.asarray(tokens, dtype=np.int64)]
        for i, t in enumerate(LAYER_TYPES):
            x = x + (self._mla(x, cache, i) if t == MLA else self._kda(x, cache, i))
        return (x @ self.unemb).astype(np.float32)


def fake_code_sha256(which: str) -> str:
    """The 'modeling file' a fake load reports: Base's for `base` and `instruct-basecode`, Instruct's otherwise."""
    return hashlib.sha256(f"fake-modeling-{which}".encode()).hexdigest()


MODELS = {"base": dict(seed=0), "instruct-basecode": dict(seed=0, delta=0.6), "instruct-owncode": dict(seed=0, delta=0.6)}


class FakeBackend:
    """The test side of the seam `kimi_sitting.TorchBackend` serves on the pod. Counts loads; `peak` is fixed."""
    activation_dtype = "float32"
    device_type = "cpu"

    def __init__(self, owncode_offset: float = 0.0):
        self.model = None
        self.loads = []
        self.owncode_offset = owncode_offset

    def load(self, ckpt: Path) -> dict:
        name = Path(ckpt).name
        if "broken" in name:
            raise RuntimeError(f"fake load failure for {name}")
        kw = dict(MODELS[name])
        if name == "instruct-owncode":
            kw["delta"] += self.owncode_offset
        self.model = FakeKimi(**kw)
        self.loads.append(name)
        code = fake_code_sha256("instruct" if name == "instruct-owncode" else "base")
        return {"load_s": 0.0, "config": FAKE_CFG, "model_code_sha256": code, "model_code_file": f"fake/{name}.py",
                "attn_implementation": "fake", "checkpoint": {"fake": name}}

    def unload(self) -> None:
        self.model = None

    def full_read(self, ids, start: int) -> np.ndarray:
        return self.model.forward(ids, FakeKimiCache())[start:]

    def prefill(self, ids):
        cache = FakeKimiCache()
        self.model.forward(ids, cache)
        return cache

    def continue_(self, cache, ids) -> np.ndarray:
        return self.model.forward(ids, cache)

    def lists_of(self, cache):
        return cache.key_cache, cache.value_cache, cache.recurrent_states, cache.conv_states

    def to_numpy(self, a, kind):
        return np.array(a, copy=True)

    def from_numpy(self, a, kind):
        return np.array(a, copy=True)

    def new_cache(self):
        return FakeKimiCache()

    def observed_shapes(self, cache) -> dict:
        key, val, rec, conv = self.lists_of(cache)
        return {"key_cache": [None if k is None else tuple(k.shape) for k in key],
                "value_cache": [None if v is None else tuple(v.shape) for v in val],
                "recurrent": [None if r is None else (str(r.dtype), tuple(r.shape)) for r in rec],
                "conv": [None if c is None else [tuple(x.shape) for x in c] for c in conv]}

    def reset_peak(self) -> None:
        pass

    def peak_bytes(self):
        return 123

    def runtime(self) -> dict:
        return {"python": "fake", "torch": "fake", "transformers": "fake", "fla": "fake", "numpy": np.__version__}

    def kernel_settings(self) -> dict:
        return {"fake": True}

    def card(self) -> dict:
        return {"name": "fake", "count": 1}
