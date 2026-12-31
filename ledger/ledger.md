# Ledger — lag-ladder

House style, borrowed with provenance {sourceRepo: linear-ceiling, filePath: ledger/ledger.md,
commitSha: 888f745084c63eb52d114acd951dc787db82a71a} (which borrowed it from kv-transfer-replication
docs/ledger.md): hypotheses are pre-registered before any run; verdicts are stated against the rule
as written, before considering which outcome is more interesting to report; entries are numbered,
dated and immutable — an amendment is a new entry, never an edit; status tags are `[VALIDATED]`
(ran, and survived an independent attempt to refute it), `[BASELINE]` (ran; numbers here),
`[STRETCH]` (designed, not run), `[FUTURE]` (not designed), `[SUPERSEDED]`.

From entry 0002 on, every entry records `prior-entries-sha256:` over the entries section above it.
A verdict cell changes only with a machine-readable line `verdict: H-XX = <VERDICT>` in a numbered
entry. Both are recomputed by `ledger_check` in CI, which also refuses any edit to an entry block
already committed at the base revision (the trailing entry included).

## Hypotheses (pre-registered; verdict column is the only cell that ever changes, and only via a numbered entry)

| id | statement | decided by | verdict |
|---|---|---|---|

No hypothesis is registered yet. The first registration is the pilot's (design §9 step 4).

## Entries

### 0001 — 2026-09-22 — Repo created; chassis, pins and the 2026-09-22 rulings on record

**What this repo is.** The measurement repo for *Holdover* — a KV cache held over a weight update.
Writer θ_t, reader θ_{t+k}; every statistic is indexed by the rung k. Design:
`docs/2026-09-19-holdover-design.md` (moved here from linear-ceiling, where it was never committed),
which inherits linear-ceiling's `docs/2026-09-02-e-rl-design.md` at commit `888f745` for the
instrument, controls and dumps.

**Separate repo, by ruling.** linear-ceiling's chassis is COPIED, not shared, so a repo under
active amendment cannot move this one's gates: `hashing`, `rng`, `seal`, `upstream_gate` verbatim;
`config`, `ledger_check`, `lint_scope` adapted — what changed is stated in each module's docstring
and in `UPSTREAM.md`. Every copied module carries `{sourceRepo, filePath, commitSha}` there.

**Inherited definitions, cited not recomputed.** f*(τ) — the oracle selective-recompute fraction —
and τ_K = 0.3186 (= 1 − 0.6814, the archived k = 1 held-out R²) are linear-ceiling ledger entry 0023
(commit `19e91286f680eaacb462733a26d24a233a14fb69`), with the τ ladder {0.3186, 0.10, 0.03} from the
same entry's descriptive addition. This repo does not recalibrate τ; if it ever does, that is a new
entry here naming the new value and the reason.

**Upstreams.** Instrument: `kv-transfer-replication` pinned at
`063f4023fdde67dedbee01a92518ce7f83f6cf5d` (its HEAD today; the Pair revision field is not in it —
design §9 step 2 re-pins). Checkpoint producer: none pinned. `ServiceNow/PipelineRL` main was
observed at `58d393458625ad63ed539f2dcd072c85700c557f` today and is recorded so a later pin can
state what moved; it is not a dependency.

**Rulings of 2026-09-22 (operator; the picked option text is quoted in the design doc §10).**
R6 — Oct 12 (ARR October cycle) dropped; the pilot decides the venue. R7 — primary framing is
prefix-cache persistence: the lag of a prefix cache that is never invalidated is unbounded, so the
long OLMo tail is the engine-relevant result and the 8-shot condition is primary. R8 — OLMo-2-0425-1B-
RLVR1 (13 revisions, stride 200) is the only source until the pilot shows signal; the own run and its
producer are deferred. R9 — this scaffold. Open with recommendations on record: R1–R5 (design §10).

**Scope sentence** (held verbatim in README.md; `lint_scope` refuses a paraphrase anywhere else): The
ladder measures what a KV cache written under one policy checkpoint costs when read under a later
one, as a function of how many optimizer updates apart they are; it does not train on stale
rollouts and does not measure serving latency.

**Status of everything here:** `[FUTURE]` for the pilot, `[STRETCH]` for the design's statistics
(A)–(C). Nothing has run. `config/pilot.toml` carries the design's proposed values with
`registered_by = ""`; the registering entry fixes them.

### 0002 — 2026-09-24 — Ruling: kv-transfer-replication is the instrument for statistic (A) only

prior-entries-sha256: 51bd44723ec5e1e969990966c57d5c889925a3967a0307261383f58e159c7710

**Ruling (operator, 2026-09-24, verbatim):** "kv-transfer-replication stays the instrument for (A) only."

**What it fixes.** Entry 0001 pinned `kv-transfer-replication` as *the* instrument. This entry narrows
that: the upstream is invoked for statistic (A) — the dump writer (`scripts/dump_kv.py`,
`kvt/data.py::dump_kv`) and the per-token scorer (`scripts/score_positions.py --per-token`,
`kvt/pertoken.py`), so that f*(τ_K) is computed by the same bytes that defined it (linear-ceiling
entry 0023) — and for nothing else. Statistic (B)'s log-prob scorer and statistic (C)'s swap scorer
(generation under a supplied cache; design §3) are built in `src/lag_ladder/`, not upstream.

**What it does not change.** τ_K = 0.3186 and the τ ladder (0001); the read-only rule and the
ancestry pin (`UPSTREAM.md` §1); the one upstream change this lane still needs — `kvt/pairs.py::Pair`
gaining a revision / local-path field, plus the bridge items G1, G4, G5 of
`docs/2026-09-24-seed-bridge-pipelinerl-instrument.md` — each of which lands upstream by the
operator's commit and is re-pinned here by a numbered entry.

**Why.** The upstream is a cross-model KV-transfer replication; Holdover uses its dump writer and a
~100-line scorer. Keeping (A) there preserves "same bytes" comparability with Carryover; putting
Holdover-specific generation code there would make an unrelated repository carry async-RL logic
and widen every future re-pin. The alternative — porting the (A) instrument into this repo — was
declined for now; it may be reopened by a new entry if the instrument cannot run on the
operator's local machine (seed G4).

**Consequences recorded elsewhere in this commit set:** design doc §10 (R10) and §11; `UPSTREAM.md`
§1 scope line; `CLAUDE.md` rules; seed §1 precondition marked ruled.

### 0003 — 2026-09-30 — Re-pin: instrument at 9ca6258 (Pair revision/local_path, device(), --dtype, CI)

prior-entries-sha256: b5e0ecf0f2a7201665f4c86aa1eec37fdaeb2ac2ae187672548092424773bdcc

**What it fixes.** `INSTRUMENT_SHA` moves from `063f4023fdde67dedbee01a92518ce7f83f6cf5d` to
`9ca6258c91acf5c43b74026a7cc3649d61165104` — kv-transfer-replication `main` after the operator's
fast-forward of `holdover-instrument` (commits e54c102, 47bdd39, 8b72f19, 9ca6258). This is the
re-pin entry 0002 and `UPSTREAM.md` §1 reserved for "the entry that lands `kvt/pairs.py::Pair`'s
revision / local-path field" (design §9 step 2).

**What the pin now carries, on the (A) paths.** `Pair.with_revision` / `with_local_path` /
`resolve(which)`; `dump_kv` records `revision`, `local_path`, `load_dtype` in meta.json (the nine
prior keys unchanged); `kvt.models.device()` prefers cuda, mps, cpu with `KVT_DEVICE` override;
`--dtype` on the dump (K/V stay float16 on disk); `kvt-dump` / `kvt-score-positions` entry points;
`--probe`; a CI workflow. `scripts/score_positions.py` and `kvt/pertoken.py` are byte-identical to
063f402, so f*(τ_K) is still computed by the bytes linear-ceiling 0023 defined it with.

**Basis.** Upstream suite 165 passed at 8b72f19 and 9ca6258 (CI run 36094690258 green on 8b72f19;
local run 2026-09-27 and 2026-09-30); `git diff --stat 063f402 9ca6258 -- scripts/score_positions.py
kvt/pertoken.py` is empty (re-run 2026-09-30 by the appending session: empty; `origin/main` =
`origin/holdover-instrument` = 9ca6258; `git status --porcelain -- kvt scripts` empty; 9ca6258 is
docs-only over 8b72f19); e54c102 and 47bdd39 are individually broken trees (ImportError DTYPES),
documented in the upstream brief `docs/handoff/2026-09-25-holdover-instrument.md` — the pin is the
tip, never an intermediate.

**What it does not change.** τ_K = 0.3186 and the ladder (0001); R10 scope (0002); `config/pilot.toml`
stays UNREGISTERED with `upstream_sha = "UPSTREAM_SHA_PENDING"` — the registering entry fills it.
Not in this pin: kv-transfer-replication PR #2 (G3 checkpoint manifests, per-side `ModelRef`),
which conflicts with this branch in four files and awaits the operator's design ruling; it will be
a later entry.

**Consequences in this commit set:** `src/lag_ladder/__init__.py::INSTRUMENT_SHA`; `UPSTREAM.md` §1
pinned-commit line and its re-pin sentence; design §6 "fork" sentence amended per the 2026-09-25
checkpoint-config learning (handoff 2026-09-25 named this for the same commit).

### 0004 — 2026-10-08 — Re-pin: instrument at 0d27c68 (G3 checkpoint provenance, per-side ModelRef)

prior-entries-sha256: 88fea86e5df18f2bdeb550ef3ee665d31a40530b8b36a9eb0446ed33a3792c3c

**What it fixes.** `INSTRUMENT_SHA` moves from `9ca6258c91acf5c43b74026a7cc3649d61165104` to
`0d27c6856c7ed6e138bb0540f3874a7e5d37a0fb` — kv-transfer-replication `main` after the operator merged
PR #1 (`50983a2`, Llama 3 pair, 2026-09-30; touches `kvt/pairs.py` only) and PR #2 (`0d27c68`, G3
checkpoint provenance, 2026-10-01 04:00Z). This is the entry 0003 reserved for PR #2 ("it will be a
later entry"). The merge is the design ruling 0003 was waiting on: G3's per-side `ModelRef` replaces
task 1's `Pair.with_revision` / `with_local_path` / `resolve`.

**What the pin now carries, on the (A) paths.** Two of the four changed: `scripts/dump_kv.py` and
`kvt/data.py`. `Pair` gains per-side `source_revision` / `source_local_path` / `target_revision` /
`target_local_path` and `model_ref(which)`; `kvt-dump --revision` / `--local-path` apply to the
`--which` model only and are refused when the pair already pins that side. The dump hashes the
checkpoint before loading (`record_checkpoint`), loads exactly the hashed ref, re-verifies after the
dump (a changed checkpoint renames meta.json to `meta.json.INVALID`), writes `checkpoint_manifest.json`,
and records a `checkpoint` provenance block in meta.json; 0003's `revision` / `local_path` keys are
gone and `model` is the provenance's model_id. `KVDump.load` verifies provenance on every load and
raises `CheckpointMismatch` when the checkpoint is changed, missing or unlocatable; dumps without
provenance load as before. `scripts/score_positions.py` and `kvt/pertoken.py` are byte-identical to
063f402 and 9ca6258, so f*(τ_K) is still computed by the bytes linear-ceiling 0023 defined it with.

**Basis.** Upstream suite 191 passed at 0d27c68 (CI run 36813097382 green 2026-10-01; local run
2026-10-08 in the upstream's own venv); `git diff --stat 063f402 0d27c68 -- scripts/score_positions.py
kvt/pertoken.py` empty (re-run 2026-10-08); `origin/main` = local `main` = 0d27c68 and
`git status --porcelain -- kvt scripts` empty; the gate against the 9ca6258 pin said `REFUSED` on the
live tree 2026-10-08 — the gate working; the answer is this entry, not a wider path tuple.

**What it does not change.** τ_K = 0.3186 and the ladder (0001); R10 scope (0002); `config/pilot.toml`
stays UNREGISTERED with `upstream_sha = "UPSTREAM_SHA_PENDING"` — the registering entry fills it. A
lag-ladder driver that reads dumps must expect `CheckpointMismatch` and the `checkpoint` block in
place of `revision` / `local_path` (design work, not this entry).

**Consequences in this commit set:** `src/lag_ladder/__init__.py::INSTRUMENT_SHA`; `UPSTREAM.md` §1
pinned-commit line and its re-pin sentence; `UPSTREAM.md` §2 "fork" sentence aligned with design §6
(per-step checkpoints are config, learning 2026-09-25 — no fork; a producer pin records the author sha).

### 0005 — 2026-10-09 — Pilot registered: f*(τ_K) on the OLMo-2 RLVR1 ladder, statistic (A) only

prior-entries-sha256: 909907063ec5641b9ac2cdd1e675a99406705a69ef172e5e93222e0c48a25c0f

**Registers** `config/pilot.toml`, now `registered_by = "0005"`: source `allenai/OLMo-2-0425-1B-RLVR1`,
the thirteen `step_*` revisions at stride 200, anchors `step_200` and `step_1200`, held-out sequences
[40, 50) of the instrument's `data/tokens/olmo2-1b-rlvr1_n50_len1024_seed0.npy` (FineWeb-Edu
`sample-10BT`, streaming, shuffle seed 0, fifty sequences of 1,024 tokens, made by the instrument's
`prepare_tokens` on 2026-10-09; sha256 `462a7a743326085462a8fdf0f7a63d79045167e71b596230117066e7ac2eeeeb`;
the instrument ignores `data/`, so the file travels by hash and the driver refuses any other), forward
dtype float32, seed 0. Rule: median over held-out sequences of f*(τ_K = 0.3186) on the K read-out;
HOLDS ≤ 0.15, DEGRADES ≥ 0.50, UNRESOLVED between; τ ladder {0.3186, 0.10, 0.03} descriptive. τ_K and
f* are linear-ceiling 0023 (entry 0001), not recalibrated. Ruled 2026-10-09: dtype, grid, bounds, seal.

**Instrument.** Re-pinned at kv-transfer-replication `1380635da3b80cb5b8e669fab0eee87438abfa96` (`main`
after PR #3: the pair `olmo2-1b-rlvr1`, both sides the same model id, revisions pinned per dump through
`--revision`). The four (A) paths are byte-identical to `0d27c68` (0004): `git diff --stat 0d27c68
1380635 -- scripts/dump_kv.py kvt/data.py scripts/score_positions.py kvt/pertoken.py` is empty.
`INSTRUMENT_SHA`, `UPSTREAM.md` §1 and `pilot.toml.upstream_sha` agree.

**Construction** (`lag_ladder.pilot`). Per anchor a, later revision r and held-out sequence: two
stride-1 single-sequence prefill dumps of the same tokens (the pinned scorer reads one sequence at a
time), scored at every position with the writer's K as the candidate and the reader's own K as the
reference; f*(τ) from the per-token record (`lag_ladder.fstar_record`, which refuses unless the record
hashes, sums to the recorded SSE and reproduces 1 − R²). Per-sequence f*, then the median per lag.

**Controls, run before any rung; the run halts on failure.** Identity: an anchor read by itself must
give f*(τ_K) ≤ 0.0 on every sequence. Scrambled: an anchor's cache for one sequence read against the
same revision's cache for the next held-out sequence must give a median f*(τ_K) ≥ 0.90; below it no
ladder table is produced. Both bounds are stated judgment. Kernel identity on the run machine (Apple
M6, MPS against CPU, float32, 48 tokens, this pin's bytes): OLMo-2-1B `step_200` 1 − R² = 1.7e-9 on K,
per-token centered deviation ≤ 6.6e-9, f* = 0 at every rung; the on-disk float16 arrays differ by at
most one ulp; attention kernel `sdpa_repeat_kv` on both devices. Same on Qwen3-0.6B (1 − R² = 3.0e-9).
The model loads under the instrument: 16 layers, 16 KV heads, d_h 128, peak 5.99 GB at 48 tokens.

**Seal.** `ledger/predictions/olmo2-1b-rlvr1.json`, sidecar sha256 `31f4e5659db321dba1c4c157d29826a9c3056978de933da9320fa37d9a874bde`, written
before any dump: from anchor `step_200`, median f*(τ_K) ≤ 0.15 at lag 200 (HOLDS) and ≥ 0.50 at lag
2400 (DEGRADES).

**Not registered here.** Statistics (B) and (C); the second prompt set (G7: the pilot reads FineWeb-Edu
only); the own run (R8); the precision (G1) and origin (G2) controls; hypotheses, which the verdict entry
states against this rule once `summarize_pilot` has run.

**Consequences in this commit set:** `config/pilot.toml` (`registered_by`, `upstream_sha`,
`tokens_sha256`); `src/lag_ladder/__init__.py::INSTRUMENT_SHA`; `UPSTREAM.md` §1; the sealed prediction
and its sidecar; `tests/test_config.py` (the repo config is now registered).

### 0006 — 2026-10-09 — Pilot outcome: f*(τ_K) is 0 at every lag to 2400 on OLMo-2 RLVR1; the cache HOLDS [BASELINE]

prior-entries-sha256: 7522fe8ef0b25aac3524b8ccb4c1026bc9cae356d508a2b034575f5421c073ad

**Ran** as registered by 0005: 230 jobs (130 dumps, 230 scores) on the run machine, 2026-10-09
16:28–17:02 UTC, instrument `1380635`, no halt, `run.json` complete; `summary.json` (sha256
`c8290607b615b6f0…`) recomputed from the score records on two machines with identical values on every
field the rule reads (`run.json` sha256 `3ae7d871f9174382…`).

**Controls passed on both anchors.** Identity: f*(τ_K) = 0 on all ten sequences (bound 0.0). Scrambled:
median f*(τ_K) = 0.999 on both anchors (bound 0.90) — the instrument sees the cache.

**Outcome against the rule** (median over held-out sequences [40, 50) of f*(τ_K = 0.3186), K read-out):

| anchor | lags | median f*(τ_K) | f*(0.10), f*(0.03) | band |
|---|---|---|---|---|
| step_200 | 200, 400, …, 2400 (12 rungs) | 0.0 at every rung | 0.0 at every rung | HOLDS at every rung |
| step_1200 | 200, 400, …, 1400 (7 rungs) | 0.0 at every rung | 0.0 at every rung | HOLDS at every rung |

Descriptive, in R²'s units (0023): the whole-cache deviation 1 − R²(K), median over sequences, rises
from 5.5e-5 at lag 200 to 7.3e-4 at lag 2200 from step_200 and flattens from lag ~1200; from step_1200 it
is 4.6e-5 at lag 200 and 3.1e-4 at lag 1400 — about two thirds of the first anchor's at the same lag.
The worst single sequence at any lag is 1.2e-2 (step_200 → step_2400), under the ladder's floor 0.03; the
worst layer is the last (1.2e-3 median at lag 2400) and deviation grows with depth; the largest
single-token deviation observed is 0.70 (one token of 10,240 at lag 2400). f* removes by the mean, and
the mean never reaches 0.03.

**Seal.** The sealed prediction (0005: HOLDS at lag 200, DEGRADES at lag 2400 from step_200) is **met at
lag 200 and falsified at lag 2400**; the outcome is the "holds throughout" shape.

**What the design's rule says** (§9 step 3, ruled 2026-09-22: "if f* ≈ 0 out to lag 2400: short note,
lane closed"): on this source, statistic (A) reads no cost of a stale K cache at any lag the published
ladder offers. Whether the lane closes, or moves to a source whose updates are larger (the RLVR
updates here move K by under a tenth of a percent of its variance), is the operator's ruling, not this
entry's. No hypothesis was registered for the pilot; nothing in the table changes. Status: [BASELINE] —
ran, numbers here, not refuted.

**Not measured.** Statistics (B) and (C); the V read-out as a verdict (recorded in every report, not
read by the rule); the second prompt set (G7); any lag below 200.

### 0007 — 2026-10-09 — Ruling: the ladder's axis is weight distance; the lag ladder is one source of it

prior-entries-sha256: 16ad43d9a4b9afdd8abc795734f7ca2b9e0616bd9fa831239c76baf9f9a7a589

**Ruled 2026-10-09, after 0006** ("re-aim at weight-distance"). The pilot read f*(τ_K) = 0 at every published
lag because the quantity the cache responds to is the distance between the writer's and the reader's
weights, and 2,400 RLVR optimizer steps on this model put almost none on the axis. Lag in optimizer steps
is not the quantity; relative weight distance is, and an RL run's lag is one way of producing it.

**What the lane measures from here** (the scope sentence is unchanged; "how many optimizer updates apart"
is read through the distance those updates produced): f*(τ) as a function of the relative L2 distance
between writer and reader over the **whole parameter vector** (R-D1; the K-projection distance is reported
beside it), with real training directions as labelled points and an isotropic-noise ladder as the
calibrated backbone — design §3's NULL arm, promoted from control to axis.

- **R-D2 — the backbone:** one checkpoint (OLMo-2 RLVR1 `step_200`) perturbed by seeded isotropic Gaussian
  noise at relative norms {1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1}, each written as a local checkpoint
  and read against the clean checkpoint, ten held-out sequences per rung.
- **R-D3 — the real points:** the Qwen2.5-1.5B family (base → Instruct, base → Math, Math → R1-Distill;
  same architecture, safetensors; Math and R1-Distill carry a different RoPE base, compared in content
  space as the instrument does) and the OLMo-2 1B chain SFT → DPO → RLVR1 (SFT and DPO ship `.bin` weights
  and enter through a converted local checkpoint whose provenance the registering entry records).
- **R-D5 — framing:** the async-RL framing stays. The first result is the pilot's: on a published RL
  ladder the cache never goes stale; the distance curve says why, and where it would.

**Measured today, descriptive, not of record:** relative weight distances on OLMo-2 1B — one RLVR rung
~1e-4, the whole RLVR ladder ~4e-4, SFT → DPO ~9e-4, and the public base checkpoint unrelated to the
post-training lineage (near-zero cosine on every matrix; it is excluded as a writer). These came from an
ad-hoc script over Hub files, not from a summarizer over `results/`, so they are not ledger numbers; the
registering entry's run re-derives every distance from the dumped checkpoints' manifests.

**Open before registration:** the sealed prediction for the backbone (the distance at which median
f*(τ_K) first leaves HOLDS) — R-D4; the rung list and controls for each pair; the conversion step's
provenance rule. Nothing is registered by this entry; `config/pilot.toml` (0005) stands as run.

### 0008 — 2026-10-09 — Weight-distance ladder registered: the isotropic backbone and six real rungs, statistic (A)

prior-entries-sha256: 7239bd4913c034602a9843993cfcf902b18ce2453315f03180c6e77f341e9d92

**Registers** `config/distance.toml`, now `registered_by = "0008"`. Rule: per rung, median over held-out
sequences [40, 50) of f*(τ_K = 0.3186) on the K read-out; HOLDS ≤ 0.15, DEGRADES ≥ 0.50, UNRESOLVED between;
τ ladder {0.3186, 0.10, 0.03} descriptive. The x-axis is the relative L2 distance between writer and reader
over the whole parameter vector, recomputed from the dumped checkpoints by `tools/weight_distance.py` and tied
to the dumps' checkpoint manifests by file hash; the K-projection distance is reported beside it (0007,
R-D1). Forward dtype float32, seed 0.

**Backbone (R-D2).** OLMo-2 RLVR1 `step_200` perturbed by seeded isotropic Gaussian noise at relative norms
{1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1} — `tools/perturb_checkpoint.py`: one standard-normal draw per
element, one global scale so the whole-vector relative norm equals the target, float32 output, provenance with
the realized norm — each read against the clean checkpoint. Seven rungs; a perturbed checkpoint's weights are
deleted after its last score, its provenance and manifest stay.

**Real rungs (R-D3).** OLMo-2 1B: SFT → DPO, DPO → RLVR1 `step_200`, SFT → RLVR1 `step_2600`; SFT and DPO
ship `pytorch_model.bin` and enter as local safetensors checkpoints written by `tools/convert_bin_checkpoint.py`
from Hub commits 0d85a3d03787 and c4b0485961ab (output sha256 e39d408cae53… and 70a636cfea16…), weights unchanged in their
stored dtype. Qwen2.5-1.5B: base → Instruct, base → Math, Math → R1-Distill (pairs `qwen2.5-1.5b-to-instruct`,
`qwen2.5-1.5b-to-math`, `qwen2.5-math-1.5b-to-r1-distill`; Math and R1-Distill carry `rope_theta` 1e4 against
the base's 1e6 and are compared in content space, as the instrument does). Six rungs. Held-out tokens: OLMo as
0005 (sha256 `462a7a74…`); Qwen `data/tokens/qwen2.5-1.5b-to-instruct_n50_len1024_seed0.npy` (FineWeb-Edu,
`prepare_tokens` seed 0, sha256 01bd7698f741…), shared by the three Qwen pairs.

**Instrument.** Re-pinned at kv-transfer-replication 5d4aa4a98b40f5ab37dd83ebb6b2ee802203994a (`main` after the three Qwen pairs merged); the
four (A) paths are byte-identical to `0d27c68` (0004).

**Controls**, per distinct writer checkpoint, before any rung that uses it; the run halts on failure: identity
f*(τ_K) ≤ 0.0 on every sequence; scrambled median f*(τ_K) ≥ 0.90. Six writers: the two converted OLMo
checkpoints, RLVR1 `step_200`, and the three Qwen writers.

**Seal.** `ledger/predictions/weight-distance.json`, sidecar sha256 `94a315dfddd4d8ad8c71215d88ffc3aacd2e9baf708e196241e6308019b642b8`,
written before any dump (R-D4, ruled 2026-10-09): the backbone's median f*(τ_K) stays within HOLDS through
1e-3, first exceeds 0.15 at 3e-3, and is DEGRADES by 1e-2; a real direction at matched distance reads a
higher median f*(τ_K) than the nearest isotropic rung.

**Not registered here.** Statistics (B) and (C); the own run (R8); any hypothesis in the table. The pilot's
registration (0005) stands as run.

### 0009 — 2026-10-09 — Weight-distance outcome: the backbone HOLDS through 3e-2 and DEGRADES at 1e-1; the sealed knee at 3e-3 is falsified; real directions tie it in f* [BASELINE]

prior-entries-sha256: 555bc9c46403fc5df18d49c25238869f722ec981fb524ef979b54c5dc181a52d

**Ran** as registered by 0008: 250 jobs on the run machine, 2026-10-09 19:32–20:20 UTC, instrument
`5d4aa4a`, no halt, `run.json` complete (sha256 `b398ce827090…`); `summary.json` (sha256 `53f65ab75363…`)
recomputed from the score and distance records on two machines with identical values on every field the rule
reads. Each rung's distance is tied by file hash to the checkpoint manifests of the two dumps it compares.

**Controls passed on all six writers.** Identity: f*(τ_K) = 0 on every sequence (bound 0.0). Scrambled:
median f*(τ_K) = 0.999 on every writer (bound 0.90).

**Outcome against the rule** (median over held-out sequences [40, 50) of f*(τ_K = 0.3186), K read-out; rungs
by relative L2 weight distance over the whole parameter vector, K-projection distance beside it; the median
1 − R²(K) is descriptive, in 0023's units):

| rung | kind | rel. distance, whole | k_proj | median f*(τ_K) | f*(0.10) | f*(0.03) | band | median 1 − R²(K) |
|---|---|---|---|---|---|---|---|---|
| `olmo-dpo-to-rlvr1-step_200` | real | 8.6e-05 | 6.1e-04 | 0.000 | 0.000 | 0.000 | HOLDS | 8.8e-05 |
| `noise-0.0001` | noise | 1.0e-04 | 5.4e-04 | 0.000 | 0.000 | 0.000 | HOLDS | 1.1e-06 |
| `noise-0.0003` | noise | 3.0e-04 | 1.6e-03 | 0.000 | 0.000 | 0.000 | HOLDS | 8.9e-06 |
| `olmo-sft-to-dpo` | real | 8.5e-04 | 4.9e-03 | 0.000 | 0.000 | 0.000 | HOLDS | 1.2e-02 |
| `olmo-sft-to-rlvr1-step_2600` | real | 9.4e-04 | 5.5e-03 | 0.000 | 0.000 | 0.000 | HOLDS | 1.2e-02 |
| `noise-0.001` | noise | 1.0e-03 | 5.4e-03 | 0.000 | 0.000 | 0.000 | HOLDS | 9.7e-05 |
| `noise-0.003` | noise | 3.0e-03 | 1.6e-02 | 0.000 | 0.000 | 0.000 | HOLDS | 8.7e-04 |
| `noise-0.01` | noise | 1.0e-02 | 5.4e-02 | 0.000 | 0.000 | 0.000 | HOLDS | 9.7e-03 |
| `qwen-base-to-instruct` | real | 1.0e-02 | 9.9e-04 | 0.000 | 0.000 | 0.000 | HOLDS | 1.1e-02 |
| `noise-0.03` | noise | 3.0e-02 | 1.6e-01 | 0.000 | 0.000 | 0.998 | HOLDS | 9.1e-02 |
| `noise-0.1` | noise | 1.0e-01 | 5.4e-01 | 0.999 | 0.999 | 1.000 | DEGRADES | 1.7e+00 |
| `qwen-math-to-r1-distill` | real | 1.2e-01 | 1.5e-02 | 0.993 | 0.999 | 1.000 | DEGRADES | 5.1e-01 |
| `qwen-base-to-math` | real | 1.1e+00 | 4.4e-01 | 1.000 | 1.000 | 1.000 | DEGRADES | 5.2e+01 |

**Backbone.** Seven rungs, realized relative norms equal to their targets to three figures. Median f*(τ_K)
= 0 through 3e-2 (HOLDS) and 0.999 at 1e-1 (DEGRADES); no rung reads UNRESOLVED, so at τ_K the knee lies
between 3e-2 and 1e-1 and the backbone resolves it no finer. At τ = 0.03 it lies between 1e-2 and 3e-2
(f*(0.03) = 0.998 at 3e-2). The whole-cache deviation grows as the square of the distance: 1.1e-06 at
1e-4, 9.7e-05 at 1e-3, 9.7e-03 at 1e-2, 1.7e+00 at 1e-1.

**Real directions.** By the rule's statistic, every real rung inside the backbone's HOLDS range ties its
nearest isotropic rung at f*(τ_K) = 0, and the one real rung with an isotropic neighbour in the DEGRADES
range reads below it (Qwen Math → R1-Distill 0.993 at 1.2e-01 against 0.999 at 1e-1). Qwen base → Math
sits at 1.1e+00, ten times past the backbone's last rung and with no neighbour: at this measure Math is
not a fine-tune of the base. Descriptively, in 1 − R²(K) at matched distance, the three OLMo-2 directions
sit 78–130 times above the backbone (SFT → DPO 1.2e-02 against 9.7e-05 at 1e-3), Qwen base → Instruct sits
on it (1.1e-02 against 9.7e-03), and Math → R1-Distill sits at a third of it (5.1e-01 against 1.7e+00).
Distance alone does not set the cache's deviation; the direction does, in either sense.

**Seal.** The sealed prediction (0008: HOLDS through 1e-3, first above 0.15 at 3e-3, DEGRADES by 1e-2; a
real direction at matched distance above the nearest isotropic rung): **met on the first clause (HOLDS
through 1e-3) and falsified on the other three.** The backbone holds more than an order of magnitude past
the sealed knee, and no real direction reads above the backbone by the rule's statistic; Qwen base → Math
reads 1.000 against the last backbone rung's 0.999, but at ten times its distance, which is not a matched
comparison.

**Read with.** f* at τ_K steps from 0 to 0.999 between two adjacent rungs, so the ladder's band is a step
function of distance and the real rungs' ties are ties at zero. The noise checkpoints were written in
float32 and pruned after their last score; their provenance (source commit, seed, realized norm, output
sha256) and the dumps' manifests stay under `results/distance/checkpoints/` and `pairs/`. A first launch
of the run halted before any job was recorded, on a driver fault (the instrument was not told where local
checkpoints live) fixed in `632f914`; the run on record is the second launch.

**Not measured.** Statistics (B) and (C); the V read-out as a verdict; any own run (R8); any hypothesis in
the table. Status: [BASELINE] — ran, numbers here, not refuted.

### 0010 — 2026-10-10 — Ruling: statistic (A) is complete under the inherited instrument; the statement of record, and how to cite it

prior-entries-sha256: da6b6b2a7c8813b693380a5ac13efc0002655e3707339e765e113b59dc1399cd

**Ruled 2026-10-10, after 0009.** The instrument this repository inherited from linear-ceiling (entry 0023:
f*(τ), τ_K = 0.3186, the K read-out, HOLDS ≤ 0.15 / DEGRADES ≥ 0.50; see 0001) has now been run on both
ladders this repository was built for — the lag ladder (0005, 0006) and the weight-distance ladder (0008,
0009) — on the same model, held-out set and dtype, with the same controls. Design §9 step 3's rule ("if f* ≈
0 out to lag 2400: short note, lane closed") has fired, and the distance ladder has located the regime in
which it would not have. No further run of statistic (A) is registered. The linear-ceiling ledger is frozen;
this repository is the record that paper cites for the behaviour of its statistic under a weight change.

**Statement of record** (every number from 0006 and 0009; `summary.json` hashes named there). On OLMo-2
1B, the median over held-out sequences of f*(τ_K) on the K cache is **0 for every writer–reader pair whose
whole-vector relative L2 weight distance is at most 3e-2**: the seven isotropic rungs from 1e-4 to 3e-2;
every published RLVR step from 200 to 2400 apart, from two anchors; every post-training direction measured
on the chain (SFT → DPO at 8.5e-4, DPO → RLVR at 8.6e-5, SFT → RLVR at 9.4e-4); and Qwen2.5-1.5B base →
Instruct at 1.0e-2. It is 0.999 at the isotropic rung 1e-1, and the two Qwen pairs beyond that distance
(Math → R1-Distill at 1.2e-1, base → Math at 1.1) read 0.993 and 1.000. The same holds at τ = 0.10; at
τ = 0.03 the isotropic rung 3e-2 reads 0.998 and everything below it 0. Controls held on every writer:
identity 0, scrambled 0.999.

**What the statistic can and cannot say here.** f*(τ_K) is a step function of distance on this model: it
reads 0 until the whole-cache deviation 1 − R²(K) is of order one and 0.999 one rung later. It therefore
answers "does a cache written under one checkpoint need recomputation under another?" with *no* for every
pair a training run produces, and it does not resolve differences inside that regime — the 78–130-fold
excess deviation of the OLMo directions over isotropic noise at matched distance (0009) is visible in
1 − R² and invisible to f*. Any claim about what the reader *does* with such a cache is outside (A).

**Not ruled here.** Whether the lane continues under statistic (B) or (C) (design §4; never built), or
the own run (R8); the sources and bounds any such continuation would register. The configurations of 0005
and 0008 stand as run; the instrument pin stays `5d4aa4a` (0008).

**Citing.** Cite this repository at the commit that carries this entry; name entries 0006 and 0009 for the
numbers and 0001 for the statistic's provenance. The score records, per-token files and distance records
behind both summaries are retained off-repository with the hashes the entries state.

### 0011 — 2026-10-10 — Ruling: the lane continues under statistic (B), "does the reader notice", defined for this repository; the run moves to a rented GPU

prior-entries-sha256: 77428a8fe762180f8fc2bb2b098cf9293581acaab6ca4dc073dfee87d69a0cb8

**Ruled 2026-10-10, after 0010** (operator; the 09-02 promotion of (B) in linear-ceiling is not binding
here). (A) is a step function of distance (0010). What it cannot read is what the reader does with a cache
that a trained direction has moved a hundredfold more than isotropic noise of the same size (0009). (B)
asks that directly, on the dumps 0008 produced, with no new instrument: the scorer is built here, as 0002
ruled. The full design, with every ruling, is design §13.

**Definition.** For a held-out sequence the first 768 positions are the prefix P and the remaining 256 the
continuation. The reader is run on the continuation twice: over its own cache of P (FRESH) and over the
writer's (STALE), both taken from the float16 dumps of 0008 and injected as the instrument injects them.
Two continuation texts: the corpus text itself, and the reader's own greedy continuation generated under
the STALE cache, the trainer's scenario. Verdict statistic (B1): mean per-token KL(fresh ‖ stale) over the
continuation, median over the held-out sequences, per rung and per text. Descriptive beside it: the
per-token p90 and maximum, the importance-weight dispersion (fresh over stale; ESS over sequences and over
tokens, on text that is a sample of neither policy), and argmax agreement. Bands: HOLDS_B ≤ 1e-3 nats per
token, DEGRADES_B ≥ 1e-1, UNRESOLVED between; ladder {1e-1, 1e-2, 1e-3} descriptive. HOLDS_B is confirmed
or lowered at registration from a float16-floor probe on one reader, run on the run machine and recorded
in the registering entry.

**Controls, per reader, before its rung; the run halts on failure.** The float16 floor (the reader's live
cache against its own float16 dump, both read on the continuation) is the halting control, its limits fixed
from the probe. Identity (the same dump in both arms) is a determinism check against a stated tolerance on
the maximum logit difference. Scrambled (another sequence's prefix) must read DEGRADES_B, or no rung of
that reader is read.

**Sources.** The thirteen rungs of 0008 exactly as dumped, the noise readers regenerated from their seeds
and verified against the recorded checkpoint hashes; Qwen base → Math with the writer's cache re-rotated
to the reader's RoPE base (the one pair whose bases differ; Math → R1-Distill shares its base and injects
as is); one Qwen2.5-1.5B isotropic rung at 1e-2, so the Qwen comparison has a backbone of its own model;
and the pilot's lag ladder (0005) re-dumped at the current pin.

**Seal, in structure; values fixed when the seal is committed, before any score.** (i) On the backbone,
(B1) grows as the square of whole-vector distance over the rungs 1e-3 to 1e-2. (ii) The backbone leaves
HOLDS_B at or below 1e-2. (iii) At the nearest backbone rung on whole-vector distance, each OLMo-2 direction
reads at least 10× the backbone. (iv) Qwen base → Instruct reads within 3× of the Qwen rung. (v) On every
rung above the floor, the on-path reading is at or below the corpus reading.

**Where it runs.** On a rented GPU (RunPod) under linear-ceiling's GPU protocol, float32 as the dumps were
made. The dumps and the converted checkpoints travel from the machine that ran 0008 by a sha-verified
private dataset, and every file is checked against 0008's manifests before any forward. The instrument
stays pinned at `5d4aa4a`.

**Not registered by this entry.** The build (`tools/score_continuation.py`, `src/lag_ladder/reader.py`,
`src/lag_ladder/summarize_reader.py`, `config/reader.toml`), the probe, the seal's values and the
registration belong to the next entry. The configurations of 0005 and 0008 stand as run.

### 0012 — 2026-10-13 — Statistic (B) registered: float16 floor probed, HOLDS_B confirmed at 1e-3; the noise backbone is re-dumped on the run machine

prior-entries-sha256: bd75c57af252f2873490023b1659b3c2f5894ecadaf8ff6c1407dad14b36ac42

**Registers** `config/reader.toml`, now `registered_by = "0012"`, as 0011 and design §13 define statistic (B).
Rule: per rung and text, median over held-out sequences [40, 50) of the mean per-token KL(π_fresh ‖ π_stale) over
the 256-token continuation after a 768-token prefix; HOLDS_B ≤ 1e-3, DEGRADES_B ≥ 1e-1 nats/token, UNRESOLVED
between; ladder {1e-1, 1e-2, 1e-3} descriptive. Two texts: corpus, and on-path generated greedily under the STALE
cache. Forward dtype float32, seed 0. Instrument `5d4aa4a` (0008); the scorer runs under its interpreter and
imports nothing from it. The reader is handed cache rows 0..766 and fed the token at 767 ahead of the continuation,
so all 256 continuation tokens are scored.

**Float16 floor (R-B9, R-B10)**, probed on the run machine (torch 2.14.1+cu130) on reader `step_200`, live float32
cache against its own float16 dump, ten sequences, both texts: median mean-KL 3.9e-8 (corpus), 2.6e-8 (on-path);
maximum per-token KL 1.6e-6; maximum absolute logit difference 1.31e-2. HOLDS_B stays at 1e-3. Halting limits at
1.7× the observed maxima: `floor_max_logit_diff = 2.2e-2`, `floor_max_median_kl = 7e-8`; within 2× of the floor is
"at the floor". Identity tolerance 1e-5 on the maximum logit difference; scrambled must read ≥ 1e-1 or the reader's
rungs are UNEVALUABLE.

**Sources.** The thirteen rungs of 0008, dumps as transferred (dataset revision `59feb035`, manifest sha256
`716585c346ddea40…`, every file verified against it before any forward). Regenerating `noise-0.01` on the run
machine from the same anchor (`model.safetensors` `3dc71849…`), seed and target reproduced the realized norm to
4e-10 but not the bytes (`out_sha256` `6acca7d5…` against 0008's `c711d73f…`; `torch.randn` differs between
arm64 torch 2.14.1 and x86_64 torch 2.14.1+cu130), so 0008's noise dumps cannot be loaded there. The seven noise
rungs are therefore regenerated and dumped on the run machine before their rungs, under the same keys, each tied
to 0008's rung by `realized_rel_norm`; R-B1's hash check is against the run machine's provenance. Added (R-B8):
one isotropic rung of `Qwen/Qwen2.5-1.5B` at whole-vector 1e-2, made the same way. Deferred: R-B4, the pilot's lag
ladder re-dumped at the current pin, to a later entry. Hub readers are pinned at the commits the 0008 dumps
resolved. Qwen base → Math re-rotates the writer's K (θ 1e6 → 1e4) with the instrument's convention.

**Seal.** `ledger/predictions/reader.json`, sidecar sha256 `ba6e3cdce1f0f9cd7d8244e6a42ae5095e50228cfb634af2ed64ccce1b2690e8`,
committed before any score (6bbd9bf): (i) on the backbone over {1e-3, 3e-3, 1e-2} the slope of log median (B1)
on log distance lies in [1.7, 2.3]; (ii) the backbone's median (B1) is ≤ 1e-3 at 1e-2; (iii) at the nearest
backbone rung each OLMo-2 direction reads ≥ 10× the backbone; (iv) Qwen base → Instruct reads within 3× of the
Qwen isotropic rung; (v) on every rung whose corpus (B1) is above 2× the floor, on-path median (B1) ≤ corpus
median (B1).

The summarizer recomputes every statistic from the per-token arrays and refuses on mismatch; its integrity check
bottoms at the driver's run record, as 0009's does. The full-vocabulary KL is recorded at the forward, not
recomputable at home.

**Not registered here.** Statistic (C); the own run (R8); R-B4; any hypothesis in the table. 0005 and 0008 stand as
run.

**Consequences in this commit set:** `config/reader.toml` (`registered_by`, floor limits, pinned readers, the R-B8
rung); the sealed prediction and sidecar (6bbd9bf).

### 0013 — 2026-10-13 — Amendment: the float16 floor halts on median KL only; the run under 0012 halted on a second reader's logit extreme and is restarted

prior-entries-sha256: ef9cb13eb0efc2af55eb83e629c048db7c1e3f2cafe40b323d5b26e4a2c7d7d1

**Amends 0012** (R-B10). `config/reader.toml` is now `registered_by = "0013"`; the sealed prediction
(`ledger/predictions/reader.json`, sidecar `ba6e3cdc…`, 6bbd9bf) is unchanged and still binds. The run was
started under 0012 on the run machine and halted at its 74th job, in the DPO reader's float16-floor control:
one sequence (on-path text) read a maximum absolute logit difference of 5.2e-2 against the registered limit
2.2e-2, at a floor mean-KL of 1.6e-8. The limit had been set at 1.7× one reader's maximum over ten sequences
(`step_200`, 1.31e-2); the maximum over 256 positions and the vocabulary of a float16 rounding difference is a
heavy-tailed extreme that a one-reader probe does not bound across readers, and it carries no information at the
scale of the verdict (the DPO reader's rung reads logit differences of 0.3–0.7 at a mean-KL of 2e-4).

**Ruled.** The float16 floor halts on the median mean-KL alone, limit `floor_max_median_kl = 7e-8` as 0012 fixed it;
the per-reader maximum absolute logit difference is recorded and reported, not a limit. Identity keeps its 1e-5
tolerance; scrambled its 1e-1. `reader.py` and `summarize_reader.py` enforce the amended control. The 74 jobs run
under 0012 are discarded and the run restarted from its first job under this entry; nothing from them enters the
record. What they showed, descriptively: `step_200`'s controls reproduced the probe to the digit (identity 0.0;
scrambled median KL 0.97), and the DPO reader's floor read median mean-KL 3.1e-8 (corpus).

**Also recorded.** The eight isotropic checkpoints regenerated on the run machine (0012): `out_sha256` prefixes
noise-0.0001 `551222c9`, 0.0003 `f9d1b9b6`, 0.001 `0b86f898`, 0.003 `fa3187eb`, 0.01 `6acca7d5`, 0.03 `711d2117`,
0.1 `3ebf590a`, qwen-noise-0.01 `fd23b4a1`; realized relative norms agree with 0008's to better than 1e-9. The
0.01 regeneration reproduced the probe sitting's bytes on a different instance: the draw is fixed by platform and
torch build, not by the machine.

**Not registered here.** Nothing beyond the control amendment; 0012's rule, sources, seal and bands stand.

**Consequences in this commit set:** `config/reader.toml` (`registered_by`, the floor limit block);
`src/lag_ladder/reader.py`, `src/lag_ladder/summarize_reader.py`, `src/lag_ladder/config.py` (the amended
control); `tests/test_reader.py`.

### 0014 — 2026-10-13 — Amendment: the float16-floor limit is band-relative, 1e-4 nats/token; the R-B4 lag rungs registered

prior-entries-sha256: 411ea1d87168993a049ede834cd30710266aa8c42dac82543b42715aeb476b22

**Amends 0013** (R-B10). `config/reader.toml` is now `registered_by = "0014"`; the seal (`ba6e3cdc…`, 6bbd9bf) is
unchanged. The run restarted under 0013 halted at its 310th job in the DeepSeek-R1-Distill-Qwen-1.5B reader's
float16-floor control: median mean-KL 3.6e-5 against the limit 7e-8, with the five readers before it at 1e-8 to
6e-8. The floor is the reader's — its logits are sharper, and float16 rounding of the same cache moves them a
thousandfold more — and a limit set at 1.7× one reader's probe measures that reader, not the band.

**Ruled.** `floor_max_median_kl = 1e-4`, one order of magnitude under HOLDS_B: a reader whose float16 floor reaches
a tenth of the HOLDS band is not read. Per-reader floors are reported; a rung within 2× of its reader's floor is "at
the floor" (§13). The run restarts from its first job under this entry; the 310 jobs under 0013 are discarded.
Descriptively, they read on-path (B1) ≤ corpus (B1) on all five rungs scored, and the Qwen base → Math cell above
the Math reader's scrambled control — the restart's reports are read against that.

**Also registered (R-B4, deferred by 0012).** Five rungs on the RL phase: writer cache at RLVR1 `step_200`, reader
at `step_400`, `step_800`, `step_1200`, `step_1600`, `step_2600` (lags 200–2400 optimizer steps), Hub readers pinned
by commit, reader dumps made on the run machine from the Hub checkpoints. Read against the bands, descriptively; not
in the seal. The Hub's checkpoint stride, 200 steps, is far above a pipelined trainer's operating lag of a few steps,
so a reading here bounds that regime rather than measuring it; the own run (R8), approved in principle 2026-10-13,
is designed and registered by later entries.

**Not registered here.** The own run; statistic (C). 0012's rule, sources, seal and bands stand.

**Consequences in this commit set:** `config/reader.toml` (`registered_by`, the floor limit, five rungs);
`tests/test_reader.py`.

### 0015 — 2026-10-14 — Outcome: statistic (B) on the weight-distance ladder; of the sealed clauses (i) and (iii) HELD, (ii), (iv) and (v) FALSIFIED

prior-entries-sha256: 9c4e6a046d0843bcb427d1d9bf0555086d4de03054b3a291c3ba6f87a4d7e7b1

**Run.** The 1,100 jobs of 0014 (`config/reader.toml`, instrument `5d4aa4a`), on one A100-SXM4-80GB under torch
2.14.1+cu130, completed without a halt. Every reader's three controls passed: float16 floors 1.3e-8 to 1.4e-7
nats/token (limit 1e-4), identity 0 on every reader, scrambled medians 0.47 to 1.9 (limit 0.1). The run machine's
eight regenerations are byte-identical to 0013's. Records: `reader-results-c2.tgz` `828a545b…` (the reports and
`run.json`); `summary.json` `5d761594…`, written by `summarize_reader`, which recomputed every number below from the
per-token arrays and refuses on any mismatch; both retained off-repository.

**Reading** — median (B1), nats/token, corpus / on-path, at whole-vector relative distance x; bands HOLDS_B ≤ 1e-3,
DEGRADES_B ≥ 1e-1. *Isotropic backbone* (OLMo-2 1B RLVR1 step_200): 1e-4 → 6.0e-7 / 4.5e-7; 3e-4 → 4.9e-6 / 3.7e-6;
1e-3 → 5.3e-5 / 4.4e-5; 3e-3 → 4.8e-4 / 3.9e-4; 1e-2 → 5.6e-3 / 4.4e-3; 3e-2 → 6.6e-2 / 5.4e-2; 1e-1 → 4.1 / 4.3.
HOLDS_B through 3e-3, UNRESOLVED at 1e-2 and 3e-2, DEGRADES_B at 1e-1; the slope of log median on log x over the
sealed rungs {1e-3, 3e-3, 1e-2} is 2.02 (corpus) and 2.00 (on-path). *Post-training directions*: SFT → DPO
(x 8.5e-4) 4.1e-2 / 3.9e-2 and SFT → RLVR step_2600 (9.4e-4) 3.8e-2 / 3.5e-2, both UNRESOLVED; DPO → RLVR step_200
(8.6e-5) 2.1e-4 / 1.9e-4, HOLDS_B. *RL phase* (writer step_200, R-B4): lag 200 (x 1.3e-4) 8.4e-5 / 7.4e-5; 600
(2.0e-4) 3.2e-4 / 2.4e-4; 1000 (2.6e-4) 6.5e-4 / 5.0e-4; 1400 (3.0e-4) 6.0e-4 / 5.5e-4; 2400 (4.0e-4) 8.1e-4 /
7.0e-4 — HOLDS_B at every lag, rising with distance, between one and two orders of magnitude above the backbone
rung nearest it. *Qwen2.5-1.5B*: isotropic 1e-2 (R-B8) 3.3e-4 / 2.1e-4, HOLDS_B; base → Instruct (1.0e-2) 3.5e-3 / 2.3e-3,
UNRESOLVED; Math → R1-Distill (1.2e-1) 2.6e-1 / 1.0e-1, DEGRADES_B / UNRESOLVED; base → Math (1.1, cache re-rotated
θ 1e6 → 1e4) 1.26 / 0.31, DEGRADES_B, above the Math reader's scrambled control (0.47) on corpus text. No rung sits
within 2× its reader's floor.

**The seal (6bbd9bf), read by the summarizer against the recomputed statistics.** (i) HELD: slopes 2.02 and 2.00
lie in [1.7, 2.3]. (ii) FALSIFIED: at x = 1e-2 the backbone reads 5.6e-3 / 4.4e-3, above 1e-3; HOLDS_B is left
between 3e-3 and 1e-2. (iii) HELD: at the nearest backbone rung the three OLMo directions read 355× to 875× the
backbone, against the 10× sealed. (iv) FALSIFIED: base → Instruct reads 10.6× / 11.2× the Qwen isotropic rung,
outside 3× either side. (v) FALSIFIED by one rung of nineteen: at noise-0.1 on-path (4.3) exceeds corpus (4.1) — a
reader whose argmax agrees with its own fresh cache on 13% / 10% of tokens, generating under the stale one; the
other eighteen rungs above 2× floor read on-path below corpus by 5–76%.

**What the reading says.** Statistic (B) is graded where (A) was a step: it grows as the square of distance over
three decades of the backbone, and its HOLDS_B edge (3e-3 < x < 1e-2) lies an order of magnitude inside (A)'s
(3e-2 ≤ x < 1e-1, entry 0009). Trained directions are not isotropic to the reader: at matched whole-vector distance
the OLMo-2 post-training steps read two to three orders of magnitude above noise and Qwen's instruct tuning one
order — the excess 0009 saw in 1 − R² and (A) could not read. On the published RL chain a cache 200–2400 optimizer
steps stale stays HOLDS_B at every lag measured; the operating lag of a pipelined trainer (a few steps) lies below
the Hub's stride and is the own run's question (R8).

**Also recorded.** The DeepSeek-R1-Distill reader's float16 floor is 1.4e-7 here against 3.6e-5 in 0014's halted
run — same dumps, same torch build, different host; a reader-and-host property, read against a limit set at the band
(0014), moving no rung. `summarize_reader` had carried each rung's position from a `run.json` field the driver never
wrote, so the slope and backbone matching were empty in every production summary until now; it reads the position
from the distance ladder's record (`results/distance/rungs/<label>/distance.json`, or a local noise checkpoint's
`provenance.json`; the five lag distances and qwen-noise-0.01's provenance were written on the run machine, hashes in
the records above),
resolves run-machine paths by trailing components under the pinned instrument with the recorded sha256 still
enforced, and reads the sealed clauses out itself.

**Not ruled here.** Whether (B) is closed and how it is cited (the analogue of 0010); the own run (R8); statistic
(C). 0012's rule, sources, bands and the configuration of 0014 stand as run.

**Consequences in this commit set:** `src/lag_ladder/summarize_reader.py`, `tests/test_summarize_reader.py`,
`README.md`, `CLAUDE.md`.

### 0016 — 2026-10-14 — Ruling: statistic (B) on the weight-distance ladder is complete; the statement of record, and how to cite it

prior-entries-sha256: ad6d936b07b8ee3c7e58520598352b03643e8c9c03e76e67d95b25f2e4dadf35

**Ruled 2026-10-14, after 0015.** Statistic (B), defined by 0011 and design §13 and registered by 0012–0014, has run
on every rung the registration named — the thirteen rungs of 0008, the Qwen2.5-1.5B isotropic rung, five lags of the
published RLVR1 chain — with the controls on all eighteen readers passed and the seal of 6bbd9bf read out (0015). No
further run of (B) on published checkpoints is registered. The scorer and driver built here remain the registered
instrument for any later rung of the same statistic; the pin stays `5d4aa4a`.

**Statement of record** (every number from 0015; `summary.json` `5d761594…`, reports `828a545b…`). On OLMo-2 1B, the
median over held-out sequences of the mean per-token KL between the reader's next-token distribution over its own
cache and over the writer's (B1), in nats per token, **grows as the square of whole-vector relative weight distance
on the isotropic backbone** — slope 2.02 on corpus text and 2.00 on the reader's own greedy continuation over the
rungs 1e-3 to 1e-2 — from 6.0e-7 at distance 1e-4 to 5.3e-5 at 1e-3, 5.6e-3 at 1e-2 and 4.1 at 1e-1. It is
**HOLDS_B (≤ 1e-3) through 3e-3 and DEGRADES_B (≥ 1e-1) at 1e-1**, the edge of HOLDS_B between 3e-3 and 1e-2, one
decade inside statistic (A)'s (3e-2 to 1e-1, entry 0010). **Trained directions are not isotropic to the reader**: at
matched whole-vector distance the OLMo-2 post-training steps read 355× to 875× the backbone over both texts (on corpus
text SFT → DPO 4.1e-2 at 8.5e-4; SFT → RLVR 3.8e-2 at 9.4e-4; DPO → RLVR 2.1e-4 at 8.6e-5) and Qwen2.5-1.5B base →
Instruct 11× (3.5e-3 against 3.3e-4 at 1e-2). **On the published RL chain** a cache written at step_200 and read 200
to 2400 optimizer steps later reads 8.4e-5 to 8.1e-4 on corpus text and 7.4e-5 to 7.0e-4 on the reader's own
continuation, HOLDS_B at every lag; it rises with distance on the reader's own continuation, while on corpus text lag
1400 reads below lag 1000 (0015's "rising with distance" holds on the former only). The two Qwen pairs beyond distance
1e-1 read 2.6e-1 (Math → R1-Distill) and 1.26 (base → Math, the cache re-rotated across RoPE bases), the latter above
the reader's scrambled control. On eighteen of nineteen rungs the reader's own greedy continuation reads below the
corpus text, by 5–76%; the exception is the isotropic rung at 1e-1, a reader whose argmax agrees with its own cache
on 13% of tokens. Controls on all eighteen readers: float16 floors 1.3e-8 to 1.4e-7, identity 0, scrambled 0.47 to
1.9.

**What the statistic can and cannot say here.** (B) is graded where (A) was a step: it resolves the regime (A) read
as uniformly HOLDS, orders the trained directions above the isotropic backbone, and places the distance past which a
stale cache moves a reader's next-token distribution by more than 1e-3 nats. It is a reader's number, not a trainer's:
the on-path text is a greedy continuation under the stale cache, a sample of neither policy, so (B2) and (B3) are
dispersion diagnostics, not the importance weights a pipelined trainer would see. The smallest lag measured is 200
optimizer steps at distance 1.3e-4; the operating lag of a pipelined trainer, a few steps, lies below the Hub's stride
and is unmeasured here. Two of the five sealed clauses held; the three that fell — the backbone's HOLDS_B reach, Qwen
Instruct within 3× of noise, on-path ≤ corpus without exception — fell toward a more sensitive statistic than sealed.

**Not ruled here.** The own run (R8): a short RL run with the cache dumped every step, lags 1 to 32, on-path text from
the trainer's own rollouts — approved in principle 2026-10-13, to be designed as §14 and registered with its own seal.
Statistic (C). The configurations of 0012–0014 stand as run.

**Citing.** Cite this repository at the commit that carries this entry (tag `statistic-b-closed`); name entry 0015 for
the numbers, 0011 and design §13 for the statistic, and 0010 for statistic (A) beside it. The reports and summary
behind 0015 are retained off-repository with the hashes 0015 states.

**Consequences in this commit set:** `README.md`, `docs/2026-09-19-holdover-design.md` §13, `CLAUDE.md`; the tag.

### 0017 — 2026-10-14 — The own run registered: statistic (B) at lags 1–32 on a GRPO trajectory of Qwen2.5-1.5B (design §14)

prior-entries-sha256: 4a530e8788348ff84de1b9d396832597929fee5d3e35f4bf5688466503bdafbd

**Registers** `config/ownrun.toml`, now `registered_by = "0017"`, as design §14 defines the own run (approved in
principle 2026-10-13, ruled all-as-recommended 2026-10-14, R-C1–R-C8). Rule, bands, controls and scorer are 0012's
as amended by 0013 and 0014: median (B1) per rung and text, HOLDS_B ≤ 1e-3, DEGRADES_B ≥ 1e-1 nats/token; float16
floor on median KL at 1e-4, identity 1e-5, scrambled 0.1, per reader; instrument `5d4aa4a`, float32, seed 0.

**Trajectory.** GRPO on Qwen2.5-1.5B (`8faed761…`), full weight, 32 optimizer steps from the released checkpoint,
one seed: TRL 1.15.0 (`dae7b6ad…`), learning rate 1e-6, no reference-KL term, 16 prompts × 8 completions per step,
temperature 1.0, 256-token completions, fp32 master weights, GSM8K train with an exact-match reward plus a format
term, one fixed system line. Weights kept at steps {0, 1, 2, 4, 8, 16, 32} as local checkpoints with provenance;
every step's whole-vector distance to step 0 is recorded. The held-out and rollout sequences are dumped from every
step on the run machine; nothing is transferred from 0008 but the Qwen token file (`01bd7698…`).

**Cells.** Writer cache at step 0, reader at step g ∈ {1, 2, 4, 8, 16, 32}. Two pairs: the ten held-out Qwen
sequences of 0008 (corpus and greedy on-path texts, as §13), and ten rollout sequences — GSM8K train prompts
{123, 306, 562, 1309, 2014, 2298, 3816, 4754, 6077, 6349}, chosen by seed 0 and excluded from the run's batches,
each with one completion sampled from the step-0 policy at temperature 1.0 on a Mac mini (CPU, torch 2.14.1):
token file `qwen2.5-1.5b-ownrun_rollout_n10_seed0.npy` `7d6dec47…`, spans `….spans.json` `e631fd84…`; prompts
75–117 tokens, completions 146–256 tokens (seven of ten ran to the 256-token cap; none reached the gold answer —
the sample is the policy's, not a solution set). On rollout text the reader teacher-forces the stored completion
under its own prompt cache and under step 0's; each reader's controls run once, on the held-out pair. 12 rungs,
6 readers, 420 jobs.

**Seal** (`ledger/predictions/ownrun.json`, sidecar `49472367…`, pre-fit, committed before any score). (i) Median
(B1) at g = 32 ≤ 1e-3 on corpus and on-path text. (ii) The slope of log median (B1) on log distance over the six
corpus lag rungs lies in [1.5, 2.5], both texts (the summarizer fits it). (iii) At every lag rung whose distance lies
inside 0015's backbone range (1e-4 to 1e-1), (B1) ≥ 10× the OLMo backbone's median at the nearest 0015 rung by log
distance, both texts — read against 0015's `summary.json` (`5d761594…`) in the outcome entry, since this
configuration carries no noise rung. (iv) At every rung above 2× floor, rollout (B1) ≤ on-path (B1) ≤ corpus (B1).
Descriptive, not sealed: (B1) at g = 1 and whether it is at the floor; the per-step distance curve; the per-step
reward mean.

**Halting and reading.** A reader whose floor median exceeds 1e-4 halts the run; a reader whose scrambled median is
under 0.1 is UNEVALUABLE. A step-1 distance under 1e-6 (the policy did not move) stops the sitting before the reader
run, and the outcome entry reads what ran. The trainer is smoke-tested for two steps on the run machine before the
registered run; its outputs are discarded. Rungs are placed by `results/distance/rungs/<label>/distance.json`,
written by the trainer's save hook.

**Not registered here.** The sliding variant (writer at t > 0); a second seed; the 128-step extension (an amendment
if (i) holds at the floor); statistic (C).

**Consequences in this commit set:** `config/ownrun.toml` (`registered_by`, the two rollout hashes, the trainer
pin); `ledger/predictions/ownrun.json` + `.sha256`; `tools/own_run.py` (the instrument pair as an argument; the
interpreter path kept unresolved).

### 0018 — 2026-10-14 — Outcome: the own run (0017); of the sealed clauses (i) and (ii) HELD, (iii) and (iv) FALSIFIED

prior-entries-sha256: 7830e2e87434f1e28d0931c8c024ffdd119423678666499f5d1d41e58d59d4e7

**Run.** The trajectory and the 420 jobs of 0017 (`config/ownrun.toml`, instrument `5d4aa4a`) ran on one
A100-SXM4-80GB under torch 2.14.1+cu130, TRL 1.15.0, without a halt. Step-1 distance 2.29e-5 (the policy moved; the
stop rule did not fire). Every reader's three controls passed: float16 floors 4.3e-8 to 5.3e-8 nats/token on corpus,
2.1e-8 to 3.0e-8 on on-path (limit 1e-4); identity 0; scrambled 0.55 on every reader (limit 0.1). Records: `ownrun-results.tgz`
`440b5055…` (reports, `run.json`, the pod's summary), `ownrun-aux.tgz` `3fd92aee…` (33 provenances, 32 step distances,
12 rung placements, trainer log); kept weights {0, 1, 2, 4, 8, 16, 32} and every step's dumps backed up to the private
dataset under `ownrun/` (manifest `SHA256SUMS`, 20,527 files, 0 missing, 0 LFS-sha mismatches); all off-repository.

**Trajectory.** Whole-vector relative distance to step 0: 2.29e-5 (step 1), 3.52e-5 (2), 5.27e-5 (4), 7.48e-5 (8),
9.55e-5 (16), 1.049e-4 (32) — concave and saturating (d32/d1 = 4.6; a √t law gives 5.7), nearly flat after step 20
(1.00e-4). Exact-match reward mean 0.030 over steps 1–8, 0.148 over 25–32; the format term 0.150 → 0.191 over the same windows; completion
entropy 2.51 → 0.98. The weights almost stop moving while the policy keeps sharpening.

**Reading** — median (B1), nats/token, at distance x; bands HOLDS_B ≤ 1e-3, DEGRADES_B ≥ 1e-1. *Held-out text*
(corpus / on-path): lag 1 (x 2.29e-5) 2.04e-7 / 1.22e-7; 2 (3.52e-5) 5.18e-7 / 2.90e-7; 4 (5.27e-5) 1.44e-6 / 7.16e-7;
8 (7.48e-5) 2.84e-6 / 1.61e-6; 16 (9.55e-5) 4.85e-6 / 2.53e-6; 32 (1.049e-4) 6.65e-6 / 3.54e-6 — HOLDS_B at every
lag, every rung above 2× its reader's floor; slope of log median on log x over the six rungs 2.26 (corpus), 2.19
(on-path). *Rollout text* (the step-0 policy's own GSM8K completions, prompt cache stale, completion teacher-forced):
lag 1 4.68e-3; 2 1.30e-2; 4 2.94e-2; 8 6.38e-2; 16 8.88e-2; 32 8.91e-2 — UNRESOLVED at every lag, four orders of
magnitude above the same reader on held-out text, with the reader's argmax agreeing with its own fresh cache on 98%
(lag 1) to 90% (lag 32) of tokens. The per-position profile is that of a stale prompt, not a misaligned one: the median
per-position KL is largest at the first continuation position (0.033 at lag 1; 2.3 at lag 32) and falls two orders of
magnitude by position 50; maximum |Δlogit| 3.1–4.8 (lag 1) and 9.9–14.1 (lag 32) against 0.01–0.02 and
0.05–0.19 on corpus text.

**The seal (`ownrun`, 49472367…).** (i) HELD: at g = 32, 6.65e-6 / 3.54e-6 ≤ 1e-3. (ii) HELD (read by the
summarizer): slopes 2.26 and 2.19 in [1.5, 2.5]. (iii) FALSIFIED (read by hand against 0015): one rung lies inside
[1e-4, 1e-1], lag 32 at 1.049e-4; the nearest 0015 backbone rung is noise-0.0001 (6.0e-7 / 4.5e-7), ratio 11.1 on
corpus, 7.88 on on-path — under the 10× sealed on on-path, and the clause asks both texts (interpolating the backbone's quadratic to 1.049e-4 gives
10.1 / 7.2; lag 16 at 9.55e-5 sits just outside the range). (iv) FALSIFIED at all six rungs: rollout exceeds corpus
everywhere; on-path ≤ corpus holds at all six (on-path 40–50% below corpus).

**What the reading says.** At the operating lag of a pipelined trainer a cache up to 32 GRPO steps stale is HOLDS_B
on held-out text by two and a half orders of magnitude, and the backbone's quadratic law (0015) holds along a real RL
trajectory at distances 1e-5 to 1e-4, a decade below where 0015 measured it. The excess of RL over isotropic noise at
matched distance (0015: 1–3 orders on OLMo's published chain; here ≈ 10× at the one comparable point) is small on
held-out text — and enormous on the policy's own text: the same step-1 reader reads 2e-7 on web text and 5e-3 on its
own prompts, and by step 32 the prompt cache of step 0 is 0.09 nats/token stale, near DEGRADES_B, while the weights
have moved 1e-4. Where the cache is read matters more than how far the weights moved; the held-out texts of 0012
measure the pretraining manifold, which RL barely touches, and understate staleness on the trainer's own stream by
four orders of magnitude at this scale.

**Also recorded.** `summarize_reader`'s seal readout asked the slope clause for a rollout slope no corpus rung can
carry and printed UNREAD on the pod; it now fits only the texts the sealed rungs carry (no number changed; the pod's
summary is retained). The reward and entropy trajectories are descriptive, not sealed.

**Not ruled here.** Whether (B)'s statement of record (0016) is amended for the rollout text; the sliding writer,
a second seed, the 128-step extension; whether rollout-text controls (floor, scrambled) join the configuration;
statistic (C).

**Consequences in this commit set:** `src/lag_ladder/summarize_reader.py`, `tests/test_summarize_reader.py`,
`README.md`, `CLAUDE.md`.

### 0019 — 2026-10-14 — Ruling: 0016's statement of record is restricted to the held-out texts it was measured on; the trainer's own text is not predicted by weight distance

prior-entries-sha256: 9d45ca8f70ae5028720d200fcb9474f907a4c835d5e582ba258d3395156c4dfb

**Ruled 2026-10-14, after 0018.** The statement of record for statistic (B) (0016) stands on every text it names: the
quadratic law on the isotropic backbone, the HOLDS_B edge between 3e-3 and 1e-2, the excess of trained directions over
noise at matched distance, and the published RL chain's HOLDS_B at lags 200 to 2400 were measured on held-out corpus
text and the reader's own greedy continuation, and 0018 re-read the first of them a decade lower in distance without
disturbing it. 0016 located the gap between a reader's number and a trainer's in the continuation and in the lags below
200. 0018 found it in the prefix: on the policy's own prompts the same readers that read 2e-7 to 7e-6 on held-out text
read 4.7e-3 to 8.9e-2, UNRESOLVED at every lag from 1 to 32, at the same weight distances (2.3e-5 to 1.05e-4).

**Amendment to the statement of record.** The statement of record is read with this clause appended: *every reading
in it is a reading of the held-out texts of 0012; on the text a pipelined trainer serves — its own prompts under the
policy that wrote them — (B1) at this scale is not predicted by whole-vector weight distance, exceeds the held-out
reading by four orders of magnitude, and leaves HOLDS_B at the first optimizer step (0018). The published chain's lag
readings bound a reader of held-out text, not a trainer's staleness.* Nothing else in 0016 is amended; 0015's numbers
and 0016's citation stand.

**What this ruling does not claim.** The rollout magnitudes of 0018 are one model, one seed, ten sequences, 32 steps,
and were read without a floor or scrambled control on rollout text (0017 ran the controls on the held-out pair only).
They support the scope restriction above — the direction and size of the gap need no control to be read — and do not
yet support a statement of record of their own. No band, slope or ratio on rollout text is ruled here.

**Prerequisite registered.** Any later entry that states a rollout-text number as a statement of record first registers
and passes, per reader, a float16-floor and a scrambled control on rollout text under 0014's limits, and places each
rollout rung against its reader's rollout floor. The configuration change is the next registration entry's, not this
one's.

**Citing.** 0016 is cited as before (tag `statistic-b-closed`), read with this entry; the README's citing line names
both. No new tag.

**Not ruled here.** The sliding writer; a second seed; the 128-step extension; whether the own run's rollout reading
becomes a statement of record once its controls exist; statistic (C).

**Consequences in this commit set:** `README.md` (the (B) paragraph's closing sentence and the citing line),
`CLAUDE.md` (the entry list and State).

### 0020 — 2026-10-14 — Amendment: float16-floor and scrambled controls on the rollout text, and the held-out sliding writer, scored from the own run's dumps

prior-entries-sha256: 610118e98ae85df2e25ebbc10e18939db50be16959509e530f459efcfb5154d0

**Registers** `config/ownrun_controls.toml` (`registered_by = "0020"`), a second reader configuration over the own run's
artefacts (0017, 0018): the same instrument (`5d4aa4a`), pins, pairs, bands and control limits as `config/ownrun.toml`,
which stays as run. It answers 0019's prerequisite and rulings R-C9 and R-C10 of this date (design §14, §14.1).

**Controls on the rollout text (0019's prerequisite).** For each reader g ∈ {1, 2, 4, 8, 16, 32}: the float16 floor on
the reader's own cache of the rollout prompts (median KL ≤ 1e-4, as 0014), identity, and the scrambled control on
rollout text (another sequence's prompt cache under the same completion; median KL ≥ 0.1). The driver and summarizer
now plan and judge controls per (reader, pair) when a configuration says `per_pair = true`, on that pair's own texts;
the default is unchanged and the plans of 0012–0018 are as they ran. Each rung is judged against the controls of its
own pair. 0017's six rollout rungs are re-run on the same pod as a descriptive replicate; the record of their reading
stays 0018.

**The sliding writer (held-out text, descriptive).** Fifteen rungs `ownrun-slide-<w>-<r>` with writer at kept step w
and reader at kept step r > w, w, r ∈ {1, 2, 4, 8, 16, 32}, on the held-out pair's corpus and on-path texts, placed by
the measured relative distance ‖θ_r − θ_w‖ / ‖θ_w‖ from the kept weights (`tools/weight_distance.py`, written to
`results/distance/rungs/<label>/distance.json` on the run machine). Rollout sliding is not registered: it needs rollouts
sampled by the step-w policy.

**Seal** (`ledger/predictions/ownrun-controls.json`, sidecar `27af2dc2…`, pre-fit, committed before any score).
(i) Every rollout rung of 0018 reads above 2× its reader's float16 floor on rollout text as measured here (read by hand
against 0018's summary), and the six replicate rungs are not at the floor (read by the summarizer). (ii) The slope of
log median (B1) on log writer–reader distance over the fifteen sliding rungs lies in [1.5, 2.5] on both texts.
Descriptive, not sealed: the sliding rungs against 0018's step-0-writer rungs at matched distance; the replicate against
0018; identity on rollout text.

**Run.** 740 jobs, inference only, on one GPU sitting under the GPU protocol: six kept readers, the held-out and rollout
dumps at the kept steps and step 0 from the private dataset; the results tar, summary and the fifteen distance files
off-repository with hashes. A rollout floor over its limit halts, as 0014; a rollout scrambled under 0.1 makes that
reader's rollout rungs UNEVALUABLE and, in the outcome, withdraws 0018's reading on that rung to descriptive.

**Not registered here.** A second seed and the 128-step extension (R-C11, R-C12: decided after this entry's outcome);
statistic (C) (R-C13: ruled in principle, designed after it); rollout sliding.

**Consequences in this commit set:** `src/lag_ladder/reader.py`, `src/lag_ladder/summarize_reader.py`,
`src/lag_ladder/config.py`, `tests/test_reader.py`, `tests/test_summarize_reader.py`, `config/ownrun_controls.toml`,
`ledger/predictions/ownrun-controls.json` + `.sha256`, `docs/2026-09-19-holdover-design.md` §14 (R-C9–R-C13, §14.1),
`README.md`, `CLAUDE.md`.

### 0021 — 2026-10-15 — Outcome: 0020's controls on the rollout text pass and both sealed clauses HELD; 0019's prerequisite is met

prior-entries-sha256: bee8ac6211baa5d390c566209d0538f01cf126dcb249fff536de2b6337e40c68

**Run.** The 740 jobs of `config/ownrun_controls.toml` (instrument `5d4aa4a`, this repository at `947171a`) ran on one
NVIDIA A40 under torch 2.14.1+cu130 from the own run's dumps and kept weights fetched from the private dataset (4,092
files, every one matching the upload's manifest; `weight_distance.py` on this host reproduces 0018's step_0→step_1
placement to the last digit), without a halt. Records: `controls-results.tgz` `b8306dbd…` (reports, `run.json`, the
pod's summary), `controls-aux.tgz` `7d57b065…` (15 distance files, the distance check, logs); backed up to the private
dataset under `ownrun-controls/` with the fifteen distance files and a manifest (`SHA256SUMS` `142b941c…`, every LFS
digest on the Hub equal to the local one).

**Controls, per (reader, pair), all eleven passed under 0014's limits.** Rollout pair, readers g ∈ {1, 2, 4, 8, 16, 32}:
float16 floor 1.53e-7 to 1.87e-7 nats/token (limit 1e-4; about three times the held-out corpus floor), identity 0,
scrambled 0.115 to 0.126 (limit 0.1). Held-out pair, readers {2, 4, 8, 16, 32}: floors 4.6e-8 to 5.8e-8 on corpus,
2.2e-8 to 2.9e-8 on on-path, identity 0, scrambled 0.552 — the same range as 0018's A100 readings, on an A40.

**Seal (`ownrun-controls`, 27af2dc2…).** (i) HELD: every rollout rung of 0018 reads 2.5e4× (lag 1) to 5.8e5× (lag 16) its
reader's float16 floor on rollout text; the six replicate rungs are not at the floor and reproduce 0018's medians to within
5e-5 relative at every lag (4.679e-3 … 8.914e-2). (ii) HELD: the slope of log median (B1) on log writer–reader distance over
the fifteen sliding rungs is 1.96 on corpus and 1.97 on on-path, in [1.5, 2.5].

**The sliding writer (descriptive).** Writer at kept step w, reader at kept step r, distance 1.63e-5 (1→2) to 9.42e-5 (1→32):
median (B1) 1.41e-7 to 5.28e-6 on corpus, 7.3e-8 to 2.85e-6 on on-path, HOLDS_B at every rung and every rung at least 2.46×
its reader's floor (1→2 on corpus). Against the quadratic fitted to 0018's six step-0-writer rungs, the sliding rungs read
0.93× to 1.85× the prediction at their distance (median 1.1 on both texts); the excess is largest at the one-doubling gaps
(16→32 1.85 / 1.65, 2→4 1.54 / 1.54, 1→2 1.50 / 1.31, 4→8 1.35 / 1.22) and vanishes above x ≈ 5e-5 (0.93 to 1.12 there).
The law off step 0 is the step-0 law within a factor of two.

**Stale against scrambled on the policy's own text (descriptive).** The rollout scrambled control — another rollout
sequence's prompt cache under the same completion — reads 0.12, not the 0.55 of held-out text: every rollout prompt shares
the system line, the GSM8K format and a 75–117-token length, so a wrong prompt is a near neighbour. 0018's rollout median
over the same reader's scrambled median is 0.037 at lag 1, 0.105 at 2, 0.24 at 4, 0.54 at 8, 0.77 at 16 and 0.74 at 32: by
sixteen steps the step-0 prompt cache moves the reader's next-token distribution on its own prompts three quarters as far
as the cache of a different prompt does. The control passed its limit by 15–26%; 0014 set that limit on held-out text.

**What this entry settles.** 0019's prerequisite is met: 0018's rollout numbers have per-reader floor and scrambled controls
on rollout text, passed, and a cross-GPU replicate. Whether they now enter (B)'s statement of record, and in what words, is a
ruling, not a reading, and is not taken here. The sliding reading answers R-C10: the quadratic law is not a step-0 artefact.

**Not ruled here.** The rollout numbers as a statement of record (0019's gate is open); a rollout-specific scrambled control
(a non-GSM8K prompt of matched length) and its limit; the second seed (R-C11); the 128-step extension (R-C12); §15 for
statistic (C) (R-C13); rollout sliding.

**Consequences in this commit set:** `README.md`, `CLAUDE.md`.

### 0022 — 2026-10-15 — Amendment: a far scrambled control on the rollout text, scored from the own run's dumps; rulings after 0021

prior-entries-sha256: e906341d42bef3ecec694e7b3c887fd69534a0d05283a07faafd1a039d7a3b50

**Rulings (2026-10-15, after 0021; design §14 R-C14–R-C18).** The amendment of (B)'s statement of record with the
rollout reading is not taken: one seed, and the scrambled control 0021 passed on rollout text is a near neighbour —
another GSM8K prompt's cache, sharing the system line, the format and the length — that cleared 0014's limit by 15–26%, so
the 0.77 reading of stale over scrambled at lag 16 has a denominator that carries the format. A far control is registered
here (R-C15); the second seed waits for the paper's sentence (R-C16); the 128-step extension is closed (R-C17); statistic
(C) is designed in §15, to be built and registered after this entry's outcome (R-C18).

**Registers** `config/ownrun_far.toml` (`registered_by = "0022"`), a third reader configuration over the own run's
artefacts: the same instrument (`5d4aa4a`), pins, pairs, bands and limits as `config/ownrun_controls.toml`, which stays
as run (0021), with `per_pair = true` and the rollout pair naming the held-out pair as its `far_pair`.

**The far control.** For each reader g ∈ {1, 2, 4, 8, 16, 32} on the rollout pair, beside the float16 floor, identity and
scrambled of 0020: the reader's own float16 dump of held-out sequence 40 + i, of which the scorer reads the first
prefix_len_i − 1 rows as it does for every arm — a web prefix of exactly the rollout prompt's token length, carrying no
information about the prompt — under rollout sequence i's stored completion. Median over the ten sequences of the mean
per-token KL; limit `far_min = 0.1`; a unit under it is UNEVALUABLE, as scrambled. Both controls must pass. The held-out
dumps at the kept steps are on the private dataset; nothing is re-dumped; the scorer is unchanged. The driver plans a
`far` job per sequence after scrambled when a pair names a far pair; the summarizer judges it and reads, per rung and
text, the rung's median over its unit's scrambled and far medians (`over_scrambled`, `over_far`) and, per unit,
`far_over_scrambled`. The default plans of 0012–0021 are unchanged. 0017's six rollout rungs run again as a second
descriptive replicate; the record stays 0018.

**Seal** (`ledger/predictions/ownrun-far.json`, sidecar `324bd425…`, pre-fit, committed before any score). (i) On every
(reader, rollout pair) unit the far median is at least 2× the same unit's scrambled median: an information-free prefix
is at least twice as far as another GSM8K prompt's. (ii) On every replicate rollout rung the median (B1) is at most 0.5×
its unit's far median (read by the summarizer), and the same for 0018's six rollout medians against these far medians
(read by hand, as 0020's clause (i)): the step-0 cache stays nearer than halfway to an information-free one at every lag
to 32. Falsified (i): the format is most of the distance and 0021's 0.77 stands as read. Falsified (ii): by sixteen steps
the stale cache is as bad as no prompt. Descriptive, not sealed: the far medians; stale over scrambled per lag; the
replicate against 0018 and 0021; near over far per reader.

**Run.** 300 jobs, inference only, on one GPU sitting under the GPU protocol: six kept readers, the rollout dumps at
step 0 and the kept steps, the held-out dumps at the kept steps, from the private dataset; the results tar and summary
off-repository with hashes. Halting and reading as 0020.

**Not registered here.** A chat-formatted non-GSM8K prompt as an intermediate control (format without content); the
second seed; statistic (C) (§15: designed, unregistered, unbuilt); rollout sliding.

**Consequences in this commit set:** `src/lag_ladder/config.py`, `src/lag_ladder/reader.py`,
`src/lag_ladder/summarize_reader.py`, `tests/test_reader.py`, `tests/test_summarize_reader.py`,
`config/ownrun_far.toml`, `ledger/predictions/ownrun-far.json` + `.sha256`, `docs/2026-09-19-holdover-design.md`
(§14 R-C14–R-C18, §14.2, §15), `README.md`, `CLAUDE.md`.

### 0023 — 2026-10-15 — Outcome: the far control on the rollout text reads 3.6× to 5.8× the near one; both sealed clauses HELD

prior-entries-sha256: 541b34d371b6a19a554f9facbcb63e498606758ff654089f0e601f4b16972671

**Run.** The 300 jobs of `config/ownrun_far.toml` (instrument `5d4aa4a`, this repository at `0f61a32`) ran on one NVIDIA A40
under torch 2.14.1+cu130 from the own run's dumps and kept weights fetched from the private dataset (4,085 files, every one
matching the upload's manifest), without a halt; no unit UNEVALUABLE. Records: `far-results.tgz` `8b7046a9…` (reports,
`run.json`, the pod's summary), `far-aux.tgz` `09caa4a8…` (logs); backed up to the private dataset under `ownrun-far/` with a
manifest (`SHA256SUMS` `1e859393…`, every LFS digest on the Hub equal to the local one).

**Controls, per (reader, rollout pair), all six passed.** Float16 floor 1.53e-7 to 1.85e-7 nats/token, identity 0, scrambled
0.115 to 0.126 — each equal to 0021's reading of the same cell to four digits on another host. Far — the reader's own cache of
a web prefix of the prompt's length, under the same completion — 0.450 (g = 1), 0.468, 0.514, 0.612, 0.669 (g = 16), 0.611
(g = 32), against the limit of 0.1.

**Seal (`ownrun-far`, 324bd425…).** (i) HELD: far over scrambled 3.57, 3.77, 4.22, 5.14, 5.80, 5.09 at g = 1 … 32, every one
above 2. (ii) HELD: 0018's rollout medians over the same reader's far median 0.010, 0.028, 0.057, 0.104, 0.133, 0.146,
every one below 0.5 — read by hand against 0018 and by the summarizer on the six replicate rungs, which reproduce 0018 to
within 5e-5 relative (the largest gap 4.95e-5, at g = 4) and 0021's replicate to within 5e-6.

**What the three controls say together (descriptive).** On the policy's own prompts a cache that carries no information
about the prompt moves the reader 0.45 to 0.67 nats/token; a cache of a different GSM8K prompt moves it 0.12, so the format
and the system line account for three quarters (g = 1) to five sixths (g = 16) of the information-free distance and the
question's content for the rest. The step-0 cache at lag 16 to 32 reads three quarters of the content term (0021) and one
seventh of the information-free distance. The far distance grows with the reader's step to g = 16 (0.45 to 0.67) and eases
at 32 (0.61) while the near one stays within 0.115 to 0.126: later policies are more certain of their own completions and
lose more when the prompt is gone.

**What this entry settles.** 0021's stale-over-scrambled reading has its anchor: 0.77 at lag 16 is three quarters of a
near-neighbour's distance and one seventh of an information-free one. The control objection of R-C14 is answered; the
one-seed caveat stands.

**Not ruled here.** The rollout numbers as a statement of record (R-C14: now only the seed count in the way); the second seed
(R-C16); statistic (C)'s registration (§15, R-C18); a chat-formatted non-GSM8K prompt as an intermediate control.

**Consequences in this commit set:** `README.md`, `CLAUDE.md`.

### 0024 — 2026-10-15 — Ruling: (B)'s statement of record gains the trainer's own text, on one seed

prior-entries-sha256: 2e1a257cec0784a9897571d419a2393611512b247eb4ea097489d28bb426da1c

**Ruled 2026-10-15, after 0023.** 0019 restricted 0016's statement of record to the held-out texts it was measured on and
set a prerequisite for any rollout-text number to enter it: per-reader float16-floor and scrambled controls on rollout
text, passed under 0014's limits. 0021 met it; 0022 and 0023 added a far control after the near one proved a near
neighbour, and a replicate on a second host. R-C14 (design §14) declined the amendment on 2026-10-15 for two reasons; one
is answered and the other — one seed — is a caveat the sentence below carries. The alternative, a second trainer sitting
first, was weighed and declined: the direction, the four orders of magnitude, the loss of HOLDS_B at the first step and
the two control ratios are not readings a second seed reverses.

**Amendment to the statement of record.** The statement of record for statistic (B) (0016, read with 0019) is read with
this clause appended after 0019's: *on the trainer's own text — its own prompts under the policy that wrote them — on one
seed of one 1.5B model (Qwen2.5-1.5B, GRPO on GSM8K, 32 optimizer steps at learning rate 1e-6; 0017, 0018), (B1) leaves
HOLDS_B at the first optimizer step (4.7e-3 nats/token at distance 2.3e-5) and reads 8.9e-2 at lags 16 and 32 (distances
9.5e-5 and 1.05e-4), UNRESOLVED at every lag from 1 to 32 and four orders of magnitude above the same readers' reading of
held-out text (2.0e-7 to 6.7e-6, HOLDS_B throughout). The readers' float16 floors on that text are 1.5e-7 to 1.9e-7, their
cache of a different GSM8K prompt reads 0.12 and their cache of a web prefix of the prompt's length 0.45 to 0.67 (0021,
0023): by sixteen steps the step-0 cache moves the reader three quarters as far as a different prompt's cache and one
seventh as far as an information-free one. The number is a reader's, on text the trainer serves; it is not an importance
weight, an advantage or a task outcome.* Nothing else in 0016 or 0019 is amended; 0019's clause — that the trainer's own
text is not predicted by whole-vector weight distance and that the published chain's lag readings bound a reader of
held-out text — stands as written.

**What this ruling does not claim.** A law on rollout text (no slope is sealed or read there); anything beyond one
seed, one model, one task, 32 steps, or a cache older than 32 steps; anything a trainer computes (the importance-weight
dispersions of 0018 are descriptive); anything about task output (statistic (C), §15, unregistered).

**Citing.** 0016 is cited as before (tag `statistic-b-closed`), read with 0019 and this entry; name 0018 for the rollout
numbers, 0021 and 0023 for their controls, 0015 for the ladder's. No new tag.

**Not ruled here.** The second seed (R-C16, deferred; it would strengthen this clause, not change it); statistic (C)'s
registration (R-C18, §15); rollout sliding.

**Consequences in this commit set:** `README.md` (the (B) paragraph's closing sentences and the citing line),
`CLAUDE.md` (the entry list and State).

### 0025 — 2026-10-15 — Statistic (C) registered: the greedy answer-flip rate under the step-0 cache, lags 1–32 (design §15)

prior-entries-sha256: 0c63f4278f58aaa119d622f712f9dcfe5c3ce04ffe2448e43fbd175402ac7436

**Registers** `config/ownrun_task.toml`, now `registered_by = "0025"`, as design §15 defines (C) after two 64-prompt
probes on the run machine (2026-10-15, pre-registration, outside `results/`; records off-repository, results tars
`a007049e…` and `5bd9e076…`). Rulings R-C19–R-C23 taken as the design records them. Instrument `5d4aa4a`, float32, seed 0.

**The statistic.** Reader at kept step g ∈ {1, 2, 4, 8, 16, 32}; writer step 0. Per prompt of GSM8K test (all 1,319;
prompts file `918c7e67…`) four greedy generations of ≤ 256 new tokens under an injected prompt cache — FRESH, STALE,
NEAR, FAR — built live and rounded through float16. The answer is the run's reward extraction (the number after the
last `####`, else the last number). **Verdict-bearing: the STALE answer-flip rate against FRESH per g**, with a seeded
bootstrap interval over prompts. The accuracy difference STALE − FRESH, with its paired bootstrap and §4's bands, is
descriptive: both probes read the step-32 policy at 4 of 64 correct, 48 of 64 at the cap, 40 of those a repeated
`#### N` line (the same at a 1,024-token cap on 17 prompts, where every capped completion was the 256-token text's
exact prefix), so a one-point accuracy band has no power on this baseline and the cap is not what limits it.

**Controls and limits.** Per reader, halting: float16 floor (FRESH in float32 against FRESH through float16) flip rate
≤ 0.01 — both probes read 0 of 64, which bounds the rate at 4.6% (rule of three); 1% is a margin ten times under the
seal's 10%, not a measured ceiling; identity (FRESH twice) zero flips. Positive, per reader, the cell UNEVALUABLE
without them: NEAR and FAR each flip ≥ 0.5 of the answers (probes at g = 32: 58 and 64 of 64). Once per sitting, before
any cell: dump equivalence — the live step-0 cache of 0017's ten rollout prompts against the step-0 dump, relative gap
≤ 2⁻¹⁰ per element (one float16 ulp; the probes read exactly one ulp, 2⁻⁷ then 2⁻⁶ absolute on elements of different
magnitude, so the limit is relative), and 0018's rollout (B1) at step_32 reproduced within 1e-3 relative (probes:
6.4e-6, 4.0e-6).

**Seal** (`ledger/predictions/ownrun-task.json`, sidecar `3da7a50d…`, pre-fit). (i) At every g NEAR and FAR each change
the answer on at least half the prompts. (ii) At g = 1 the STALE flip rate is ≥ 10%: the greedy output is not
reproducible from the first optimizer step. (iii) At g = 32 the STALE flip rate is ≥ 10%. (iv) Growth: the g = 1 flip
interval lies entirely below the g = 32 interval. Read, by pre-commitment, as reproducibility — "the greedy output
changes under a stale cache" — not as task degradation; the accuracy claim is the descriptive Δ's. **(ii) and (iv)
are blind**: no probe read g = 1. **(i) and (iii) at g = 32 are confirmations**: both probes read 55 of 64 STALE flips
there. Descriptive, not sealed: Δ per g; FRESH accuracy; the first-`####` answer beside the registered one; cap and
no-answer rates per arm; first divergence; the rank correlation of flips with (B1) on the fresh path; g ∈ {2, …, 16}.

**What the probes also fixed.** The 256-token pass reproduced the first probe's completions on 255 of 256 across two
torch builds (2.14.1+cu130, 2.11.0+cu128); the one difference is a STALE completion that diverges at token 0 on both
builds and lands on a different wrong answer — the flip count is unchanged, so a replicate's one-in-64 STALE hash
mismatch is expected jitter, not a defect. Records are `task-record-v2` and keep the completion text.

**Run.** One A40 sitting under the GPU protocol at the 256-token cap: six readers × 1,319 prompts × (four arms + two
control arms), inference only; the torch build, CUDA flag and host driver recorded in the sitting's runbook; one log per
stage and attempt. Halting as above; the outcome entry reads what ran.

**Not registered here.** Sampled generation (the trainer samples at T = 1.0; every (C) sentence says *greedy*); the
first-`####` answer as verdict; a cap above 256; the second seed (R-C16).

**Consequences in this commit set:** `tools/task_swap.py`, `src/lag_ladder/{config,task,summarize_task}.py`,
`tests/{test_task_swap,test_task,test_summarize_task,test_config,fake_task_swap}.py`, `config/ownrun_task.toml`,
`ledger/predictions/ownrun-task.json` + `.sha256`, `docs/2026-09-19-holdover-design.md` (§15), `README.md`, `CLAUDE.md`.

### 0026 — 2026-10-16 — The (C) dump-equivalence limit restated: absolute 2⁻⁵ (R-C21), after the first sitting attempt halted on the relative one

prior-entries-sha256: c19cb698e8752e92a0c19bed77d661b9ac9faa8d0f41ba4f033c8ca6c2df56d5

**Amends** 0025's dump-equivalence control in `config/ownrun_task.toml`: the gap limit is now `equivalence_max_abs_diff
= 0.03125` (2⁻⁵) on the live step-0 cache rounded through float16 against the step-0 dump, replacing the per-element
relative limit `equivalence_max_rel_diff = 2⁻¹⁰`. The (B1) reproduction within 1e-3 relative stays the material check.
The relative gap and the share of elements that differ after the rounding are carried as descriptives. The statistic,
the arms, the floor and identity controls, the positive controls, the seal `ownrun-task` (`3da7a50d…`) and its four
clauses are untouched; the reader order in the config is `step_1, step_32, 2, 4, 8, 16` (run order, not a statistic).

**What halted.** The sitting under 0025 (one A40, torch 2.14.1+cu130, driver 580, tree `fab88ed`) ran the equivalence
job and refused before any cell: `max_rel_diff` 0.3263 against 2⁻¹⁰, with `max_abs_diff` 0.0078125 (2⁻⁷) and (B1) at
step_32 reproduced at median 0.0891364 against 0.089137 (relative gap 6.4e-6) — the absolute gap and the (B1) figure
equal to the first probe's on the same build to every digit. The worst relative gaps sit on V elements (seq 0: layer 24;
seq 1: layer 11). Record: the attempt's `equivalence.json` and `run.json` (`halted` set), off-repository.

**Why the relative limit could not be met.** 0025 took the probes' reading of exactly one float16 ulp at the max-abs
element (2⁻⁷ at magnitude 8–16; 2⁻⁶ on another build) for a per-element property and registered the limit relative to
the element. A read-only diagnostic on the sitting's host (same dump, same live cache; not a repository tool) read the
discrepancy as float32 forward-to-forward noise — the prompt-only live forward against the dump's full-row forward, the
live path itself deterministic — of order 1e-5 absolute whatever the element's size: most elements agree bit-for-bit
after the rounding, large elements flip at most one float16 ulp, and near-zero V elements differ by hundreds of their own
ulps. No live cache meets a per-element relative limit under such noise; the dump is itself float16-rounded. The
absolute limit is what the noise model supports: 2⁻⁵ is one float16 ulp in the top binade the caches occupy, 4× over the
cu130 reading and 2× over the cu128 one. The restated tool records `share_differing` so the outcome entry can state the
share from the sitting's own record.

**Consequences.** The sitting relaunches under this entry on the same pod from the commit carrying it; the equivalence
job re-runs and the outcome entry reads it against 2⁻⁵. 0025's seal and clauses stand unchanged. Nothing below the
equivalence control ran under 0025, so no (C) record exists under the superseded limit.

### 0027 — 2026-10-20 — Statistic (C) read on the own run: the step-0 cache changes the greedy answer on 71% of prompts at g = 1 and 87% at g = 32; all four clauses held

prior-entries-sha256: 0f53cb5048a60cad3c398cce7392d012ac4d2f9543eb2887a214ab051e39b43b

**Reads** the sitting registered by 0025 under the equivalence limit of 0026 (`config/ownrun_task.toml` at `152dbd0`;
instrument `5d4aa4a`, float32, seed 0; one A40, torch 2.14.1+cu130, driver 580; records off-repository, results tar
`8e0c2381…`, Hub `ownrun-task/`). Six readers × 1,319 GSM8K test prompts × six arms, greedy at the 256-token cap, in
57.8 h of cells; the dump-equivalence control once before any cell; no halt. `summarize_task` at home recomputed every
figure below from the records and matched the pod's summary on all of them.

**Controls.** Equivalence: `max_abs_diff` 0.0078125 (limit 0.03125), (B1) at step_32 reproduced at 0.0891364 against
0.089137 (relative gap 6.4e-6, limit 1e-3); descriptive, `max_rel_diff` 0.3263 and 3.6% of elements differing after the
float16 rounding. Floor (FRESH in float32 against FRESH through float16), flips of 1,319 per reader: 6, 7, 5, 5, 3, 2 at
g = 1, 2, 4, 8, 16, 32 (0.0015–0.0053; limit 0.01). Identity: 0 flips at every reader. Positive controls, flip rate of
NEAR / FAR (limit 0.5 each): 0.961/0.979, 0.916/0.981, 0.879/0.985, 0.873/0.984, 0.890/0.991, 0.929/0.989. Every reader
evaluable.

**The statistic.** STALE answer-flip rate against FRESH, with the seeded bootstrap interval over prompts (2,000
resamples):

| g | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| flips | 0.710 [0.686, 0.735] | 0.837 [0.817, 0.857] | 0.895 [0.878, 0.911] | 0.892 [0.875, 0.909] | 0.864 [0.844, 0.882] | 0.869 [0.851, 0.886] |

**Seal `ownrun-task` (`3da7a50d…`), read by the summarizer.** (i) HELD — the positive controls fire at all six readers.
(ii) HELD — 0.710 ≥ 0.10 at g = 1 (blind at registration). (iii) HELD — 0.869 ≥ 0.10 at g = 32 (the probes read 55/64).
(iv) HELD — g = 1's interval [0.686, 0.735] lies entirely below g = 32's [0.851, 0.886] (blind). (iv) is the comparison of
the two ends and says nothing about the lags between: the flip rate rises to 0.895 at g = 4 and sits at 0.86–0.89 from
there, so "g = 1 below g = 32" holds and "the flip rate grows with lag" does not.

**Descriptives (R-C22).** FRESH greedy accuracy at the cap: 5.5, 5.5, 4.5, 4.5, 5.7 and 12.3% at g = 1 … 32. Δ accuracy
STALE − FRESH in points with the paired interval: −0.76 [−2.05, +0.53], −0.99 [−2.35, +0.38], +1.06 [−0.45, +2.58],
+1.36 [−0.23, +2.96], +0.15 [−1.52, +1.82], −6.22 [−8.26, −4.25]; bands UNRESOLVED at g = 1–8, HOLDS_C at g = 16,
DEGRADES_C at g = 32. STALE cap rates 0.92, 0.87, 0.85, 0.82, 0.84, 0.86; STALE no-answer 0.016–0.037; FAR no-answer
0.52–0.54 at every reader. The accuracy baseline moved with training only at g = 32, where the stale cache also costs
accuracy; at g ≤ 16 the two arms are equally bad at the task while answering differently on 71–90% of prompts.

**What (C) says and does not say.** One GRPO step is enough for the step-0 prompt cache to change the reader's greedy
final answer on seven prompts in ten; by four steps it is nine in ten and stays there. The reader does notice; what it
notices is not, at g ≤ 16, a loss of accuracy under this greedy protocol. §15's limits stand: every sentence here is
about the *greedy* task output (the trainer samples at T = 1.0); one seed, one 1.5B model, one task, 32 steps; nothing
about a swap inside a generation, a cache older than 32 steps, a reward model, or accuracy beyond the descriptive Δ.

**Record.** `results/ownrun_task` pulled 14:12Z 2026-10-18 (results tar `8e0c2381…`, aux `46003246…`, prompts
`918c7e67…`; digests equal both ends); Hub `ownrun-task/` with `SHA256SUMS`, LFS digests equal; receipt bound to the pod;
pod terminated through the interlock. Attempt 1 (`fab88ed`) halted at the equivalence gate under 0025's relative limit
and wrote no cell — the record behind 0026.

### 0028 — 2026-10-20 — The own run's second trainer seed registered: statistic (B) at lags 1–32, agreement clauses against 0018 (design §14.3)

prior-entries-sha256: 42cd7b55218ddc0f03a926ab80bfe2d8c9fde404d448d55706e3f085bd52b82b

**Registers** `config/ownrun_seed2.toml`, now `registered_by = "0028"`, as design §14.3 defines after R-C16 was ruled on
2026-10-20: a second GRPO trajectory of Qwen2.5-1.5B (`8faed761…`) under 0017's recipe unchanged — `tools/own_run.py` at
this commit with the same arguments, TRL 1.15.0 (`dae7b6ad…`), learning rate 1e-6, no reference-KL term, 16 prompts × 8
completions per step, temperature 1.0, 256-token completions, fp32 master weights, 32 optimizer steps, weights kept at
{0, 1, 2, 4, 8, 16, 32}, both token sets dumped from every step — with the trainer seed 1 in place of 0. Instrument
`5d4aa4a`, float32, reader seed 0; rule, bands and limits 0012's as amended by 0013 and 0014. 0024's qualifier "on one
seed" is what this entry addresses; a second bootstrap seed on seed 1's records was not taken (it moves interval edges and
says nothing about the trajectory).

**What is the same.** The held-out pair (`01bd7698…`, sequences 40–49, corpus and on-path) and 0017's rollout pair
(`7d6dec47…`, spans `e631fd84…`): the rollout rows are the step-0 policy's samples and step 0 is the same released
checkpoint under both seeds, so the same text is read under both trajectories and the comparison is on the trajectory
alone; the ten rollout prompts stay excluded from the batches. Cells: writer cache at step 0, reader at step g ∈ {1, 2, 4,
8, 16, 32}, twelve rungs `ownrun-seed2-lag-<g>` and `ownrun-seed2-rollout-lag-<g>`. Controls per (reader, pair) on the
pair's own texts as 0020 (`per_pair`): float16 floor, identity, scrambled; the rollout pair also carries 0022's far control
(`far_pair` the held-out pair, `far_min` 0.1) as evaluability insurance, with the rule pre-committed by
`evaluable_under_far = true`: a reader whose rollout scrambled misses 0.1 but whose far clears it is EVALUABLE under the far
control — the driver runs its rungs and the summarizer judges them, the unit marked `evaluable_under = "far"` — and a reader
that misses both is UNEVALUABLE as before (seed 1 cleared scrambled by 15–26%). 660 jobs. Not registered on this seed: the
sliding writer and statistic (C) (ruled deferred past the reviewer round).

**Seal** (`ledger/predictions/ownrun-seed2.json`, sidecar `7c3e74a7…`, pre-fit, committed before any score). The clauses
are agreement clauses against seed 1's readings (0018; `results/ownrun/summary.json` `f3b8f00f…`, whose medians the seal
carries), not 0017's bands re-tested; the summarizer reads all four. (i) Held-out text HOLDS_B (median (B1) ≤ 1e-3) at
every lag on corpus and on-path, every rung above 2× its reader's floor, and the slope of log median (B1) on log distance
over the six held-out lag rungs in [1.5, 2.5] on both texts (seed 1: 2.26 / 2.19). (ii) At every lag the rollout median
(B1) lies within a factor of three of seed 1's at the same lag — 4.679e-3, 1.303e-2, 2.937e-2, 6.380e-2, 8.882e-2,
8.914e-2 at g = 1 … 32 — and at g = 1 it is at least 1e-3: HOLDS_B is lost at the first optimizer step on this seed too,
its own half because it is the paper's sentence. (iii) At every lag the rollout median is at least 1e3× the same reader's
median on corpus and on on-path text (seed 1: 1.3e4× to 2.5e4× on corpus, 2.5e4× to 4.5e4× on on-path). (iv) Every
(reader, pair) unit passes its controls under 0014's limits or is EVALUABLE under far as pre-committed; no unit
UNEVALUABLE; the readout names the units far carried. Descriptive, not sealed: the per-step distance curve against seed
1's (2.29e-5 at step 1, 1.049e-4 at step 32, flat from step 20) — expected to agree closely and uninformative, since
Adam's first step has a magnitude nearly independent of the batch (seed 1's two-prompt smoke read a step-1 distance within
1.1% of the registered run's) while the seed acts on the update's direction, which the rollout KL sees; the reward and
entropy trajectories against 0018's; rollout over scrambled and over far per lag against 0021's and 0023's; the per-lag
ratio seed 2 / seed 1 on every text.

**Halting and reading.** The step-0 weights the trainer saves must hash to seed 1's (`3779c0b9…`) before the first
optimizer step — the same checkpoint under the same libraries writes the same bytes; a different digest is an environment
drift, not a seed, and the sitting stops before it bills the trajectory. A step-1 distance under 1e-6 stops the sitting
before the reader run (0017). A floor over 1e-4 halts the reader run (0014). A unit that misses scrambled and far makes
clauses (ii) and (iii) UNREAD at that lag. The trainer is smoke-tested for two steps on the run machine first, through the
same step-0 gate; its outputs are discarded.

**Run.** One A100 sitting under the GPU protocol: setup, smoke, the 32-step trajectory with per-step dumps, the 660-job
reader run, summary, pull with digests both ends; kept weights, every step's dumps, the token files and the pulled tars
to the private dataset under `ownrun-seed2/` with a manifest (R-C7); the results tar and summary off-repository with
hashes. Budget from seed 1's measured stages (trainer 4 h 18 min, 11.6 s per reader job): ≈ 8 pod-hours.

**Consequences in this commit set:** `config/ownrun_seed2.toml`, `ledger/predictions/ownrun-seed2.json` + `.sha256`,
`src/lag_ladder/config.py`, `src/lag_ladder/reader.py`, `src/lag_ladder/summarize_reader.py` (`evaluable_under_far`; the
replication readout `i-holds`, `ii`, `iii`, `iv`), `tests/test_reader.py`, `tests/test_summarize_reader.py`,
`docs/2026-09-19-holdover-design.md` (§14 R-C16 as ruled, §14.3), `README.md`, `CLAUDE.md`.

### 0029 — 2026-10-21 — Outcome: the own run's second trainer seed (0028); all five sealed clauses HELD

prior-entries-sha256: 642c2c3bf8fcce78a71dfbc17b30f4c31eee71b5d12f4c901a59eb61d1819d89

**Run.** The trajectory and the 660 jobs of 0028 (`config/ownrun_seed2.toml`, instrument `5d4aa4a`, this repository at
`4f12ecb`) ran on one A100-SXM4-80GB under torch 2.14.1+cu130, transformers 5.20.2, TRL 1.15.0, without a halt. The step-0
weights hashed to seed 1's (`3779c0b9…`) in the smoke and in the run, so the environment is the same checkpoint and not a
drift; step-1 distance 2.29e-5 (the stop rule did not fire). Every unit's controls passed under 0014's limits, none
carried by far: held-out pair, float16 floors 3.6e-8 to 5.1e-8 nats/token on corpus, 2.0e-8 to 3.4e-8 on on-path,
identity 0, scrambled 0.553 to 0.555; rollout pair, floors 1.5e-7 to 1.9e-7, identity 0, scrambled 0.114 to 0.124, far
0.433 (g = 1), 0.439, 0.464, 0.559, 0.622, 0.630 (g = 32) — 3.5× to 5.3× scrambled (0023 read 3.6× to 5.8× on seed 1).
Records: `seed2-results-final.tgz` `962eabe6…` (660 reports, `run.json`, the pod's summary), `seed2-aux-final.tgz`
`1fc3a4ef…` (7 provenances, 32 step distances, 12 rung placements, trainer and pod logs), digests equal both ends; the home
summarizer's reading equals the pod's on every rung, control and clause. kept weights {0, 1, 2, 4, 8, 16, 32} and every step's dumps backed up to the private
dataset under `ownrun-seed2/` (manifest `SHA256SUMS`, 20,527 files, 0 missing, 0 LFS-sha mismatches); all off-repository.

**Trajectory.** Whole-vector relative distance to step 0: 2.29e-5 (step 1), 3.53e-5 (2), 5.25e-5 (4), 7.47e-5 (8),
9.62e-5 (16), 1.063e-4 (32) — within 1.3% of seed 1's at every kept step (ratios 0.998 to 1.013), concave and flat after
step 20, as 0028 expected of Adam's first steps. Exact-match reward mean 0.023 over steps 1–8, 0.138 over 25–32 (seed 1:
0.030, 0.148); the format term 0.146 → 0.197 (0.150 → 0.191); completion entropy 2.22 → 0.84 (2.51 → 0.98). The same
distance, a similar sharpening.

**Reading** — median (B1), nats/token, at distance x; bands HOLDS_B ≤ 1e-3, DEGRADES_B ≥ 1e-1. *Held-out text* (corpus /
on-path): lag 1 (x 2.29e-5) 1.78e-7 / 1.00e-7; 2 (3.53e-5) 4.73e-7 / 2.21e-7; 4 (5.25e-5) 1.13e-6 / 5.61e-7; 8 (7.47e-5)
2.44e-6 / 1.19e-6; 16 (9.62e-5) 3.90e-6 / 1.84e-6; 32 (1.063e-4) 4.63e-6 / 2.20e-6 — HOLDS_B at every lag, every rung
3.5× to 110× its reader's floor; slope of log median on log x over the six rungs 2.13 (corpus), 2.05 (on-path). Against
seed 1 the held-out medians run 0.70 to 0.91 (corpus) and 0.62 to 0.82 (on-path) of 0018's at the same lag, the gap
widest at lag 32. *Rollout text*: lag 1 3.75e-3; 2 1.12e-2; 4 2.35e-2; 8 5.64e-2; 16 8.71e-2; 32 9.32e-2 — UNRESOLVED at
every lag, 0.80, 0.86, 0.80, 0.88, 0.98, 1.05 of seed 1's; argmax agreement with the fresh cache 98% (lag 1) to 91% (lag
32) (seed 1: 98% to 90%); rollout over the same reader's far 0.009, 0.025, 0.051, 0.101, 0.140, 0.148 (0023: 0.010 to
0.146); over scrambled 0.030 to 0.78.

**The seal (`ownrun-seed2`, 7c3e74a7…), read by the summarizer.** (i) HELD: HOLDS_B on both texts at all six lags; slopes
2.13 / 2.05 in [1.5, 2.5]. (ii) HELD: every rollout median within a factor of three of 0018's at the same lag (the
widest ratio 0.80), and 3.75e-3 ≥ 1e-3 at g = 1 — HOLDS_B is lost at the first optimizer step on this seed too. (iii)
HELD: rollout over corpus 2.0e4× to 2.4e4×, over on-path 3.7e4× to 5.1e4× (seed 1: 1.3e4× to 2.5e4×, 2.5e4× to 4.5e4×),
every one above 1e3×. (iv) HELD: all twelve (reader, pair) units passed their controls; `evaluable_under` null everywhere.

**What the reading says.** 0024's qualifier "on one seed" is answered for the trajectory: a second GRPO seed under the same
recipe reproduces 0018's distances to 1%, its held-out medians to within a factor of 1.6, its rollout medians to within
a factor of 1.25, the quadratic slope, the four orders of magnitude between the policy's own text and the held-out texts,
and the loss of HOLDS_B at the first step. The one systematic difference — seed 2's held-out medians sit 10–40% below
seed 1's at equal distance while its rollout medians sit within ±20% — is descriptive here; the clauses were agreement
clauses with a factor of three, and nothing in them resolves it.

**Not ruled here.** Whether 0024's sentence drops its qualifier; the sliding writer and statistic (C) on this seed (deferred
past the reviewer round); a third seed.

**Consequences in this commit set:** `README.md`, `CLAUDE.md`.

### 0030 — 2026-10-23 — A fourth statistic-(B) text registered on the own run: `agentic`, fifty windows of the MLPerf Agentic Inference trajectories read by seed 1's kept readers at lags 1–32; sealed to land with held-out text, not with the trainer's prompts

prior-entries-sha256: 79d22fe648d3612d2456a850c2f12b6e5825dfc0c7726aeb89a2a1959f089f2f

**Registers** `config/ownrun_agentic.toml`, now `registered_by = "0030"`, with the token file pinned
(`tokens_sha256 = "9dce6082d057fb739a17b0c5454ecc57cf2ec0476a902bf1609d563de9221351"`): the kept readers of the seed-1 run (0017, local checkpoints `step_g`, g ∈ {1, 2, 4, 8,
16, 32}, restored from the private Hub backup, R-C7) read a FOURTH text under the registered convention of 0012–0017 —
P = tokens[:768], C = tokens[768:1024], float32, reader seed 0, instrument `5d4aa4a`, rule, bands and limits 0012's as
amended by 0013 and 0014 — with one departure from the earlier texts: `heldout = [0, 50)`, every row. Nothing in the own run
trained on this text, so every window is held out and the readers read all fifty. Nothing trains; no weight is new. Six rungs `ownrun-agentic-lag-<g>`, writer
cache at step 0 and reader at step g on this text (R-C3), `texts = ["agentic"]` per rung; the rule's own texts stay
`["corpus", "on-path"]` and `agentic` is a per-rung text only (`load_reader_config` refuses it as a rule text). Statistic
(C) is not registered on this text and will not be: the trajectories carry no gold a greedy-flip scorer can read.

**The text.** The MLCommons MLPerf Agentic Inference dataset (one flat JSONL, 613 trajectories: 113 DeepSWE coding traces,
500 Workato workflow conversations; SHA-256 `1beb24c8…` against its README). Licenses, as the shipped `LICENSES.txt` and
`NOTICE` put it: DeepSWE "Mixed" — Datacurve AI Inc.'s Apache-2.0 covers its task specs, harness, verifiers and curation
only, the published traces are MLCommons derivative works under MLCommons' Apache-2.0, and the upstream project code inside
them carries each project's own permissive license, none copyleft; Workato CC BY 4.0 with an attribution header the NOTICE
requires preserved verbatim wherever the data is distributed; the compilation Apache-2.0. The token file and the rendered
export DROP that header, so neither is distributed from this repository (the token file stays in the instrument's gitignored
directory; this entry carries hashes and the manifest's trajectory ids), and any copy that leaves the sitting machine — the
private backup — carries `NOTICE` and `LICENSES.txt` beside it: an operator rule, enforced by no code here. Rendered by linear-ceiling's adapter (its own registration entry, drafted alongside this one, will register the rendering; export
`58b3b1e25063…`): rows grouped by conversation, ordered by turn, role-tagged, reasoning kept, tool calls as
`name(arguments)`, tool results' contents; the shared system prompt and tool schema that every workflow conversation
opens with (about 31K tokens, identical across all 500; the coding traces' own shared 77-token block likewise) is NOT rendered, because under a first-window rule it would make
every workflow window the same tokens. Windows by `tools/agentic_tokens.py`, which restates linear-ceiling's 0016 §4 rule
(one window per trajectory, the FIRST 1,024 tokens, shorter trajectories skipped never padded, 25 + 25 drawn with
`make_rng(8)` from each suite's eligible trajectories sorted by id, rows written suite by suite: coding 0–24, workflow 25–49)
under the instrument pair's Qwen2.5 tokenizer (snapshot `989aa7980e4c`, tokenizer.json
`c0382117ea32…`). **One bridge with linear-ceiling.** These are the SAME fifty windows its cell reads under the
mapper (its entry 0064, which appends after this one and names this entry back): seed 8 and the rule are linear-ceiling's
`config/e8m.toml`, and the builder asserts, row by row, that the ids equal its `data/e8m/agent_n50_len1024_seed8.npy` — the
Qwen2.5 and Qwen3 tokenizers give identical ids on this text, and the assert, not the claim, is the proof. The two files are
byte-identical (one SHA-256, `9dce6082d057…`; this entry pins it in the config, linear-ceiling's entry 0064 in its text);
manifests `d184215195ec…` here (it records the equality under `equal_to`) and `08f05359e524…` there. So every window
gets a reader reading here and a mapper reading there. 50 distinct windows, 25 per suite, recomputed by this script. Eligibility
is not a constraint (113/113 coding and 492/500 workflow trajectories reach 1,024 tokens under the rendering and either
tokenizer). Said once:
the first 1,024 tokens of a coding trace are mostly its task statement (median first user turn ≈ 1,100 tokens), so this
cell reads the opening of an agent trajectory, not its accumulated history; the long form is a later registration.

**Controls** per (reader, pair) on the agentic text itself (0020's `per_pair`): float16 floor ≤ 1e-4, identity ≤ 1e-5,
scrambled ≥ 0.1 (0014). No far control. The scrambled control takes the NEXT row's prefix (`reader.plan`, wrap 49 → 0), so
under the suite-blocked rows it pairs WITHIN suite for every row but two: row 24's coding continuation under row 25's
workflow prefix, and the wrap, row 49's workflow continuation under row 0's coding prefix. That is the weaker form of the
control (a same-suite prefix is the nearer impostor) and it is stated, not adjusted for. 1,200 jobs, the planner's count
(per reader: 50 floor, 50 identity, 50 scrambled; six rungs × 50); at the 11.8 s/job the seed-1 run measured (420 jobs,
0018's record; seed 2's 660 ran at 7.9 s/job), ≈ 3.95 h of reading before the seven dumps.

**Seal** (`ledger/predictions/ownrun-agentic.json`, pre-fit, committed before any dump). The summarizer reads all four
clauses: (i), (ii) and (iv) under the keys of 0017/0028 (`iv_controls_as_0020`, `i_heldout_holds_at_every_lag`,
`i_backbone_quadratic`), (iii) under `iii_lands_with` (the `lands` readout, landed ahead of this entry with its test, which also
names the side each lag lands with), and the distance pin below under `distance_must_equal` (`assert_distance_pins`, likewise).
The question the cell asks is whether the injury 0018 read on the trainer's own prompts (rollout median (B1)
8.914e-02 at lag 32, UNRESOLVED) or the near-silence it read on held-out text (corpus 6.646e-06,
on-path 3.542e-06, HOLDS_B) is what an agent-serving benchmark's own text draws. The seal takes a side.
(i) Every (reader, pair) unit passes its controls; no unit UNEVALUABLE. (ii) The sealed direction: median (B1) on
`agentic` ≤ 1e-3 at every lag, every rung above 2× its reader's floor — the reading lands with held-out text. (iii)
at every lag the agentic median is closer in log10 to seed 1's corpus median than to its rollout median by at least one
decade (the gap between the two is 1.3e+04× to 2.5e+04×, so the clause has room on
both sides); a new readout reads it and the outcome entry states which text the reading lands with, in those words.
(iv) The quadratic law along the trajectory, slope of log median (B1) on log distance over the six rungs in
[1.5, 2.5] (seed 1: 2.26 corpus, 2.19 on-path). Descriptive, not sealed: the two suites read separately over their
twenty-five rows each; the per-lag ratios against seed 1's and seed 2's readings on every text; the scrambled medians
against 0018's 0.55 and 0029's 0.12; and the per-window join with linear-ceiling's mapper reading of the same fifty
windows (its 0064: per-sequence R² drop at k = 1 beside the per-window median KL at each lag) — a figure, no verdict.
The clauses are about seed 1's readers; a seed-2 sibling would be its own entry.

**Halting and reading.** The restored step-0 and step-g weights must hash to the backup manifest before any dump. The six
new rung labels need their own `results/distance/rungs/<label>/distance.json`, re-derived on the sitting machine by
`tools/weight_distance.py` from the same weights; the summarizer refuses the run if any differs from 0018's
`rel_delta_all` at the same step by more than 1e-9 relative (same weights, same tool; a different number is a wrong
checkpoint) — the seal carries the six reference values (`distance_must_equal`), `summarize_reader.assert_distance_pins`
refuses. A rung without its file has no position (no provenance fallback exists for the own run's checkpoints) and refuses too.
A floor over 1e-4 halts the reader run (0014). A unit that misses scrambled is UNEVALUABLE and its rung UNREAD in (ii)–(iv).

**Run.** One sitting on a 48 GB card under the GPU protocol (no trainer, so an A40 carries it; watchdog sitting ceiling $5,
account kill $6, TTL 6 h, set explicitly): weights from the Hub backup, seven dumps of the fifty sequences through the pinned
instrument (`source@local-step_0` as the writer's, `source@local-step_g` as each reader's, filed under this pair, R-C3), the
six distance files, the 1,200-job reader run, summary, pull with digests both ends; dumps, the token file and the pulled tar
to the private dataset under `ownrun-agentic/` with a manifest (R-C7). Budget ASSUMED until the first dump is timed: ≈ 4 h
of reading at the measured rate plus the dumps, ≈ 5 h wall on an A40.

**Consequences in this commit set:** `config/ownrun_agentic.toml` (`registered_by`, `tokens_sha256`),
`ledger/predictions/ownrun-agentic.json` + `.sha256`, `docs/2026-09-19-holdover-design.md` (§14.4, the fourth text under the
own run, beside §14.1–14.3: the same readers, not a new ladder), `README.md`, `CLAUDE.md` (the config's line loses UNREGISTERED).
Landed ahead of it as their own commits: `src/lag_ladder/summarize_reader.py` (the `lands` readout for clause (iii) and
`assert_distance_pins`) with `tests/test_summarize_reader.py`; `tools/agentic_tokens.py` (seed 8, rows suite by suite, the
row-by-row equality assert against linear-ceiling's file) with `tests/test_agentic_tokens.py` and the config's layout
(`heldout = [0, 50]`, the seed-8 file).

### 0031 — 2026-10-23 — The own run on a second family registered: statistic (B) at lags 1–32 on a GRPO trajectory of Llama-3.2-3B (design §14.5)

prior-entries-sha256: 02b286a4dea84f08a4c8d87cde1e16f6ad545495e5b6849d1435e81223d4bf47

**Registers** `config/ownrun_llama.toml`, now `registered_by = "0031"`, as design §14.5 defines after R-F1–R-F8 were ruled on
2026-10-23: 0017's recipe on a second family. Policy `meta-llama/Llama-3.2-3B@13afe5124825b4f3751f836b40dafda64c1ed062`
(base, bf16 release shards, 3,212,749,824 parameters); TRL 1.15.0 (`dae7b6ad…`), transformers 5.20.2, torch 2.14.1+cu130 as
0029's sitting ran them; learning rate 1e-6, no reference-KL term, 16 prompts × 8 completions per step, temperature 1.0,
256-token completions, fp32 master weights, gradient checkpointing, no vLLM, trainer seed 0, 32 optimizer steps, weights kept at
{0, 1, 2, 4, 8, 16, 32}, both token sets dumped from every step through the pinned instrument `5d4aa4a` (pair
`llama3.2-3b-to-llama3.1-8b`, `--which source --local-path`; float32 forward). Rule, bands and limits 0012's as amended by 0013
and 0014; reader seed 0.

**One departure from 0017, disclosed.** Llama-3.2-3B ships no chat template, so prompts are rendered plain —
`{SYSTEM_LINE}\n\nQuestion: {question}\nAnswer:` with 0017's system line — under `[trainer] prompt_format = "plain"` in the
config and `--prompt-format plain` on both `sample-rollouts` and `train`; the reward parsing is unchanged. The Qwen cells
(0017–0029) ran under Qwen's template and are not re-run; every comparison to them crosses this change. Rollout prompt token
counts under the plain format: 67–107 (median 78) (0017: 75–117).

**Cells.** Writer cache at step 0, reader at step g ∈ {1, 2, 4, 8, 16, 32}. Held-out pair `llama3.2-3b-to-llama3.1-8b`: the
instrument's own windows for this pair (`data/tokens/llama3.2-3b-to-llama3.1-8b_n50_len1024_seed0.npy`,
`2a79dbe4c8b59f245d876426f2b930d36df8696c0dc9e91e9718ef220170af21`; FineWeb-Edu, 50 × 1024, seed 0), sequences 40–49, corpus
and greedy on-path texts. Rollout pair `llama3.2-3b-ownrun-rollout`: GSM8K train prompts {123, 306, 562, 1309, 2014, 2298,
3816, 4754, 6077, 6349} (`select_prompt_indices(seed 0)`, model-independent, so 0017's; excluded from the batches), one
completion each sampled from the step-0 policy at temperature 1.0, ≥ 64 tokens — token file
`llama3.2-3b-ownrun_rollout_n10_seed0.npy` `09407b03…`, spans `….spans.json` `14619581…`,
`llama3.2-3b-ownrun_rollout_excluded.json` beside them (sampled on the Mac mini, CPU, torch 2.14.1, transformers 5.15.1, 2026-10-23); completion lengths and how many ran
to the cap 81–256 tokens, 5 of ten at the 256-token cap. Controls per (reader,
pair) as 0028: float16 floor ≤ 1e-4, identity ≤ 1e-5, scrambled ≥ 0.1; the rollout pair carries 0022's far control (`far_pair`
the held-out pair, `far_min` 0.1) with `evaluable_under_far = true`. Twelve rungs `ownrun-llama-lag-<g>` and
`ownrun-llama-rollout-lag-<g>`; 660 jobs, the planner's count.

**The distance axis, and a prediction.** Rungs are placed by `results/distance/rungs/<label>/distance.json`, written by the
trainer's save hook from `tools/weight_distance.py` against the saved step 0; this entry pins no distance it has not seen.
Expected: the released weights' whole-vector RMS is 2.003e-2 (recomputed from the two shards), so lr / RMS puts one Adam step
near 5.0e-5 relative (Qwen2.5-1.5B: 2.4e-5 expected, 2.29e-5 measured, 0018), and under Qwen's trajectory shape step 32 sits
near 2.2e-4 — inside 0015's backbone range from about step 4. The two-step smoke (R-F6 as ruled 2026-10-23: the sitting's
first stage, outputs discarded) reads the step-1 and step-2 distances, peak memory and seconds per step on the pod; the outcome
entry records them.

**Seal** (`ledger/predictions/ownrun-llama.json`, pre-fit, committed before any dump; the summarizer reads every clause — (i)
under 0028's keys, (ii) under `ii_rollout_lost_at_lag_1` (the `ii-lost` readout, landed ahead of this entry with its test) and
0028's `iii_rollout_over_heldout`, (iii) under `iv_controls_as_0020`, (iv) under `iii_rl_excess_over_0015_backbone` in
machine-readable form (the `iii-excess` readout, landed ahead with a test that reproduces 0018's 11.1 / 7.88 from 0015's
`summary.json` `5d761594…`). (i) Held-out text HOLDS_B (median (B1) ≤ 1e-3) at every lag on corpus and on-path, every
rung above 2× its reader's floor (`i_heldout_holds_at_every_lag`), and the slope of log median (B1) on log distance over the six
held-out lag rungs in [1.5, 2.5] on both texts (`i_backbone_quadratic`; Qwen 2.26 / 2.19 on seed 1, 0018, and 2.13 / 2.05 on seed 2, 0029). (ii) Rollout median
(B1) ≥ 1e-3 at g = 1 — HOLDS_B lost at the first optimizer step on this family too (`ii_rollout_lost_at_lag_1`) — and at every
lag ≥ 1e3× the same reader's median on corpus and on on-path text (`iii_rollout_over_heldout`; Qwen 1.3e4× to 5.1e4×).
(iii) Every (reader, pair) unit passes its controls under 0014's limits or is EVALUABLE under far as pre-committed; no unit
UNEVALUABLE; the readout names the units far carried (`iv_controls_as_0020`). (iv) At every lag rung whose distance lies inside
0015's backbone range [1e-4, 1e-1], (B1) ≥ 10× the OLMo backbone's median at the nearest 0015 rung by log distance, both texts,
read against 0015's `summary.json`, pinned by `against_sha256` `5d761594…`, `backbone_pair` `olmo2-1b-rlvr1`, rungs outside
the range listed and not read, no rung inside UNREAD (`iii_rl_excess_over_0015_backbone`; on Qwen it fell on its one rung by
1.27 on on-path, read by hand in 0018; here several rungs are expected). Descriptive, not sealed: per-lag ratios to 0018 and 0029
at matched distance; the per-step distance curve against the 5.0e-5 prediction; the reward and entropy trajectories against
0018's and 0029's; rollout over scrambled and over far per lag; the plain-format prompt token counts beside 0017's.

**Halting and reading.** The step-0 safetensors the trainer saves must equal the snapshot's weights before the first optimizer
step: `tools/weight_distance.py` against `meta-llama/Llama-3.2-3B@13afe5124825…` reads `rel_delta_all` 0 with all 254 tensors
compared (bf16 → fp32 is exact), in the smoke and in the run, and the run's step-0 digest equals the smoke's; a different reading
is an environment drift and the sitting stops before it bills the trajectory. The smoke is the sitting's first stage (no separate
pod): two steps on two prompts per step, peak memory and seconds per step logged, OOM aborts the sitting, otherwise its outputs
are deleted and the run starts. A step-1 distance under 1e-6 stops the sitting before the reader run (0017). A floor over 1e-4 halts the reader
run (0014). A unit that misses scrambled and far is UNEVALUABLE and its rungs UNREAD in (ii) and (iv) at that lag. Before every
dump the instrument fetches the pair's target config (`meta-llama/Llama-3.1-8B`, gated) for `check_matched_kv`; the pod's token
carries that access (R-F9 as ruled: the account dumped the 8B for linear-ceiling's 0039–0053) and the smoke's first dump
exercises the fetch.

**Run.** One A100-SXM4-80GB sitting under the GPU protocol (H200 only if the smoke OOMs): setup, the smoke with its step-0
check, the 32-step trajectory with the save hook, 330 dumps, 32 distances, 660 jobs, the pod-side summary, then — the pod's
last step — the results and record tars with their manifest, the kept weights, every step's dumps and the token files to the
private dataset under `ownrun-llama3.2-3b/` (R-C7; the Llama 3.2 Community License file beside the weights); the watchdog
closes the pod at its TTL and the morning pull comes from the Hub, verified against the manifest. Caps `--sitting-max 25
--kill 30`, TTL = the expected wall plus one hour, set from the smoke's seconds per step; the budget is ASSUMED until then.

**Not registered here.** SmolLM3-3B-Base (its pair does not exist at the pin; after the kvt PR and the re-pin entry); `agentic`
on this family; a second trainer seed; the sliding writer; statistic (C).

**Consequences in this commit set:** `config/ownrun_llama.toml` (`registered_by`, the two rollout hashes), `ledger/predictions/
ownrun-llama.json` + `.sha256`, `README.md`, `CLAUDE.md`. Landed ahead of it as their own commits: `tools/own_run.py`
(`--prompt-format {chat,plain}` on both commands, the loud failure for a template-less tokenizer under `chat`, the format,
prompt token counts, peak memory and seconds per step in `run_config.json` and the spans sidecar) with `tests/test_own_run.py`;
`summarize_reader`'s `ii-lost` and `iii-excess` readouts with `tests/test_summarize_reader.py`; `config/ownrun_llama.toml`
UNREGISTERED with its `[trainer]` table; §14.5 of the design doc and the README / CLAUDE lines.

### 0032 — 2026-10-24 — Outcome: the own run on Llama-3.2-3B (0031); of the sealed clauses (i-holds), (ii), (iii) HELD, (i) and (iv) FALSIFIED

prior-entries-sha256: acf61aaf471588457e4a105ec358289feec99944ee4e7d4a351ceb1465e3111c

**Run.** The trajectory and the 660 jobs of 0031 (`config/ownrun_llama.toml`, instrument `5d4aa4a`) ran on one A100-SXM4-80GB
under torch 2.14.1+cu130, transformers 5.20.2, TRL 1.15.0, without a halt. The trainer, smoke and reader ran at this repository's
`54c4d48`, two commits past the registering `641a381`: `732c8d4` (two tests skip or self-contain without the gitignored 0015/0018
records, after the pod's suite failed on them at the first setup) and `54c4d48` (one line in `tools/own_run.py`,
`tok(list(ds["prompt"]))` in the prompt-count statistic, after the first smoke failed on a `datasets` Column passed to the
tokenizer); neither touches the rendered prompt, the loss, the hook or the config. Two stages failed before the run and are on
record: setup on the suite (21:05Z, 2 failed of 280) and the first smoke on that `ValueError` (02:50Z, 31 s, after the model had
downloaded). The two-step smoke (R-F6, the sitting's first stage, outputs discarded) then read: step-1 distance 4.679e-5 against the
registered prediction of ≈ 5.0e-5 (lr / RMS), step-2 5.861e-5; 667 s per step on two prompts; peak CUDA memory 54.9 GB (51.1 GiB)
of 80. The step-0 safetensors the trainer saved equal the Hub snapshot by value in the smoke and in the run —
`tools/weight_distance.py` against `meta-llama/Llama-3.2-3B@13afe5124825…`: `rel_delta_all` 0.0, 254 tensors compared, none
only on either side — and hash to the same digest in both, `28250bd5…f933` (bf16 → fp32 is exact; the environment is the
checkpoint and not a drift). Step-1 distance of the run 4.709e-5 (the stop rule did not fire). Training prompts under the plain
format: 7,463 prompts, 42–239 tokens, median 84; the rollout prompts 67–107 (0017's under Qwen's template: 75–117). Every
(reader, pair) unit passed its controls under 0014's limits, none carried by far: held-out pair, float16 floors 1.2e-8 to 3.4e-8
nats/token (the twelve (reader, text) medians over ten sequences each, corpus and on-path), identity 0, scrambled 0.525 to 0.528; rollout pair, floors 4.2e-8 to 4.7e-8,
identity 0, scrambled 0.346 to 0.367 (limit 0.1), far 0.552 to 0.766 (1.50× to 2.20× scrambled). Records: `llama-results-final.tgz`
`66d5758d…1119` (660 reports, `run.json` `b742d0bd…`, the pod's summary), `llama-aux-final.tgz` `3b860c3d…c0b4` (7 provenances,
32 step distances, 12 rung placements, trainer log, run config, the two step-0 comparisons, pod logs); digests equal both ends
(evidence folder `2026-10-24-pod-sitting-llama/`). Kept weights {0, 1, 2, 4, 8, 16, 32} with the Llama 3.2 Community License
beside them, every step's dumps, the token files, the tars and a manifest backed up to the private dataset under
`ownrun-llama3.2-3b/`: 20,537 files, 0 missing, 0 LFS-sha mismatches, `MANIFEST_OK`; all off-repository. The home summarizer's
`summary.json` (`e595ca11…`) equals the pod's in every value; the pod's carries the stale-side manifest digests the home tree
cannot see.

**Trajectory.** Whole-vector relative distance to step 0: 4.709e-5 (step 1), 7.178e-5 (2), 1.073e-4 (4), 1.515e-4 (8), 1.936e-4
(16), 2.111e-4 (32) — concave and saturating (d32/d1 = 4.5; Qwen 4.6), flat from about step 20 (2.028e-4), inside 0015's backbone
range [1e-4, 1e-1] from step 4, as §14.5's RMS prediction said (≈ 5.0e-5 per step, saturation near 2.2e-4). Means over steps 1–8 and
over 25–32, every figure: exact-match reward 0.045 → 0.066 (Qwen 0.030 → 0.148); the format term 0.129 → 0.200; completion
entropy 2.02 → 1.74 (0018's 2.51 → 0.98 is stated there without its window); mean completion length 111 → 65 tokens. The weights move as Qwen's did at twice the distance; the policy
sharpens less.

**Reading** — median (B1), nats/token, at distance x; bands HOLDS_B ≤ 1e-3, DEGRADES_B ≥ 1e-1. *Held-out text* (corpus /
on-path): lag 1 (x 4.71e-5) 6.08e-7 / 4.36e-7; 2 (7.18e-5) 1.79e-6 / 1.12e-6; 4 (1.07e-4) 5.29e-6 / 3.55e-6; 8 (1.52e-4) 1.04e-5 /
8.49e-6; 16 (1.94e-4) 1.70e-5 / 1.43e-5; 32 (2.11e-4) 2.10e-5 / 1.78e-5 — HOLDS_B at every lag, every rung above 2× its reader's
floor; slope of log median on log x over the six rungs 2.3404 (corpus), 2.5063 (on-path). *Rollout text* (the step-0 policy's own
GSM8K completions under the plain prompt, prompt cache stale, completion teacher-forced): lag 1 1.185e-3; 2 5.28e-3; 4 2.07e-2;
8 3.11e-2; 16 4.49e-2; 32 6.14e-2 — UNRESOLVED at every lag, 1.9e3× to 3.9e3× the same reader on corpus and 2.7e3× to 5.8e3× on
on-path (Qwen seed 1: 1.3e4× to 2.5e4× and 2.5e4× to 4.5e4×), the reader's argmax agreeing with its fresh cache on 98.6% (lag 1) to
91.6% (lag 32) of tokens.

**The seal (`ownrun-llama`, `36c4693e…`).** (i-holds) HELD: HOLDS_B at all six held-out rungs on both texts, all above 2× floor.
(i) FALSIFIED: the on-path slope 2.5063 lies 0.0063 above the sealed upper bound 2.5; corpus 2.3404 is inside (Qwen 2.26 / 2.19
and 2.13 / 2.05). (ii) HELD, both halves: rollout median at g = 1 is 1.185e-3 ≥ 1e-3 (`ii-lost`; 18% above the line where Qwen
read 4.68e-3), and rollout ≥ 1e3× held-out at every lag on both texts (`iii`). (iii) HELD: all twelve control units passed, none
carried by far (`iv`). (iv) FALSIFIED (`iii-excess`, read against 0015's `summary.json` `5d761594…`): four rungs lie inside
[1e-4, 1e-1]; lag 8 (1.515e-4) reads 17.4× / 18.9× its nearest backbone rung noise-0.0001 and clears; lag 4 (1.073e-4) reads
8.8× / 7.9× against the same rung; lags 16 (1.936e-4) and 32 (2.111e-4) read 3.5× / 3.8× and 4.3× / 4.8× against noise-0.0003,
their nearest by log distance; lags 1 and 2 lie below 1e-4 and are not read. One of four, under the "every rung" sealed. Descriptive,
not a reading: the reference ladder steps by a factor of three in distance and noise-0.0003's medians are 8.2× noise-0.0001's, so
the ratio a rung reads depends on which side of the midpoint between two backbone rungs its distance falls; the sealed statement
named the nearest rung and stands as falsified.

**What the reading says.** On a second family the two sentences of 0018 and 0024 hold in kind and move in degree: held-out text is
HOLDS_B at every lag with the quadratic law along the trajectory (slopes 2.34 and 2.51 against Qwen's 2.26 / 2.19 and 2.13 / 2.05,
one of them 0.006 past the sealed edge), and the trainer's own text loses HOLDS_B at the first optimizer step and sits three orders
above held-out text at every lag — three, not four: Llama's step-32 rollout median (6.1e-2) is 0.7× Qwen's and its held-out medians
are 3× to 5× Qwen's at twice the distance, so the gap narrows to 2e3×–6e3× from 1e4×–5e4×. The excess over isotropic noise at matched
distance is 3.5× to 19× here against 11× on Qwen's one comparable rung, both under the 10× every-rung clause on at least one text.
The size and prompt-format confounds §14.5 names are unchanged: two 3B bases under plain prompts against a 1.5B base under a
template, and nothing here separates them.

**Not ruled here.** Whether 0016's and 0024's statements of record gain the family (a ruling after SmolLM3 or without it); the
slope band for later families; SmolLM3-3B-Base (its pair and re-pin entry).

**Consequences in this commit set:** `README.md`, `CLAUDE.md`. Records and the Hub backup under the hashes above; nothing in
`results/` is committed. Landed ahead as their own commits: `732c8d4`, `54c4d48`.

### 0033 — 2026-10-24 — Re-pin for one family: the instrument at de6ce9e (PR #4, the `smollm3-3b-base` identity pair); INSTRUMENT_SHA stays 5d4aa4a

prior-entries-sha256: 181aa91654adf8436e6286954436a8cab8ff179099070dff9a5e85de23677f92

**What it records.** kv-transfer-replication `main` moved from `5d4aa4a98b40f5ab37dd83ebb6b2ee802203994a` to
`de6ce9e944d9914c1964be7227bce146c9d29c3a` by the merge of PR #4 (branch commit `8d2de2e`, 2026-10-24): one `Pair`,
`smollm3-3b-base`, source and target `HuggingFaceTB/SmolLM3-3B-Base`, no revision and no local path on either side, with its
comment; `kvt/pairs.py` is the only file touched (`git diff 5d4aa4a de6ce9e --stat`: 9 insertions; the committed blob
`git show de6ce9e:kvt/pairs.py` sha256 `443e60fe…a463`). The four statistic-(A) paths the gate checks are byte-identical at M — the
blobs `scripts/dump_kv.py 926bb13c…`, `kvt/data.py 42be71ed…`, `scripts/score_positions.py de8e71bd…`, `kvt/pertoken.py 847fdd01…`
equal the pin's blobs digest for digest — which is the gate's own check
(`upstream_gate`: pin an ancestor of HEAD and those paths unchanged), so every earlier configuration pinned at 5d4aa4a keeps passing
on a checkout at M. The instrument's suite on the branch: 193 passed, as at the pin.

**Which pin moves, and which does not.** `INSTRUMENT_SHA` in `src/lag_ladder/__init__.py` stays `5d4aa4a`: statistic (A) is
closed (0010) on those bytes, the constant is read only by `tests/test_imports.py` against `UPSTREAM.md`, and every driver reads
its configuration's `upstream_sha`. The SmolLM3 family pins M in `config/ownrun_smollm3.toml` (its registration entry), and
`UPSTREAM.md`'s pin chain records M after 5d4aa4a as a pair-only re-pin. Nothing in the Qwen or Llama configurations changes.

**Why the identity pair (R-F8, decided by a run).** `assert_shared_tokenizer` (`kvt/models.py` 127–131) compares `get_vocab()`
between a pair's source and target before any token file or dump. Run on 2026-10-23 (transformers 5.15.1) with the post-trained
`HuggingFaceTB/SmolLM3-3B` at `a07cc9a04f16…` as the target, it refused: `tokenizers differ: 128256 vs 128256 entries or
different mapping` — the two `tokenizer.json` files share `model.vocab` (128,000 entries) and differ in `added_tokens` at ids
128017 and 128018 (`<|reserved_special_token_9|>` / `<|reserved_special_token_10|>` in Base, `<code>` / `</code>` in the
post-trained). Nothing in the own run reads a target (every dump is `--which source`, `--local-path` to a saved step), so the pair
follows `olmo2-1b-rlvr1` (PR #3): source = target = Base; the source side is unpinned because `dump_kv` (77–80) refuses
`--local-path` on a side the pair pins. The checkpoint revision is pinned by the registering entry and by each dump's
`checkpoint_manifest.json`, as for the other families.

**The model under the instrument.** SmolLM3ForCausalLM: 36 layers, 16 heads, `num_key_value_heads` 4, `head_dim` null so
`kv_shape` takes 2048 / 16 = 128, vocab 128,256, `rope_theta` 5e6 present (`_rope_theta` resolves), `no_rope_layer_interval` 4:
every fourth layer carries no rotary embedding. Statistic (B) is unaffected: `dump_kv` records K (the model's own cache) and V on
every layer and `score_continuation.py` rebuilds the cache from them layer by layer, with no per-layer RoPE assumption.
`K_stripped`, which statistic (A)'s scorer reads, is meaningless on the rope-free layers; (A) is closed (0010) and is not run on
this pair. `check_matched_kv` passes trivially on an identity pair.

**The token file, and one fact it exposes.** `scripts/prepare_tokens.py --pair smollm3-3b-base --n-seqs 50 --seq-len 1024
--seed 0` at M wrote `data/tokens/smollm3-3b-base_n50_len1024_seed0.npy`, 50 × 1024 int64, 50 distinct rows, sha256
`2a79dbe4c8b59f245d876426f2b930d36df8696c0dc9e91e9718ef220170af21` — **byte-identical to the Llama pair's held-out file**
`llama3.2-3b-to-llama3.1-8b_n50_len1024_seed0.npy` (0031). The reason, read from the two `tokenizer.json` files (SmolLM3-3B-Base
`ab4da6b2…` at `d78a42f7`, Llama-3.2-3B `79e3e522…` at `13afe5124825`): SmolLM3 ships the Llama 3 byte-level BPE — `model.vocab`
equal (128,000 entries), all 280,147 merges equal in order, pre-tokenizer and normalizer equal; the files differ only in eight
`added_tokens` (ids 128002, 128003 and 128011–128016: `<think>`, `</think>`, `<|im_start|>`, `<|im_end|>` and the tool tags,
against Llama's reserved names) and in the
post-processor (Llama prepends `<|begin_of_text|>`, SmolLM3 does not). `prepare_tokens` adds no special tokens (row 0 begins with
id 49), so the FineWeb-Edu windows tokenize identically. Consequence, stated here so the registration can use it: the two families'
held-out texts are the SAME fifty windows, and every held-out comparison between Llama-3.2-3B and SmolLM3-3B-Base is on identical
tokens; the rollout texts remain each family's own samples. (SmolLM3's chat-template tokens are irrelevant to the own run: the
base ships no template and the prompts are plain, as 0031.)

**Not registered here.** The SmolLM3 own run (its entry pins the model at `d78a42f79198603e614095753484a04c10c2b940`, the
rollout hashes and the seal); statistic (A) on this pair; any change to `INSTRUMENT_SHA`.

**Consequences in this commit set:** `UPSTREAM.md` (M in the pin chain, pair-only, (A) paths byte-identical), `CLAUDE.md`
(header line). No code; no config.

### 0034 — 2026-10-24 — The own run on a third family registered: statistic (B) at lags 1–32 on a GRPO trajectory of SmolLM3-3B-Base (design §14.5; instrument at de6ce9e, 0033)

prior-entries-sha256: 6f240acafbd2d534c7d6ca7b7a6731c3a28dd1773a20e8f74a0930e705ec9bd3

**Registers** `config/ownrun_smollm3.toml`, now `registered_by = "0034"`, as design §14.5 defines after R-F1–R-F10 were ruled on
2026-10-23 and the pair-only re-pin of 0033: 0017's recipe on a third family, 0031's form unchanged. Policy
`HuggingFaceTB/SmolLM3-3B-Base@d78a42f79198603e614095753484a04c10c2b940` (base, bf16 release shards, 3,075,098,624
parameters, 36 layers, 16 heads / 4 KV heads of 128, vocab 128,256, every fourth layer without RoPE); TRL 1.15.0 (`dae7b6ad…`),
transformers 5.20.2, torch 2.14.1+cu130 as 0029's and 0032's sittings ran them; learning rate 1e-6, no reference-KL term, 16 prompts
× 8 completions per step, temperature 1.0, 256-token completions, fp32 master weights, gradient checkpointing, no vLLM, trainer
seed 0, 32 optimizer steps, weights kept at {0, 1, 2, 4, 8, 16, 32}, both token sets dumped from every step through the instrument
at `de6ce9e` (0033; the identity pair `smollm3-3b-base`, `--which source --local-path`; float32 forward). `INSTRUMENT_SHA` stays
`5d4aa4a`; this configuration's `upstream_sha` is `de6ce9e`, and the gate checks it by ancestry and by the four (A) paths, which are
byte-identical to the pin's blobs. Rule, bands and limits 0012's as amended by 0013 and 0014; reader seed 0.

**The departure from 0017, as 0031.** SmolLM3-3B-Base ships no chat template, so prompts are rendered plain —
`{SYSTEM_LINE}\n\nQuestion: {question}\nAnswer:` with 0017's system line — under `[trainer] prompt_format = "plain"` and
`--prompt-format plain` on both commands; the reward parsing is unchanged. Under `plain` the tokenizer's special tokens stay on, as
TRL 1.15.0 tokenizes string prompts; SmolLM3's tokenizer has no BOS post-processor where Llama's prepends `<|begin_of_text|>`, so the
prefix here is the plain text's ids alone (recorded as `prefix_len` in the spans file). Rollout prompt token counts:
66–106 (median 77) (Llama 67–107 under the same format; 0017 75–117 under Qwen's template).

**Cells.** Writer cache at step 0, reader at step g ∈ {1, 2, 4, 8, 16, 32}. Held-out pair `smollm3-3b-base`: the instrument's own
windows for this pair (`data/tokens/smollm3-3b-base_n50_len1024_seed0.npy`,
`2a79dbe4c8b59f245d876426f2b930d36df8696c0dc9e91e9718ef220170af21`; FineWeb-Edu, 50 × 1024, seed 0, built at `de6ce9e`), sequences
40–49, corpus and greedy on-path texts. **Disclosed (0033):** that file is byte-identical to the Llama pair's held-out file — SmolLM3
ships the Llama 3 byte-level BPE (vocab and all 280,147 merges equal; the files differ only in eight added special tokens and the
post-processor, neither of which `prepare_tokens` uses) — so the two families' held-out texts are the same fifty windows and every
held-out comparison between them is on identical tokens; the on-path text is each reader's own greedy continuation and differs.
Rollout pair `smollm3-3b-base-ownrun-rollout`: GSM8K train prompts {123, 306, 562, 1309, 2014, 2298, 3816, 4754, 6077, 6349}
(`select_prompt_indices(seed 0)`, model-independent, so 0017's; excluded from the batches), one completion each sampled from THIS
family's step-0 policy at temperature 1.0, ≥ 64 tokens — token file `smollm3-3b-base-ownrun_rollout_n10_seed0.npy`
`b7b61d51…`, spans `….spans.json` `74318451…`, `smollm3-3b-base-ownrun_rollout_excluded.json`
beside them (sampled on the Mac mini, CPU, torch 2.14.1, transformers 5.15.1, 2026-10-24); completion lengths and how many ran to the cap 122–256 tokens, 4 of ten at the 256-token cap. Controls per
(reader, pair) as 0028: float16 floor ≤ 1e-4, identity ≤ 1e-5, scrambled ≥ 0.1; the rollout pair carries 0022's far control
(`far_pair` the held-out pair, `far_min` 0.1) with `evaluable_under_far = true`. Twelve rungs `ownrun-smollm3-lag-<g>` and
`ownrun-smollm3-rollout-lag-<g>`; 660 jobs, the planner's count.

**The distance axis, and a prediction.** Rungs are placed by `results/distance/rungs/<label>/distance.json`, written by the
trainer's save hook from `tools/weight_distance.py` against the saved step 0; this entry pins no distance it has not seen. Expected:
the released weights' whole-vector RMS is 5.125e-2 (recomputed from the two bf16 shards, 326 float tensors), so lr / RMS puts one
Adam step near 1.95e-5 relative (Llama-3.2-3B: 5.0e-5 expected, 4.709e-5 measured at step 1, 0032; Qwen2.5-1.5B 2.4e-5 / 2.29e-5);
under the shape both earlier families showed (step 32 at 4.5–4.6× step 1, flat from about step 20), step 32 sits near
8.8e-5 to 9.0e-5 — BELOW 0015's backbone range, so clause (iv) is expected to read UNREAD on this family (no rung inside
[1e-4, 1e-1]), which §14.5 named in advance ("SmolLM3 only where distance allows"); the prediction is stated so the outcome
can say whether the distance did what the RMS said. The two-step smoke (R-F6: the sitting's first stage, outputs discarded) reads the step-1 and step-2 distances,
peak memory and seconds per step on the pod; the outcome entry records them.

**Seal** (`ledger/predictions/ownrun-smollm3.json`, pre-fit, committed before any dump; the summarizer reads every clause under the
keys 0031 used). (i) Held-out text HOLDS_B (median (B1) ≤ 1e-3) at every lag on corpus and on-path, every rung above 2× its
reader's floor (`i_heldout_holds_at_every_lag`), and the slope of log median (B1) on log distance over the six held-out lag rungs in
[1.5, 2.5] on both texts (`i_backbone_quadratic`; Qwen 2.26 / 2.19 and 2.13 / 2.05; Llama 2.3404 / 2.5063, the on-path slope
0.0063 past this bound in 0032 — the band is kept as sealed on the first two families, not widened after a reading). (ii) Rollout
median (B1) ≥ 1e-3 at g = 1 (`ii_rollout_lost_at_lag_1`; Qwen 4.68e-3, Llama 1.185e-3) and at every lag ≥ 1e3× the same reader's
median on corpus and on on-path text (`iii_rollout_over_heldout`; Qwen 1.3e4× to 5.1e4×, Llama 1.9e3× to 5.8e3×). (iii) Every
(reader, pair) unit passes its controls under 0014's limits or is EVALUABLE under far as pre-committed; no unit UNEVALUABLE
(`iv_controls_as_0020`). (iv) At every held-out lag rung whose distance lies inside 0015's backbone range [1e-4, 1e-1], (B1) ≥ 10×
the OLMo backbone's median at the nearest 0015 noise rung by log distance, both texts, read against 0015's `summary.json`
`5d761594…` as 0031's clause was (`iii_rl_excess_over_0015_backbone`; FALSIFIED on Qwen's one rung and on three of Llama's four;
rungs below 1e-4 listed, not read). Descriptive, not sealed: the per-step distance curve against the prediction; per-lag ratios to
0032, 0018 and 0029 at matched lag and distance; the per-window join on held-out text against Llama (the same fifty windows:
per-sequence mean KL at matched lag, a figure with no verdict); the reward and entropy trajectories; rollout over scrambled and
over far; the prompt token counts.

**Halting and reading.** The step-0 safetensors the trainer saves must equal the snapshot's weights before the first optimizer
step: `tools/weight_distance.py` against `HuggingFaceTB/SmolLM3-3B-Base@d78a42f7…` reads `rel_delta_all` 0 with every float
tensor compared and none only on one side (bf16 → fp32 is exact), in the smoke and in the run, and the run's step-0 digest equals
the smoke's; a different reading is an environment drift and the sitting stops before it bills the trajectory. The smoke is the
sitting's first stage: two steps on two prompts per step, peak memory and seconds per step logged, OOM aborts the sitting,
otherwise its outputs are deleted and the run starts. A step-1 distance under 1e-6 stops the sitting before the reader run
(0017). A floor over 1e-4 halts the reader run (0014). A unit that misses scrambled and far is UNEVALUABLE and its rungs UNREAD in
(ii) and (iv) at that lag. The pair is the identity pair, so `check_matched_kv` compares the model with itself and no gated
config is fetched; the model and GSM8K are public, and the only token on the pod is the dataset write token for the upload.
`K_stripped`, which statistic (A) reads, is meaningless on the rope-free layers; (A) is closed (0010) and is not run on this pair;
statistic (B) rebuilds the cache from K and V per layer and is unaffected (0033).

**Run.** One A100-SXM4-80GB sitting under the GPU protocol (H200 only if the smoke OOMs), the Llama sitting's scripts with the
pins and names swapped: setup (the instrument cloned at `de6ce9e`), the smoke with its step-0 check, the 32-step trajectory with
the save hook, 330 dumps, 32 distances, 660 jobs, the pod-side summary, then — the pod's last step — the results and record tars
with their manifest, the kept weights, every step's dumps and the token files to the private dataset under `ownrun-smollm3-3b/`
(R-C7; the model's license, Apache-2.0 as its model card declares, with README.md copied beside the weights — the repo ships no
license file); the watchdog closes the pod at its TTL and the morning pull comes
from the Hub, verified against the manifest. Caps as 0031's as re-armed in practice: sitting ceiling and TTL set from the smoke's
seconds per step and the measured Llama pace (12.6 min/step, 11.3 s/job); the budget is ASSUMED until then.

**Not registered here.** `agentic` on this family; a second trainer seed; the sliding writer; statistic (C); any further family;
the statement-of-record ruling for the families (after this run).

**Consequences in this commit set:** `config/ownrun_smollm3.toml` (`registered_by`, the two rollout hashes),
`ledger/predictions/ownrun-smollm3.json` + `.sha256`, `README.md`, `CLAUDE.md`. Landed ahead: 0033 (the re-pin, `UPSTREAM.md`);
`config/ownrun_smollm3.toml` UNREGISTERED with its `[trainer]` table.

### 0035 — 2026-10-24 — The own run from an Instruct initialisation registered, both halves: statistic (B) at lags 1–32 and statistic (C) at cap 768 on a GRPO trajectory of Qwen2.5-1.5B-Instruct

prior-entries-sha256: 750ccd0332f82a192450aac178b986d0e5a1e080dd50e3f57fa14882684ab39e

**Registers** two configurations, now `registered_by = "0035"`: `config/ownrun_instruct.toml` (statistic (B), 0031's layout) and
`config/ownrun_instruct_task.toml` (statistic (C), 0025's layout, two departures below), as the brief of 2026-10-21 proposed and
the rulings of 2026-10-24 fixed. Policy `Qwen/Qwen2.5-1.5B-Instruct@989aa7980e4cf806f80c7fef2b1adb7bc71aa306` (bf16 release
shard, 1,543,714,304 parameters; the same architecture and tokenizer as the base of 0017–0029); TRL 1.15.0 (`dae7b6ad…`),
transformers 5.20.2, torch 2.14.1+cu130 as 0029's and 0032's sittings ran them; learning rate 1e-6, no reference-KL term, 16
prompts × 8 completions per step, temperature 1.0, 256-token completions, fp32 master weights, gradient checkpointing, no vLLM,
trainer seed 0, 32 optimizer steps, weights kept at {0, 1, 2, 4, 8, 16, 32}, both token sets dumped from every step through the
pinned instrument `5d4aa4a`. The pair `qwen2.5-1.5b-to-instruct` pins neither side, so the trained checkpoint is dumped as the
pair's TARGET (`--kvt-which target`; dumps filed under `target@local-step_<g>`, the keys the config names): no instrument change,
no re-pin. Prompts under the checkpoint's chat template with 0017's system line (`--prompt-format chat`, as 0017). Rule, bands and
limits 0012's as amended by 0013 and 0014; reader seed 0. The run is on external compute under its own hands; nothing on that
side needs a token (the model and GSM8K are public), and the records come back as tars with digests.

**Five rulings, 2026-10-24.** (1) *Decoding pinned per call.* The checkpoint's `generation_config.json` ships `repetition_penalty
1.1`, `temperature 0.7`, `top_p 0.8`, `top_k 20` and a two-token eos list; `generate` fills whatever a call omits from it. The
sampler passes the full spec (`decoding_spec()`: `do_sample`, T 1.0, `top_p 1.0`, `top_k 0`, `repetition_penalty 1.0`,
`no_repeat_ngram_size 0`, `num_beams 1`, eos the tokenizer's) and records it in the spans sidecar; the three base checkpoints of
0017–0034 ship none of this, so their registered rollouts are what the spec says. (2) *The stop set is the tokenizer's eos
everywhere.* TRL 1.15.0 unions the checkpoint's eos list into the trainer's stop set (grpo_trainer.py 398–405 at `dae7b6ad`);
`GRPOConfig.generation_kwargs = {eos_token_id: tokenizer eos}` overrides it (1116–1131), a no-op on the base families, printed
on the trainer's `DECODING` line; (C)'s decoder (`task_swap._greedy`, raw argmax, stop on the tokenizer's eos) never read the file.
(3) *Cap 768 for (C).* The Instruct policy reasons in LaTeX and answers in `\boxed{}`; under (C)'s decoder the Step-1 probe read
accuracy 72.0 [65.5, 78.0] at cap 768 against 51.5 at cap 256 on 200 GSM8K test prompts (a penalised decoder had read 64.5 and
44.5 — the finding behind ruling 1). (4) *The answer rule is kept*: the number after the last `####`, else the last number; the
probe's marker rates at cap 768 under (C)'s decoder (plain argmax, n = 200) are disclosed here: `####` written in 3.0%, `\boxed{}`
in 59.0%, no answer 0.0%, none at the cap; accuracy 72.0 by the registered rule against 41.0 by the last `\boxed{}` (the
registered rule reads the number after the last `####`, else the last number); at cap 256,
45.5% ran to the cap with `####` in 2.5% and `\boxed{}` in 25.0%; the penalised decoder of ruling 1 had written `####` in 10.5%
at 768. The first-`\boxed{}` answer stays a descriptive beside the registered one. (5) *The shared windows, disclosed.* The held-out pair is 0017's registered file (`01bd7698…`), so the
Instruct run reads the same fifty FineWeb-Edu windows as both Qwen seeds — a comparison across initialisations on identical
tokens, as 0034 disclosed for SmolLM3 against Llama; a disclosure, not a clause.

**(B) cells.** Writer cache at step 0, reader at step g ∈ {1, 2, 4, 8, 16, 32}. Held-out pair `qwen2.5-1.5b-to-instruct`
(`data/tokens/qwen2.5-1.5b-to-instruct_n50_len1024_seed0.npy`, `01bd7698f7413ab9a3b6958991487bbba626f5a8cc4f24142cd22091d96af747`;
sequences 40–49), corpus and greedy on-path texts. Rollout pair `qwen2.5-1.5b-instruct-ownrun-rollout`: GSM8K train prompts
{123, 306, 562, 1309, 2014, 2298, 3816, 4754, 6077, 6349} (0017's; excluded from the batches), one completion each sampled from
the Instruct step-0 policy at temperature 1.0 under the pinned sampler, ≥ 64 tokens — token file
`qwen2.5-1.5b-instruct-ownrun_rollout_n10_seed0.npy` `79a65f8c…`, spans `….spans.json`
`429a5323…` (carrying the decoding block: temperature 1.0, top_p 1.0, top_k 0, repetition_penalty 1.0, eos 151645, cap 256), `qwen2.5-1.5b-instruct-ownrun_rollout_excluded.json` beside them
(sampled on the Mac mini, CPU, torch 2.14.1, transformers 5.15.1, 2026-10-24, at 3add994); prompt token counts under the template
75–117, median 88 — 0017's range exactly, the same tokenizer and template on the same ten prompts; completion lengths 75–256
tokens, 4 of ten at the 256-token cap, every row sampled at the first attempt (≥ 64 tokens). Controls per (reader, pair) as 0028, the rollout pair
with 0022's far control and `evaluable_under_far = true`. Twelve rungs `ownrun-instruct-lag-<g>` and
`ownrun-instruct-rollout-lag-<g>`; 660 jobs, the planner's count.

**(B) distance axis and prediction.** Rungs placed by the trainer's save hook against the saved step 0. The released weights'
whole-vector RMS is 4.173e-2 (recomputed from the shard, 338 float tensors; the base's 4.2e-2), so lr / RMS puts one Adam step
near 2.40e-5 relative (the base measured 2.29e-5) and, under the shape every earlier run showed, step 32 near 1.05e-4 to 1.1e-4:
at most lag 32 inside 0015's backbone range, as on the base, and clause (iv) below reads UNREAD if it falls under 1e-4.

**(B) seal** (`ledger/predictions/ownrun-instruct.json`, pre-fit; 0031's clauses, the summarizer reads every one). (i) Held-out
HOLDS_B at every lag on both texts, every rung above 2× floor (`i_heldout_holds_at_every_lag`), and the slope of log median (B1)
on log distance over the six held-out rungs in [1.5, 2.5], both texts (`i_backbone_quadratic`; base 2.26 / 2.19 and 2.13 / 2.05,
Llama 2.3404 / 2.5063). (ii) Rollout median (B1) ≥ 1e-3 at g = 1 (`ii_rollout_lost_at_lag_1`; base 4.68e-3, Llama 1.185e-3) and
≥ 1e3× the same reader's held-out median at every lag (`iii_rollout_over_heldout`). (iii) Every (reader, pair) unit passes its
controls or is EVALUABLE under far (`iv_controls_as_0020`). (iv) At every held-out rung inside [1e-4, 1e-1], (B1) ≥ 10× 0015's
nearest OLMo noise rung, both texts (`iii_rl_excess_over_0015_backbone`, machine-readable against `summary.json` `5d761594…`).
Descriptive: the per-step distance curve against 2.40e-5; per-lag ratios to 0018 and 0029 (the same windows, tokenizer and
prompts) and to 0032; the per-window join against seeds 1 and 2; reward and entropy trajectories; the prompt token counts.

**(C) cells and seal** (`config/ownrun_instruct_task.toml`; `ledger/predictions/ownrun-instruct-task.json`, pre-fit). Reader at
kept step g, writer step 0; per prompt of GSM8K test (all 1,319; prompts file `918c7e67…`) four greedy generations of ≤ 768 new
tokens under an injected prompt cache — FRESH, STALE, NEAR, FAR — built live and rounded through float16, `tools/task_swap.py`
under the instrument's interpreter; controls per reader as 0025 (float16 floor ≤ 0.01, identity 0, NEAR and FAR each ≥ 0.5 flips),
dump equivalence once per sitting at the absolute 2⁻⁵ (0026) with the rollout (B1) at step_32 reproduced within 1e-3 relative
against THIS run's (B) summary (`results/ownrun_instruct/summary.json`, rung `ownrun-instruct-rollout-lag-32`), which the (B)
stage writes first on the same machine — the config points at it and `task run` records the value used, with the summary's
sha256 beside the pointer (`b1_expected_from`: recorded with its digest; 0025 pinned 0018's number, a new initialisation has none). Clauses: 0025's four on flips unchanged in form — (i) NEAR and FAR fire at every g; (ii)
STALE flips ≥ 10% at g = 1; (iii) ≥ 10% at g = 32; (iv) the g = 1 flip interval entirely below the g = 32 interval — plus two on
accuracy that the base policy (4–12% FRESH) could not carry: (v) FRESH accuracy under the registered rule ≥ 50 points at every
reader (`v_fresh_accuracy_at_least`; the brief's decision rule, the probe's 72.0 as the prior at step 0); (vi) at g = 32 the paired
STALE − FRESH accuracy interval lies entirely below zero (`vi_degrades_at_lag`; the band the summarizer assigns, DEGRADES_C at
Δ ≤ −5 with the upper end ≤ −2, reported beside it). g = 1 is not sealed on accuracy: 0027 read Δ −0.76 [−2.05, +0.53] there on the
base and the flip symmetry at the first step is unknown on this policy; its Δ is descriptive. (ii)–(vi) are blind; (i) is the
form 0027 confirmed on the base.

**Halting and reading.** 0031's rules for (B): the step-0 safetensors must equal the snapshot by value (`weight_distance.py`:
`rel_delta_all` 0, 338 tensors, none only on one side) in the smoke and the run, and the run's digest must equal the smoke's; the
two-step smoke is the sitting's first stage; a step-1 distance under 1e-6 stops the sitting; a floor over 1e-4 halts the reader
run; scrambled and far both missed = UNEVALUABLE. The step-0 digest the smoke prints is pinned in the outcome entry. 0025's rules
for (C): the floor, identity and equivalence limits halt; a reader whose NEAR or FAR does not fire is UNEVALUABLE. A halt is a
result; nothing is loosened on the machine.

**Run.** One sitting on external compute, no caps of ours: setup (`setup_run.sh`: instrument at `5d4aa4a`, this repository at the
registration commit, three venvs, the gates), the smoke, the trajectory with the save hook, the 660 (B) jobs and the pod-side
summary, the (C) equivalence and six cells runs and their summary, then three tars with digests (`instruct-results-final.tgz`,
`instruct-task-final.tgz`, `instruct-aux-final.tgz`) sent back; kept weights and dumps stay there until the digests are confirmed.
Every number is recomputed at home before anything is written.

**Not registered here.** Statistic (C) at cap 256 on this policy; a second trainer seed; the sliding writer; `agentic`; the
statement-of-record ruling for the families and initialisations (after SmolLM3 and this run).

**Consequences in this commit set:** `config/ownrun_instruct.toml` and `config/ownrun_instruct_task.toml` (`registered_by`, the
rollout hashes), `ledger/predictions/ownrun-instruct.json` + `.sha256`, `ledger/predictions/ownrun-instruct-task.json` +
`.sha256`, `README.md`, `CLAUDE.md`. Landed ahead as their own commits: `tools/own_run.py` (`--kvt-which {source,target}` threaded
into the dump command and the dump key; `GRPOConfig.generation_kwargs` pinning the stop set, with the trainer's `DECODING` line)
with tests; `summarize_task`'s `v` and `vi` readouts with tests; `task`'s run-time resolution of the equivalence (B1) from a
(B) summary the config points at, recorded with the summary's digest, with tests; the two configurations UNREGISTERED.

### 0036 — 2026-10-24 — Outcome: the agentic text on the own run (0030); all four sealed clauses HELD

prior-entries-sha256: 3cd422e79c8d7e5aee12a5bd234d69125fcbdca901080014355d63a4e4c2fc36

**Run.** The 1,200 jobs of 0030 (`config/ownrun_agentic.toml`, instrument `5d4aa4a`) ran on one A40 48 GB (secure cloud)
under torch 2.14.1+cu130, transformers 5.20.2, at this repository's `ebe5ee4` — the registering commit itself (suite
267 passed, 4 skipped, 9 seals OK, `reader gate ok`, plan 1,200) — without a halt. Seed 1's seven kept weights were restored from the private
backup and hashed to its manifest (`MANIFEST_CHECK rc 0`; step-0 provenance `3779c0b9…794d`); the step-0 → step-1 distance re-derived
on the pod read 2.2895683763734974e-05, 0018's figure to the digit, and the six rung distance files equal the sealed pins (`distance_must_equal`) at
relative 0 — all before the first dump. Seven dumps of the fifty sequences through the pinned instrument (writer `source@local-step_0`,
readers `source@local-step_g`), 350 per-sequence calls at 1024–1073 s per fifty (≈ 21.1 s each, the fp32 checkpoint
reloaded per call; the per-call cost is the budget's miss, 2.1 h of dumps against the ≈ 0.6–2 h assumed); the reader run
16:01:06–19:10:43Z, 9.48 s/job (0018's A100: 11.8). Every (reader, pair) unit passed its controls on the agentic text under 0014's limits:
float16 floors 5.77e-8 to 6.73e-8 nats/token (limit 1e-4), identity max |Δlogit| 0 and KL 0 (limit 1e-5), scrambled 0.854 to 0.859
(limit 0.1; 0018's 0.55 on held-out text, 0029's 0.12 — the next-row prefix under the suite-blocked rows, coding medians 0.994–0.996,
workflow 0.716–0.717); none UNEVALUABLE. Records: `agentic-results-final.tgz` `d5317591…d44a` (1,200
reports, `run.json` `f883149e…`, the pod's summary `9dcb7cac…`), `agentic-aux-final.tgz` `55c08818…20fa` (six rung distance
files, `dist-check.json`, the 350 dump `meta.json`, every pod log and rc file); digests equal both ends (evidence folder
`2026-10-24-pod-sitting-agentic/`). The home summarizer's `summary.json` (`d492009f…`) equals the pod's in every rung median.
Backup to the private dataset under `ownrun-agentic/` (R-C7): the 350 dumps, both tars, the token file and its manifest, the six
distance files, `dist-check.json`, a `SHA256SUMS`, and the dataset's `NOTICE` and `LICENSES.txt` beside them (0030's licence rule) —
8 commits, 10,863 files, `manifest: 10,863 wanted, 0 missing, 0 lfs-sha mismatches`, `MANIFEST_OK` (20:21Z;
the pod's `upload.log` verdict lines as read over ssh before the close, `upload-transcript.txt` `40fd23df…`), and the operator's read-token listing of `ownrun-agentic/` on the dataset at 20:50Z (10,864 files: `SHA256SUMS` + its 10,863 entries, 1,550 per dump step, 0 missing, 0 extra; 10,153 LFS digests each equal to its `SHA256SUMS` line, the 710 small JSON files the Hub stores outside LFS present by name only; `hub-listing.json` `94048762…`);
all off-repository. **Disclosed:** the home-side watchdog (sitting ceiling $5, account kill set to the campaign figure plus $6, TTL
re-armed from 6 h to 8 h at the first dump step's clock mark, `--no-drain`) was killed by the operator's host at ≈ 19:20Z, after
`RUN_RC 0` (19:10:43Z) and before the pull (19:21:56Z); the pod ran unwatched for the pull, the upload and the close, under the
operator's eye, and no scored output was at risk — every report was on disk and pulled with digests. Sitting 6 h 49 min from `up` (13:33:54Z) to `PROVEN GONE` (20:23:09Z), under the registered ceiling.

**Reading** — median (B1), nats/token, at distance x (0018's); bands HOLDS_B ≤ 1e-3, DEGRADES_B ≥ 1e-1. *Agentic text*: lag
1 (2.29e-5) 3.61e-6; 2 (3.52e-5) 7.56e-6; 4 (5.27e-5) 2.20e-5; 8 (7.48e-5) 4.84e-5; 16 (9.55e-5) 9.42e-5; 32 (1.05e-4) 1.76e-4 — HOLDS_B at every lag, every rung 60× to 2620× its reader's floor; ESS/N 0.997, 0.995, 0.984, 0.959, 0.910, 0.845;
the reader's argmax agreeing with its fresh cache on 99.9% (lag 1) to 99.5% (lag 32) of tokens; pooled p90 8.76e-6 (lag 1) to 4.59e-4 (lag 32), pooled max
5.74e-4 to 0.0226. *By suite* (coding rows 0–24 / workflow rows 25–49, descriptive): 1: 3.93e-6 / 3.46e-6; 2: 8.24e-6 / 6.82e-6; 4: 2.42e-5 / 2.17e-5; 8: 5.52e-5 / 4.48e-5; 16: 1.11e-4 / 8.30e-5; 32: 2.14e-4 / 1.58e-4 — the two suites read within
1.4× of each other at every lag, no suite above 1e-3. *Against seed 1's texts at the same lag* (0018's `results/ownrun/summary.json`, `f3b8f00ff6ed…`): 14.6× to 26.5× the corpus
median (lags 1–32: 17.6, 14.6, 15.3, 17.0, 19.4, 26.5), 26× to 50× the on-path median, and 1/506 to 1/1723 of the rollout median
(1298, 1723, 1335, 1319, 943, 506× below it); against seed 2's corpus (0029's `results/ownrun_seed2/summary.json`, `3e051800b225…`) 16.0× to 38.1×. The agentic text draws more than held-out prose
and three orders less than the trainer's own prompts, and the gap to prose is widest at the last lag (the ratio to corpus sits at 15–19× through lag 16 and
27× at lag 32); the quadratic law holds along the trajectory (slope 2.48). The first continuation position reads a median 3.29e-6 (lag 1) to 1.63e-4 (lag 32)
against the rung medians above — the stale-prompt profile of 0018, in miniature.

**The seal (`ownrun-agentic`, `876ab109…`), read by the summarizer** (clauses in 0030's numbering; the summarizer's keys in
parentheses). (i) HELD (`iv_controls_as_0020`): all six (reader, pair) units passed, none UNEVALUABLE. (ii) HELD
(`i_heldout_holds_at_every_lag`): median (B1) on `agentic` ≤ 1e-3 at every lag, every rung above 2× its reader's floor — the
reading lands with held-out text. (iii) HELD (`iii_lands_with`, margin one decade): at every lag the agentic median is closer in
log10 to seed 1's corpus median than to its rollout median, by 1: 1.25 / 3.11; 2: 1.16 / 3.24; 4: 1.18 / 3.13; 8: 1.23 / 3.12; 16: 1.29 / 2.97; 32: 1.42 / 2.70 decades (corpus / rollout), the margin
1.28 to 2.07 decades; **the reading lands with held-out text, not with the trainer's prompts**, in those words. (iv) HELD
(`i_backbone_quadratic`): slope of log median (B1) on log distance over the six rungs 2.4784 on `agentic`, inside [1.5, 2.5] by
0.0216 (seed 1: 2.26 corpus, 2.19 on-path; seed 2: 2.13, 2.05; Llama 2.34, 2.51). **Disclosed, as 0032 disclosed its drift:** the
summarizer the sitting ran (`ebe5ee4`, the registering commit) built `slope_fit` over the rule-level texts only, so the per-rung
text `agentic` received no fit and this clause read UNREAD on the pod and at home (`slope: {"agentic": null}`); `3add994`
(`fix(summarize_reader): fit the slope over every text the rungs carry`, with a synthetic test), landed after the sitting, produces the
registered definition — 0030's "slope of log median (B1) on log rel_delta_all over the six rungs … on the agentic text" — and
the verdict here is its output on the same 1,200 reports at home (`summary.json` `d9131524…`), equal to `ebe5ee4`'s in
every rung median and every other clause. The fix changes which texts get a fit, not any fitted number.

**What the reading says.** An agent-serving benchmark's own text — the opening 1,024 tokens of coding and workflow trajectories,
nothing the trainer saw — draws from seed 1's readers a stale-cache injury that sits with held-out prose, not with the trainer's
prompts: HOLDS_B at every lag to 32 GRPO steps, 15× to 27× the corpus reading and three orders under the rollout reading.
The two sentences of 0018 hold on this text in kind: the cache a pipelined trainer serves is HOLDS_B on text it did not train on,
and the one text that loses the band remains the trainer's own. New here, descriptive: the agentic text is the most sensitive
held-out text the own run has read (above corpus and on-path at every lag, the excess widest at lag 32), and the two suites
agree within 1.4×; the slope 2.48 is the steepest the own run has read on held-out text and sits
0.02 under the band's edge, where Llama's on-path 2.51 fell 0.006 past it (0032).

**Not ruled here.** The slope band for later texts (two readings within 0.03 of its upper edge); the per-window join with linear-ceiling's mapper reading
of the same fifty windows (its 0064; a figure, no verdict); the long-form agentic cell (windows past the opening); a seed-2 sibling.

**Consequences in this commit set:** `README.md`, `CLAUDE.md`. Records and the Hub backup under the hashes above; nothing in
`results/` is committed. Landed ahead as its own commit: `3add994` `src/lag_ladder/summarize_reader.py` (slope over every text the rungs
carry) with `tests/test_summarize_reader.py`.

### 0037 — 2026-10-28 — Outcome: the own run on SmolLM3-3B-Base (0034); of the sealed clauses (i-holds), (ii), (iii), (iv) HELD, (i) FALSIFIED, the backbone excess UNREAD as predicted

prior-entries-sha256: 8af9d729271909fe0aeb10f13d79412997ebda6d266dd7015fb69d803b32020f

**Run.** The trajectory and the 660 jobs of 0034 (`config/ownrun_smollm3.toml`, instrument `5d4aa4a` with the pair at `de6ce9e`,
0033) ran on one A100-SXM4-80GB (community cloud) under torch 2.14.1+cu130, transformers 5.20.2, TRL 1.15.0, without a halt, at
this repository's registering commit `a4c9f1e` exactly (suite 275 passed, 5 skipped; eleven `OK <pair>` lines from `seal verify`; `reader plan` 660 jobs). Setup
passed at the first attempt (`SETUP_DONE` 21:41Z). The two-step smoke (R-F6, the sitting's first stage, outputs discarded) read:
step-1 distance 1.8636e-5 against the registered prediction of ≈ 1.95e-5 (lr / RMS 5.1248e-2), step-2 2.3323e-5; 714 s per step on
two prompts; peak CUDA memory 52.1 GB of 80. The step-0 safetensors the trainer saved equal the Hub snapshot by value in the smoke
and in the run — `tools/weight_distance.py` against `HuggingFaceTB/SmolLM3-3B-Base@d78a42f7…` (shards `7e270ac5…`, `c6a6e769…`):
`rel_delta_all` 0.0, 326 tensors compared (the seal's halting sentence says 254, Llama's count carried into it; its own
`weight_rms` line says 326; the condition read was `rel_delta_all` 0 with none only on either side), none only on either side —
and hash to the same digest in both, `0e732db9…8f6d`. Step-1
distance of the run 1.8688e-5 (the stop rule did not fire). Training prompts under the plain format: 7,463 prompts, 41–238 tokens,
median 83 (Llama 42–239, median 84: the same BPE); the rollout prompts 66–106. The run's 32 steps took 785 s each including the
per-step dumps (train and save ≈ 4 min, the twenty `dump_kv` subprocesses ≈ 9 min, each reloading the 12 GB checkpoint), peak CUDA
memory 52.5 GB. Every (reader, pair) unit passed its controls under 0014's limits, none carried by far: held-out pair, float16
floors 8.4e-9 to 1.8e-8 nats/token (the twelve (reader, text) medians over ten sequences each, corpus and on-path), identity 0,
scrambled 0.533 to 0.541; rollout pair, floors 1.2e-8 to 1.9e-8, identity 0, scrambled 0.395 to 0.499 (limit 0.1), far 0.582 to
0.727 (1.46× to 1.56× scrambled). Records: `smollm3-results-final.tgz` `f1cf8a82…1f65` (660 reports, `run.json` `8e28feb0…`, the
pod's summary), `smollm3-aux-final.tgz` `dd63b0d9…0539` (7 provenances, 32 step distances, 12 rung placements, trainer log, run
config, the two step-0 comparisons, pod logs); digests equal both ends (`remote.sha256` on the pod, `sha256sum` at home; evidence
folder `2026-10-25-pod-sitting-smollm3/`), pulled by ssh with the pod live. The chain's upload stage failed before its
first commit (`UPLOAD_RC 1`: one `sha256sum` argv over every staged file exceeded the kernel's argument limit — SmolLM3's 36 layers
stage more dump files than Llama's 28 did), so the pod's `summary.json` carries no manifest digests; the manifest is now hashed
in-process and the operator's re-run, under the dataset write token pasted into that shell alone, backed up the kept
weights {0, 1, 2, 4, 8, 16, 32} with the model card beside them, every step's dumps, the token files, the tars and the manifest to the
private dataset under `ownrun-smollm3-3b/`: 25,809 files in 17 commits, 0 missing, 0 LFS-sha mismatches, 24,444 LFS-verified,
`MANIFEST_OK`; all off-repository. The pod's own
summary refused as expected (`iii-excess` needs 0015's `results/reader/summary.json`, which lives only at home); the record is the
home summarizer's `summary.json` (`5438a8cf…`) on the pulled reports.

**Trajectory.** Whole-vector relative distance to step 0: 1.8688e-5 (step 1), 2.8670e-5 (2), 4.2809e-5 (4), 6.1017e-5 (8), 7.8626e-5
(16), 8.6450e-5 (32) — concave and saturating (d32/d1 = 4.63; Llama 4.5, Qwen 4.6), flat from about step 20 (8.2713e-5), and below
0015's backbone range [1e-4, 1e-1] at every step, as 0034's RMS prediction said (≈ 1.95e-5 per step, saturation near 1e-4). Means
over steps 1–8 and over 25–32, every figure from the trainer log: exact-match reward 0.460 → 0.808 (Llama 0.045 → 0.066; Qwen
0.030 → 0.148); the format term 0.065 → 0.190; completion entropy 0.826 → 0.317 (Llama 2.02 → 1.74); mean completion length 123 →
122 tokens, the share of completions at the 256-token cap 0.135 → 0.058. The step-0 policy's own batch (logged at step 1) answers GSM8K at 13% exact-match
under the plain prompt (steps 2 / 4 / 8: 0.188 / 0.445 / 0.734); the steps 1–8 mean is 0.46 and the policy sharpens hard; the weights
move 0.4× Llama's distance while doing so.

**Reading** — median (B1), nats/token, at distance x; bands HOLDS_B ≤ 1e-3, DEGRADES_B ≥ 1e-1. *Held-out text* (corpus / on-path):
lag 1 (x 1.87e-5) 3.41e-7 / 2.48e-7; 2 (2.87e-5) 1.04e-6 / 6.94e-7; 4 (4.28e-5) 2.93e-6 / 1.93e-6; 8 (6.10e-5) 7.20e-6 / 4.70e-6;
16 (7.86e-5) 1.40e-5 / 9.51e-6; 32 (8.65e-5) 1.99e-5 / 1.50e-5 — HOLDS_B at every lag, every rung at least 22× its reader's floor;
slope of log median on log x over the six rungs 2.6172 (corpus), 2.6184 (on-path). *Rollout text* (the step-0 policy's own GSM8K
completions under the plain prompt, prompt cache stale, completion teacher-forced): lag 1 2.514e-3; 2 6.07e-3; 4 1.57e-2; 8 4.17e-2;
16 5.74e-2; 32 8.44e-2 — UNRESOLVED at every lag, 4.1e3× to 7.4e3× the same reader on corpus and 5.6e3× to 1.0e4× on on-path (Llama
1.9e3× to 5.8e3×; Qwen seed 1 1.3e4× to 4.5e4×), the reader's argmax agreeing with its fresh cache on 98.5% (lag 1) to 91.6% (lag
32) of rollout tokens (Llama 98.6% to 91.6%).

**The seal (`ownrun-smollm3`, `3c26822e…`).** (i-holds) HELD: HOLDS_B at all six held-out rungs on both texts, all above 2× floor.
(i) FALSIFIED: both slopes lie above the sealed upper bound 2.5 — corpus 2.6172 and on-path 2.6184 (Llama 2.34 / 2.51, Qwen 2.26 /
2.19 and 2.13 / 2.05); the third family's slope is the steepest and the first with both texts outside the band. (ii) HELD, both
halves: rollout median at g = 1 is 2.514e-3 ≥ 1e-3 (`ii-lost`; 2.5× the line, Llama 1.19e-3, Qwen 4.68e-3), and rollout ≥ 1e3×
held-out at every lag on both texts (`iii`). (iii) HELD: all twelve control units passed, none carried by far (`iv`). (iv) UNREAD
(`iii-excess`, read against 0015's `summary.json` `5d761594…`): every rung's distance lies below 1e-4 (1.87e-5 to 8.65e-5), none
inside [1e-4, 1e-1], so the clause has nothing to read — the reading 0034 predicted from the step size, on record there as expected.

**What the reading says.** On a third family the two sentences of 0018 and 0024 hold in kind: held-out text is HOLDS_B at every
lag and grows as a power of distance along the trajectory, and the trainer's own text loses HOLDS_B at the first optimizer step
and sits three to four orders above held-out text at every lag. In degree the family moves two things. The slope is 2.62 on both
texts, past the quadratic band that Qwen set (2.05–2.26) and Llama grazed (2.51): the three families now read 2.05–2.26, 2.34–2.51 and 2.62,
ordered as their step-32 distances are not (Llama 2.1e-4, Qwen ≈ 1e-4, SmolLM3 8.6e-5), so the exponent is a property of the
family and not of how far the weights moved. And the gap between the policy's text and held-out text is 4e3×–1e4× here, between
Llama's 2e3×–6e3× and Qwen's 1e4×–5e4×: the rollout medians of the three families at lag 32 lie within 1.5× of each other (6.1e-2,
8.4e-2, 8.9e-2) while their held-out corpus medians at lag 32 span 3× (2.1e-5, 2.0e-5, 6.7e-6), so the gap is set by the held-out side. The
excess-over-noise clause is unread at this step size, as registered; it stays read on Llama alone (3.5×–19×) and Qwen (11× corpus / 7.9× on-path).
The size and prompt-format confounds §14.5 names are unchanged, and the fifty held-out windows are Llama's (0034's disclosure):
SmolLM3's held-out medians against Llama's are a same-token comparison, 0.54× to 0.95× at equal lag.

**Not ruled here.** Whether 0016's and 0024's statements of record gain the two families (the ruling §14.5 reserves for after
SmolLM3); the slope band for later families, now 2.05–2.62 across three; the Instruct-initialised run (0035, external compute).

**Consequences in this commit set:** `README.md`, `CLAUDE.md`. Records and the Hub backup under the hashes above; nothing in `results/` is committed. Nothing landed ahead: the run was at the registering commit.

### 0038 — 2026-11-09 — Statistic (B) on three base families: held-out text HOLDS_B at every lag, the trainer's own text UNRESOLVED from the first step

prior-entries-sha256: 97b2ce78b36b8d95db1cdad0794c0d0ca8e784b7da9a81366d60e246cc5cf04d

**Amendment to the statement of record.** 0032 and 0037 left open whether the statement of record for statistic (B) (0016, read
with 0019 and 0024) gains the families. It is read with this clause appended after 0024's: *on three base families under 0017's
recipe (GRPO on GSM8K, 32 optimizer steps at learning rate 1e-6) — Qwen2.5-1.5B on two trainer seeds under its chat template
(0018, 0029), Llama-3.2-3B and SmolLM3-3B-Base under plain prompts (0032, 0037) — held-out text is HOLDS_B at every lag from 1 to
32 on both texts, and (B1) there grows as a power of whole-vector distance whose exponent is a property of the family: 2.05 to
2.26 (Qwen), 2.34 to 2.51 (Llama), 2.62 (SmolLM3). The exponents are steeper than the backbone's 2.0 (0016) and not ordered by
step-32 distance (SmolLM3 8.6e-5, Qwen 1.05e-4 and 1.06e-4, Llama 2.1e-4); they are a description, not a law. On the trainer's
own text every run leaves HOLDS_B at the first optimizer step (1.2e-3 to 4.7e-3 nats/token) and reads 6.1e-2 to 9.3e-2 at lag
32, UNRESOLVED at every lag and 1.9e3× to 5.1e4× the same readers' held-out reading. The four lag-32 rollout medians span a
factor of 1.5 while the held-out corpus medians span 4.5 (4.6e-6 to 2.1e-5), so the gap between the two texts is set by the
held-out side. Every control unit passed on every run (on seed 1's rollout text, 0021 and 0023). Where the excess of trained
directions over isotropic noise at matched distance was read (Qwen seed 1 on one rung, Llama on four), it was 3.5× to 19×, not
uniformly 10× or more; seed 2's step 32 (1.06e-4) lies inside the backbone's range but 0028 registered agreement clauses only, so
its excess is unread; every SmolLM3 step lies below the backbone's range, so its excess is unread.* 0024's qualifier "on one seed
of one 1.5B model" is answered by this clause for base initialisations. 0024's numbers and the rest of 0016, 0019 and 0024 stand
as written, and 0016's quadratic law stays the isotropic backbone's. Where 0018, 0021, 0032 and 0036 write that the quadratic law
holds along the trajectory (the name 0030 gives its clause (iv)), the phrase is read as the sealed slope band [1.5, 2.5] and each
entry's own slopes, not as 0016's law beyond the isotropic backbone. Two of the three families fell outside the [1.5, 2.5] they
sealed (0032 on on-path, 0037 on both texts).

**What this entry does not claim.** Anything about model size or prompt format: 3B against 1.5B and plain prompts against a chat
template are both confounded with family, and nothing here separates them; the fifty held-out windows are Llama's for both 3B
bases (0034's disclosure). Anything about an Instruct initialisation (0035, registered, not yet run), statistic (C) on the
families, `agentic` on the 3B bases, a cache older than 32 steps, or any quantity a trainer computes. The rollout number is a
reader's, on text the trainer serves.

### 0039 — 2026-11-11 — Outcome: the Instruct-initialised own run (0035); (B) sealed clauses (i), (ii), (iii) HELD, (iv) the backbone excess UNREAD as registered; (C) HALTED at the dump equivalence

prior-entries-sha256: 9184896b4e6d1d3d9cbd377f1bd84cc41e20b967a38498e1248dd494dec4c83b

**Run.** One sitting on 2026-11-10 on one A100-SXM4-80GB on our own pod, not on external compute: a departure from 0035's
"Run." paragraph, ruled 2026-11-02 with no new registration, together with the sitting's schedule — (B), then (C) at readers
step_1 and step_32, the other four (C) readers to a second sitting. Instrument `5d4aa4a`; this repository at `2d7feeb`, one code
commit past the registering `13fffd9` (`feat(task): --readers filter on task run`: "Run order only … No job, record or sealed
value changes"); suite 292 passed, 5 skipped; thirteen `OK` lines from `seal verify`; `reader plan` 660 jobs. torch 2.14.1+cu130
in the trainer's venv and in the instrument's. The trainer's ran TRL 1.15.0 and transformers 5.20.2, as 0035 registers; the
instrument's, which writes the dumps and builds (C)'s live caches, ran transformers 5.22.2, where seed 2's sitting ran 5.20.2
(the instrument pins `transformers>=4.51`, and the sitting's version gate read torch alone in that venv). Both sides of the (C)
gate below ran in that one 5.22.2 environment; whether 5.20.2 writes the same layer-0 K values for this model is not established.
The two-step smoke (the sitting's first stage, outputs discarded) read step-1 distance 2.1968e-5 against 0035's ≈ 2.40e-5, step-2
2.7312e-5, 635 s per step, peak CUDA memory 27.0 GB of 80. The step-0 safetensors equal the snapshot by value in the smoke and in
the run (`rel_delta_all` 0.0, 338 tensors compared, none only on either side), and own_run's provenance `out_sha256` (one sha256
over the safetensors in name order) is the same in both, `7573a32b…835a`.
Step-1 distance of the run 2.2034e-5 (the stop rule did not fire). The 32 steps took 681 s each including the save hook's dumps
(the trainer's own step time 45.8 s), peak CUDA memory 27.2 GB; the 660 jobs ran 10:57:15–14:05:40Z without a halt. Every
(reader, pair) unit passed its controls under 0014's limits, none carried by far: held-out pair, float16 floors 1.96e-8 to 6.18e-8
nats/token, identity 0, scrambled 0.588; rollout pair, floors 5.08e-8 to 1.18e-7, identity 0, scrambled 0.519 to 0.604 (limit
0.1), far 0.640 to 0.816 (1.23× to 1.35× scrambled). Records: four tars, not 0035's three — `instruct-results-final.tgz`
`b62a39df…dddc` (660 reports, the pod's summary `6af92b08…`) and `instruct-aux-b.tgz` `f13bc8b7…8390` at the (B) checkpoint,
`instruct-task-final.tgz` `e545aaac…3955` and `instruct-aux-final.tgz` `0ac2188f…f00d` at the close; digests equal both ends
(evidence folder `2026-11-10-pod-sitting-instruct/`). The chain's upload stage failed at its first file; the operator's re-run
backed up the kept weights {0, 1, 2, 4, 8, 16, 32}, every step's dumps, the token files and the tars to the private dataset under
`ownrun-instruct/`: 20,538 files, 0 missing, 0 LFS-sha mismatches, 19,164 LFS-verified, `MANIFEST_OK`; then the (C) records, 4
files, `MANIFEST_OK`; all off-repository. The record is the home summarizer's `summary.json` (`5576409d…`) on the pulled reports,
equal to the pod's in every rung median and every seal verdict.

**Trajectory.** Whole-vector relative distance to step 0: 2.2034e-5 (step 1), 3.4170e-5 (2), 5.1477e-5 (4), 7.2298e-5 (8),
9.0200e-5 (16), 9.8230e-5 (32) — concave and saturating (d32/d1 = 4.46; the four base runs 4.48 to 4.65), and below 1e-4 at
every step: step 1 at 0.92× the lr / RMS prediction of ≈ 2.40e-5, step 32 under the 1.05e-4 to 1.1e-4 0035 drew from the base's
shape. Means over steps 1–8 and over 25–32, every figure from the trainer log: exact-match reward 0.620 → 0.739; the format term
0.144 → 0.195; completion entropy 0.347 → 0.194; mean completion length 156 → 129 tokens, the share at the 256-token cap 0.137 →
0.033. The step-0 policy's own batch (logged at step 1) answers at 44.5% exact-match under the chat prompt (steps 2 / 4 / 8: 0.438
/ 0.734 / 0.781). **Disclosed:** the run's `prompt_token_counts` read min, median and max 2 over all 7,463 training prompts, in the
smoke and in the run. `tools/own_run.py` :375 takes `len()` of what `apply_chat_template(…, tokenize=True, …)` returns, which
under the trainer's transformers 5.20.2 (and 5.22.2) is a `BatchEncoding` of two keys, so the 2 is its key count — reproduced on
this checkpoint's tokenizer at `989aa79`: 2 against 77 tokens for one GSM8K prompt. The counts are a 0035 descriptive and reach
nothing but a print and a stats key; the true counts are unread. The line's fix is its own commit, outside this entry.

**Reading** — median (B1), nats/token, at distance x; bands HOLDS_B ≤ 1e-3, DEGRADES_B ≥ 1e-1. *Held-out text* (corpus /
on-path): lag 1 (x 2.20e-5) 1.36e-7 / 9.15e-8; 2 (3.42e-5) 3.43e-7 / 2.30e-7; 4 (5.15e-5) 8.89e-7 / 5.98e-7; 8 (7.23e-5) 1.96e-6
/ 1.21e-6; 16 (9.02e-5) 2.99e-6 / 1.74e-6; 32 (9.82e-5) 3.63e-6 / 2.25e-6 — HOLDS_B at every lag, every rung 2.74× (lag 1, corpus)
to 111× (lag 32, on-path) its reader's floor. On the same held-out sequences as both Qwen seeds (40–49 of the fifty windows, 0035's
disclosure) these are 0.55× to 0.69× seed 1's corpus medians at equal lag (seed 2: 0.72× to 0.80×), on identical tokens
(`continuation_sha256` equal 10 of 10 against both), and 0.63× to 0.84× its on-path (seed 2: 0.91× to 1.07×), where each run reads
its own greedy text (equal 1 of 10), at 0.94× to 0.98× seed 1's distance (seed 2: 0.92× to 0.98×). *Rollout text*
(the Instruct step-0 policy's own GSM8K completions under the chat
prompt, prompt cache stale, completion teacher-forced): lag 1 4.196e-3; 2 2.061e-2; 4 8.959e-2; 8 0.1116; 16 0.1278; 32 0.1388 —
UNRESOLVED at lags 1 to 4 and DEGRADES_B from lag 8, where every base run reads UNRESOLVED at every lag (at most 9.3e-2); 3.1e4×
to 1.0e5× the same reader on corpus and 4.6e4× to 1.5e5× on on-path; the reader's argmax agreeing with its fresh cache at a mean
per-sequence rate of 98.3% at lag 1 and 92.9% to 93.7% from lag 8; ESS/N 0.383 at lag 1, 0.101 at lag 32.
Against seed 1's rollout medians at
equal lag: 0.90× (lag 1), 1.58×, 3.05× (lag 4), then 1.44× to 1.75×; the texts differ (each policy's own completions on 0017's ten
prompts).

**The seal (`ownrun-instruct`, `9ea6461d…`), read by the summarizer** (0035's numbering; the summarizer's keys in parentheses).
(i) HELD, both parts: HOLDS_B at all six held-out rungs on both texts, every rung above 2× floor (`i-holds`; the closest, lag 1
corpus, 2.74×), and both slopes of log median on log distance inside [1.5, 2.5], 2.2162 corpus and 2.1295 on-path (`i`; seed 1
2.26 / 2.19, seed 2 2.13 / 2.05). (ii) HELD, both halves: rollout median at g = 1 is 4.196e-3 ≥ 1e-3 (`ii-lost`; seed 1 4.68e-3),
and rollout ≥ 1e3× held-out at every lag on both texts (`iii`; 3.1e4× to 1.5e5×). (iii) HELD: all twelve control units passed, none
carried by far (`iv`). (iv) UNREAD (`iii-excess`, read against 0015's `summary.json` `5d761594…`): every rung's distance lies below
1e-4 (2.20e-5 to 9.82e-5), none inside [1e-4, 1e-1], so the clause has nothing to read — the case 0035 named. The pod's summary
reads the same six verdicts.

**(C): HALTED at the dump equivalence; nothing read.** `task run --readers local:step_1`, the first of the two readers the
2026-11-02 schedule set for this sitting, runs the equivalence first: the writer's live step-0 cache over the ten rollout prompts,
rounded through float16, against its step-0 dump, then (B1) at reader step_32. `max_abs_diff` 0.125 against the absolute limit
2⁻⁵ = 0.03125 (0026); (B1) 0.13880282 against the 0.13880730 the run's own (B) summary carries (`b1_expected_from`: the pod's
`summary.json`, sha256 `6af92b08…`, rung `ownrun-instruct-rollout-lag-32`), relative gap 3.23e-5 against 1e-3; `max_rel_diff`
0.4435 and `share_differing` 0.0211 descriptive. `task REFUSED: dump equivalence failed … the live cache is not the dump's`,
14:18:40–14:19:00Z; no `cells` job ran, and clauses (i)–(vi) of `ownrun-instruct-task` (`c644d1d3…`) are unread. *Diagnosis*
(read-only, under the instrument's interpreter on the sitting's machine, the same day; not a repository tool): the 0.125 is one
element — sequence 4, layer 0 K, row 11, head 1, dim 124: dump −244.375, live float16 −244.5, live float32 −244.4375, the midpoint
of the two exactly — one float16 step on a rounding tie. The live forward is deterministic and the gate's value reproduced in a
fresh process; every other sequence's largest gap is 0.0078125. By magnitude, 11,823 elements in [1, 64) differ, each by one step;
one in [128, 256); 243,014 in [0, 1), by up to 1,127 of their own steps — the noise 0026 described. Layer-0 K reaches 319.50 to
320.25 on every sequence, with 1,628 to 2,552 elements ≥ 128 per sequence, where one float16 step is 2⁻³ to 2⁻². 0026 took 2⁻⁵ as
"one float16 ulp in the top binade the caches occupy", which is [32, 64); this dump's layer-0 K reaches [256, 512). **Ruling
(A)**, the operator, 2026-11-10: the halt is the registered result, read with this diagnosis; no re-run and no amended limit.

**What the reading says.** From an Instruct initialisation the two sentences of 0018 hold in kind: held-out text is HOLDS_B at
every lag with its slope inside the sealed band, and the trainer's own text loses HOLDS_B at the first optimizer step and sits
four to five orders above held-out text at every lag. In degree the trainer's side reads higher from lag 2: from lag 8 its own
text reads DEGRADES_B, the first own run past 1e-1 (the four base runs 6.1e-2 to 9.3e-2 at lag 32), while its held-out reading
sits at 0.55× to 1.07× both Qwen seeds' on the same held-out sequences (corpus tokens identical, on-path each run's own greedy
text) at 0.92× to 0.98× their distance. Its rollout text is its own
completions on 0017's ten prompts, not seed 1's, so this entry does not separate the initialisation from the text it samples.
Statistic (C) on this policy is unread.

**Not ruled here.** Whether (B)'s statement of record (0016, read with 0019, 0024 and 0038) gains the Instruct initialisation —
the joint ruling 0035 scheduled, of which 0038 took the families-only form; (C) on this policy, a (C) limit for caches past the
binade 0026 assumed, and the four readers left to a second sitting; whether the instrument's venv at 5.20.2 writes the same dumps;
the true training-prompt token counts.

**Consequences in this commit set:** `README.md`, `CLAUDE.md`. Records and the Hub backup under the hashes above; nothing in
`results/` is committed. Landed ahead as its own commit: `2d7feeb` (`src/lag_ladder/task.py`, `summarize_task.py`: `--readers`,
run order only) with tests.

### 0040 — 2026-11-13 — Listing: the 26 entries of this ledger that the paper's first public form cites; 25 were on this ledger at 2026-11-10 16:00 UTC and one, 0039, was appended after it

prior-entries-sha256: 4382465cdb0070aeefabb8198ff544b6a37748d4a0cc430d432ad34c7e5e84ad

**What this entry is.** A listing. Nothing is measured here and no figure is restated. Entry 0066 of the
handoff record's ledger (`ledger/ledger.md` in linear-ceiling) lets the paper's first public form draw on every figure that an
entry states at 2026-11-10 16:00 UTC, and says that date applies to both ledgers. Until now this ledger had no entry listing
the entries the paper cites. The handoff record's ledger carries its own listing.

**The entries cited.** The paper's table of ledger entries cites 26 entries of this ledger by number: 0005, 0006, 0008, 0009,
0011, 0012, 0013, 0014, 0015, 0017, 0018, 0020, 0021, 0025, 0027, 0028, 0029, 0030, 0031, 0032, 0034, 0035, 0036, 0037, 0038
and 0039. Each figure is read as the entry states it and as the summary file the entry names states it, where it names one.

**At the date.** Twenty-five of the 26 were on this repository's main branch before 2026-11-10 16:00 UTC. The last of them is
0038, committed at `52736c5` on 2026-11-10 at 01:22 UTC. One was not: 0039, committed at `840098e` on 2026-11-11 at 06:51 UTC.
0039 is the outcome of the run that 0035 registered on 2026-10-24. The registration, its sealed clauses and its limits were on
this ledger at the date; the outcome was not. By 0066, the figures of an entry appended after that date are material for the
full paper and not for its first public form. The paper cites 0039's figures all the same. This entry records that as a departure from the
date. It does not move the date.

**Not cited by number.** The other thirteen entries (0001, 0002, 0003, 0004, 0007, 0010, 0016, 0019, 0022, 0023, 0024, 0026
and 0033) are not in that table.

**What this does NOT touch.** No `verdict:` line; every cell as decided; every sealed prediction and every registered limit.
No entry is amended. Nothing runs under this entry.

**Consequences in this commit set.** `README.md` and `CLAUDE.md`, one clause each naming this listing.

### 0041 — 2026-11-15 — Read-out: on the record 0027 read, two of the descriptives 0025 names, first divergence and the rank correlation of flips with (B1) on the fresh path, neither of which 0027 states, and one summary new here, the median of that (B1): the STALE and FRESH completions differ on 0.916–0.993 of prompts; that median is 3.79e-3 at g = 1 and 2.77e-2 at g = 32

prior-entries-sha256: ee052d9561a48a00f49e2a1d92d0a10113e5de22b50669a8fc52a76ae18f780d

**Reads** the record of the sitting that 0025 registered and 0027 read (results tar `8e0c2381…`, Hub `ownrun-task/`).
Nothing ran under this entry. 0025 names among its descriptives, not sealed, "first divergence; the rank correlation of
flips with (B1) on the fresh path"; 0027 states neither of these two. This entry states both, from keys the summary already
held (`diverged_rate`, `mean_first_divergence`, `rank_correlation_b1`). It adds two things 0025 does not name, for which
`summarize_task` gains two keys per arm in this commit set, with tests: the median over prompts of that (B1)
(`median_b1_fresh_path`), and a count that checks the record (`flips_without_divergence`). Recomputed from the records, every
value 0027 read from the summary (each lag, the equivalence control, the sealed clauses) is unchanged.

**What the record holds.** For each prompt and reader: the position of the first token at which the STALE completion
differs from the FRESH one, or none when the two are equal token for token; and (B1) on the fresh path, the FRESH completion
teacher-forced under the FRESH cache and under the STALE one, KL(fresh ‖ stale) averaged over that completion's tokens. Both
are the caches the FRESH and STALE arms generate under, each rounded through float16. STALE against FRESH over the 1,319
prompts:

| g | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| flips, of 1,319 | 937 | 1104 | 1180 | 1177 | 1139 | 1146 |
| completions differ, of 1,319 | 1208 | 1286 | 1308 | 1305 | 1288 | 1310 |
| share that differ | 0.916 | 0.975 | 0.992 | 0.989 | 0.976 | 0.993 |
| flips between equal completions | 0 | 0 | 0 | 0 | 0 | 0 |
| median (B1) on the fresh path | 3.79e-3 | 8.88e-3 | 1.43e-2 | 2.25e-2 | 2.46e-2 | 2.77e-2 |
| rank correlation of flips with it | -0.039 | -0.093 | -0.068 | +0.080 | +0.190 | +0.111 |
| mean position of the first differing token (from 0), over the prompts that differ | 29.7 | 13.7 | 3.6 | 0.3 | 0.5 | 0.8 |

**What it says and does not say.** At every reader the completions differ on more prompts than the answers do:
1,208 against 937 at g = 1, 1,310 against 1,146 at g = 32. No flip lies between two equal completions. The answer is
read from the completion, so that count is a check on the record and not a finding. The median (B1) on the fresh path is
smallest at g = 1, 3.79e-3, and largest at g = 32, 2.77e-2. That text is the reader's own greedy completion of a test prompt.
It is not a text (B) is registered on: no (B) band is read on it and it enters no statement of record. The rank correlation
of a prompt's flip with its (B1) runs from -0.093 to +0.190 across the readers; it is negative at g = 1, 2 and 4 and
positive at g = 8, 16 and 32. Descriptive throughout, under the limits 0027 states: greedy output, one seed, one model, one
task.

**What this does NOT touch.** No `verdict:` line, no seal, no registered limit. No entry is amended.

**Consequences in this commit set.** `src/lag_ladder/summarize_task.py` and `tests/test_summarize_task.py` (the two keys and
their tests, in the commit before this entry's); `README.md` and `CLAUDE.md`, one clause each naming this read-out.

### 0042 — 2026-11-18 — Two descriptive runs on the own run registered: noise readers at the kept steps' distances, read on the trainer's text and on held-out text, and held-out text read with its prefix cut toward the prompts' length; nothing sealed

prior-entries-sha256: c5fb1109c4c4c3867f2f110a9dea64f4d3d569ec90ff32c8f7b3f298f101cf5e

**Registers** five configurations on the own run of 0017 and 0018 (Qwen2.5-1.5B, trainer seed 0, steps {0, 1, 2, 4, 8,
16, 32}), each `registered_by = "0042"` under the seal `ownrun-noise-cut` (`ledger/predictions/ownrun-noise-cut.json`,
sidecar `d83d1bda…`, committed before any score). Instrument `5d4aa4a`, float32, reader seed 0; statistic (B1) under
0012's rule as amended by 0013 and 0014. Nothing is sealed: the seal holds no clause (`predictions` is empty), so no
reading under it is HELD or FALSIFIED. It carries the readings this entry states before any score, the kept weights'
digests and distances, and the rules below. At the same weights 0018 read the trainer's text, the stored completions of
0017's rollout pair, at 4.679e-3 to 8.914e-2 (g = 1 to 32), 1.3e4× to 2.5e4× its reading on held-out corpus
and 2.5e4× to 4.5e4× on on-path. Three candidates for that gap are not separated on the record: the direction
the weights moved, the text, and the cached length. The noise readers separate direction from text; the prefix cut
separates length from text.

**The noise readers** (`config/ownrun_noise.toml`, 1,100 jobs). Ten readers, each step 0 plus seeded isotropic
Gaussian noise over every floating tensor, scaled so that its relative L2 norm equals step g's whole-vector distance to
step 0 (`rel_delta_all`, 2.2896e-5 at g = 1 to 1.0494e-4 at g = 32): seed 0 at every g, seeds 1 and 2 at g = 1 and g = 32.
`tools/noise_reader.py` (new) makes each on the run machine with `tools/perturb_checkpoint.py` (noise bytes do not travel
between machines, 0012), measures it from step 0 with `tools/weight_distance.py` and dumps both token sets from it; it
refuses a reader before its scores unless the measured distance equals the perturbation's realized norm to 1e-9
relative and the realized norm equals the target to 1e-4 relative. What is matched is the whole-vector distance, the
ledger's axis (0007); the per-tensor profile of the trained change is not matched. Each reader is read as 0017's were,
writer step 0: on the rollout pair (`7d6dec47…`, spans `e631fd84…`, text `rollout`) and on the held-out pair
(`01bd7698…`, sequences 40–49, corpus and on-path at the 768-token prefix). Rungs `ownrun-rollout-noise-lag-<g>-s<s>`
and `ownrun-noise-lag-<g>-s<s>`, each placed by its reader's realized norm.

**The trained readers again** (`config/ownrun_replicate.toml`, 660 jobs): 0017's twelve rungs under their labels,
at the steps whose digests the seal carries, in the same sitting, so that every term below is read on one machine in
one environment. 0018 stays the record of those readings. The read-out sets the replicate beside 0018's summary
(`f3b8f00f…`) per rung and text, and the ratios use the replicate's values. Controls of both configurations: per
(reader, pair) as 0020 (`per_pair`), float16 floor (over 1e-4 halts the reader run, 0014), identity 1e-5, scrambled
0.1, and on the rollout pair 0022's far control (`far_pair` the held-out pair, `far_min` 0.1) under
`evaluable_under_far = true`, the rule 0028 committed. 0017 ran each reader's controls once, on the held-out pair;
here each pair has its own.

**What the noise readers are read for, stated before the run.** At each g and held-out text, with T the trained reader
at step g and N the seed-0 noise reader at step g's distance, each a median (B1):

T_rollout / T_heldout = (T_rollout / N_rollout) × (N_rollout / N_heldout) × (N_heldout / T_heldout).

On on-path each reader is scored on its own greedy continuation, so N and T at the same g are read on continuations
that may differ; on corpus and on the rollout text they share the stored tokens. The factors are read on corpus; the
read-out reports the on-path values beside them, marked as read on continuations that may differ.

- For the trained direction: T_rollout / N_rollout is large at every g, above the 3.5× to 19× by which trained
  directions exceeded isotropic noise at matched distance on held-out text where that was read (0038).
- Against it: T_rollout / N_rollout is of order one at every g. The trainer's text is then as sensitive to an
  undirected change of that size, and the gap sits in N_rollout / N_heldout.
- Between the two, the identity states how the gap splits.

The spread over seeds 0, 1 and 2 at g = 1 and g = 32 is the scale below which a ratio of noise readings is not read as
a difference; at g = 2 to 16, where seed 0 alone is read, the scale is the larger of the two spreads on the same text.
A median within 2× of its unit's floor is at the floor (0012): a ratio with it as denominator is a lower
bound and with it as numerator an upper bound, and the read-out marks each.

**The prefix cut** (`config/ownrun_cut_prompt.toml`, `config/ownrun_cut_192.toml`, `config/ownrun_cut_384.toml`,
360 jobs each). The six trained readers, writer step 0, on the held-out pair with a spans file: held-out sequence
40 + i keeps its first P tokens as prefix and reads the next C_i, C_i the length of rollout row i's completion
(146–256 tokens), and P is rollout row i's prompt length (75–117 tokens), 192 or 384.
`tools/cut_spans.py` (new) writes each spans file from 0017's rollout spans file at its pin, and each configuration pins
its file (`8199ced5…`, `53f61d8b…`, `974d08a9…`). The caches are the existing 768-token dumps: a cache is
causal, so the first P rows of a dump are the cache of its P-token prefix. Six rungs per configuration under 0017's
held-out labels, corpus and on-path; the controls per reader run on the cut cells, at the cut.

**What the prefix cut is read for, stated before the run.** Against the same rung at 768 in the replicate:

- For the cached length: the cut readings rise by orders toward the rollout reading at the same g, steadily from 384
  to 192 to the prompts' length.
- Against it: they stay near the 768-token readings at every g. Length then does not separate the two texts at these
  lengths, and what is left between them is the text itself: its task, its format and how it was produced, which
  neither run varies.

The cut cell continues from token P of the same document where the 768 cell continues from token 768, and for C_i
tokens where the 768 cell reads 256: the same documents at an earlier place, not the same tokens. The ladder shows
whether that matters.

**A scrambled control that misses at a short prefix.** The scrambled control has not been read at a held-out prefix
this short; on the trainer's text, whose prompts are as long, it cleared 0.1 by 15–26% (0021). A cut unit has no far
control: one whose scrambled median misses 0.1 is UNEVALUABLE under the standing rule. Its rungs are not scored, the
read-out reports the unit with its scrambled median, and the length ladder is read from the lengths whose units pass.

**Run and halting.** One sitting, 2,840 jobs by the planner. The kept steps, their dumps and both token files come
from 0018's private backup, each step's weights checked against the digest the seal carries before any score; the cut
spans files are written and checked against their pins; the ten noise readers are made, measured and dumped; then the
replicate, the noise readers and the three cuts run, each is summarized, and `summarize_noise_cut` reads the five
summaries. A floor over 1e-4 halts the reader run (0014). A noise reader that misses either norm check stops the
sitting before its scores. The results, with each noise reader's provenance and distance records, go to the private
backup with a manifest and off-repository with hashes.

**Not separated by these runs.** Prompt format and task content: the rollout prompts are chat-formatted GSM8K prompts
and the held-out text is web text (0022 names a chat-formatted non-GSM8K prompt as an intermediate control, not
registered). How the text was produced: the rollout completions were sampled from the step-0 policy, where the
held-out continuations are the corpus's own (corpus) or the reader's own greedy continuation under the stale cache
(on-path). 0041 read (B1) on another text, each reader's greedy completion of a GSM8K test prompt under its own cache
against step 0's (0025's sitting): the median over the 1,319 prompts is 3.79e-3 at g = 1 and 2.77e-2 at g = 32.
That text differs from the rollout text in how it was produced, and from the held-out text in its task and in what
is cached, a GSM8K prompt and not a prefix of web text; these runs do not read it. One run, one model, one trainer seed.

**What this does NOT touch.** No `verdict:` line, no sealed clause, no registered limit. No entry is amended.

**Consequences in this commit set.** `tools/cut_spans.py` and `tools/noise_reader.py` with their tests;
`src/lag_ladder/summarize_noise_cut.py` (the read-out: per g, T and N on each text, the three factors and their
product, floor bounds and withheld rungs, the seed spread, each cut over 768 and the rollout reading over each, the
replicate beside 0018) with its tests; the five configurations; `ledger/predictions/ownrun-noise-cut.json` and
`.sha256`; a clause in `README.md`; in `CLAUDE.md`, a clause naming this entry and the new read-out, tools and
configurations in its command list and file map.

### 0043 — 2026-11-19 — Listing: the 28 entries of this ledger that the arXiv version of the paper cites; 26 are the entries 0040 lists, and 0041 and 0042 were appended after it

prior-entries-sha256: 5b1320e2d1c0b6235a7266954fd1f7510a45348868c4154f6bae4ec0eec1a4db

**What this entry is.** A listing. Nothing is measured here and no figure is restated. Entry 0040 lists the 26 entries of this
ledger that the paper's first public form cites. The arXiv version of the paper is the full paper in preprint form. Its table of
ledger entries cites those 26 and two more, and this entry lists them.

**The entries cited.** The 26 that 0040 lists: 0005, 0006, 0008, 0009, 0011, 0012, 0013, 0014, 0015, 0017, 0018, 0020, 0021,
0025, 0027, 0028, 0029, 0030, 0031, 0032, 0034, 0035, 0036, 0037, 0038 and 0039. And two appended after 0040: 0041, the read-out
on the record 0027 read, and 0042, the registration of two descriptive runs on the own run. Each figure is read as the entry
states it and as the summary file the entry names states it, where it names one. 0042 reports no result: its two runs have not
run. The arXiv version describes them as registered designs and reports no figure from them.

**At the date.** Entry 0066 of the handoff record's ledger (`ledger/ledger.md` in linear-ceiling) sets 2026-11-10 16:00 UTC for
the paper's first public form, on both ledgers, and says that the figures of an entry appended after that date are material for
the full paper. The arXiv version is the full paper in preprint form, so it cites 0039 and 0041 under that sentence. 0041 was
committed at `fadc29f` on 2026-11-15 at 19:16 UTC; nothing ran under it. 0042 was committed at `430523a` on 2026-11-18 at 22:19
UTC: its two runs were registered after the date, as descriptions with no sealed clause. This entry does not move the date.

**Not cited by number.** The other fourteen entries (0001, 0002, 0003, 0004, 0007, 0010, 0016, 0019, 0022, 0023, 0024, 0026,
0033 and 0040) are not in that table.

**What this does NOT touch.** No `verdict:` line; every cell as decided; every sealed prediction and every registered limit.
No entry is amended. Nothing runs under this entry.

**Consequences in this commit set.** `README.md` and `CLAUDE.md`, one clause each naming this listing.

### 0044 — 2026-11-24 — Outcome: the noise readers and the prefix cut (0042), nothing sealed; every noise reader reads at the float16 floor on every text, and every cut reading stays within a factor of 2.3 of its 768-token reading

prior-entries-sha256: b52825a81202816251df6129ce180e3416b0a0c2b78a695246b307791edfb4a3

**Run.** One sitting on 2026-11-21 and 22, on one NVIDIA A40, at this repository's `430523a`, the registering commit;
instrument `5d4aa4a`, its venv at torch 2.15.0+cu132 and transformers 5.24.0 (0018 ran on an A100 under torch
2.14.1+cu130). Suite 328 passed, 8 skipped; fourteen `OK` lines from `seal verify`; the five gates planned 2,840 jobs, the
seal's count. Before any score: the 4,405 files fetched from the private backup matched its manifest with 0 mismatches;
each step's weights hashed to the digest the seal carries, and 0018's distance records equalled the seal's; the step 0 to
step 1 distance, re-measured on the run machine, read 2.2895683763734974e-05, 0018's to the digit; the three cut spans
files equalled their pins. A smoke before the run made the lag-1 seed-0 reader (weights digest equal to the run's,
`068123b1`) and a 20-job float16 probe on step 32; its outputs enter no figure. The ten noise readers passed both norm
checks: measured distance equal to the realized norm (relative gap 0 for all ten), realized norm within 3.71e-7 relative
of the target (limits 1e-9 and 1e-4). The jobs ran from 2026-11-21 21:29:39Z to 2026-11-22 04:50:40Z without a halt
(replicate 660, noise 1,100, each cut 360), and `summarize_noise_cut` read the five summaries.

**Controls.** All fifty (reader, pair) units passed under their registered limits (12 replicate, 20 noise, 18 cut), none
carried by far, no rung withheld. Float16 floors (nats/token, limit 1e-4): corpus 3.70e-8 to 6.30e-8, on-path 1.83e-8 to
4.25e-8, rollout 1.53e-7 to 2.30e-7. Identity: max |logit| 0 throughout. Scrambled (limit 0.1): rollout pair 0.115 to
0.128, with far 0.432 to 0.669 (`far_min` 0.1); held-out pair 0.552 at 768 and, on the cut cells, 0.426 at the prompts'
length, 0.563 at 192 and 0.605 at 384. No cut unit is UNEVALUABLE.

**Records.** `0042-results-final.tgz` `242fdb423083` (2,840 reports, the five summaries, the read-out `6136b189`) and
`0042-aux-final.tgz` `f098cd049d70` (each noise reader's provenance, distance and noise records, the spans files,
`dist-check.json`, the logs); digests equal both ends. At home the summarizers recomputed the five summaries and the
read-out from the pulled reports: within 6.6e-16 relative in every numeric value of the five summaries, and the read-out
exactly. Both tars and the loose records are backed up with a `SHA256SUMS` to the private dataset under
`ownrun-noise-cut/final/` (38 files, 0 missing, 0 mismatches). The noise readers' weights and dumps were not kept: noise
bytes are made where they are read (0012). All off-repository.

**Reading: the noise readers.** Median (B1), nats/token. T is the trained reader at step g; N is the seed-0 noise reader
at step g's distance (noise over trained distance 1.0000000 to 1.0000003). Every noise reading, at every g, seed and text,
is 0.08 to 1.92 times its unit's floor, so all of them are at the floor (0012). At g = 1, 2, 4, 8, 16, 32:

- T_rollout 4.679e-3, 1.303e-2, 2.937e-2, 6.379e-2, 8.881e-2, 8.914e-2. T_rollout / N_rollout ≥ 1.16e5, 2.47e5, 3.85e5,
  6.14e5, 5.03e5, 4.58e5 (lower bounds).
- T_heldout on corpus 2.20e-7 to 6.69e-6. T_heldout / N_heldout ≥ 21, 31, 56, 86, 99, 128 on corpus, and ≥ 15, 46, 69,
  66, 70, 103 on on-path, read on continuations that may differ (lower bounds).
- N_rollout / N_heldout is a ratio of two floor readings: unread on both texts.

The identity's left side, T_rollout / T_heldout, is 2.12e4, 2.46e4, 2.04e4, 2.25e4, 1.81e4, 1.33e4 on corpus (on-path
2.50e4 to 4.53e4). Of its three factors the first is bounded below and the third above; the second is unread. The split
is therefore bounded on one side, not read. The spread over seeds 0, 1 and 2 (max over min) is 2.37 / 1.12 on rollout,
1.66 / 1.22 on corpus and 2.33 / 1.04 on on-path (continuations that may differ), at g = 1 / 32. Every seed's reading is
at its floor, so the spread, which 0042 makes the scale, is the floor's scatter; N_rollout / N_heldout exceeds the
larger of the two texts' spreads at every g but is unread under the floor rule, which governs. Of the readings 0042
stated: T_rollout / N_rollout is large at every g, above the 3.5 to 19 of 0038, as a lower bound. 0038's figures were
read against 0015's isotropic backbone, not against noise readers on this model. The reading against it, T_rollout /
N_rollout of order one, did not occur: its lower bound is five orders above one at every g.

**Reading: the prefix cut.** Each cut reading over the same rung at 768 in the replicate. On corpus: 0.44 to 0.49 at the
prompts' length, 0.61 to 0.68 at 192 and 0.89 to 1.00 at 384 (1.004 at g = 2), falling from 384 to 192 to the prompts'
length at every g. On on-path: 0.70 to 0.92, 0.83 to 1.07 and 0.84 to 1.04. The rollout reading over each cut reading is
1.50e4 to 5.54e4 on both texts. Of the readings 0042 stated, the one for the cached length did not occur: the cut
readings do not rise toward the rollout reading (none is above 1.07 times its 768-token reading). On corpus they fall
steadily, by at most 2.28 times, a pattern neither stated reading names; whether the shorter cache or the other tokens
the cut cells read (0042) produce it is not separated. Either way, at the prompts' length the cut moves held-out text
away from the trainer's text on both texts: there the rollout reading is 2.90e4 to 5.13e4 times the corpus cut reading,
against 1.33e4 to 2.46e4 at 768. 0042 stated the reading against the cached length as the cut readings staying "near the
768-token readings at every g" and gave "near" no size. This entry reads a change of at most 2.28 times as near, against
the four orders between the two texts; that is this entry's judgment, not a registered threshold.

**Replicate beside 0018** (0018's summary `f3b8f00f`). The six rollout rungs are within 4.8e-5 relative of 0018's
medians. The twelve held-out rungs are 0.947 to 1.079 times 0018's, farthest at lag 1, where the rungs sit nearest their
floor (5.15 times it on corpus and 3.62 on on-path, the lowest of the twelve). The cause is not separated: the card and
the torch version differ from 0018's, and 0021 and 0023 replicated rollout rungs only. The ratios above use the
replicate's values, as registered. With 0018's in their place, T_heldout / N_heldout at g = 1 is 19.5 on corpus and 15.9
on on-path, the g = 1 corpus cut at the prompts' length is 0.52 of the 768-token reading, and the largest fall stays 2.28
times; no reading here changes.

**What the reading says.** An undirected change of each kept step's size leaves all three texts at their float16 floor.
The trained change of the same size lifts held-out text at least 21 to 128 times above its noise reading on corpus, and
the trainer's text at least 1.16e5 times. So the size of the change alone does not produce the trainer's text's reading.
The noise readers do not match the trained change's per-tensor profile (0042), so what they separate from size includes
how the change is spread over tensors. They bound the split of the gap between the texts; they do not measure it.
Cutting the prefix leaves held-out text within a factor of 2.3 of its 768-token reading and four orders below the
trainer's text at every g, so on that scale length does not separate the two texts at these lengths. What is left
between them is the text itself, read under the trained change: its task, its format and how it was produced, which
neither run varies (0042). One run, one model, one trainer seed.

**Not ruled here.** What 0042 names as not separated: prompt format, task content, and how the text was produced. A noise
reader far enough from step 0 to read off the floor, which the second factor would need, is not registered. Nothing here
enters (B)'s statement of record.

**What this does NOT touch.** No `verdict:` line, no sealed clause, no registered limit. No entry is amended.

**Consequences in this commit set.** `README.md`, two clauses (the ledger paragraph, and the citing paragraph, where this
entry is marked descriptive, nothing sealed), and `CLAUDE.md`, one clause naming this outcome, with 0043's clause made to
say that 0042's runs had not run at that listing. The records and the backup are under the hashes above; nothing in
`results/` is committed.

### 0045 — 2026-12-16 — Registration: the sitting on Kimi Linear 48B-A3B (§16), by the sha256 of its page and of its frozen passage list; nothing sealed

prior-entries-sha256: 12106cb81f0d49ff542eaff6005e5e3f0c7461424ba7e517d9e16468248583ba

**Registers** the GPU sitting on Kimi Linear 48B-A3B by two files committed with this entry, before any GPU machine
starts for it: the page `docs/2026-12-15-kimi-registration.md`, sha256
`a1ffb4c57c40ace276c2339e6b45104fc80034b4a9242f1981cbf7386ad0b1f0`, and the frozen passage list
`config/kimi_passages.json`, sha256 `4df3c440099dbbf2a757bf203078595822cca91c4b686b1a486e27e7554fad49`.
The page is the registration. It cites the sitting plan by its sha256,
`8066304bd9ed7a533280b472380bebbd087b568b5e59cc5b22c975631ef900b7`, and fixes the five choices the plan leaves open:
20 passages, falling to ranks 1–12 only if GPU time expires or a failure stops the work, never because of a result; the
registered direction, the seven attention layers above each of two depth-matched sets of
seven linear layers, tested per set and reading direction by a one-sided sign test, all four to pass; the floor's
orientation; the secondary passage-level log-ratio of the 20 linear layers to the seven attention layers with its 95%
interval, descriptive; and the passage list with the rules that built it. It also fixes the median the plan leaves
undefined: the mean of the two middle values of 256. The page says that the design was made after
the October probe's results (§16) were seen and lists what changed from the floor-relative rule drafted at the end of
§16, which was never registered.

**Nothing sealed.** No file is written under `ledger/predictions/`, no hypothesis enters the table and no `verdict:`
line is set. The page's tests are read against the page as committed here.

**What this does NOT touch.** R-K1–R-K8 and the probe's result of record (§16) stand. No entry is amended.

**Consequences in this commit set.** The page and the list; in the design, §16's heading and its last paragraph; in
`README.md`, one clause of the ledger paragraph; in `CLAUDE.md`, the §16 clause, the entry list, the line for
`score_hybrid.py` and the layout's `config/` and `docs/` lines.

### 0046 — 2026-12-16 — Build: the tools and configuration of the sitting on Kimi Linear 48B-A3B (0045); nothing sealed

prior-entries-sha256: 06a41c4b393c62ad203f748862c1b8bfc4b8311520df9bba830fee6fdceefbe1

**Written before any score file of the sitting exists.** No GPU machine has started for it, and nothing is under
`results/kimi/`.

**Builds** the sitting 0045 registers, to run as its page and the plan the page cites say: `tools/kimi_sitting.py`, the
pod tool (`check`, `plan`, `run` by session and block, `stop`, `modelfile`); `src/lag_ladder/summarize_kimi.py`, the
read-out at home in two stages, both committed here before any run: `complete`, which reads the records only for
presence, checksums, alignment, finiteness and restore equality and writes the completion record that fixes the primary
sample, then `results`, which refuses unless that record and its sha256 still hold on disk; and `config/kimi_sitting.toml`
(`registered_by = "0046"`), which pins the page, the passage list and the plan by sha256, the two checkpoints' revisions
(each repository's `main` on the Hub, read 2026-12-16) with their config, model-code and tokenizer hashes, the software
stack and card October ran on (torch, transformers, flash-linear-attention, flash-attn and one card, an H200 SXM, as
§16 records them; Python, fla-core, triton, numpy and the card's reported name as the setup log of the float32
reference of 2026-10-23 records them, read 2026-12-16), the layer map and the two sets, the geometry, the October
token file and its rows, and the model-file check's time limit (1,800 s). `tests/test_kimi_sitting.py` and
`tests/test_summarize_kimi.py` run both on a 27-layer fake with Kimi's layer partition at a small geometry. The page's
choices are not restated here.

**Build choices the page leaves to the tools.** (1) At cut c the prefix is original tokens 768 − c to 767, numbered from 0
with no start token; the continuation feeds 768–1023 and scores those rows; the uninterrupted read is one forward over
768 − c to 1023 with no cache. (2) The repaired October Instruct floor uses October's indexing (767 cached rows, the
continuation fed 767–1022, the uninterrupted read over 0–1022), stores both orientations and reads KL(uninterrupted ‖
cached) first; the config names original token 963, where the Instruct reader's three October arm reports on that
passage peak (read from those reports on 2026-12-16).
(3) A path's predictions are the float32 logits; a row's hash is the sha256 of its float32
bytes; stored arrays are float32 log-probabilities computed in float64. (4) The restore gate requires all 256 row hashes
of an own continuation restored from its snapshot to equal those of the continuation from the live cache, in every pass
that restores an own state written in its own session; a mismatch halts.
(5) KL is in nats, in float64; the top token is the argmax of the float32
logits, the lowest index on a tie. (6) Session 2 replays session 1's own path and attention swap from session 1's
snapshots, whose checksums are read first: a snapshot that fails them halts at the state-file gate. With the same card,
device type and runtime versions, a mismatch flags a determinism failure on every session-2 cell; on another stack
the difference is recorded. (7) `check` on the pod refuses any other version of the
configured stack or another card. (8) The model-file check runs in a subprocess under the time limit, compares the
rank-1 uninterrupted read at 768 with the pinned reference's kept log-probabilities, and records a failure or a timeout
without stopping the sitting; the read-out reads its values only when its own alignment and finiteness gates hold.
(9) A smoke on October's passage 0, outside `results/`, computes no KL and no top token;
it passes on the shapes, every file with its checksum, aligned rows, finite values and an exact restore, halts on a
failed gate, and records peak memory. (10) Session 2 is a new process and session ID and repeats the shape check and
the warm-up; the tool refuses it until session 1's last block has finished in the same output folder, and the runbook
has session 1's records pulled and verified at home before it starts. (11)
Top tokens are decoded at home from the pinned tokenizer files, each ID alone: its bytes in hex and their UTF-8 text
with escapes; a special token by its name; an ID with no entry as `<id:N>`. (12) The tool's printer passes only
presence, alignment, finiteness, restore equality, checksums, counts, identifiers, status and error text, elapsed time
and peak memory; it refuses any other field and a float scalar in any field but elapsed time, and does not read inside
text, lists or mappings (taken only as blocks, problems and files); no KL value, log-probability or top token is
passed to it. (13) Blocks, the units a stop ends on: smoke; rank 1 with the repair and the model-file check; ranks
2–8; 9–12; 13–20; the union; session 2 at 768; cut 256; cut 512; each block finishes both readers, and a reader stays
loaded across the passages of one step of a block (a block with references and arms loads Base, Instruct, then Base
again: 3 loads in the smoke and 23 after it, and one more for the model-file check's own load in its subprocess; the
driver logs each load it makes once the load's checks pass (a load whose checks fail halts, and the halt names it), a
finished block's record lists the loads its finishing process made in that block, and the model-file check's own load
is not logged: a done model-file record times it). (14) A rank is complete when both readers' references, floors and
own-path arrays, the anchor, the three arms and both sets in both directions are present with their checksums, aligned
and finite. (15) A pass halted by a check inside it (its tokens, its cache's shapes, or another pass's record or
arrays it needs) writes no pass record; a pass whose gates fail, a snapshot that is missing or fails its checks among
them, writes its record, marked `gate_failed`, and then halts (the model-file check excepted: (8)). The record of each
pass that ran and wrote one, and its cells, except the model-file check's, carry the plan's fields between them (the
passage by its rank in the list whose sha256 they carry, or by its October row; the prefix span and snapshot checksums
on the pass record; the layers and state components on the arm cells), the loaded checkpoint's digest (none on an
anchor, which reads stored arrays and names no source pass), and the runtime, card and kernel settings; each such pass
record says whether it was the first pass of its kind at its input shape in its process, and every cell among them
whose reader is Instruct records that Instruct's weights were read with Base's modeling file. A pass recorded missing
(October's tokens unreadable) carries its identifiers and its reason and none of the context above. The model-file
check's records carry the checkpoint's digest (or the error reading it) and, when done, the model-code digests and
timings; the session record carries the runtime, card and kernel settings. A working state is released after the
continuation that uses it. (16) A pipeline change after rank 1 reruns every processed passage;
earlier records are moved aside, never deleted. (17) In the read-out, a swap's spikes are counted against its reader's
floor at the same passage and cut, the anchor's against the floor of its first-named reader, and session 2 at 768,
which writes no floor, against session 1's; an incomplete rank takes its cause from a failed gate in its own pass
record, else the halt record, else the stop record, else reads `unrecorded`; the halt and stop records are kept in the
completion record whatever the sample; the sign-test count is the smallest whose exact one-sided tail is at most
0.025. (18) `check` refuses an empty `registered_by` or one with no ledger entry; a config, ledger, passage list,
page, `tools/kimi_sitting.py` or `tools/score_hybrid.py` that `git status` shows changed from the checked-out commit;
a passage list or page whose sha256 is not the one 0045 registered; any other geometry; a layer
map whose attention indices are not the config's own 1-based full-attention list made 0-based; sets A and B that are
not seven distinct linear layers each, disjoint, and the layers one and two before each attention layer; and on the
pod, any other version of the configured stack, another card or count of cards, a checkpoint file that does not hash
to its pin, a checkpoint whose `config.json` puts full attention on other layers, and three checkpoint folders without
three different names (transformers caches a folder's remote code under its name).

**The upstream gate does not apply.** The sitting runs no path of `../kv-transfer-replication`, and the pod tool
imports nothing from it or from `lag_ladder`; `kimi_sitting` does not call `check_upstream`.

**Nothing sealed.** No file is written under `ledger/predictions/`, no hypothesis enters the table and no `verdict:`
line is set.

**What this does NOT touch.** The page, the passage list, `tools/score_hybrid.py` and 0045 are unchanged.

**Consequences in this commit set.** The three files above and their tests; in `CLAUDE.md`, the §16 clause, the
upstream-gate rule's exception, the entry list, the commands and the layout; in `README.md`, one clause of the ledger paragraph.

### 0047 — 2026-12-17 — Outcome: the sitting on Kimi Linear 48B-A3B (0045, 0046), nothing sealed; two of the four sign tests pass and the claim needs all four, so it is not supported

prior-entries-sha256: 1eb35b0e0f00b6d0270c136bcd5c029efc70c9bcb0474683255cfc3d2e6d41a0

**Run.** One sitting on 2026-12-17, on one NVIDIA H200, at this repository's `b000998`, the commit that carries 0046.
`check` passed on the pod: the stack is the one `config/kimi_sitting.toml` pins (Python 3.12.13, torch 2.8.0+cu128,
transformers 4.57.1, flash-linear-attention and fla-core 0.4.0, triton 3.4.0, flash-attn 2.8.3.post2, numpy 2.5.4),
and every pinned file of the two checkpoints (configuration, model code, tokenizer) equals its hash. The smoke,
session 1 and session 2 ran without a halt or a stop, with 3 checkpoint loads in the smoke and 23 after it, as planned.

**Completion.** The sitting's 4,466 files were copied home and verified against the pod's manifest, sha256
`40cdd7f0fdd5319255ec08f50f051e04db08d5d5e3835c9c7c8c9e117e93dfe4`. Both read-out stages ran at home from an extract
of `src/` and `config/` at `b000998`, not from a clone; before stage 2, its 42 files were checked equal to `b000998`'s
by sha256. Stage 1 (`complete`), blind: ranks 1–12 and 13–20 all complete, mode `primary`, n = 20, no halt, no stop.
The completion record's sha256 is `b35a471f80b5136285ea2ed775410a4e9ba43629325e67ad034dc1614a86d7b1`.
Stage 2 (`results`) read it with the pinned tokenizer files, each equal to its hash. The read-out's sha256 is
`34a15f175404dd6f60d9f85ab6ac84318ace58a4dd8f3342a69543c41cef887b`.

**Primary (page choices 1, 2 and 6).** For each passage, reading direction and linear set, the passage agrees when the
true median over the 256 scored positions of KL(own ‖ swapped) is greater with the seven attention layers swapped than
with the set's seven linear layers swapped; a tie disagrees. Each one-sided sign test passes at 15 of 20 (exact
tail 0.0207), and the claim needs all four:

- Base reading Instruct's state: set A 15 of 20, PASS; set B 19 of 20, PASS.
- Instruct reading Base's state: set A 8 of 20, FAIL; set B 14 of 20, FAIL.

Two of the four pass, so the claim is not supported. Base with set A passes at 15 of 20, exactly the threshold;
one passage fewer fails it. An independent recompute from the raw arm records, kept off-repository (sha256
`5fcc5f3f6d5a6d02d23d52fbcb956ce7327240b0271e9ba522a615dc5635ebec`), gives the same four counts, and each test's pass
or fail, and so the claim, is the same if the lower or the upper of the two middle values is used. The split by
reading direction, both of Base's tests passing and neither of Instruct's, was seen after the run and is descriptive;
Instruct's 8 of 20 is a failed test, not evidence for the opposite order. The registered statistic is the median: the
means over the 256 positions that the read-out also stores are not registered and are not results here. The KL values
are the pod tool's; their orientation and their unit (nats) rest on the code 0046 built.

**Secondary (choice 4).** exp(mean r), where r = ln(median KL with the 20 linear layers swapped / median KL with the
seven attention layers swapped): 2.11 for Base reading Instruct's state, 95% interval [1.71, 2.60], and 3.20 for Instruct
reading Base's, [2.50, 4.11]; n = 20, none undefined. r is above 0 on 19 of 20 passages for Base and on 20 of 20 for
Instruct. Descriptive; no test.

**Floor (choice 3) and the anchor.** Each figure is the median over the 20 passages of each passage's median. The floor,
KL(uninterrupted ‖ cached), is 6.88e-4 for Base and 8.75e-4 for Instruct; the other orientation is 6.86e-4 and 8.85e-4.
The anchor, the two checkpoints compared with nothing swapped, is 0.134 with Base's predictions first and 0.123 with
Instruct's. On every passage, every swap (the seven attention layers, set A, set B, the 20 linear layers and the whole
state; both readers) has a median between 2.76 and 81.3 times its reader's floor on that passage and at most
0.464 times the anchor read with the reader's predictions first.

**Descriptive additions.**

- Union, ranks 1–12: the 14-layer union of sets A and B lies between each set and the 20 linear layers on 11 of 12
  passages for each set with Base, and on 12 of 12 with Instruct.
- Session 2 at 768, ranks 1–12, both readers: the replay of session 1's own path and attention swap from session 1's
  snapshots matched on all 24 passage–reader pairs, with every position's logit hashes, top tokens and KL equal, and
  session 2's attention and 20-linear swaps gave session 1's medians exactly on all 48. The determinism flag is raised
  only by a replay that differs on the same card, device type and runtime versions as session 1. All 24 ran on that
  stack and none differed, so the flag is not raised.
- Cuts 256 and 512, ranks 1–12, both readers, the attention and 20-linear swaps (48 readings per cut): no reading
  equals its 768-token reading, so with a session spread of 0 none is unresolved. 42 of 48 are below it at 256,
  and 35 of 48 at 512.
- The repaired October Instruct floor (October's indexing): median 1.25e-3 in both orientations; in both the maximum
  is at original token 963, 5.79 with the uninterrupted read first and 4.09 the other way.
- The model-file check, rank 1, Instruct: `failed_recorded` after 7.9 s. Instruct's own modeling file did not load
  under transformers 4.57.1: its `@auto_docstring` decorator raised `AttributeError: 'types.UnionType' object has no
  attribute '__name__'`. The sitting went on, as 0046 provides. Every Instruct cell read Instruct's weights with Base's
  modeling file, so whether Instruct's own file reads them the same way is not read here. This is the read-out's one
  gap.

**Records.** Off-repository: the 4,466 files under the manifest above, the completion record and the read-out
under the hashes above, and the independent recompute. Nothing in `results/` is committed.

**What this does NOT touch.** No `verdict:` line, no sealed clause, no hypothesis row. The page, the passage list, the
configuration and the tools are unchanged. No entry is amended.

**Consequences in this commit set.** `README.md`, one clause of the ledger paragraph; `CLAUDE.md`, the §16 clause, the
entry list and two sentences in the State section; in the design, §16's heading and its last paragraph.

### 0048 — 2026-12-29 — Read-out: the own run's weight change by tensor at g = 1 and g = 32, nothing sealed; per weight, no tensor changed more than 1.06 times the expected size of 0042's noise at g = 1, nor more than 1.36 times at g = 32

prior-entries-sha256: 169dfd81e0e0a043500eb8cc2f5bf2b4b2a66363f7c92fb9928727fdc2f4552f

**What is read.** How the change that 0018 and 0044 scored is spread over the 338 stored tensors (0017's run: Qwen2.5-1.5B,
trainer seed 0). 0042 matched its noise to the size of the whole change and not to each tensor's, and 0044 names that
as not separated. No model runs here and nothing is scored. The embedding and the output head are one stored tensor.

**Known before it.** 0044's readings. From 0018's records and the public weights: per weight, the K projections had
moved 1.04 to 1.06 times the root mean square change at every kept step, and layer 0's V projection 1.05 times at g = 1
and 1.11 at g = 32, so the embedding was expected to have moved least. From the trainer's settings (`run_config.json` in
0018's `ownrun-aux.tgz`: AdamW, learning rate 1e-6, no weight decay, no warmup): at step 1 no weight moves more than
1e-6 before rounding, which is 1.05 times the root mean square change of 9.56e-7; after float32 rounding no weight
passes 1.06 times it but 75 query and key bias values, which can reach 2.0 times, and no tensor does; by step 32 no
weight has moved more than 4.04 times the root mean square change there, before rounding. Stated off-repository on
2026-12-29 at 00:02 UTC, before the two trained files were fetched that day, and not sealed: no tensor over 1.05 at g =
1, rounding aside, nor over 2 at g = 32.

**Method.** `tools/weight_distance.py --by-tensor` (new here) divides each tensor's root mean square change per weight
by the whole vector's. 0042 drew noise of one expected size for every weight, so the quotient is the tensor's change
over that expected size. A draw's own size departs from it, by about 4% (one standard deviation) in a tensor of 256
weights, 2% in one of 1,536 and 0.1% in the smallest matrix. Against seed 0 as drawn, regenerated off-repository
(`956c7311…`), the greatest quotient is 1.144 at g = 1 and 1.392 at g = 32, in a bias vector and a layer norm. Step 0 is
read from the public checkpoint the run started from (`Qwen/Qwen2.5-1.5B` at `8faed761`, weights `a961db72…`): cast to
float32 and laid out as the kept steps are, it hashes to the digest 0042's seal carries for step 0 (`b8278aa1…`). The
files of steps 1 and 32 hash to the seal's digests too, and the whole distances are the sealed ones, within one unit in
the last digit of a float64.

**Reading.** Change per weight over the noise's expected size, least to greatest over the tensors of each kind:

| tensors | count | share of the weights | share of the squared change, g = 1 / 32 | g = 1 | g = 32 |
|---|---|---|---|---|---|
| the embedding | 1 | 15.12% | 8.32% / 8.90% | 0.742 | 0.767 |
| attention and MLP matrices | 196 | 84.87% | 91.67% / 91.09% | 1.012 to 1.046 | 0.977 to 1.181 |
| bias vectors | 84 | 0.004% | 0.004% / 0.004% | 0.885 to 1.046 | 0.814 to 1.330 |
| layer norms | 57 | 0.006% | 0.006% / 0.007% | 0.998 to 1.059 | 1.007 to 1.359 |

- At g = 1 the greatest is 1.059 (`layers.0.post_attention_layernorm.weight`). Fifteen tensors read over 1.05,
  all layer norms, so the first limit above holds only with its allowance for rounding: a check off-repository
  (`8771cbee…`) finds each of them within what a full step of 1e-6 comes to once rounded at its own weights.
- At g = 32 the greatest is 1.359 (`layers.25.input_layernorm.weight`). None is over 2.
- At both the least is the embedding, 0.742 and 0.767.

**What it says.** The change is not concentrated in a few tensors: the embedding apart, none holds more than 1.1% of the
squared change at either step. Each tensor's change was 0.74 to 1.06 times the size 0042's noise was drawn at for g = 1,
and 0.77 to 1.36 times for g = 32. The embedding moved less than that noise did. The tables do not say what
noise matched to each tensor would read; none was made. 0044's readings and their limits stand, and nothing here enters
(B)'s statement of record.

**Not read here.** Steps 2, 4, 8 and 16; how the change is arranged inside a tensor; the other runs.

**What this does NOT touch.** No `verdict:` line, no sealed clause, no registered limit. No entry is amended.

**Consequences in this commit set.** `tools/weight_distance.py` (the option; its record is unchanged);
`docs/2026-12-29-weight-change-by-tensor-step-1.csv` (sha256 `217928ee2b4c1ec7…`) and `-step-32.csv` (`77b4ec36d84f418e…`);
`tests/test_weight_distance.py`, which ties the two tables to the sealed distances, recomputes from them the figures of
the Reading and of What it says, and checks that this entry states them. These figures come from the tables in `docs/`
and that test, not from `results/` by a summarizer. A clause each in `README.md`,
`CLAUDE.md` and `AGENTS.md`. The weights stay off-repository.

### 0049 — 2026-12-30 — Read-out: on the record 0027 read, the share of FRESH completions that reached the 256-token cap, a descriptive 0025 names and 0027 does not state: 0.701, 0.782, 0.917, 0.908, 0.958 and 0.767 at g = 1, 2, 4, 8, 16 and 32; nothing sealed

prior-entries-sha256: 72a69ff50e499b53b4241de5e6009b9f5112aa985f106e463adfb6b0b5e663c3

**Reads** the record of the sitting that 0025 registered and 0027 read (results tar `8e0c2381…`, Hub `ownrun-task/`).
Nothing ran under this entry. 0025 names "cap and no-answer rates per arm" among its descriptives, not sealed; of the cap
rates 0027 states STALE's alone. This entry puts FRESH's beside them. It is a read-out after the fact: 0027's readings were
known, 0025's probes had read the step-32 policy at 48 of 64 at the cap, and the counts below were seen before the entry
was written. `summarize_task` gains one key per reader in this commit set, `cap_rate_fresh`, with a test. Recomputed from
the records, every value 0027 read from the summary is unchanged.

**What the record holds.** For each prompt, reader and arm, `reached_cap`: the completion ran to 256 tokens and the last of
them is no end token. FRESH is `fresh.jsonl`; its share correct is the one 0027 states, 5.5% at g = 1 and 12.3% at g = 32.
`fresh2.jsonl` is the identity control, FRESH generated a second time: the same completion on every prompt.
`fresh32.jsonl` is the floor control, FRESH from the cache not rounded through float16: its count is within 2 of FRESH's
at every reader (counted from the records, not by the summarizer). The table uses neither. Completions that reached the
cap, of 1,319 prompts:

| g | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| FRESH | 925 | 1031 | 1209 | 1197 | 1263 | 1012 |
| share | 0.701 | 0.782 | 0.917 | 0.908 | 0.958 | 0.767 |
| STALE | 1211 | 1149 | 1119 | 1080 | 1110 | 1131 |
| share | 0.918 | 0.871 | 0.848 | 0.819 | 0.842 | 0.857 |
| STALE − FRESH, in points | +21.7 | +8.9 | -6.8 | -8.9 | -11.6 | +9.0 |

**What it says and does not say.** The STALE shares are the ones 0027 states. The difference changes sign over the updates:
STALE reached the cap more often than FRESH at g = 1, 2 and 32, and less often at g = 4, 8 and 16. No interval is
computed, and nothing is concluded here about the effect of the stale cache. Descriptive throughout, under the limits 0027
states: greedy output, one seed, one model, one task.

**Not stated here.** NEAR's and FAR's cap rates and NEAR's no-answer rate, which the summary holds, and FRESH's no-answer
rate, which it does not.

**What this does NOT touch.** No `verdict:` line, no seal, no registered limit. No entry is amended.

**Consequences in this commit set.** `src/lag_ladder/summarize_task.py` and `tests/test_summarize_task.py` (the key and its
test); `README.md` and `CLAUDE.md`, a clause or two each.

### 0050 — 2026-12-30 — Registration and build: random signs, a random rotation and noise matched by tensor against the own run's weight change at g = 1 and 32, and 0042's noise again at every kept step, all read on float32 caches; nothing sealed

prior-entries-sha256: fe3f7e57f059f18bceb09ada4196dacc21273d8ad6ddb5b6a68f2e053ec8c188

**Registers** 66 readers on the own run of 0017 and 0018 (Qwen2.5-1.5B, trainer seed 0), in
`config/ownrun_weight_controls.toml` (`registered_by = "0050"`), and builds what makes and reads them. No control arm had
been read when this entry was written, and no GPU machine had been requested. 0044 found every noise reader at the float16
floor, so its trained-over-noise ratios are lower bounds, and 0042's noise was not matched to each tensor (0048). This run
asks two things: what those ratios are once the floor is out of the way, and, at a fixed size in every tensor, what the
trained change's reading owes to the sizes of its single weights, to its spectrum and to its directions.

**The readers.** D is a tensor's change from step 0 to step g. A reader is step 0 plus X, rounded to float32:

| arm | X | what it keeps of D | steps | draws at each |
|---|---|---|---|---|
| trained | D | everything | 1, 2, 4, 8, 16, 32 | 1 |
| whole | 0042's noise, seeds 0 to 2 | the size of the whole change | 1 and 32; 2, 4, 8, 16 | 3; 1 |
| equal | c · sign(D) | the sign of every weight, the size of every tensor | 1, 32 | 1 |
| gauss | Gaussian noise | the size of every tensor | 1, 32 | 8 |
| signs | D with a random sign per weight | the size of every weight | 1, 32 | 8 |
| rotation | U D Vᵀ, U and V uniform orthogonal | the singular values of every matrix | 1, 32 | 8 |

A bias or norm vector is a one-column matrix, so its rotation is a uniform direction at its norm, as in `gauss`. A weight
that did not change (0.007% at g = 1, 0.016% at g = 32) stays unchanged under `signs` and `equal`. At steps 2 to 16 there is
one noise draw, so a size without a spread.

**Reading.** (B1) as 0042 reads it, writer step 0, on the ten rollout sequences of 0017 and on the held-out corpus
(sequences 40 to 49, 768-token prefix). Both caches stay in memory in float32, and KL is summed in float64. The trained
readers are read a second time with both caches rounded to float16, as the instrument stores them, so that the change of
path has a number of its own. On-path is not read: its continuations differ between readers. Per arm the read-out gives
every draw, their mean, least and greatest, and takes ratios on the means. Two of `rotation`, `gauss` and `signs` are
called different only if no draw of one lies among the draws of the other. For two equal arms of eight that happens by
chance in 1.6e-4 of cases, and at most in 0.002 for the twelve comparisons together (three pairs, two steps, two texts).
`gauss` over `whole`, eight draws against three, is given without a verdict. A median within 2 times its reader's floor is
at the floor (0012). In a ratio such a draw counts as 2 times its floor, which makes the ratio a bound; with one on each
side the ratio is unread, and an arm with one is not called different from any other.

**The floor** is read twice, and the larger reading counts: for every reader, its own cache from one pass of the prefix
against the same from two; and once for the run, step 0 plus 0042's kind of noise at a thousandth of the distance of g =
1, read as a reader is, so that rounding falls on both caches and the change itself is far below any reader's.

**Known before.** 0044's and 0048's readings. In the stored weights, over the 196 attention and MLP matrices, D has a
stable rank (squared Frobenius norm over squared spectral norm) of 4.2 to 32.8 at g = 1 and 2.0 to 19.3 at g = 32, and c ·
sign(D) has a cosine of 0.983 and 0.821 with the whole of D. One trial draw of `signs`, `rotation` and `gauss` at each
step, not among the registered seeds and never read by a model, kept every matrix's size within 5.3e-6, and the rotation
its spectrum within 1.6e-5 of the greatest singular value; over 128 trial rotations of 16 matrices, the most concentrated
among them, the greatest share on D's strongest direction was 0.077 of D's own, and 0.022 over 84 trial draws each of
`signs` and `gauss`. On step 0 and the rollout text, on a CPU, the float16 floor read 2.2e-7 and the float32 floor
3.5e-12, one pass against two. 0015's Qwen noise reading at 1e-2, taken down by the square law, gives 1.7e-9 at g = 1 and
3.6e-8 at g = 32 on corpus. These are off-repository checks, not readings of this ledger.

**Expected, stated before any arm is read and not sealed.** `rotation`, `signs` and `gauss` read within 3 times of each
other at both steps on both texts; if a sequence's reading is quadratic in X, `rotation` and `gauss` have the same mean on
it, which does not by itself fix their medians over sequences. `trained` reads over 1,000 times each of them on the rollout
text and 50 to 500 times on corpus. Then neither the sizes nor the spectrum of the change gives its reading without its
directions. If `rotation` reads far above `gauss`, the spectrum carries a part of it.

**Halts.** Before a reader is scored: a matrix off its size by more than 1e-4 relative, a vector by 3e-2 (`whole` is
held to neither; a vector is rescaled up to five times after rounding, but not under `signs`), the whole change by 1e-4;
under `signs`, rounding that takes more than 1e-3 from the sizes of a matrix's single weights, or 3e-2 from a vector's;
under `rotation`, a singular value off by more than 1e-4 of the greatest; a control other than `equal` with a cosine
with D over 1e-2 as a whole, 5e-2 in a matrix or 0.5 in a vector; a matrix of `rotation`, `signs` or `gauss` that puts
on D's strongest direction, on either side, over 0.25 of the share D has there, as one turned on one side only, or given
one sign a row, would (both read 1); `equal` off its cosine with D, 0.983 and 0.821, by more than 1e-3; a trained
reader, or one of 0042's, whose weights do not have the recorded digest; any weight that reads back from the model other
than it was made. 0013 found the draw fixed by platform and torch build, so the run uses 0044's torch; a noise digest
that still differs stops the run and is ruled on, not passed over. After each trained reader: its float16 reading on the
rollout text off 0044's by more than 1%; identity not 0; a scrambled median under 0.1. A floor at step 0 over 1e-10 on
either text stops the run before any other reader is made. There is no float64 fallback: the model's norms and rotary
angles compute in float32 whatever the dtype of its weights, so a float64 floor would look lower than it is. A run that
is resumed refuses unless its files, versions and card are the first part's.

**Build.** `tools/weight_controls.py` makes each reader in memory and scores it with `score_continuation.py`'s cache
injection. It runs no path of the instrument and only borrows its interpreter, so it does not call the upstream gate; it is
the second such tool after 0046's. It refuses unless this entry, the configuration, the tool and the scorer are committed as
they stand and every checkpoint and token file has its registered digest. `lag_ladder.summarize_weight_controls` recomputes
the read-out from the per-token records. Tests of both, the tool's on a two-layer model: its trained reading equals one made
without the tool, its `whole` weights are those of `perturb_checkpoint.py`, byte for byte, and a run cut short ends as one
that was not.

**Run.** One sitting on one A40, as 0044's. A smoke reads step 0's floor and the six trained readers and makes one of
0042's noise readers for its digest without reading it; the rest follows only after that. The records go off-repository
under hashes, and an outcome entry reads them.

**Not separated.** How large the single changes are, by `signs` over `gauss`. The cosine of c · sign(D) with D is 1 for
changes of one size and 0.798 for sizes spread as a Gaussian's; it is 0.983 at g = 1 and 0.821 at g = 32. At g = 1
`signs` is nearly noise of one size, with few large changes to place, so the pair differs mostly in the spread of the
sizes, to which the mean of a quadratic reading is blind. At g = 32 the sizes are spread almost as those of `gauss`, and
the pair tests where the large changes sit, hardly how large they are. Which directions matter, and which tensors. One
run, one model, one trainer seed; between steps 1 and 32 no control but one draw of 0042's noise. The rollout and the
corpus text differ in task, format and origin (0042).

**What this does NOT touch.** No `verdict:` line, no sealed clause, no registered limit. No entry is amended.

**Consequences in this commit set.** The tool, the summarizer, the configuration and two test files; in `AGENTS.md` the
second exception to the upstream-gate rule, the commands and the layout; a clause each in `README.md` and `CLAUDE.md`.

### 0051 — 2026-12-30 — Amendment: three limits that 0050 sets on its made readers, one of which halted the run; the run starts again from its first reader; nothing sealed

prior-entries-sha256: b3369d64ac4de3897fd89be731fdcbef10c91a067a85906421b6b593b0c36f61

**Amends 0050.** `config/ownrun_weight_controls.toml` is now `registered_by = "0051"`. The 66 readers, their seeds
(`seed_key` stays `"0050"`), the texts, the statistic, the floors, the rules of the read-out, the expectations and every limit
not changed here stand as 0050 has them. 0050 itself is not edited.

**What happened.** The run under 0050 was started on 2026-12-30 on one A40. Its smoke held. It read the six trained readers
and the ten `whole` ones and halted at the next, `equal` at g = 1, before scoring it: the embedding was off its size by
1.78e-4, over the limit of 1e-4. No reader of `equal`, `gauss`, `signs` or `rotation` has been read, so none of the faults
below touched a reading, and no reading of a `whole` reader had been looked at when this entry was written. After the halt
every arm was made from the stored weights and held to every limit, which 0050 had not done; that found the second fault and
the third.

**First: a matrix's size under `equal`.** `equal` moves every changed weight of a tensor by one amount, 7.1e-7 to 1.0e-6 at
g = 1. Weights of about one size then round to float32 the same way, and the error does not average out as it does over
changes of many sizes. 0050 set 1e-4 from trial draws of the other three arms and did not try `equal`, which misses by up to
6.1e-4 at g = 1, with 134 of the 197 matrices over 1e-4, and by up to 1.2e-4 at g = 32, with 4 over. The limit for `equal`
alone is now 1e-3 (`equal_matrix_size`). A miss m moves a reading that is quadratic in that matrix's change by 2m.

**Second: the cosine of `equal` with D.** The cosines that 0050 gives belong to one c for all weights; the arm has one c per
tensor. `equal` would have halted here too, 8.4e-3 and 4.1e-3 off with 1e-3 allowed. It is now held to 0.9916 and 0.8251.

| c · sign(D) against D, by its cosine | g = 1 | g = 32 |
|---|---|---|
| one c for all weights, as 0050 states it | 0.983 | 0.821 |
| one c per tensor, as the arm is built | **0.9916** | **0.8251** |
| the same, over the 196 attention and MLP matrices | 0.9993 | 0.8251 |
| the same, in the embedding alone | 0.907 | 0.824 |

0.983 and 0.821 stand in 0050 in three places, and the second row takes their place in each: in "Known before", of
c · sign(D) without saying which c; in "Halts", as what `equal` is held to; and in "Not separated", under the sentence that at
g = 1 `signs` is nearly noise of one size. That sentence holds more closely than stated in the 196 matrices, and less closely
in the embedding, which has 8.3% of the squared size of the whole change. What is said there of g = 32 stands.

**Third: a vector's size under `gauss` and `rotation`.** In a few bias vectors float32 is coarser than the change: in the key
bias of layer 0 one step at the largest weight is 2.25 times the size of the vector's whole change at g = 1. Noise cannot
always be placed there at the right size. By 200,000 trial draws of each vector that comes near the limit, a reader has 0.046
vectors over 0050's 3e-2 at g = 1 and 0.015 at g = 32, which over the 32 readers of these two arms is a chance of about 0.6
that the run halts. The tool rescales a vector up to five times; a search over 181 scales where that misses would bring the
chance to about 2 in 100, not to nothing. This entry widens the limit and does not change how noise is placed: for these two
arms alone the limit is now 0.2 (`drawn_vector_size`). The 141 vectors have 1e-4 of the squared size of D. Which share of a
reading they carry is not measured, and a bias can move the predictions by more than its size suggests. So the read-out names
every reader with a vector more than 3e-2 off, about one of which is expected, and gives the arms, the ratios and the
comparisons a second time without such readers.

**Every limit, and the worst value found.** From the stored weights without a model; the last four from the halted run.

| limit | held to it | value | worst found |
|---|---|---|---|
| size of a matrix | `gauss`, `signs`, `rotation` | 1e-4 | 5.3e-6 (0050) |
| size of a matrix | `equal` | **1e-3**, was 1e-4 | 6.1e-4 |
| size of a vector | `equal`, `signs` | 3e-2 | 1.2e-2 |
| size of a vector | `gauss`, `rotation` | **0.2**, was 3e-2 | 0.156 in 2.0 million draws |
| size of the whole change | every control | 1e-4 | 5.3e-5, `equal` |
| singular values | `rotation` | 1e-4 | 1.7e-5 |
| share on D's strongest direction | `gauss`, `signs`, `rotation` | 0.25 | 0.077 (0050) |
| cosine with D, the whole | all controls but `equal` | 1e-2 | 4.7e-5 |
| cosine with D, a matrix | all controls but `equal` | 5e-2 | 7.1e-3 |
| cosine with D, a vector | all controls but `equal` | 0.5 | over it in 1.4e-5 of the readers drawn for `signs` at g = 32 |
| cosine with D | `equal` | **0.9916, 0.8251**, within 1e-3 | 3e-5 off |
| size of single weights, a matrix | `signs` | 1e-3 | 1.3e-4 with every sign turned |
| size of single weights, a vector | `signs` | 3e-2 | 2.5e-2 with every sign turned |
| step 0's float32 floor | the run | 1e-10 | 2.4e-11 |
| float16 path against 0044 | `trained` | 1% | 0.011% |
| identity | `trained` | 0 | 0 |
| scrambled, at least | `trained` | 0.1 | 0.115 |

Two of these can still halt the run by the draw alone, over its 48 drawn readers: a vector's size under noise, not seen once in
200,000 draws of each of the ten vectors where it is possible, and a vector's cosine under `signs`. Together the chance is
about 1e-4 by the draws, and under 6e-3 with each part at its bound.

**The smoke** reads the six trained readers and then makes, without reading it, the first draw of every other arm at g = 1 and
at g = 32, so that a limit or a digest that cannot hold stops the smoke and not the run.

**The run starts again.** All 66 readers are read, from the first, in one sitting on one A40. The halted run is not resumed
and enters no arm. Its 16 records are kept off-repository under hashes as a second reading of the same weights; the outcome
sets them beside the new ones, reader by reader, as the ratio of the two values (`summarize_weight_controls --earlier`),
which says how far two runs differ.

**What this does NOT touch.** No `verdict:` line, no sealed clause, no limit other than the three above.
0050 states no expectation for `equal`, and none is added. The trials are off-repository checks, not readings of this ledger.

**Consequences in this commit set.** `config/ownrun_weight_controls.toml` (`registered_by`, the three limits);
`tools/weight_controls.py` (the limits, the smoke, and one vector copied so that the matrix it came from is freed);
`src/lag_ladder/summarize_weight_controls.py` (the limits, the misses of size, the second read-out without far vectors,
`--earlier`); their two test files; a clause each in `AGENTS.md`, `README.md` and `CLAUDE.md`.

### 0052 — 2026-12-31 — Outcome: the controls on the own run's weight change (0050, 0051), nothing sealed; random signs, a random rotation and noise matched by tensor read within 1.42 times of each other, 4.4e5 to 7.0e5 times below the trained change on the rollout text and 89 to 174 times below it on corpus

prior-entries-sha256: e8ee3ae431a433a9fce60ae484be1b06c9ef3bf6599ca86fde46bbc6d709dbe6

**Run.** One sitting on one NVIDIA A40, 2026-12-30 19:41Z to 2026-12-31 01:49Z, at this repository's `7a89392`, the commit
of 0051, under 0044's torch 2.15.0+cu132 and transformers 5.24.0. Before it: suite 384 passed, 51 skipped, the 115 tests
that make commits not run; the tool's own 40 tests passed with torch; fourteen `OK` lines from `seal verify`. The smoke
read the floor and the six trained readers and made the first draw of every other arm at g = 1 and 32. The other 60 readers
followed without a halt.

**Controls.** Every limit of 0050, as 0051 amends them, held. Step 0's float32 floor is 2.4e-11 on rollout and 1.6e-11 on
corpus (limit 1e-10). The trained readers' float16 readings on rollout are within 0.012% of 0044's, their identity is 0,
and the least scrambled median is 0.115 (limit 0.1). The worst of the made readers, with its limit: a matrix off its size
by 4.4e-6 (1e-4), under `equal` by 6.1e-4 (1e-3); the whole change by 5.3e-5 (1e-4); a singular value by 1.8e-5 of the
greatest (1e-4); on D's strongest direction 0.094 of the share D has there (0.25); a cosine with D of 8.1e-5 as a whole,
8.6e-3 in a matrix and 0.33 in a vector (1e-2, 5e-2, 0.5); single weights off their sizes by 9.7e-5 in a matrix and 0.025
in a vector (1e-3, 3e-2). No median is at its floor, the largest floor being 0.012 of its reading, so no ratio below is a
bound.

Three readers have a vector more than 3e-2 off its size, within the 0.2 that 0051 allows these two arms, each time the key
bias of layer 0 at g = 1: `gauss` draw 5 (0.031) and `rotation` draws 0 and 4 (0.037 and 0.038). 0051 expected about one;
by its rates three or more come in about 8 of 100 runs. Without them no comparison comes out otherwise, and no ratio
between drawn arms moves by more than 0.03.

**Records.** `0050-results-final.tgz` `0b05f369727f` (66 reader records, the run's versions, the read-out) and
`0050-aux-final.tgz` `805f1808c331` (the logs); digests equal at both ends. The summarizer, run again at home, gives the
run machine's read-out exactly, and the figures below were computed a second time from the per-token records without it.
The halted run's 16 records (0051), `0050-results-stop-9.tgz` `8f30062c0987`, equal this run's in every number, token by
token: on two A40s with one torch build the reading did not vary. All off-repository.

**Reading.** (B1) on float32 caches, nats per token. An arm of several draws gives their mean, with least and greatest.

| | rollout, g = 1 | rollout, g = 32 | corpus, g = 1 | corpus, g = 32 |
|---|---|---|---|---|
| `trained` | 4.677e-3 | 8.910e-2 | 1.742e-7 | 6.696e-6 |
| `equal` | 4.631e-3 | 7.438e-2 | 1.718e-7 | 4.376e-6 |
| `signs` | 7.82e-9 (6.19 to 9.77) | 2.00e-7 (1.56 to 2.51) | 1.97e-9 (1.84 to 2.23) | 4.07e-8 (3.70 to 4.27) |
| `rotation` | 7.17e-9 (5.73 to 8.47) | 1.63e-7 (1.12 to 2.49) | 1.93e-9 (1.68 to 2.13) | 3.85e-8 (3.32 to 4.32) |
| `gauss` | 6.68e-9 (5.74 to 7.89) | 1.41e-7 (1.22 to 1.85) | 1.93e-9 (1.76 to 2.04) | 3.93e-8 (3.49 to 4.34) |
| `whole` | 7.29e-9 (6.42 to 7.76) | 1.49e-7 (1.30 to 1.60) | 1.77e-9 (1.72 to 1.80) | 3.47e-8 (3.40 to 3.52) |
| `trained` over `signs` | 5.98e5 | 4.44e5 | 88.6 | 165 |
| `trained` over `rotation` | 6.52e5 | 5.46e5 | 90.1 | 174 |
| `trained` over `gauss` | 7.00e5 | 6.31e5 | 90.2 | 170 |
| `trained` over `whole` | 6.42e5 | 5.99e5 | 98.7 | 193 |
| `equal` over `trained` | 0.990 | 0.835 | 0.986 | 0.654 |

**Expected and found.** What 0050 expected of these arms holds throughout. The three drawn arms are within 1.42 times of
each other (expected: 3). `trained` reads at least 4.4e5 times each of them on rollout (expected: over 1,000) and 89 to 174
times on corpus (expected: 50 to 500). In none of the twelve comparisons do all draws of one arm lie apart from the
other's, so no two arms are called different. The farthest is `signs` over `gauss` at g = 32 on rollout, 1.42: there
`signs` reads higher in 62 of the 64 pairs of draws, where the rule asks for all 64, so a part of that size for where the
large changes sit (0050) is not excluded. `rotation` over `gauss` is 0.98 to 1.16, so the spectrum is not seen to carry a
part. A small part would not show: eight draws spread by up to 2.2 times.

**`equal`.** 0050 states no expectation for it. An off-repository note written before the arm was read, not a registered
prediction, put it near its squared cosine with D times the trained reading, 0.983 and 0.681, within 0.5 to 1.5 times of
that; it is. At g = 1 it is nearly D itself (cosine 0.9916) and says little. At g = 32, where every weight keeps its sign
and the sizes within a tensor are made one (cosine 0.8251), 0.835 of the reading stays on rollout and 0.654 on corpus; by
sequence, 0.73 to 0.87 and 0.63 to 0.68.

**0044's bounds, now sizes.** `trained` over `whole` at g = 1, 2, 4, 8, 16, 32 is 6.42e5, 7.19e5, 7.30e5, 7.86e5, 6.72e5
and 5.99e5 on rollout, where 0044 has at least 1.16e5 to 6.14e5, and 98.7, 126, 160, 159, 169 and 193 on corpus, where it
has at least 21 to 128. At steps 2 to 16 there is one draw. The factor of 0042's identity that 0044 leaves unread, noise on
rollout over noise on corpus, is 4.13, 4.46, 4.49, 4.52, 4.53 and 4.29. These are on the means; 0042 and 0044 take seed 0
alone, which at g = 1 and 32 gives 6.09e5 and 5.58e5 on rollout, 98.0 and 190 on corpus, and 4.32 and 4.54 for the factor.
The trained change reads higher on rollout than on corpus by a factor of 1.33e4 to 2.69e4. 0042's noise gives a factor of
4.1 to 4.5 of that; the rest, a factor of 3.1e3 to 6.5e3, comes with the trained change alone. 0050 registers these readers
and not this split, which is descriptive. On the older path, float16 caches, the trained readings on corpus are 1.22 and
1.09 times these at g = 1 and 2, and within 1.6% from g = 4; on rollout they are within 0.11% throughout.

**Matching by tensor.** `gauss` over `whole` is 0.92 and 0.95 on rollout and 1.09 and 1.13 on corpus, at g = 1 and 32,
given without a verdict (0050). What 0042's noise leaves unmatched in single tensors (0048) moves its reading little beside
the ratios above.

**What the reading says.** At a fixed size in every tensor, the trained change does not owe its reading to the sizes of its
single weights, nor to its singular values: with either kept and the directions drawn at random it reads as Gaussian noise
does, within 1.42 times, on both texts and at both steps. With the sign of every weight kept and the sizes levelled, most
of the reading stays. What gives the reading is the direction of the change. One run, one model, one trainer seed.

**Not ruled here.** Which directions carry it, and in which tensors. Steps 2 to 16, for any control but one draw of 0042's
noise. Why the trained change gains so much more on rollout than on corpus, and what 0042 names as not separated between
the two texts. Nothing here enters (B)'s statement of record.

**What this does NOT touch.** No `verdict:` line, no sealed clause, no registered limit. No entry is amended.

**Consequences in this commit set.** `README.md`, three clauses (the own run, the ledger, citing), and `CLAUDE.md`, two
(the entry list and the State paragraph). The records are under the hashes above; nothing in `results/` is committed.
