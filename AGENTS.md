# lag-ladder: agent contract

A pre-registered experiment record on what a KV cache written under one policy checkpoint costs when it is
read under a later one. `README.md` says what the record is and what it found;
`docs/2026-09-19-holdover-design.md` is the authority on scope and carries the rulings; `ledger/ledger.md` is
the record. This file holds the stable rules, the checks, the commands and the layout, for any person and any
agent. `CLAUDE.md` imports it and adds the brief the operator keeps in step with the ledger, which is the
entry list and the State paragraph, and the git rules for a Claude Code session.

## Who this binds
Everyone who works in this repository, and every agent working for them. "The operator" is the maintainer:
the one person who owns `main`, appends to the ledger, seals a prediction, takes a ruling and registers a
config. A contributor is anyone else. A rule that binds only one of the two says so.

## Rules
- `../kv-transfer-replication` is **read-only** and pinned (`UPSTREAM.md`). Never write there, never
  `import kvt`, never copy its code; `tests/test_imports.py` refuses it. Borrowed facts carry
  `{sourceRepo, filePath, commitSha}`. It is the instrument for **statistic (A) only** (ledger 0002);
  the (B) and (C) scorers are built here.
- The chassis is **copied from linear-ceiling, not shared**. Do not import from it or symlink to it;
  a change there is not a change here until an entry says so.
- Every driver calls `lag_ladder.upstream_gate.check_upstream` on the four (A) paths before it runs.
  A red gate is answered by a numbered re-pin entry, never by widening the path tuple. The two exceptions are
  `tools/kimi_sitting.py` (0046) and `tools/weight_controls.py` (0050): neither runs a path of the instrument, and neither
  imports anything from it or from `lag_ladder`.
- Never write a number into the ledger or a doc that was not recomputed from `results/` by a
  summarizer. A fact from outside the repo carries a primary source and a retrieval date, or the word
  "unverified".
- Never edit a hypothesis after its experiment starts; never edit a committed ledger entry or a
  sealed prediction; append.
- Ledger entries are short: what was registered, ruled or measured, its sources, its status.
- Seeds and thresholds live in `config/*.toml`. Randomness only via `lag_ladder.rng.make_rng`.
- A config with `registered_by = ""` is UNREGISTERED; no driver may run while it is empty. A
  `*_PENDING` pin is refused by name.
- Every GPU run follows linear-ceiling's `docs/gpu-experiment-protocol.md` (R1–R12).
- Build what the next step calls. A module nothing imports does not belong here yet.
- Working documents (handoffs, learnings, seeds, designs in progress) stay out of the repository.

## Where to read current state
- `ledger/ledger.md`: the hypothesis table, then the entries its cells cite. An entry's own "does not say",
  "not ruled here" and "not registered here" paragraphs are part of its result.
- `README.md`, "Result and status": the statements of record in prose.
- `CLAUDE.md`: the entry list and the State paragraph, a digest the operator updates with each entry. If it
  and the ledger disagree, the ledger is right.
- The runs' own records, summaries, dumps and weights are not in this repository; an entry states the
  hashes they are held under. The outside records that are here are one co-author probe of 2026-10-21 under
  `docs/provenance/`, kept verbatim with its hashes; it is not evidence (*Layout*).

## Before changing anything
- Run `git status`: parallel sessions leave uncommitted work in a tree.
- Leave to the operator, or do only on the operator's explicit instruction: appending an entry; sealing a
  prediction; taking or reinterpreting a ruling; a re-pin (`UPSTREAM.md`, `INSTRUMENT_SHA`); registering a
  config (`registered_by`); requesting or releasing a GPU. Proposed: adding a dependency is left to the
  operator as well.

## Checks: the definition of done
The four commands at the top of "Commands" below: the suite, `seal verify`, `lint_scope`, `ledger_check`.
A green suite proves the tools work, not a scientific claim. Green means the CI run
(`.github/workflows/ci.yml`, Linux, Python 3.12), which checks out this repository alone: the suite and the
checks need no sibling checkout and no GPU. The suite needs `git` on the path: its fixtures make throwaway
repositories with a few commits in temporary folders, and never touch this repository's history. `README.md`
has the setup.

## Contributing by pull request
For contributors. The operator's own changes land on `main` directly.
- Work on a branch of your own clone or fork and open a pull request against `main`. Proposed: a
  contributor never pushes to `main`.
- CI runs on every push and every pull request: the suite, `seal verify`, `lint_scope`, `ledger_check`, and
  then `ledger_check --against <base>`, which requires every entry block committed at the base to be
  byte-identical in the pull request. A base it cannot read fails; it never skips. Proposed: a pull request
  is merged by a merge commit, so that the commits CI checked are the ones that land on `main`.
- A pull request does not touch `ledger/ledger.md` or `ledger/predictions/`. An entry is appended and a
  prediction is sealed by the operator; `seal verify` refuses a seal that changed.
- A pull request does not change a registered config (one whose `registered_by` names an entry), a file an
  entry registers by its sha256 (`docs/2026-12-15-kimi-registration.md` and `config/kimi_passages.json`, entry
  0045), a pin in `UPSTREAM.md`, anything under `docs/provenance/`, or `docs/2026-09-19-holdover-design.md`,
  which carries the rulings and is the operator's to change. A changed setting is a new config file with
  `registered_by = ""`, which no driver will run.
- A pull request carries no records, dumps, weights or mappers, no private note, and no token, key, balance,
  host name or address. `.gitignore` already refuses the result trees.
- Seeds and thresholds go in `config/*.toml`. Proposed: new code comes with a test that runs offline on
  CPU on made-up inputs, and adding a dependency is the operator's.
- One concern per commit, a conventional subject line (`feat:`, `fix:`, `docs:`, `test:`), and no line
  crediting a tool or a model, in a commit or in the pull request's description.
- Proposed: merging is the operator's.

## A run made by a contributor
Proposed; the operator rules each case. The four steps below are what this repository asks. They are drawn
from linear-ceiling's `docs/2026-10-03-co-author-run-admission.md`, which is proposed there too and asks for
more; a GPU run also follows linear-ceiling's `docs/gpu-experiment-protocol.md`, as *Rules* says.
1. Before the first forward, the config is registered by an entry the operator appends, with its seal if it
   has one. No output is read before that entry is on `main`.
2. The run is made at the commit that carries the entry. The runner keeps the whole raw record, with a
   checksum list over it, and hands it to the operator outside git.
3. The operator recomputes every figure from the record with the summarizer on another machine, and appends
   the outcome entry. A halt is a result and is kept as one.
4. The runner does not append or number an entry, and writes no figure from the run into a doc.

A record made outside this path is not evidence. `docs/provenance/2026-10-21-lag-ladder-instruct-probe/` is
the precedent: a co-author's probe, kept as written with its hashes; the readings it informed are rulings of
entry 0035, not results.

## A LEARNINGS.md at the root
If a file named `LEARNINGS.md` sits at the repository root, it is untracked and ignored (`.gitignore`). It
is a digest for people writing from this record, passed along outside git. Its figures are pointers into the
ledger, not evidence: every number still comes from the entry it names. A clone without the file loses
nothing that is on the record.

## Commands
```
.venv/Scripts/python.exe -m pytest -q                 # suite (synthetic, offline)
.venv/Scripts/python.exe -m lag_ladder.seal verify
.venv/Scripts/python.exe -m lag_ladder.lint_scope
.venv/Scripts/python.exe -m lag_ladder.ledger_check   # --against <rev> in CI
.venv/Scripts/python.exe -m lag_ladder.pilot plan     # the dump and score jobs; decides nothing
.venv/Scripts/python.exe -m lag_ladder.pilot check    # the gate: registration, pin, token hash, seal
.venv/Scripts/python.exe -m lag_ladder.pilot run      # refuses until the gate passes; resumable, --limit N
.venv/Scripts/python.exe -m lag_ladder.summarize_pilot   # recomputes every f* from disk; refuses on mismatch
.venv/Scripts/python.exe -m lag_ladder.distance plan|check|run   # the weight-distance ladder (config/distance.toml)
.venv/Scripts/python.exe -m lag_ladder.summarize_distance        # rungs by measured distance; refuses on mismatch
.venv/Scripts/python.exe -m lag_ladder.reader plan|check|run|probe [--config config/ownrun.toml]   # statistic (B)
.venv/Scripts/python.exe -m lag_ladder.summarize_reader [--config config/ownrun.toml]
.venv/Scripts/python.exe -m lag_ladder.task plan|check|run|probe [--config config/ownrun_task.toml]   # statistic (C), §15; probe: --out OUTSIDE results/, --n 64 [--max-new N overrides the config's cap]; run: [--readers a,b] runs the equivalence then only those readers, in the config's order (run order, not a statistic; `run.json` and the summary record `readers_run`)
.venv/Scripts/python.exe -m lag_ladder.summarize_task [--config config/ownrun_task.toml]
.venv/Scripts/python.exe -m lag_ladder.summarize_noise_cut   # 0042: the read-out over the five summaries it recomputes
python tools/weight_controls.py plan | check|run --checkpoints DIR --tokens DIR [--smoke]   # 0050, 0051, on the run machine with the instrument's interpreter
.venv/Scripts/python.exe -m lag_ladder.summarize_weight_controls [--results DIR] [--earlier DIR]   # 0050, 0051: the read-out from the readers' records
python tools/kimi_sitting.py check [--pod --base D --instruct D --instruct-owncode D] | plan | run --session smoke|1|2 --blocks B,.. --out DIR --october-tokens F --base D --instruct D --instruct-owncode D [--rerun-all] | stop --out DIR --cause time|failure --detail T   # 0046, on the pod with its interpreter
.venv/Scripts/python.exe -m lag_ladder.summarize_kimi complete [--results DIR]   # 0046 stage 1, blind: the completion record and its sha256
.venv/Scripts/python.exe -m lag_ladder.summarize_kimi results --completion F --completion-sha256 HEX --tokenizer-dir D [--results DIR]   # stage 2
```
On macOS/Linux the interpreter is `.venv/bin/python`. The project pins Python 3.12.

The upstream gate, as every driver will call it:
```
.venv/Scripts/python.exe -c "from pathlib import Path; from lag_ladder import INSTRUMENT_SHA; from lag_ladder.upstream_gate import check_upstream; check_upstream(Path('../kv-transfer-replication'), INSTRUMENT_SHA, ('scripts/dump_kv.py','kvt/data.py','scripts/score_positions.py','kvt/pertoken.py'), who='check'); print('gate ok')"
```

## Layout
`src/lag_ladder/` — `hashing` · `rng` · `config` (seal + pilot loaders) · `seal` · `upstream_gate` ·
`ledger_check` · `lint_scope` · `pertoken` (centered deviation, f\*, the band; copied from linear-ceiling 0023) ·
`fstar_record` (one scored job read back: hash, sums, the exact bridge to 1 − R²) · `pilot` (the (A)-only
driver: identity and scrambled controls, then the ladder, by subprocess into the pinned instrument) ·
`summarize_pilot` (recomputes the ladder from disk) · `distance` (the weight-distance driver: rungs of writer
and reader refs, Hub revision or local checkpoint; controls per writer; the noise backbone written and pruned
per rung) · `summarize_distance` (rungs by measured distance, tied to the dumps' manifests) · `reader` (the
(B) driver: plan|check|run|probe; controls per reader, then the rungs, by subprocess into the pinned
instrument; refuses while `reader.toml` is unregistered) · `summarize_reader` (recomputes B1–B4 from the
reports, withholds failed-control rungs, places rungs by the distance ladder's `distance.json`, reads the sealed
clauses out; per-rung texts and ragged continuations for §14; from §14.5 also `ii_rollout_lost_at_lag_1` (`ii-lost`) and the
machine-readable `iii_rl_excess_over_0015_backbone` (`iii-excess`: the sealed rungs inside a distance range against the
nearest noise rung of another summary, pinned by sha256; 0017's prose-only form is left alone)) · `task` (the (C) driver, §15: plan|check|run|probe; the
dump-equivalence control first, then one `cells` job per reader with the floor and identity arms; halts on the
equivalence, the floor or the identity) · `summarize_task` (recomputes Δ accuracy with a seeded paired bootstrap, the
(C) bands, flip / no-answer / cap rates, the (B)→(C) rank correlation; withholds a lag whose positive controls do not
fire; reads the sealed clauses out) · `summarize_noise_cut` (0042, nothing sealed: from the five summaries, per lag
the trained and noise medians on each text, the three factors of their ratio, floor bounds, the seed spread, the prefix
cut over 768, the replicate beside 0018) · `summarize_weight_controls` (0050, nothing sealed: from the readers' per-token
records, each arm's draws, the ratios with their floor bounds, which arms are apart, the trained readings on both paths;
0051: how far each arm misses its sizes, all of it again without readers that have a vector far off, and `--earlier`, the
readers of a halted run beside these) · `summarize_kimi` (0046: the Kimi Linear sitting's read-out; `complete` reads the
records only for presence, checksums, alignment, finiteness and restore equality and writes the completion record that
fixes the primary sample; `results` refuses unless that record and its sha256 still hold, then reads the sign tests, the
secondary log-ratio and the descriptives, top tokens decoded from the pinned tokenizer files). `tools/` — `perturb_checkpoint.py`,
`convert_bin_checkpoint.py`, `weight_distance.py` (`--by-tensor` also writes each tensor's change; 0048), `score_continuation.py` (the (B) scorer: injects a stale vs fresh
cache, scores the continuation; `--text rollout` teacher-forces a stored continuation cut at `--length`; `--text agentic`
scores a stored continuation exactly as `corpus`): run with the instrument's interpreter, import nothing from it.
`score_hybrid.py` (§16, the October probe's scorer; 0045 registers the sitting's page, not this tool: the hybrid-state scorer for Kimi Linear — `shapes` | `dump` | `score`;
the `hybrid-dump-v1` layout that `lag_ladder.hybrid_state` reads, arms FRESH / FULL-STALE / MLA-STALE / KDA-STALE on the
consumed state plus ONE-PASS as the bf16 floor; torch, transformers and fla imported inside the functions so the layout and
report test offline; `--dtype float32 --attn sdpa [--device-map auto]` for the float32 reference probe and `gaps`, the torch-free
split-point readout over ONE-PASS reports; run with the pod's interpreter, imports nothing from here or the instrument).
`kimi_sitting.py` (0046, the Kimi Linear sitting on the pod: `check` | `plan` | `run` | `stop` | `modelfile`; blocks are the
stop units, each pass writes its cells and then `pass.json`, a failed gate writes `halt.json`; swaps compose two snapshots
layer by layer in `score_hybrid.py`'s `hybrid-dump-v1` layout; torch, transformers and fla imported inside the backend;
run with the pod's interpreter, imports nothing from here or the instrument).
`agentic_tokens.py` (the 2026-10-22 plan, cell 1b: the MLPerf Agentic Inference windows as a held-out token file, built
from linear-ceiling's rendered export under the instrument pair's tokenizer by the 0016 §4 window rule restated there, seed 8,
rows suite by suite — the SAME fifty windows as linear-ceiling's `data/e8m` file, which `--assert-equal` checks id for id;
writes the .npy and a manifest sidecar; needs `tokenizers`, imports only `lag_ladder.rng`). `own_run.py` (§14: the GRPO trajectory with its save hook;
`--prompt-format {chat,plain}` on both commands from §14.5 — `chat` fails loudly on a template-less tokenizer, `plain` renders the registered
string and keeps the tokenizer's special tokens as TRL 1.15.0 does for string prompts; the format, prompt token counts, peak CUDA memory
and seconds per step go to `run_config.json` / the spans sidecar; run with the trainer's interpreter, imports nothing from here or the instrument). `task_swap.py` (§15, the (C) tool:
`equivalence` | `cells` | `prepare`; builds prompt caches live, rounds them through float16 and injects them through
`score_continuation.py`'s functions; greedy generation per arm; one `task-record-v2` per prompt and arm, keeping the
decoded completion text and the first-`####` answer beside the registered last-`####` answer; run with the instrument's
interpreter). Built 2026-10-15, registered by 0025 after two probes: `config/ownrun_task.toml` pins the GSM8K test
prompts file, floor 1%, positive controls at 0.5 flips, dump equivalence at an absolute 2⁻⁵ (0026; the relative
gap and the share of differing elements descriptive). `noise_reader.py` (0042: `plan` | `make` | `prune`; makes each
noise reader of `config/ownrun_noise.toml` with `perturb_checkpoint.py`, measures it with `weight_distance.py`, refuses
it off its norm and dumps both pairs from it; run on the run machine). `cut_spans.py` (0042: the held-out spans file of
a prefix cut, written from 0017's rollout spans file at its pin). `weight_controls.py` (0050: makes each reader of
`config/ownrun_weight_controls.toml` in memory from the kept steps, checks it against its limits and digests, and scores it on
float32 caches with `score_continuation.py`'s functions; resumes; 0051: its smoke makes one of every arm at the first and the
last step).
`config/` — `seal.toml`, `pilot.toml`, `distance.toml`, `reader.toml`, `ownrun.toml` (0017, as run), `ownrun_controls.toml` (0020; `per_pair` controls), `ownrun_far.toml` (0022; `far_pair` + `far_min`), `ownrun_task.toml` (0025; §15, the (C) arms and controls), `ownrun_seed2.toml` (0028; §14.3, the second trainer seed: `per_pair`, `far_pair`, `evaluable_under_far`), `ownrun_agentic.toml` (0030, read by 0036; the fourth text `agentic` on the seed-1 readers: six per-rung rungs on the pair `qwen2.5-1.5b-mlperf`, every row held out, the token file linear-ceiling's `data/e8m` draw id for id), `ownrun_smollm3.toml` (0034; §14.5 on the third family, `upstream_sha` de6ce9e, pair `smollm3-3b-base` + rollout pair `smollm3-3b-base-ownrun-rollout`, labels `ownrun-smollm3-*`), `ownrun_instruct.toml` (0035; (B) on Qwen2.5-1.5B-Instruct@989aa79, chat prompts, pair `qwen2.5-1.5b-to-instruct` with the Instruct side dumped as `target`, rollout pair `qwen2.5-1.5b-instruct-ownrun-rollout`, labels `ownrun-instruct-*`), `ownrun_instruct_task.toml` (0035; (C) on that run: cap 768, n 1,319, `equivalence_expect_b1` a pointer at the run's own (B) summary, seal `ownrun-instruct-task` with clauses (v) and (vi) on accuracy), `ownrun_llama.toml` (0031; §14.5: 0028's layout on the pair `llama3.2-3b-to-llama3.1-8b` plus the rollout pair `llama3.2-3b-ownrun-rollout`, hashes pinned; a `[trainer]` table the pod script and the entry read — `prompt_format = "plain"`, the model revision, the pins), and the five 0042 registers, nothing sealed: `ownrun_replicate.toml` (0017's twelve
rungs again, in that sitting), `ownrun_noise.toml` (ten noise readers `local:noise-ownrun-lag<g>-s<s>` on both pairs)
and `ownrun_cut_prompt.toml`, `ownrun_cut_192.toml`, `ownrun_cut_384.toml` (the held-out pair with a cut spans file), and `kimi_passages.json` (0045: the Kimi Linear
sitting's frozen passage list, not a run configuration), and `kimi_sitting.toml` (0046: that sitting's pins: page, list
and plan by sha256, revisions and hashes, stack and card, layers, geometry, October's rows), and
`ownrun_weight_controls.toml` (0050, amended by 0051: 66 readers by arm, step and draw, digests, limits, texts).
`ledger/` — `ledger.md`, `predictions/`. `results/fstar/` and
`mappers/` — seal artifact roots, gitignored past their placeholders. `docs/` — the design doc; `docs/2026-12-15-kimi-registration.md`, the Kimi Linear sitting's registration page
(0045); `docs/2026-12-29-weight-change-by-tensor-step-<g>.csv`, the own run's change by tensor at steps 1 and 32 (0048); `docs/provenance/` — verbatim outside records with their hashes (the Instruct Step-1 baseline probe of 2026-10-21, run by a co-author; not evidence, the readings it informed are 0035's rulings).
