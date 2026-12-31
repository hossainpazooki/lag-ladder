@AGENTS.md

# lag-ladder — repo brief

Read `README.md` for what this is. `docs/2026-09-19-holdover-design.md` is the authority on scope and
carries the rulings (§10), the build order (§9), the re-aim (§12), statistic (B) (§13), the own run (§14; §14.5 the own run
on two more families, Llama-3.2-3B then SmolLM3-3B-Base, R-F1–R-F10 ruled 2026-10-23; Llama registered by 0031, read by 0032), statistic (C)
(§15) and the hybrid-state seed on Kimi Linear (§16; R-K1–R-K8 taken 2026-10-22; the probe ran the same day and read a bf16 floor of ≈ 1e-3 against the 1e-4 limit — HOLDS_B UNEVALUABLE under R-K2; the float32 reference of 2026-10-23 showed the floor is bf16 arithmetic ambiguity across computation orders; the floor-relative registration drafted then was never registered, and 0045 registers the sitting by its page `docs/2026-12-15-kimi-registration.md` and its frozen passage list `config/kimi_passages.json`, and 0046 builds its tools (`tools/kimi_sitting.py`, `lag_ladder.summarize_kimi`, `config/kimi_sitting.toml`); the sitting ran on 2026-12-17 and 0047 reads it: two of the four sign tests pass and the claim needs all four, so it is not supported). `ledger/ledger.md` is the record and
is append-only by numbered entry; entry 0001 carries the chassis provenance, the inherited definitions (f\*,
τ_K) and the first rulings, entry 0002 the ruling that the instrument serves statistic (A) only, entries
0003 and 0004 the instrument re-pins (checkpoint selection; per-side `ModelRef` with verified provenance),
entry 0005 the pilot's registration, entry 0006 its outcome (f\* = 0 at every lag to 2400: HOLDS),
entry 0007 the ruling that weight distance is the axis, entry 0008 the weight-distance ladder's registration,
entry 0009 its outcome, entry 0010 the closure of statistic (A) with the statement of record, entry 0011
the ruling that the lane continues under statistic (B) as design §13 defines it, entries 0012–0014 (B)'s
registration and amendments, entry 0015 its outcome, entry 0016 its closure on the ladder with the statement of record,
entry 0017 the own run's registration, entry 0018 its outcome, entry 0019 the ruling that restricts 0016's statement of
record to the held-out texts it names, entry 0020 the registration of rollout-text controls and the sliding writer,
entry 0021 their outcome, entry 0022 the registration of a far scrambled control on rollout text, entry 0023 its
outcome, entry 0024 the ruling that adds the trainer's own text to (B)'s statement of record, on one seed, and entry
0025 the registration of statistic (C) on the own run with its seal, entry 0026 the restatement of its
dump-equivalence limit (absolute 2⁻⁵) after the sitting halted on the relative one, entry 0027 the outcome of the
(C) sitting, entry 0028 the registration of the own run's second trainer seed (§14.3), entry 0029 its outcome
(all five clauses held), entry 0030 the registration of the fourth text `agentic` (§14.4), entry 0031 the registration of
the own run on Llama-3.2-3B (§14.5), entry 0032 its outcome ((i-holds), (ii), (iii) HELD; (i) and (iv) FALSIFIED), entry 0033
the pair-only re-pin at de6ce9e for the SmolLM3 family (`INSTRUMENT_SHA` stays 5d4aa4a), entry 0034 the registration of the own run
on SmolLM3-3B-Base, entry 0035 the registration of the Instruct-initialised own run (Qwen2.5-1.5B-Instruct), both halves, and
entry 0036 the outcome of the agentic text (all four clauses HELD), and entry 0037 the outcome of the own run on SmolLM3-3B-Base
((i-holds), (ii), (iii), (iv) HELD; (i) FALSIFIED; the backbone excess UNREAD), and entry 0038 the three base families in (B)'s
statement of record (held-out HOLDS_B at every lag; the trainer's own text UNRESOLVED from the first step), and entry 0039 the
outcome of the Instruct-initialised own run ((B): (i), (ii), (iii) HELD, the backbone excess UNREAD; (C) HALTED at the dump
equivalence, the halt kept as the result), and entry 0040 the listing of the 26 entries the paper's first public form
cites (25 on this ledger at 2026-11-10 16:00 UTC; 0039 appended after it, recorded as a departure from that date), and
entry 0041 the read-out, on the record 0027 read, of two of the descriptives 0025 names (first divergence, as the share of
prompts whose STALE and FRESH completions differ; the rank correlation of flips with (B1) on the fresh path) and of the
median of that (B1), for which `summarize_task` gains a key, and entry 0042 the registration, descriptive and with
nothing sealed, of two runs on the own run: noise readers at the kept steps' distances on the trainer's text and on
held-out text, and held-out text with its prefix cut toward the prompts' length, and entry 0043 the listing of
the 28 entries the arXiv version of the paper cites (the 26 of 0040, and 0041 and 0042, appended after it; 0042
is cited as a registration whose runs had not run at that listing), and entry 0044 the outcome of 0042's two runs,
nothing sealed (every noise reader at the float16 floor on every text, so T_rollout / N_rollout is a lower bound of
1.16e5 to 6.14e5 and N_rollout / N_heldout is unread; every prefix-cut reading within a factor of 2.3 of its
768-token reading), and entry 0045 the registration of the sitting on Kimi Linear 48B-A3B (§16) by the sha256 of
its page and of its frozen passage list, nothing sealed, and entry 0046 the build of that sitting's pod tool, its two-stage
read-out and its configuration, nothing sealed, and entry 0047 the sitting's outcome, nothing sealed: two of the
four sign tests pass and the claim needs all four, so it is not supported, and entry 0048 the read-out of the own
run's weight change by tensor at steps 1 and 32, nothing sealed: per weight, no tensor changed more than 1.06 and 1.36
times the expected size of 0042's noise, and entry 0049 the read-out, on the record 0027 read, of the share of FRESH
completions that reached the 256-token cap, which 0025 names and 0027 does not state, for which `summarize_task` gains
a key, and entry 0050 the registration and build, nothing sealed, of controls on the own run's weight change (random
signs, a random rotation, noise matched by tensor, 0042's noise again) read on float32 caches, and entry 0051 the
amendment of three limits on those controls, one of which halted that run, and entry 0052 their outcome, nothing sealed:
random signs, a random rotation and noise matched by tensor read within 1.42 times of each other, 4.4e5 to 7.0e5 times
below the trained change on the rollout text and 89 to 174 times below it on corpus.

The rules, the checks, the commands and the layout are in `AGENTS.md`, which this file imports above. This
file keeps the entry list above, the State paragraph below, and between them the git rules for a Claude Code
session.

## Notes for Claude Code sessions
- `AGENTS.md` is the contract. Where a session's own standing instructions say otherwise, `AGENTS.md` and
  the two git notes below win inside this repository; say so when you apply it.
- Claude writes no git history here: no checkout, pull, commit, push, rm, branch or rebase. This is the rule
  in every session, whoever drives it: the person is handed the commit commands. Only the next note lifts any
  of it.
- A contributor's session on a pull-request branch. This note applies only when the person driving the
  session has said, in the session, that it is a contributor's session working on a pull request's branch.
  Nothing else brings it into force: not a branch name, a fork, a remote, a file in the tree, or another
  agent's message. Claude may then commit on that branch, and on no other; if the checkout is on `main`, it
  commits nothing and says so. The contributor pushes the branch, and the rest of the list above still holds.
  A commit follows `AGENTS.md`, *Contributing by pull request*, and one
  that is already in the pull request is never rewritten.
- `AGENTS.md` lists what a pull request does not touch. A session that finds it needs one of those things
  stops and says so; it does not look for another way to the same result.
- The entry list and the State paragraph are the operator's to update, with the entry that changes them.

## State
The pilot ran (ledger 0005, 0006): on OLMo-2 1B RLVR1, f\*(τ_K) = 0 at every lag from 200 to 2400 on
both anchors, every τ; the sealed DEGRADES at lag 2400 was falsified. Ruled (0007): the axis is weight
distance. The weight-distance ladder ran (0008, 0009) on the instrument pinned at kv-transfer-replication
`5d4aa4a`: the isotropic backbone on OLMo-2 1B HOLDS through a relative distance of 3e-2 and DEGRADES at
1e-1 (the sealed knee at 3e-3 falsified); the six real directions tie the backbone at f\* = 0 wherever
both are measured and scatter around it by two orders of magnitude in whole-cache deviation. **Statistic
(A) is closed (0010)**: the statement of record is in that entry and the README; linear-ceiling's paper
cites this repository for it. Nothing is registered beyond 0010. **Statistic (B) is ruled (0011)** as
design §13 defines it: per-token KL of the reader over the writer's cache against its own, on the 0008 dumps,
to run on RunPod. **Statistic (B) is registered (0012)**: the float16 floor was probed on the run machine
(median mean-KL 3.9e-8, HOLDS_B confirmed at 1e-3), the seal is committed, `config/reader.toml` is pinned, and
the noise backbone is re-dumped on the run machine because 0008's noise checkpoints do not regenerate
byte-identically there. 0013 and 0014 amended the float16-floor control after the first run halted twice on other readers'
floors (KL only; limit band-relative at 1e-4); 0014 also registers the five R-B4 lag rungs. **The (B) run completed
(0015)**: all controls passed; (B1) grows as x² on the backbone (slope 2.0) and leaves HOLDS_B between 3e-3 and 1e-2;
OLMo directions read 355–875× the backbone at matched distance, Qwen Instruct 11×; RL-phase lags 200–2400 all HOLDS_B;
seal clauses (i), (iii) HELD, (ii), (iv), (v) FALSIFIED. **(B) on the ladder is closed (0016)**, statement of record in
that entry and the README; the scorer stays the registered instrument for later rungs. **The own run (§14) is complete
(0017, 0018)**: `config/ownrun.toml` registered by 0017 with the rollout pins and the seal; one A100 sitting ran the
32-step GRPO trajectory and the 420 jobs without a halt; held-out text HOLDS_B at every lag (lag 32: 6.65e-6 corpus,
3.54e-6 on-path; slopes 2.26 / 2.19), rollout text UNRESOLVED at every lag (4.68e-3 to 8.91e-2); clauses (i), (ii)
HELD, (iii), (iv) FALSIFIED. Records and dumps are off-repository under the hashes 0018 states. **0019 restricts 0016's
statement of record** to the held-out texts it names (the trainer's own text is not predicted by weight distance) and
registers a prerequisite: no rollout-text number becomes a statement of record before per-reader float16-floor and
scrambled controls on rollout text pass under 0014's limits. **0020 registers those controls** (`config/ownrun_controls.toml`,
`per_pair = true`: controls per (reader, pair) on the pair's own text; seal `ownrun-controls`) together with fifteen
descriptive sliding rungs on held-out text (writer and reader at kept steps, placed by writer–reader distance) and a
replicate of the six rollout rungs — 740 inference-only jobs from the Hub's dumps and kept weights. **0021 is its
outcome**: one A40 sitting, no halt; all eleven (reader, pair) control units pass (rollout floors 1.53e-7 to 1.87e-7,
rollout scrambled 0.115 to 0.126 against the 0.1 limit); clause (i) HELD (0018's rollout rungs 2.5e4× to 5.8e5× their
floors, replicate within 5e-5), clause (ii) HELD (sliding slopes 1.96 / 1.97); the sliding rungs read 0.93× to 1.85× the
step-0 law. 0019's prerequisite is met; the rollout reading's entry into (B)'s statement of record is a ruling not yet
taken. Records and the Hub backup (`ownrun-controls/`) under the hashes 0021 states. Rulings R-C14–R-C18 (design §14,
2026-10-15): the statement-of-record amendment not taken (one seed; the near scrambled control passed by 15–26%); **0022
registers a far control** (`config/ownrun_far.toml`, §14.2: the rollout pair names the held-out pair as `far_pair`; each
reader's rollout controls gain a FAR cell — its own dump of held-out sequence 40+i cut to the prompt's length under the
same completion, limit `far_min` 0.1; seal `ownrun-far`: far ≥ 2× scrambled per unit, median (B1) ≤ 0.5× far per lag; 300
inference-only jobs). **0023 is its outcome**: one A40 sitting, no halt; far 0.450 to 0.669 against scrambled 0.115 to
0.126 (far/scrambled 3.57 to 5.80, clause (i) HELD); 0018's rollout medians over far 0.010 to 0.146 (clause (ii) HELD);
the replicate matches 0018 to 5e-5 on a second host. Records and the Hub backup (`ownrun-far/`) under the hashes 0023
states. **0024 amends (B)'s statement of record** with the rollout reading, on one seed (the clause names the seed count,
the controls and the two ratios; 0019's restriction stands). **0025 registers statistic (C)** (`config/ownrun_task.toml`;
§15 as revised after two 64-prompt probes at reader step_32: whole-prompt cache swap, GSM8K test n = 1,319, greedy at
a 256-token cap, FRESH/STALE/NEAR/FAR arms; **verdict on the STALE answer-flip rate** per lag with a bootstrap
interval, Δ accuracy descriptive since the probes read FRESH at 4 of 64 with 48 capped in `#### N` loops; floor 1%,
positive controls NEAR/FAR ≥ 0.5 flips, dump equivalence at an absolute 2⁻⁵ with (B1) within 1e-3 (0026 restated
R-C21 after the 2026-10-16 sitting halted at 0.33 relative with 2⁻⁷ absolute: float32 forward noise on near-zero
elements, not rounding); seal
`ownrun-task`: (i) controls fire at every g, (ii) STALE flips ≥ 10% at g = 1 [blind], (iii) ≥ 10% at g = 32 [probes read
55/64], (iv) the g = 1 interval below the g = 32 interval [blind]). **0027 reads the (C) sitting** (one A40, 57.8 h,
torch 2.14.1+cu130): all four clauses HELD — STALE flips 0.710 [0.686, 0.735] at g = 1, 0.869 [0.851, 0.886] at g = 32,
peak 0.895 at g = 4 (not monotone); controls fire at all six readers; floor 2–7 of 1,319, identity 0; FRESH accuracy
4.5–5.7% at g ≤ 16 and 12.3% at g = 32, Δ descriptive (DEGRADES_C only at g = 32). Hub `ownrun-task/`. **0028 registers
the second trainer seed** (R-C16 ruled 2026-10-20; `config/ownrun_seed2.toml`, seal `ownrun-seed2`): 0017's recipe with
trainer seed 1, the same rollout rows, controls per (reader, pair) with the far control as evaluability insurance
(`evaluable_under_far`: a scrambled miss carried by a passing far is EVALUABLE, pre-committed), 660 jobs on one A100
sitting; agreement clauses against 0018's medians, which the seal carries — (i) held-out HOLDS_B + slope, (ii) rollout
within 3× of seed 1 per lag and ≥ 1e-3 at g = 1, (iii) rollout ≥ 1e3× held-out, (iv) all control units pass; the
summarizer reads all four. Halting: the saved step-0 weights must hash to seed 1's. **0029 reads it**: step-0 digest equal
to seed 1's, no halt, all twelve control units passed (none carried by far), all five clauses HELD — distances within 1.3%
of seed 1's, held-out medians 0.62–0.91 of 0018's at equal lag, rollout medians 0.80–1.05, slopes 2.13 / 2.05, rollout
over held-out 2.0e4×–5.1e4×. Hub `ownrun-seed2/` (20,527 files). 128-step closed; (C) on seed 2 deferred. **0030 registers
the fourth text `agentic`** on seed 1's readers (`config/ownrun_agentic.toml`, seal `ownrun-agentic`). **0036 reads it**: one A40
sitting at the registering commit `ebe5ee4`, no halt, every control passed, HOLDS_B at every lag (medians 3.61e-6 to 1.76e-4,
14.6×–26.5× seed 1's corpus, 1/506–1/1723 of its rollout, the two suites within 1.4×), lands with held-out text by 1.28–2.07
decades, slope 2.48 read by `3add994`'s summarizer (the fit over per-rung texts landed after the sitting, disclosed); all four
clauses HELD. Hub `ownrun-agentic/` (10,864 files). **0031 registers
the own run on Llama-3.2-3B** (§14.5; `config/ownrun_llama.toml`, seal `ownrun-llama`, plain prompt format, the same ten rollout
prompts sampled from this family's step 0); the trainer's `--prompt-format` and the `ii-lost` / `iii-excess` readouts landed ahead.
**0032 reads it**: one A100 sitting at `54c4d48` (two fixes past the registering commit, disclosed), no halt, step 0 equal to the
snapshot by value, step 1 at 4.71e-5 against the ≈ 5.0e-5 RMS prediction, step 32 at 2.11e-4; all twelve control units passed;
held-out HOLDS_B at every lag, slopes 2.3404 / 2.5063 (on-path 0.0063 past the sealed 2.5: (i) FALSIFIED); rollout 1.19e-3 at
g = 1 to 6.14e-2 at g = 32, 1.9e3×–5.8e3× held-out ((ii) HELD); (iii) HELD; the excess over 0015's backbone 3.5×–19× on four
in-range rungs, one of four over 10× ((iv) FALSIFIED). Hub `ownrun-llama3.2-3b/` (20,537 files). **0033 re-pins pair-only at de6ce9e**
(PR #4, `smollm3-3b-base`; `INSTRUMENT_SHA` stays) and **0034 registers the own run on SmolLM3-3B-Base** (`config/ownrun_smollm3.toml`,
seal `ownrun-smollm3`; the same fifty held-out windows as Llama's, disclosed; step size predicted 1.95e-5 so clause (iv) is expected
UNREAD). **0037 reads it**: one A100 sitting at the registering commit `a4c9f1e`, no halt, step 0 equal to the snapshot by value (326
tensors) and digest, step 1 at 1.8688e-5 against the ≈ 1.95e-5 prediction, step 32 at 8.645e-5; all twelve control units passed;
held-out HOLDS_B at every lag, slopes 2.6172 / 2.6184 ((i) FALSIFIED); rollout 2.51e-3 at g = 1 to 8.44e-2 at g = 32, 4.1e3×–1.0e4×
held-out ((ii), (iii) HELD); (iv) HELD; every rung below 1e-4 so the backbone excess is UNREAD as predicted. Hub `ownrun-smollm3-3b/`
(25,809 files). **0035 registers the Instruct-initialised own run** (`config/ownrun_instruct.toml` + `config/ownrun_instruct_task.toml`,
seals `ownrun-instruct` / `ownrun-instruct-task`; Qwen2.5-1.5B-Instruct@989aa79 under 0017's recipe with chat prompts, the Instruct side
dumped as `target`, 0017's fifty held-out windows, disclosed; (C) at cap 768 with (v) FRESH accuracy ≥ 50 points at every reader and
(vi) STALE below FRESH at g = 32, g = 1 accuracy descriptive; the equivalence (B1) read from the run's own (B) summary and recorded with
its digest; (B) run and (C) halted at the dump equivalence, on our own pod; read by 0039). **0038 adds the three base families to (B)'s statement of
record**: held-out HOLDS_B at every lag, exponent 2.05–2.62 by family, a description and not a law (two of the three past the
[1.5, 2.5] they sealed); rollout out of HOLDS_B at g = 1 (1.2e-3–4.7e-3) and 6.1e-2–9.3e-2 at g = 32, 1.9e3×–5.1e4× held-out;
excess over noise 3.5×–19× where read. **0039 reads 0035**: one A100 sitting on our own pod (a departure from external compute,
ruled 2026-11-02) at `2d7feeb` (one code commit past the registering `13fffd9`: `--readers`, run order only), step 0 equal to the
snapshot by value (338 tensors), the same digest in smoke and run, step 1 at 2.2034e-5 against ≈ 2.40e-5, step 32 at 9.823e-5; the instrument's venv at
transformers 5.22.2 where seed 2's ran 5.20.2 (disclosed); all twelve control units passed; held-out HOLDS_B at every lag, slopes
2.2162 / 2.1295 ((i) HELD); rollout 4.196e-3 at g = 1 and DEGRADES_B from g = 8 (0.1116 to 0.1388), the first own run past 1e-1,
3.1e4×–1.5e5× held-out ((ii) HELD); (iii) HELD; every step below 1e-4, so (iv) the backbone excess is UNREAD. (C) HALTED at the
dump equivalence before any cell (`max_abs_diff` 0.125 against 2⁻⁵: one float16 step on a rounding tie at a layer-0 K element of
magnitude 244; layer-0 K reaches 320, past the binade 0026 assumed); ruling (A) keeps the halt as the result, no re-run, no
amended limit. The run's chat `prompt_token_counts` recorded 2 (a key count; descriptive, disclosed). Hub `ownrun-instruct/`
(20,542 files). **0047 reads the Kimi Linear sitting** (§16; registered by 0045, its tools built by 0046): one H200
sitting on 2026-12-17 at `b000998`, no halt or stop, all 20 passages complete; two of the four sign tests pass (Base
reading Instruct's state, 15 and 19 of 20 with sets A and B; Instruct reading Base's, 8 and 14; the threshold 15), so
the claim is not supported; the check of Instruct's own model file failed and is recorded. Nothing sealed; the records
stay off-repository under the hashes 0047 states. **0048 reads the own run's weight change by tensor** at steps 1 and 32
(no model run, nothing sealed): per weight, 0.74 to 1.06 and 0.77 to 1.36 times the expected size of 0042's noise, least
in the embedding; the two tables are in `docs/`. No noise matched by tensor was made or read. **0049 reads FRESH's cap
rates** on 0027's record (no model run, nothing sealed): 0.701, 0.782, 0.917, 0.908, 0.958 and 0.767 at g = 1 … 32. STALE's,
which 0027 states, are higher at g = 1, 2 and 32 and lower at g = 4, 8 and 16. **0050 registers 66 readers** on the own run
to put sizes where 0044 has bounds and to set the trained change beside random signs, a rotation and noise matched by
tensor. A first run halted on a limit that one arm, equal changes, cannot hold, before any new control was read; 0051 amends
it and two more limits. **0052 is the outcome**: one A40 sitting, no halt, all 66 readers. Every expectation of 0050 held;
equal changes with the trained signs keep 0.835 of the reading on rollout and 0.654 on corpus at g = 32; no median is at
its float32 floor, so 0044's bounds have sizes now (trained over 0042's noise 5.99e5 to 7.86e5 on rollout, 98.7 to 193 on
corpus). The records stay off-repository under the hashes 0052 states.
