# Kimi Linear sitting: registration

This page registers the GPU sitting on Kimi Linear 48B-A3B set out in the sitting plan, kept privately, sha256
`8066304bd9ed7a533280b472380bebbd087b568b5e59cc5b22c975631ef900b7`. The plan leaves five choices to this page, and
it does not say how a median is taken. All six are fixed below before either checkpoint reads a fresh passage.

## The six choices

1. **Sample size: 20 passages.** This is the second option in the plan's line 3: the same 12 passages plus eight more at
   768 only. The primary sample is fixed from the completion record, as in the plan's line 40. It falls to ranks 1–12
   only if GPU time expires or a failure prevents further work, never because of a result. Lines 38 and 120 say what
   work a complete rank holds and when a cell is accepted; all three lines are quoted below. The sign tests pass at 15
   of 20, or at 10 of 12 if the sample falls to 12.
2. **Direction of the difference.** For each passage, reading direction and linear set (A or B), the passage agrees when
   the median KL with the seven attention layers swapped is greater than the median KL with that linear set swapped.
   All four tests use this direction. A tie counts as a disagreement.
3. **Primary floor orientation:** KL(uninterrupted ‖ cached), with the uninterrupted read first. The spike rule in the
   plan's line 122 uses this orientation. The other orientation is reported as well.
4. **Secondary statistic.** For each reading direction at 768, each passage in the primary sample gives
   r = ln(median KL with all 20 linear layers swapped / median KL with the seven attention layers swapped). The result
   reports exp(mean r) and the two-sided 95% Student-t interval for the mean of r, with n − 1 degrees of freedom,
   exponentiated. Both are computed over the passages where r is defined. The number of undefined passages is
   reported, and nothing is imputed. The statistic is descriptive and receives no test.
5. **Frozen passage list:** `config/kimi_passages.json`,
   sha256 `4df3c440099dbbf2a757bf203078595822cca91c4b686b1a486e27e7554fad49`.
   The corpus is the file `sample/10BT/000_00000.parquet` of `HuggingFaceFW/fineweb` at revision
   `9bb295ddab0e05d785b879661af7260fed5140fc` (file sha256
   `6b552ea48424648dc86d00df276f93fdfc55e9ad342ce3e4affc23a3a370792b`), read in file order. The tokenizer is
   `tiktoken.model` of `moonshotai/Kimi-Linear-48B-A3B-Base` at revision `3b171c17bfc4ee348599b6781a2ca8715c21c8dc`,
   with that repository's split pattern and special tokens. The first 87 rows are excluded: they hold the October
   probe's source text and the passages of the Qwen3.5 pilot below. A row is eligible when its text holds no
   special-token string and tokenizes, with no special tokens added, to at least 1,024 tokens. Its window is its first
   1,024 tokens. A window equal by token identity to another window is excluded, with every copy, as is a window equal
   to either October probe window. The rest are ranked by the SHA-256 of the concatenation of the 1,024 tokens' byte
   strings as the tokenizer defines them, ascending, with ties broken by the row's `id`. The list holds these pins and
   the ordered row numbers, IDs, hashes and exact token IDs of all 20 passages.
6. **The median.** Each median in choices 2 and 4 is taken over the 256 scored positions of a cell, and it is the true
   median: the mean of the 128th and 129th smallest values, not the lower of the two. A passage whose two medians are
   equal still counts as a disagreement.

## The plan's rules, quoted

Line 3, the stop rule:

> When a Kimi Linear reader inherits another checkpoint's state, which moves its predictions more at a 768-token cut: the keys and values of seven attention layers or the state of seven nearby linear layers? Before either checkpoint runs, the registration chooses **12 passages with full coverage** or **the same 12 plus eight more at 768 only**. Stop early only if GPU time expires or a failure prevents further work. Observed results never govern the sample size or continuation. Until the completion record fixes the primary sample in step 2, inspect only file presence, alignment, finiteness, restore equality, checksums, elapsed time and peak memory. Write the result files as the runs finish, but keep KL values, top-token rates and arm comparisons closed, including at the rank-12 boundary when 20 were registered.

Line 9, what is measured:

> Both checkpoints read identical token IDs. At every cut (256, 512 and 768), use the manifest tokens as supplied, with no added start-of-sequence token. At original position i, feed token i and compare the distributions predicting token i + 1. Thus the 256 rows at 768–1023 predict tokens at 769–1024. The final prediction needs no observed token 1024. All KL values use natural logarithms and are reported in nats. In each direction, measure KL(own ‖ swapped) using the same reader and the same observed continuation tokens.

Line 11, the test rule:

> **Primary comparison at 768.** For each passage and reading direction, compare the median KL for the seven attention layers separately with the median KL for linear set A and for linear set B. Each median uses the same 256 positions. The registration names the direction of the difference. Each set and each reading direction (Base receiving Instruct, Instruct receiving Base) gets a one-sided sign test in that registered direction at 0.025. A passage whose two medians are equal counts as a disagreement for that comparison. At 12 passages, 10 of 12 passes (p = 0.0193). At 20 passages, 15 of 20 passes (p = 0.0207). **The claim requires all four tests to pass.** Report the original 20-linear-versus-seven-attention comparison descriptively on every passage. It receives no test. The depth-matched primary comparison was chosen after the October two-passage results were seen and before any fresh-passage result exists.

Line 31, the layer sets:

> On each reader, run `attention_keys_values` (attention layers {3, 7, 11, 15, 19, 23, 26}), `linear_layers_state` (all 20 linear layers) and `whole_state` (both parts). Run two more swaps at 768. Set A = {2, 6, 10, 14, 18, 22, 25} takes the linear layer just before each attention layer. Set B = {1, 5, 9, 13, 17, 21, 24} takes the one before that. Each swaps both recurrent and convolution state. The attention arm already supplies the seven-layer comparator for both sets.

Line 38, the work at every rank:

> **Finish the registered 768 block.** Complete ranks 2–8, then 9–12. If 20 were registered, run 13–20 together immediately afterwards and before step 3. At every rank, finish both readers' references and floors, the two-orientation anchor, the original three arms and the A and B swaps in both reading directions. Store the same per-position comparisons for every rank. Later cuts, the 14-layer union and the session-2 repeats use ranks 1–12 only.

Line 40, the primary sample:

> **Fix the primary sample from the completion record.** A rank is complete when it has all the 768 work above. Use exactly ranks 1–20 if 20 were registered and all 20 are complete. Otherwise use exactly ranks 1–12 if all 12 are complete. Ranks 13–20 never replace a missing rank 1–12. In a partially finished extension, completed ranks 13–19 are descriptive only. If ranks 1–12 are incomplete, report no primary test. With 8–11 complete, describe all completed passages, including how often the top token changed and how each swap compared with the reader's floor and the Base–Instruct difference. With fewer than eight, report the shortfall. Preserve every completed cell and identify gaps.

Line 120, when a cell is accepted:

> For each reader, passage and cut, the own continuation in the three-arm pass must reproduce the saved cached predictions exactly at all 256 positions. A mismatch is a failed restore gate under step 1. Verify the own path in a separately loaded A/B pass the same way. Accept a cell solely on the presence of its required files (including both floors), their alignment across the 256 scored positions and the finiteness of their values. No magnitude of KL, floor, spike or between-arm difference can exclude a cell. The floor measures variation between two valid bfloat16 computation paths. Use it as a scale alongside the arm, without subtracting it or treating it as arm measurement noise.

## When the design was made

The design, including the direction above, was chosen after the October probe's two-passage results had been seen
(design §16, the probe outcome) and after a pilot on Qwen3.5-0.8B, a hybrid model with 18 linear-attention layers and
6 attention layers. No result on a fresh passage existed when this page was written, and the passage list was frozen
before any model read it.

The direction follows from three readings. In October, the 20 linear layers moved Kimi's predictions more than the seven
attention layers in all four cells, but scaled by 7/20 the linear means fall below the attention means in all four (0.57
to 0.95 of them); each October cell is the mean per-token KL over one window. In the Qwen3.5 pilot, the layers in each
smaller set were drawn at random six times, and each passage's results were averaged over the six draws. At equal
numbers of layers, the attention layers gave the larger median KL at three layers on 8 of 8 passages with each reader in
a second run (the first run gave 8 and 7 of 8). In that run each draw took its three linear layers from the blocks of
its three attention layers, one at each of the three linear positions in a block, where a block is three linear layers
and the attention layer after them. At six layers, drawn in the first run only, the attention layers gave the larger
median KL on 8 and 6 of 8 passages. Against two fixed six-layer sets placed as A and B are here, the linear layer just
before each attention layer and the one before that, the attention layers gave the larger median KL on 8 and 8 of 8
passages with the Base reader and on 6 and 5 of 8 with the post-trained reader. Against the six-draw average, all 18
linear layers moved predictions more than three times as much as six did, on every passage, so a smaller linear set
should fall below its proportional share. Single draws do not all agree. The records these counts come from are not in
this repository. They are kept privately, as the files with sha256
`b7a3dc75e069a53a95e914ac433209cf674668caedaaf6da593e0de5472c20d7` (the first run, 2026-12-14),
`60db9b3275dd24a808e084ab3247d30f64e9266993624244d0371249b3fb9660` (the second run, 2026-12-15) and
`b1a582e55a4944812991925b427821d7147be4571c1570633e1f9aec9c5c2795` (the fixed sets, 2026-12-14), each dated by the UTC
time its run ended. The registered direction tests whether October's ordering in total comes from the number of layers
rather than from what each layer holds.

## What changed from the October draft

The October draft is the floor-relative rule at the end of design §16, with blind order clauses on fresh windows. It
was never registered. This design differs from it in seven ways.

- **The question.** The draft had three order clauses: the whole-state swap at least as large as either partial swap,
  the 20 linear layers at least as large as the seven attention layers, and the ratio of the whole-state swap to the sum
  of the partial swaps within [0.5, 1.5]. This design tests one comparison: seven attention layers against two
  depth-matched sets of seven linear layers.
- **The direction.** The draft's clause put all 20 linear layers above the seven attention layers. This design compares
  seven layers with seven, registers the attention layers above each linear set, and tests nothing on 20 against 7.
- **The test.** The draft required each clause on every cell. This design uses a one-sided sign test over passages for
  each linear set and reading direction, and the claim needs all four to pass.
- **The 20-against-7 comparison.** The draft tested it as a clause. This design reports it, with its log-ratio, on
  every passage, and does not test it.
- **The floor.** The draft used the floor as a gate: a unit was evaluable when its two floors agreed within a factor of
  two, and an arm counted only above twice its floor. This design reports the floor as a scale beside each arm, and no
  magnitude of floor or KL excludes a cell.
- **The passages and sample size.** The draft cut fresh windows from a token stream at a fixed offset and had no rule
  for stopping early. This design takes 20 document-start windows, as in choice 5, and allows a fall to 12 only on lost
  time or a failure.
- **Added, all descriptive:** the two checkpoints compared with nothing swapped, as a scale for the swaps; cuts at 256
  and 512 tokens; a 14-layer union of the two linear sets; a second session that repeats the 768 cut; a check of
  Instruct's own model file; and a repaired October Instruct floor.
