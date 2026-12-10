# REAX yardstick: measure your model yourself

The yardstick runs your model on the **public part of our preview**. It uses the preview's scoring with the stock vLLM
readout or a compatible native REAX Engine server. One command gives you a score per family and the composite with the preview's weights, each with its
standard error.

**Placements are estimates, not results.**

How to interpret your score

* It is a **proxy on public items**. Official scores come from a separate run on **private items that rotate** every
  window (Rules 5.3). Your yardstick number tells you roughly where you stand. It does not predict your official score
  exactly, and a high yardstick number earns nothing on its own.
* Use the public items to measure your model. A higher public score alone gives no assurance of a higher private score. Several sources ask that their items never be used for training (see [THIRD-PARTY.md](THIRD-PARTY.md)).
  If you train on any public data, declare it in your lineage record with its source and licence (Rules 4.8).
* Everything runs on your own machine. Nothing is sent to us.

## What it measures

| Family | Items | What it is | Weight | How you get the items |
|---|---:|---|---:|---|
| `PV-HF` | 300 | Tasks from the Hugging Face Decision Index public suite (33 benchmarks in this release), HF-style prompt | 0.4 | ids + hashes here; you rebuild the suite locally (below) |
| `PV-HLE` | 509 | Humanity's Last Exam multiple choice with an "I don't know" option, AA-style prompt | 0.2 | ids + hashes here; loaded from `cais/hle` after you accept its terms |
| `PV-W2C` | 3,423 | When2Call: pick the right next reply (answer, call a tool, ask, or decline) | 0.2 | included (`items/when2call/`) |
| `PV-ONET` | 1,000 | EvalSafe O*NET: judgements about synthetic workplace documents | 0.2 | included (`items/onet/`) |

These four families and weights are the preview's. A preview scores about 1,000 of these items: a fixed part plus a part
that rotates every week. The yardstick scores all of them by default, so its standard errors are smaller than a
preview's. The family means estimate the same thing.

Every item is pinned by a hash of exactly what the model sees plus the gold answer (`items/*/index.jsonl`). The option
order is part of the hash. An item whose text does not match is refused and listed, never scored with different text.

## External native REAX Engine

If you already operate a compatible REAX Engine server, use its `/v1/systemone` readout with the four preview families.

```bash
python3 -m reax_yardstick run --model 'org/model@FULL_COMMIT' \
  --engine-url http://127.0.0.1:8741 --native-setup 'SETUP_NAME' \
  --served-model-name 'NAME_RETURNED_BY_SERVER' --engine-version 'ENGINE_COMMIT' \
  --dtype 'MODEL_DTYPE' --readout-dtype 'READOUT_DTYPE' --max-model-len CONTEXT_LIMIT
```

Set `S1M_INTERNAL_TOKEN` in your environment if your server requires it. This mode sends structured questions to the server's own prompt and readout. It records the declared setup details and checks the returned model name. Official setup equivalence is reported as unknown until the engine, runtime and model revision can be independently verified. Use the published [setup list](https://reax.co/competitions/generalist/list/) when selecting your serving configuration. The optional local `PV-OWN` family uses a separate renderer and is unavailable in this mode.

## Requirements

* Python 3.10+ on Linux or macOS. The yardstick itself uses only the standard library.
* To serve the model: one GPU that fits it in BF16 (see the current [competition rules](https://reax.co/competitions/rules/) for the entry limit) and
  **vLLM's OpenAI-compatible server**. The preview pins **vLLM 0.33.0**. The readout needs `/tokenize` and
  `/v1/completions` with `logprob_token_ids`.
* For `PV-HF`: the Decision Index reproduction kit (MIT), to rebuild the public suite on your machine.
* For `PV-HLE`: a Hugging Face account that accepted the `cais/hle` terms, plus `pyarrow` (to read the parquet) or `datasets`.

## Run it

From this directory (`tools/reax-yardstick/`), with a model that vLLM can serve:

```bash
python3 -m reax_yardstick run --model <org>/<repo>@<revision> --vllm \
    --di-suite <path to the rebuilt suite> --hle <path to cais/hle test parquet>
```

`--vllm` downloads the pinned revision and normalises it to a text-only causal LM, as the stock preview does. It then serves
it with the preview's vLLM flags (BF16, max model length 16,384, prefix caching, seed 0) and stops the server at the
end. If you already serve the model yourself:

```bash
python3 -m reax_yardstick run --model <org>/<repo>@<revision> --engine-url http://127.0.0.1:8000 \
    --di-suite <suite> --hle <hle.parquet>
```

Both modes use the stock vLLM readout. Use these commands for vLLM-compatible measurements. A model scored with a
native readout in the competition needs that same native serving path for an official-setup comparison. Use the
external native mode above when you have its exact approved engine and serving setup.

`--served-model-name` sets the name your server expects; the default is the repo id. Without `--di-suite` or `--hle`, those families are
skipped. The composite then uses the families you ran, with the weights renormalised, and the report says
`complete: false`. For a quick check, `--limit 50` takes 50 items per family (a fixed seeded subsample). The default, `--limit 0` and `--limit -1` select all items. A stopped
run resumes where it stopped: run the same command again. Use a separate `--out` directory when changing the model, server, or item selection.

Output in `yardstick-runs/<repo>-<revision>/` (or `--out`):

* `summary.md`: the table below, readable
* `yardstick.json`: family means, SEs and item counts, the composite and its SE, the weights used, loader reports and completeness
* `yardstick.items.json`: the score of every item
* `<family>/results.jsonl`: every answer with the per-option probabilities

```
Composite (weights PV-HF 0.4, PV-HLE 0.2, PV-W2C 0.2, PV-ONET 0.2): 61.23 ± 0.84 (SE)
| family  | score (0-100) | SE   | items scored | errors | not loaded |
```

`python3 -m reax_yardstick verify-items --di-suite ... --hle ...` checks every item hash without a model.
`python3 -m reax_yardstick score --out <dir>` rescores a finished run.

### Getting the PV-HF items (Hugging Face Decision Index public suite)

The Decision Index maintainers do not redistribute their suite: some sources forbid republishing, and others are
non-commercial or share-alike. So we do not ship it either. Rebuild it once with their kit
(<https://github.com/apolinario/decision-index>, "The suite"). That takes about 7 GB of downloads and needs the HLE terms accepted.

**Rebuild at the frozen state.** A rebuild at Decision Index `main` is not byte-identical to the frozen suite rows that
our hashes pin. Upstream commit `2d7791c` (13 Oct) changed the SGD builder after the freeze (open upstream issue
[apolinario/decision-index#274](https://github.com/apolinario/decision-index/issues/274)). The rebuild then marks
release v1 as not byte-identical and skips the later steps. Revert that commit locally before you rebuild, and check
that every `byte_identical` flag is true:

```bash
git -C decision-index revert --no-edit 2d7791c   # local only; see upstream issue #274
python -m decision_index suite rebuild --work work
python3 -m reax_yardstick run ... --di-suite \
    work/artifacts/benchmark-suite/release-v2-rebuilt/selected-rows.jsonl.gz \
    work/artifacts/benchmark-suite/release-v2-rebuilt/added-rows.jsonl.gz \
    work/artifacts/benchmark-suite/release-v3-rebuilt/gsm8k-rows.jsonl.gz
```

`--di-suite` takes files or a directory (`*.jsonl`, `*.jsonl.gz`, read recursively; naming the three row files is
faster). The yardstick picks its 300 items by run id and checks each hash.

### Getting the PV-HLE items

Accept the terms of <https://huggingface.co/datasets/cais/hle>, download `data/test-00000-of-00001.parquet`, and pass
it with `--hle` (needs `pyarrow`). Alternatively, pass `--hle hub` with the `datasets` package and your token. The
yardstick rebuilds our 509 items from the HLE rows: the question without its answer list, the lettered options, and one
decline option ("I don't know" or "It would be best to consult a human expert") as the next letter. It checks each item's hash.

## Direction report

After a run, read the largest resolved HF skill gaps, estimated positions on HF and JevBench, and component coverage for AA DI.

```bash
python3 -m reax_yardstick direction --out yardstick-runs/my-run --params-b 31 --architecture dense
```

The command writes `direction.md` and `direction.json`. Add `--json` for JSON on stdout. The four preview families use **public-test** items. The report has a row for each measured PV-HF benchmark, with the mean item score, count and standard error. Below 30 items it says **indicative only**. A singleton has no estimable item SE. An unavailable comparison appears as a dash.

**Near-top relative-order comparison.** `direction.json` adds `near_top_relative_order` and `direction.md` reports the same comparison. It is a separate, rank-only score from the same 18 public skills as the HF DI Full estimate, using the pinned nonnegative fit in `refs/rank-calibration.json` (SHA-256 `b607539e…`, checked on load). It is a top-band ordering signal only: not a Full score, interval or rank, and the calibrated Full estimate and interval are unchanged. On published 4 Dec 2026 HF aggregate skills it ordered 44/55 top-11 and 236/300 top-25 pairs correctly, against 33/55 and 219/300 for the calibrated estimate. It orders ranks 51–100 worse and has larger point error. With `--parent`, it also reports `above` or `below` the parent by the unsigned difference, or `tied with` it (`parent.delta` in JSON is signed, run minus parent). The parent comparison is made only when both runs pass the paired PV-HF checks: the same shipped item manifest, the same scored PV-HF item IDs, the same verified content hash and the same sampling protocol. Otherwise `parent` reads `available: false` with the reason, and the run's own rank score is still reported. No published HF score, rank or lineage is an input. If any of the 18 skills is missing or not finite, or the calibration digest differs, the field reads `available: false` with a reason, the command still exits 0 and the rest of the report is unchanged.

The absolute rank-score gap between two runs (the size of `parent.delta`) is in rank-score points, while published HF Full uses Full points; the two scales differ. In the [published 4 Dec 2026 top 25 model panel](https://huggingface.co/spaces/multimodalart/jev-decision-index/blob/979dc721e2d52a5f7005739304116c199c5c7b73/data/index.json), scored from its published aggregate skills, gaps under one rank-score point had the favored model ahead by strictly more than 0.50 HF Full points in 37 of 80 historical pairs. For gaps of two or more rank-score points, this occurred in 120 of 153 pairs. These retrospective frequencies share models, and the probability that a private miner submission clears the margin remains unknown. Use `sampling_resolution.paired_interval` to assess the sampling resolution of your own gap across observed public groups.

`sampling_resolution.benchmarks` gives scored row counts for the 18 rank benchmarks. When the parent delta is available, the optional `sampling_resolution.paired_interval` reports its sampling resolution in rank-score points. It requires verified case groups on the pinned expanded PV-HF roster and at least 15 effective paired case groups in each benchmark. Effective count is the squared row count divided by the sum of squared group sizes. The report marks results below 30 effective groups in any benchmark as indicative. Fixed-roster reports still show scored support. Their metadata leaves within-benchmark case grouping unverified.

The central 95% resampling interval uses 2,000 fixed-seed draws. Each draw samples whole observed case groups with replacement within each benchmark, keeping both runs and all scored variants of a group together. It recomputes row-weighted accuracy, chance correction and clipping for each run, then subtracts the two scores from the fixed near-top fit. The interval describes variation across the observed public groups under the recorded setups. The `constant_resamples` flag means every draw gave the same delta. The calculation does not cover new domains or private items, dependence across benchmarks, changes in serving setup, model fits, HF prediction error, or the probability of an official placement.

For a larger sample, use the same local rebuilt DI suite with a new run directory. The opt-in sample draws up to N distinct case groups per benchmark from the pinned TUNE roster, with one request per group. Seeded SHA-256 ordering fixes both choices. Some benchmarks have fewer than N groups. The original filenames and row hashes must match. A simultaneous `--limit` caps the selected items per family. An expanded run uses a different PV-HF roster and yields a development composite.

```bash
python3 -m reax_yardstick run --model org/model@revision --engine-url http://127.0.0.1:8000 \
    --families PV-HF --di-suite /path/to/di-suite --hf-per-benchmark 100 --out expanded
python3 -m reax_yardstick direction --out expanded
```

### Compare with your declared parent

Run your candidate and parent on the same public Yardstick selection. Use the same family list, `--limit`, and
PV-HF and PV-HLE inputs. Give them separate output directories and retain each run's observed serving configuration.

```bash
python3 -m reax_yardstick direction --out yardstick-runs/candidate \
    --parent yardstick-runs/declared-parent --margin 0.5
```

The report shows the candidate-minus-parent lift in Yardstick composite points, a 95% paired interval, and
**probability that this clears the margin**. That probability is the fraction of 2,000 fixed-seed paired resamples
whose lift is strictly above the supplied margin, conditional on the observed public groups and serving setups.
The reported probability applies to this public kit measurement.

Calls to `direction` without `--parent` write the original report. With both `--parent` and `--margin`, the JSON adds
`paired_parent` and `paired_comparison`. The latter contains status, reason, lift and interval in points, margin,
strict clearance probability on 0–1, item and group counts, method and replicate count. The
`official_setup_parity` field reports the candidate and parent separately. Local run files capture serving
metadata. Verification requires an originating official setup receipt for each model.

The paired calculation uses the same per-item scores and family weights as the composite. It resamples groups
within each family, keeping the candidate and parent together, and assumes independence across families.
PV-ONET uses document groups. Fixed-roster PV-HF uses benchmark groups because the full case grouping is
unavailable. On expanded PV-HF the pinned roster samples one request per case group. HLE and When2Call use
item IDs. Both item files must match their own run reports for every weighted family. If both runs omit a
family, weights are renormalized over the shared measured families. Every included family requires identical,
fully scored item support. PV-OWN keeps its separate zero-weight diagnostic.
The report withholds uncertainty on singleton-group families and entirely flat resamples. Small samples and
benchmark clusters leave substantial uncertainty about new items.

### Reading the numbers

This example uses Sieve-31B-v3's **published public benchmark scores** as input. The HF Full and JevBench rows show estimated positions. The VAST row gives the contribution if its combined same-skill component reached the pinned HF leader's score. This example used the earlier snapshot led by Karpo.

```text
HF DI Full       69.59 [61.05, 78.13]    ordinal rank 1–76
VAST             +0.83 [+0.07, +1.60]    estimated Full points
JevBench         83.95 [73.32, 94.93]    gap to #1 5.50 [−5.48, 16.13]
```

The example uses the fitted map on an entry in its training table. Item counts and SEs are unavailable for this illustration. Real runs add sampling uncertainty. Public-item estimates at the top are weak. On a panel of 96 open models, Public versus Full Kendall τ was 0.48.

- **Public scale.** The kit score averages the fraction of correct decisions per item. The sample public skill uses `100 × clip((metric − chance)/(1 − chance), 0, 1)` with a metric on 0–1 and HF's benchmark baseline. Where possible the kit reconstructs case-exact accuracy, macro-F1 or positive-class F1 (English A for iSarcasm). F1 uses represented labels and an item jackknife. Metrics requiring unavailable ranking, track or label details have no skill or gap estimate. Older runs can recover accuracy and case-exact comparisons from their item scores. An incomplete selected benchmark keeps its raw breakdown. Reference columns show HF public skill, the separate private test displayed in All benchmarks, and the index’s combined same-skill component.
- **Largest gaps.** Across the pinned board, the kit fits each combined component against its public skill. The expected Full contribution is `0.6069 × area weight × within-area share × (leader combined − predicted combined)`. A gold twin has 1.2 shares, other twins have one, and shares are normalised within each area. A positive contribution indicates a potential same-skill improvement if other skills stay fixed. New-domain gains are outside this calculation. A combined component's approximate 95% prediction range includes its regression residual SD and propagated sampling uncertainty. The linear fit can extend beyond observed scores.
- **Unusually high public scores.** The kit compares each public benchmark score with the score expected for your overall level. It measures that level as the mean of the 18 default public accuracy skills, leaving out the benchmark being checked. All remaining skills must be available. Each benchmark has its own linear fit on published HF scores. A flag appears only if the measured score minus two sampling SEs still exceeds the prediction by more than 2.5 residual SDs. The kit uses the same conservative SE floor as the score intervals. Published aggregates have no kit sampling margin. With each model held out of its fit, the check flagged 109 of 14,679 published scores (0.74%) and 2 of 1,260 scores among the top 30 by HF Full (0.16%). A flag identifies an unusual score. If it comes from training on this public test set, it will not carry to HF DI (HF scores a private twin).
- **Position.** Eighteen public accuracy benchmarks available on the default roster predict HF Full. All 18 need a scored sample. In the original model selection the ridge fit beat a regression on their mean in leave-one-publisher-out validation (RMSE 3.89 versus 6.69). Since 4 December 2026 the shipped `full` calibration is a top-weighted refit of the same 18-feature ridge: training rows within the published top band (HF Full ≥ 70.86, the published leader's band) count up to three times as much. On 317 entries from 163 publishers its held-out RMSE is 3.80 [3.25, 4.35]. Top-band Kendall τ-b is 0.52 [0.11, 1.00] for the 7 entries in that band. Brackets on these diagnostics are 95% publisher-bootstrap intervals. Several features correlate, so the fitted coefficients are unsuitable as training priorities.
- **What the top-weighted calibration changes.** (1) It up-weights the top band, and its anchor is derived from the published leader. (2) In a frozen comparison against the previous unweighted fit it reduced point error near the top, but the ordering of the top band did not improve. (3) It costs a little in the lower bands: about +0.03 RMSE overall and up to +0.19 in one decile. (4) On 6 top rows the fit had not seen, mean absolute error fell from 0.62 to 0.42, and the interval for that change spans zero. Treat estimates near the top as directional. The previous calibration (`refs/hf-calibration.json` SHA-256 `7e4f51da8bb3323ea1996d74a95c54de663970fee3dc5ac1ba96375c72a3df23`) is in the repository history.
- **Intervals and ranks.** The Full range combines the 95th percentile of absolute held-out error (7.97 points) with an approximate 1.96-SE sampling margin across independent benchmarks. To avoid a false zero at singleton or unanimous samples, sampling uncertainty uses at least `50 / sqrt(n)` raw percentage points before chance correction. Predictions have been validated on published public vectors. Empirical coverage on yardstick samples is unknown. The rank range inserts the score limits among all pinned Full scores, including endpoints tied at an equal score. HF also publishes tie groups with a 0.9-point threshold.

### Where the HF surrogate tracks private scores

In the 4 December replay, GPQA Diamond and MMLU-Pro had the strongest positive rank agreement among benchmarks with at least four matched top-band models. VAST had the largest private-score error, and PhishNChips often reversed the order. Treat these as diagnostic results from the matched models. [HF Decision Index score snapshot](https://huggingface.co/spaces/multimodalart/jev-decision-index/blob/979dc721e2d52a5f7005739304116c199c5c7b73/data/index.json)

| Benchmark | Matched models in top band | Private-score RMSE, HF points | Rank agreement, Kendall τ-b |
|---|---:|---:|---:|
| GPQA Diamond | 6 | 3.34 | +0.60 |
| MMLU-Pro | 5 | 4.07 | +0.60 |
| MuSR | 3 | 1.01 | +0.33 |
| VAST | 4 | 11.96 | −0.33 |
| PhishNChips | 5 | 7.25 | −0.80 |
| POP909-CL | 4 | 5.54 | 0.00 |
| Home appliance simulator | 4 | 5.44 | +0.33 |

The top band is the 11 models within three Full points of the published leader. Coverage varies by task. RMSE compares the surrogate's private-score estimate with the published private-test score. Positive Kendall τ-b means the surrogate more often preserves model order. The calculation uses archived observations. Exact native validation on the current scorer is pending, and the small samples make fine differences hard to interpret.

If you are choosing between revisions, start with the kit's paired family results, including the sample counts and uncertainty. Compare on the same setup. Give particular weight to a fresh check when VAST or PhishNChips drives the apparent gain. The kit's Full and JevBench rank ranges are directional. The family results leave AA DI placement unresolved. [Miner Kit direction report](#direction-report)

In Window 2 Draw 1, 39 entries had both a held-out preview and an official score. Their rank correlation (Spearman) was 0.13. The serving setup could be verified for none of the 39. Neither entry added in the final results had a Kit or held-out preview matched to its exact revision, so final-order predictiveness remains unknown.

We checked both Previews against the [corrected Window 3 results](https://reax.co/releases/w3-2026-12-10-corrected/results.json). By the 9 December 08:00 UTC readiness deadline, 53 of the 104 scored entries, from 22 holders, had both Preview scores on their exact revisions. We took the highest-ranked matched entry per holder and compared the top ten. Kit Preview and held-out Preview each ordered 29 of 45 Draw 1 pairs correctly. Among the 12 pairs separated by at least 0.50 official points, Kit got 8 right and held-out got 10. The paired 95% holder-bootstrap interval for that difference spans −100 to +89 percentage points.

One more entry had both Previews before the first results became public. Including it changes which entries represent the top ten holders. Kit then ordered 30 of 45 Draw 1 pairs correctly and held-out ordered 25. Both got 9 of the 12 pairs with gaps of at least 0.50 points right.

Six of ten corrected Draw 2 finalists had both Previews by the readiness deadline, including two of the three podium entries. Only one of the three podium pairs could be checked. Held-out Preview ordered it correctly and Kit Preview reversed it. The HF Decision Index order of these entries remains unknown.

### References and offline use

The kit verifies the SHA-256 of each reference download on every read and caches it under `${XDG_CACHE_HOME:-~/.cache}/reax-yardstick/`. A mismatch stops the command. The default HF DI reference is the 4 December 2026 score snapshot from the public Space `multimodalart/jev-decision-index`. REAX 1.4 leads with 74.78 Full and serves as both the leader and the REAX 1.4 comparison. The report uses its published public skills, private tests and combined components where available. The earlier REAX 1.4 Public (0.3) run can be added with `reax_index` for comparison across editions. No endorsement is implied. [Pinned HF index](https://huggingface.co/spaces/multimodalart/jev-decision-index/blob/979dc721e2d52a5f7005739304116c199c5c7b73/data/index.json) · [REAX 1.4 model card](https://huggingface.co/decisionmodels/REAX-1.4) · [Pinned REAX public run](https://huggingface.co/datasets/decisionmodels/REAX-1.4-decision-index/blob/2dcfac7b6778593807be40bcfb35b9778dc38d84/runs/reax14-public-0.3-20261126/index.json)

**Companion tables.** [`refs/hf-kit-reference.csv`](refs/hf-kit-reference.csv) lists, per benchmark, Karpo's public and private-test points from the earlier HF DI 0.4.1 snapshot, REAX 1.4's public points (published 0.3 run) and, where published, the REAX 1.4 private-test points (HF DI 0.4.1), all in HF points (0–100). Columns name their edition; a blank value is unavailable, not zero, and private-test and combined values stay in separate columns. [Notes and sources](refs/HF-KIT-REFERENCE.md). [`refs/family-setups.csv`](refs/family-setups.csv) lists the official serving route for each setup. The current table marks native routes without verified parity as unavailable. Use the same verified setup for each member of a paired comparison. [Table](refs/FAMILY-SETUPS.md)

Pass `--refs refs.json` to add explicit references or read local copies. Paths are relative to that file. Omit `hf_index` and `reax_index` to use the verified downloads. `hf_engines` selects extra entries by exact engine ID. Custom benchmark values use HF points and require a source.

```json
{
  "schema_version": 1,
  "hf_index": "hf-index.json",
  "reax_index": "reax14-public-index.json",
  "hf_engines": ["sieve-31b-v3"],
  "references": []
}
```

A self-contained `leaderboard` override provides `source`, `entries` (id, name, full) and `top_benchmarks` (benchmark ID to score fields for the highest Full entry). The schema version 1 keys `public` and `private` carry public skill and the combined component, respectively. Supply the optional `private_test` for the separate private result. The output exposes the combined estimate as `expected_combined`, with `expected_private` retained as an alias. In this mode the file supplies all references, and no downloads occur. The offline fixture shows the format. [Synthetic references](tests/fixtures/direction-refs.json)

The shipped `refs/crossindex.json` contains the JevBench open capability fit for dense models with 25–32 billion total parameters and HF Public ≥65. Schema version 2 permits only `jevbench` under `models`. Supply `--params-b` and `--architecture dense|moe` to describe your model. Omitting either leaves its JevBench position unestimated. Size alone cannot establish density.

The 18 public skills also predict HF Public in a separate publisher-held-out fit. The lower end of its estimated interval must reach 65 to establish eligibility. The published-score illustration uses the model's actual published HF Public for that gate. Once eligible, the HF **Full** estimate enters the comparable cohort's affine fit (17 models, 16 providers, leave-provider-out RMSE 2.59, 95% provider-bootstrap interval [1.80, 3.30]). The kit maps both ends of the Full interval and adds the signed 2.5% and 97.5% held-provider residuals. Displayed JevBench scores and bounds are clipped to [0, 100]. The gap can be negative. Ordinal placement uses the eligible open capability board and assumes the cost and latency caps are met. Coverage on future kit runs is unvalidated.

AA DI lists When2Call, HLE and O*NET among its components; this kit measures those three families (PV-W2C, PV-HLE, PV-ONET); its other components are not covered here.

### Optional private-style dev set

Add `PV-OWN` to the family list to run the public v5.1 dev set in this checkout. Install NumPy for this option and put the repository's `src` directory on `PYTHONPATH`. From the yardstick directory:

```bash
PYTHONPATH=../../src python3 -m reax_yardstick run --model org/model@revision --engine-url http://127.0.0.1:8000 \
    --families PV-W2C,PV-OWN --out own-check
python3 -m reax_yardstick direction --out own-check
```

PV-OWN has weight zero in the composite. Each question uses the v5.1 renderer, including position codes and the extra IDK option when applicable. The yardstick reads code log-likelihoods, applies the v5 temperature and maps probabilities back to the original option keys. This is a local causal readout. The report shows the reference scorer's raw T (180 items) and N (120 items) with SEs from 400 fixed-seed item bootstraps stratified by task type. Partial runs show coverage only. All 300 dev items are public; 99 carry the dev set's formal freshness flag. Do not train on these items. [Dev set and sources](../../eval-v5/devset-v1/DEV-CARD.md) · [Format and scoring](../../eval-v5/devset-v1/FORMAT.md)

### Reproducing a result

Both JSON reports record the acquisition kit commit, engine name and version, dtype, maximum model length, Python version, GPU names/UUIDs/drivers and hashes of the loaded and scored item sets. Managed vLLM records its launch settings. For an external server, `--engine-version`, `--dtype` and `--max-model-len` record known settings. Otherwise the kit queries `/version` and `/v1/models` for the available metadata. GPU discovery reports local host inventory on a loopback connection. Remote or undiscoverable hardware is `unknown`. Rescoring preserves acquisition metadata. A resume with different observed settings records each configuration. Older runs report unknown acquisition fields.

To reproduce the published-score calibration, flag audit and examples with Python 3.10+ and the pinned inputs, run the following from the kit directory.

```bash
python3 calibration/fit_direction.py --table hfdi-detail-table.csv --index hf-index.json --audit-dir audit
python3 calibration/published_example.py --index hf-index.json --reax-index reax14-public-index.json --architecture dense --out example
python3 calibration/published_example.py --model karpo-decision-31b --index hf-index.json --reax-index reax14-public-index.json --architecture dense --out example-karpo
```

Here `hf-index.json` is the 21 November 2026 snapshot (revision `43c7f9b7`, SHA-256 `f13d6558…`) used for calibration. To generate a report for Karpo against the 4 December 2026 snapshot (revision `979dc721`, SHA-256 `2d369db9…`), run these commands from the kit directory.

```bash
curl -fL 'https://huggingface.co/spaces/multimodalart/jev-decision-index/resolve/979dc721e2d52a5f7005739304116c199c5c7b73/data/index.json' -o hf-index-20261204.json
curl -fL 'https://huggingface.co/datasets/decisionmodels/REAX-1.4-decision-index/resolve/2dcfac7b6778593807be40bcfb35b9778dc38d84/runs/reax14-public-0.3-20261126/index.json' -o reax14-public-index.json
python3 calibration/published_example.py --model karpo-decision-31b --index hf-index-20261204.json --reax-index reax14-public-index.json --architecture dense --out example-karpo-20261204
```

The example runner verifies both input hashes and names the HF snapshot date and revision in its report. Select a model ID present in the chosen snapshot.

## Separate public development roster

The [TUNE development panel](tune/README.md) provides IDs and hashes for 10,484 requests from 43 benchmarks
and a verifier for your local copy of the upstream suite. Use it for evaluation under the original source terms.
Its items are outside the preview composite.

## Same scoring as the preview

The readout code is the preview's, ported line by line:

* System prompt, user message renderers (`render_prompt` for `PV-HF`, `render_prompt_aa` for the other three) and
  the score-rubric handling are the preview's.
* The fast next-token label readout is the preview's: chat template through vLLM `/tokenize`, label-prefix trie,
  `logprob_token_ids`, softmax over label log-likelihoods, first label wins a tie.
* The kit uses the preview's item and family scoring. `question_correct`, `item_score` and
  `family_summary` are byte-identical (`tests/test_kit.py` pins their hashes). An item scores the share of its
  questions answered right. A yes/no question counts as yes when p ≥ 0.5. A family score is the mean over items (0-100), with an SE
  clustered by item. The composite is the weighted mean, and its SE treats the families as independent.
  If a contributing family has unknown SE (for example, only one scored item), the kit reports
  `composite_se: null`. A known composite mean remains available.

We checked this. The preview pipeline and the yardstick read the same mock model on all 5,232 items. Every answer,
every item score, every family mean and SE and the composite came out identical.

Differences in the code path, none of which changes a score:

1. The preview runs each family through its pool client in a subprocess, with receipts and cost accounting. The yardstick runs
   the same per-item readout in a thread pool, with a resumable journal.
2. If any item errors, the preview stops and gives no score. The yardstick scores the items that answered, counts the
   errors, and reports `complete: false` (exit code 3). Completeness requires a scored result for every selected
   item in all four preview families and an answer for each selected optional dev item. Empty answer maps count as
   unscorable. Coverage reports how many items the scorer excluded as unscorable, including unanswered requests.
   `--retry-errors` retries errors and empty responses, including those marked successful in older journals.
3. The preview draws about 1,000 items per week; the yardstick uses all items (or `--limit`).
4. Items come through loaders with hash checks instead of frozen copies, so the content is the same by construction.
5. Your vLLM version and GPU are your own. Log-probabilities can differ slightly across vLLM versions and GPUs, so small
   differences from a preview on our hardware are normal.

Not in the yardstick: the preview's comparison of your entry with its parents on the same items. To get it, run the
yardstick on each parent and compare family by family.

## Tests (CPU, no model)

```bash
python3 -m unittest discover -s tests -v
```

The tests check item hashes and both loaders (with synthetic upstream rows), pin the scoring code, and run end to end
against a mock vLLM server (`tests/mock_server.py`), including a resume.

## Licence

Our code is under Apache-2.0 ([LICENSE](LICENSE)). The items keep their own licences and terms: [THIRD-PARTY.md](THIRD-PARTY.md).

## Diagnostics

The `diagnostics` object in `yardstick.json` and `direction.json`, and the Diagnostics section of
`direction.md`, are report-only. Calibration and coverage use the original requests. Run
`python3 -m reax_yardstick direction --out RUN` after measuring to generate the direction reports.

- **Option order.** Add `--symmetry 20` to a normal `run` command to re-ask up to 20 loaded items per
  family. The default is off. A fixed seed selects items and shuffles each question. Opaque letter
  codes can be reassigned to the shuffled descriptions. Semantic keys and score levels retain
  their meaning. Questions with explicit positional descriptions such as “both of the above” stay
  in their original order and are excluded from paired statistics. The public v5 dev set uses its native renderer and positional codes. The kit maps
  probe answers back to the original options and reports the share of changed decisions and mean total
  variation (half the sum of absolute probability differences). Both are question-weighted with
  standard errors clustered by paired item. One paired item gives an unavailable SE. Check paired
  versus sampled counts. Extra model calls are journaled under `RUN/symmetry/`; repeats and
  `score` reuse this journal. Run both passes with the same model and serving settings.
- **Calibration.** Each labeled question with a probability vector contributes once. ECE uses
  15 equal-width top-confidence bins. Brier is the sum of squared errors across all classes, averaged
  across questions (0–2). The signed gap is mean confidence minus accuracy. Positive means
  overconfidence. Mean top probability on wrong answers shows confidence when a mistake occurs.
  JevBench Capability averages Intelligence and Calibration. Its public methodology describes
  versioned normalization and equating without a complete formula. The kit reports ECE and Brier
  on their own scales. [JevBench methodology](https://benchmarkheaven.com/jev-models/methodology)
- **Coverage.** Option counts include every loaded question. Token counts use the served chat
  template via the existing `/tokenize` call, including the generation prompt. The report shows
  how many lengths were observed and flags a served context limit below the longest measured prompt.
  Legacy journals can lack token counts. Explicit truncation, context overflow, unsupported
  requests, refusals and other errors are counted once per original request. A one-token completion
  ending at its generation limit is normal for this readout. Unreported server-side truncation is
  unobservable. HF DI counts abstention and unanswered requests as wrong. The full-denominator
  diagnostic averages item accuracy over all selected requests, including missing and unloaded
  items at zero. It applies no HF benchmark weighting or chance correction.
- **Serving identity.** For an external server, supply its known `--dtype`, `--weight-quantization`
  and `--max-model-len`. Managed runs inspect the staged weight configuration. The report flags a
  known dtype different from BF16 or a below-eight-bit format in weight metadata or the served model
  name. A model-name hint is labeled as such. Old or undisclosed formats can remain unknown.
