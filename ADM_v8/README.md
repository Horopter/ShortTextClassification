# ADM v8 · ConceptStream 🌊

**ConceptStream is a local Python implementation of concept-based short-text stream classification and topic drift detection.** It converts each short text to a sparse Probase vector, predicts from an ensemble of recent chunk models, and updates the ensemble as labeled records arrive. You can run the paper-style adjacent-chunk detector, combine two stride-1 window sizes, or let the combined detector work in the background while predictions continue.

This directory is the eighth iteration in the ShortTextClassification repository. It uses the concepts, classification equations, and directed drift score described by Li et al. in *Concept-Based Short Text Stream Classification with Topic Drifting Detection* (ICDM 2016). The Python implementation has independent synthetic streams with known change points. The paper supplies the algorithmic reference. [ICDM paper](https://doi.org/10.1109/ICDM.2016.0128)

## Contents

- [Choose a replay mode](#choose-a-replay-mode)
- [Install and build the local index](#install-and-build-the-local-index)
- [Replay the shifted noisy stream](#replay-the-shifted-noisy-stream)
- [Use combined alerts during classification](#use-combined-alerts-during-classification)
- [Anytime replay](#anytime-replay)
- [Bring your own text](#bring-your-own-text)
- [How the model works](#how-the-model-works)
- [Rerun and interpret the experiments](#rerun-and-interpret-the-experiments)
- [Results](#results)
- [Repository map](#repository-map)
- [Troubleshooting](#troubleshooting)

## Choose a replay mode

| Command | Model and drift behavior | What it measures |
| --- | --- | --- |
| `run` | Predict with the current ensemble, then fit ordinary chunks and compare consecutive chunk models. | Paper-style classification and drift at fixed chunk boundaries. |
| `detect --combined` | Compare back-to-back window pairs of 25 and 100 documents at stride 1. Deduplicate alerts across the two sizes. | Detector behavior on its own, including the window that produced each alert. |
| `run --combined-drift` | Predict each document, then feed it to the detector. A qualifying alert resets the ensemble to the triggering window model. | Classification with synchronous combined drift resets. |
| `run --combined-drift --anytime` | Predict from the last completed ensemble while a sequenced background worker scores both detector windows. Apply completed alerts before the next prediction that can use them. | Trade-off between prediction latency and when a drift reset reaches the classifier. |
| `validate` | Generate and replay stable, abrupt, recurring, and noisy streams at selected chunk sizes. | Repeatability across chunk sizes and topic-boundary positions. |

All modes run on one machine with Python, NumPy, SciPy, Matplotlib, and SQLite. There is no Spark cluster to configure. The offline graph import is the main disk and setup cost. In the measured scoped build, the `isa_core.sql` dump was about 2.4 GB, the SQLite index was 313 MB, and the import took about two minutes with a peak resident size around 362 MB. Those figures describe the supplied dumps and the 12-term benchmark lookup scope. [Index rebuild manifest](benchmarks/adm-style-rerun/index-build.json)

## Install and build the local index

### 1. Install the package

Use Python 3.11 or later. The commands below assume a Unix shell and start at the repository root.

```sh
cd ADM_v8
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
python -m conceptstream --help
```

The test suite creates small SQL fixtures in temporary directories. You can run those tests before acquiring the full graph. The installed `conceptstream` command is equivalent to `python -m conceptstream`.

### 2. Point the CLI at the Probase dumps

The graph import takes the relationship dump `isa_core.sql` and the exclusion dump `stop_concept.sql`. Use the copies you already have, or set the variables below to your local copies of those two exports. [Source file hashes and index metadata](benchmarks/adm-style-rerun/index-build.json)

```sh
PROBASE_ISA=/absolute/path/to/isa_core.sql
PROBASE_STOP=/absolute/path/to/stop_concept.sql

python -m conceptstream audit --isa "$PROBASE_ISA" --stop "$PROBASE_STOP"
```

The audit samples relationship rows and reads the exclusion list. By default the importer looks for both SQL files in the current directory. The explicit options allow you to keep the dumps wherever you store the data.

### 3. Build the benchmark index once

```sh
mkdir -p local
python -m conceptstream build-index \
  --isa "$PROBASE_ISA" \
  --stop "$PROBASE_STOP" \
  --vocabulary benchmarks/validation-offset/noisy/vocabulary.txt \
  --output local/probase.sqlite
```

The vocabulary has one normalized lookup term per line. A scoped index recognizes those terms while retaining relationship information needed to construct their concept supports and sense map. For a different corpus, supply a vocabulary that covers its expected lookup terms. Omit `--vocabulary` to build the full graph and allow lookup over all imported terms. The full-graph build will need more disk and build time than the measured scoped build.

The importer publishes a new SQLite file when the build finishes. If you already have the compatible benchmark index, point `--index` at that file. Commands that create run directories expect fresh output paths so a new experiment cannot overwrite a previous one.

## Replay the shifted noisy stream

The bundled shifted noisy stream contains 1,513 labeled texts. It changes from produce to devices at index 513 and back to produce at 1013. The 13-document prelude puts both boundaries inside ordinary 25- and 100-document chunks. The underlying 500-document segments include 5% off-topic records.

Set the input paths once for the next examples.

```sh
INDEX=local/probase.sqlite
STREAM=benchmarks/validation-offset/noisy
```

Start with the paper-style replay and save the center comparisons for inspection.

```sh
python -m conceptstream run \
  --index "$INDEX" \
  --input "$STREAM/records.jsonl" \
  --truth "$STREAM/truth.json" \
  --chunk-size 25 \
  --trace-drift \
  --output runs/shifted-noisy-paper
```

Then run drift detection by itself.

```sh
python -m conceptstream detect --combined \
  --index "$INDEX" \
  --input "$STREAM/records.jsonl" \
  --truth "$STREAM/truth.json" \
  --output runs/shifted-noisy-detector
```

A 25-document pair produces its first possible check at index 49. A 100-document pair starts at 199. After warmup, each size compares its current window with the immediately preceding window of the same size. Those two windows are disjoint within that check. They each slide forward by one document for the next check.

A score of `0.8` qualifies. An emitted alert starts a 100-document cooldown shared by the two window sizes. Candidates up to 99 documents later are suppressed, and the next candidate at least 100 documents later can emit. Suppression leaves the cooldown clock at the previous emission. The 25-document alert wins if both sizes qualify at the same index. [Combined detector analysis](benchmarks/combined-overlap/analysis.md)

## Use combined alerts during classification

```sh
python -m conceptstream run --combined-drift \
  --index "$INDEX" \
  --input "$STREAM/records.jsonl" \
  --truth "$STREAM/truth.json" \
  --chunk-size 25 \
  --output runs/shifted-noisy-combined
```

The two detector sizes are fixed. In this example, `--chunk-size 25` controls the ordinary classification training cadence. It can be changed independently.

1. Predict the incoming record with the models and past-label counts already available.
2. Reveal its label and submit the encoded record to the detector.
3. On an emitted alert, clear the ensemble and retain the fitted model from the winning window. Restart the fallback label counts from that window.
4. Discard the ordinary training examples pending at the reset. Resume training on subsequent examples at the original classification chunk boundaries.

This sequencing lets an emitted alert affect the next eligible prediction without letting the triggering label influence its own prediction. Use `--keep-history` to see the same detector decisions while retaining the rolling ensemble. [Classification replay results](benchmarks/combined-classification/analysis.md)

## Anytime replay

Add `--anytime` to give the combined detector a single ordered background worker. The classifier keeps predicting with the last completed ensemble and checks for finished detector work before each prediction. The worker scores both sizes at every eligible position. The 0.8 threshold, the 100-document cooldown, and the fitted model used on reset follow the same rules as synchronous replay.

```sh
python -m conceptstream run --combined-drift --anytime \
  --index "$INDEX" \
  --input "$STREAM/records.jsonl" \
  --truth "$STREAM/truth.json" \
  --chunk-size 25 --arrival-ms 4 \
  --output runs/shifted-noisy-anytime
```

Use `--arrival-ms` to schedule records against a common clock. Run the same command without `--anytime` and with a different output path for a synchronous timing comparison. Omitting the arrival interval lets the replay consume records as quickly as the pipeline can process them.

### What kept the original worker busy

Each overlapping window used to rebuild its sparse matrix and repeat dot-product work already done for its neighbors. The worker could fall hundreds of documents behind even when it emitted the correct alerts at their source positions. Overlapping windows carry mostly the same documents, so the updated worker keeps a rolling matrix of document dot products. A center is still a mean of its member vectors. Expressing that mean as coefficients on the documents makes the same dot products available to both the clustering and drift calculations.

The worker uses the reference fit for close assignment ties and verifies alerts and close threshold decisions with the reference score. It falls back to sparse fitting for very wide feature spaces or signed custom vectors. The foreground replay caches recent deterministic text encodings, and the SQLite similarity query uses bounded posting counts to start from the shorter list when the counts differ. Ordinary classification chunk fitting stays in the foreground.

### How to read source and delivery times

A detector event has a **source index** where its current window ends. The replay records a **delivery index** when it consumes the completed event. These indices can differ in anytime mode. A reset records the model source, the index where the reset was applied, and relative clock times. The clock starts with the replay. An alert whose source was timely can still miss the delivery window if the background worker falls behind.

At end of input the worker finishes the remaining stride-1 checks. Alerts that complete too late to be applied during replay are recorded as undelivered. Prediction latency starts at each scheduled arrival and ends when its prediction is available. It includes queueing in the replay; it is broader than the time spent in the predictor function. Peak outstanding jobs counts submitted work that the replay has yet to collect, including finished work still in the queue. [Backlog analysis and full timing results](benchmarks/anytime-backlog-fix/analysis.md)

## Bring your own text

Use UTF-8 JSON Lines in stream order. Each record carries a unique nonempty string ID, a text string, and one nonempty string class label. An input file can contain empty text; that record will have no features and still occupies a document position.

```jsonl
{"id":"sample-001","text":"orchard apple mango","label":"produce"}
{"id":"sample-002","text":"compare phone models","label":"devices"}
```

If you know the actual drift points, supply their positions in increasing order as zero-based indices of the first records under the new topic. The truth file is used for evaluation. The classifier sees labels according to the replay mode.

```json
{"boundaries":[513,1013]}
```

Omit `--truth` to run without annotated change points. Feature coverage, classification accuracy, and detector events still appear in the outputs. Drift misses, false alarms, and matched delay require truth. For exploratory data work, generate a new stream with `generate stable|abrupt|recurring|noisy`; choose one scenario per invocation. Set `--period`, `--noise`, `--seed`, and `--offset` to reproduce a particular configuration.

## How the model works

### Text and concepts 🔎

1. **Normalize and segment text.** Normalize Unicode, use Python word and sentence rules, and scan each segment right to left with Backward Maximum Matching. Known phrases can contain stop words. Standalone lexical stop words are skipped. Probase frequency resolves whether a matched term functions as a concept or an entity.
2. **Select senses.** Group an entity's candidate concepts by sense. Use base-2 entropy as an ambiguity test. When a term is ambiguous, score candidate senses with their prior mass and similarity to unambiguous context. With no useful context, fall back to the highest prior.
3. **Make a sparse vector.** A coordinate is a `(sense, concept)` pair. Entity weights are conditional concept probabilities from Probase. Each literal recognized concept contributes one. The resulting vector retains the distinction between the same concept under different senses.
4. **Handle missing features.** Rows with zero vector norm are excluded from cluster fitting. A prediction without usable center votes falls back to the majority of labels observed so far. A drift comparison without centers on either side records an unavailable score.

### Chunk models and prediction 🧠

The first chunk warms up the ensemble. To train a chunk, sample one seed for each represented class using the seeded random generator, assign each usable row to the closest center by cosine, and update centers by arithmetic means. During training a vacant center may still attract a later assignment. The final model keeps nonempty centers and labels them by majority membership, with the seed label breaking a tie when it is among the leaders.

For prediction, each retained model ranks its centers using Equation 2. The closest available centers each get an equal vote inside that model. Then add the per-class distributions across models with equal model weights, following Equation 1. By default the classifier uses up to five neighbors per model and ten recent models. The pooled-neighbor option in `report` measures a separate voting interpretation on saved prediction events.

### Directed drift score 📐

For each current center, find the maximum Equation 2 cosine with any previous center. The drift score is one minus the mean of those maxima. Every current center gets equal weight in that mean. The current-to-previous order matters because the score looks for earlier matches for today's centers. Both norms include all coordinates of their respective vectors, including coordinates absent from the other center.

Consider orthogonal topic centers A and B. Comparing an A-only previous chunk to a current chunk containing both A and B gives best matches of 1 and 0, hence drift score 0.5. The next B-only chunk finds a B center in the mixed chunk and scores 0. The clean A-to-B comparison would score 1. This is why a mixed chunk can hide a real topic change at a threshold of 0.8.

`--trace-drift` records the full cosine matrix as `center_cosines` and the row maxima as `best_cosines`. The shifted noisy case was checked against an independent dense calculation. All 148 traced scores across the four noisy replays agreed within roughly 3.4 × 10⁻¹⁶. [Shifted-boundary analysis and equation audit](benchmarks/drift-trace/analysis.md)

### Python choices for details left open in the paper

| Area | ADM v8 implementation |
| --- | --- |
| Tokenization and matching | Unicode-aware Python rules, a fixed lexical stop list, and frequency-based Probase role selection. |
| Sense representatives | Process concepts by frequency and compare normalized entity distributions. The default grouping cosine floor is `0.65`. |
| Sense ambiguity | Use a default cutoff of `0.5` bits. Multiply the sense prior mass by cosine evidence from unambiguous terms. |
| Duplicate graph rows | Normalize term strings, keep the maximum stored counts for duplicate edges, and preserve source denominators used for typicality. |
| Seeds and ties | Seed one center per represented label. Use deterministic order and seeded randomness for repeatable fitting. |
| Ensemble | Use equal model weights, normalized within-model votes, and a bounded history. Reset by default after a qualifying alert. |
| Validation | Generate independent labeled streams. The benchmark uses a 500-document segment period, seed 42, and offsets 0 and 13. |

The combined detector and timed background replay are extensions to the adjacent-chunk algorithm. The former changes where window comparisons occur. The latter changes when the classifier receives a finished alert.

### Where this came from in ADM v7

ADM v7 trained file-based chunk models and reused intermediate word bags, representations, and trained models. Its anytime test path checked a wall-clock budget while reading a test chunk and could stop processing the remaining input. ADM v8 takes the same practical interest in prediction time into an ordered replay, where the latest completed ensemble can serve a prediction and all detector windows still run. It also keeps the direct procedural flow and camelCase helper names used in ADM v7. [ADM v7 classifier](../ADM_v7/src/TextClassifier.py) · [ADM v7 budgeted word bag](../ADM_v7/src/AnyWordBag.py)

## Rerun and interpret the experiments

### Generate the baseline matrix

```sh
python -m conceptstream validate \
  --index "$INDEX" --output runs/validation-aligned --repeats 5

python -m conceptstream validate \
  --index "$INDEX" --output runs/validation-offset --offset 13 --repeats 5
```

These commands cover the four scenarios at both 25- and 100-document chunk sizes. The stable scenarios measure alerts when there is no planted change. Abrupt changes once. Recurring changes away from the first topic and then returns. Noisy uses the recurring sequence with 25 off-topic examples per 500-record segment. Five repeats at each alignment provide 80 replays across the full matrix.

### Reproduce the overlapping and combined experiments

```sh
python -m experiments.compare_overlap \
  --index "$INDEX" --runs benchmarks \
  --output runs/overlap/recomputed.json

python -m experiments.combine_overlap \
  --runs benchmarks --overlap runs/overlap/recomputed.json \
  --output runs/combined/recomputed.json
```

The overlap driver refits each phase and confirms the disjoint results against the bundled drift-only event references before comparing rolling geometries and strides. The combination driver checks source hashes, merges the two stride-1 alert lists in index order, and applies the shared cooldown. The tracked references contain the generated input texts, truth, vocabularies, summary metrics, and the drift rows needed for verification.

### Rerun the anytime comparison

```sh
python -m experiments.compare_anytime \
  --runs benchmarks --index "$INDEX" \
  --output runs/anytime-recomputed
```

This script runs the synchronous and anytime modes at 4 ms on all eight saved streams and at 1 ms and 10 ms on the shifted noisy stream. It verifies each input hash, every eligible window position, the alert and cooldown decisions, and numerical agreement with the synchronous scores. It reports p50, p95, and p99 latency from individual predictions. Run it in isolation if you want timing that reflects this workload on your machine. Source-score and alert agreement are deterministic checks. Arrival lag and delivered reset timing depend on the machine's scheduling.

### Read the output files

| File | What it contains |
| --- | --- |
| `events.jsonl` | Prediction events, available model IDs, nearest-center votes, chunk updates, per-window drift checks, suppressed alerts, and resets. Timed runs include relative arrival, completion, and application times. |
| `metrics.json` | Feature coverage, incremental accuracy, per-chunk metrics, source drift matches, and, when timed, delivered drift matches and reset delay. |
| `manifest.json` | Software versions, model settings, the input and truth hashes, Probase metadata, and stage timings. |
| `accuracy.png` | Per-chunk and cumulative prediction accuracy when scored predictions exist. |

A drift boundary is matched to the first valid alert in its matching window, which ends at the next boundary or the configured document limit. The plain replay's default limit is twice the classification chunk size. The combined replay uses a default 200-document limit. A boundary without a match is a miss. An alert outside the matching windows is a false alarm. Reset-delay averages use only matched resets, so check the matched count when comparing them.

Re-score a saved log using the matching limit from its manifest. With an adjacent run manifest, `--compare-pooled` also reconstructs the alternate voting policy.

```sh
python -m conceptstream report \
  --events runs/shifted-noisy-paper/events.jsonl \
  --truth "$STREAM/truth.json" \
  --max-delay 50 --compare-pooled \
  --output runs/shifted-noisy-paper-report
```

## Results

### Why combine the window sizes?

On the shifted noisy stream, disjoint chunks of both sizes missed both changes. Across all shifted streams, each single stride-1 window size caught three of five changes. The combined detector caught all five, with zero false alarms, and reproduced those counts on the aligned streams. The combined mean source delay was 53.2 documents. Small windows picked up the noisy changes after 24 documents, while the 100-document window detected the abrupt shifted change after 98. [Overlap experiments](benchmarks/overlap-comparison/analysis.md) · [Combined alerts](benchmarks/combined-overlap/analysis.md)

Synchronous classification with combined resets raised pooled accuracy on all eight streams from **88.14% to 92.91%** for 25-document classification chunks and from **65.92% to 85.23%** for 100-document chunks. Both chunk sizes reached ten detections and no false alarms. The shifted noisy 25-document replay rose from 72.11% to 91.60%. [Classification results](benchmarks/combined-classification/analysis.md)

### What changed after fixing the anytime backlog?

| Arrival interval | Prediction p95, before → after | Accuracy, before → after | Delivered misses / false alarms, before → after | Mean matched reset delay, before → after |
| --- | ---: | ---: | ---: | ---: |
| 4 ms, eight streams | 614.64 → 4.20 ms | 85.68% → 92.43% | 8 / 4 → 0 / 0 | 1,025.12 → 230.87 ms |
| 1 ms, shifted noisy | 1,787.89 → 47.64 ms | 72.11% → 90.39% | 2 / 0 → 0 / 0 | No matched resets → 78.78 ms |
| 10 ms, shifted noisy | 5.83 → 5.40 ms | 91.40% → 91.53% | 0 / 0 → 0 / 0 | 268.15 → 257.47 ms |

The 4 ms delay averages cover two matches before the update and ten after it. The two 1 ms resets took effect 46 and 26 documents after their boundaries. The peak at that cadence went from 1,025 outstanding jobs to 145, and both alerts reached the classifier before the stream ended. At 10 ms, synchronous p95 was 3.49 ms and anytime p95 was 5.40 ms in this rerun.

The verification counted **25,676** eligible individual window checks per mode. The largest absolute score difference from synchronous replay was about **1.89 × 10⁻¹⁵**. Every emitted and suppressed alert agreed. Timed classification accuracy can differ because past updates and reset delivery affect the ensemble each prediction sees. [Full backlog report](benchmarks/anytime-backlog-fix/analysis.md) · [Machine-readable results](benchmarks/anytime-backlog-fix/results.json)

## Repository map

| Path | Responsibility |
| --- | --- |
| `conceptstream/text.py` | Tokenization, matching, sense choice, and document vectors. |
| `conceptstream/probase.py` | SQL dump audit, versioned SQLite index construction, and Probase lookups. |
| `conceptstream/model.py` | Equation 2, arithmetic-center fitting, Equation 1 voting, and fixed-chunk replay. |
| `conceptstream/detection.py` | Combined window geometry, alert order, and the shared cooldown. |
| `conceptstream/window.py` | Rolling dot products, centroid coefficients, and reference fallback for anytime detection. |
| `conceptstream/adaptive.py` | Online classification replay, async delivery, ensemble resets, and timing. |
| `conceptstream/validation.py` | Synthetic streams, truth matching, reports, and plotting. |
| `conceptstream/cli.py` and `pyproject.toml` | Command-line interface and packaging. |
| `tests/` | Unit and CLI-level regression tests, including drift direction, threshold behavior, resets, and rolling parity. |
| `experiments/` | Reusable overlap, alert combination, and timed replay drivers. |
| `benchmarks/` | Inputs, selected event rows, verification reports, and aggregate results. |
| `local/` and `runs/` | Ignored locations for locally built indexes and generated replay outputs. |

The benchmark archive also retains the [ADM-style rerun report](benchmarks/adm-style-rerun/analysis.md) and its historical orchestration script. The latter documents the original workspace procedure and refers to its local raw logs. The commands under [Rerun and interpret the experiments](#rerun-and-interpret-the-experiments) work with the references shipped here. The SQL dumps, publisher PDF, generated SQLite indexes, and bulk replay logs are local inputs or generated files.

## Troubleshooting

- **Missing SQLite index.** Confirm the path passed to `--index` points at a completed index. Build it once with the two dumps or reuse your existing compatible index.
- **Output path already exists.** Pick a fresh directory name for the next run. A report can be regenerated from the original event log independently.
- **Few texts have features.** Check `feature_coverage` and inspect the lookup vocabulary. A scoped index represents only the configured lookup terms. Rebuild it for the target corpus if those terms differ.
- **The output contains no drift score.** There must be enough records to fill a pair, and both models need at least one nonempty center. Inspect unavailable checks and feature coverage before interpreting a miss.
- **Accuracy and source scores reproduce, but timings differ.** Compare latency and reset timing on the same machine, arrival interval, index, and workload. Use the alert and score audit to verify detector correctness separately from the timing outcome.
- **Pooled report asks for a manifest.** Keep `manifest.json` next to the full prediction event log. The report reads the original neighbor count there. The bundled drift-only extracts are for detector verification.

The repository's [MIT license](../LICENSE) covers the code in this directory. Use the Probase data and reference paper under their respective terms.
