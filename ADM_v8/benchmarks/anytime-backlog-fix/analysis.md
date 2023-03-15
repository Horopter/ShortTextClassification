# Anytime detector backlog rerun

The updated anytime replay delivered every drift alert on the tested streams. At 4 ms per document it recovered all eight missed deliveries and removed four late false alarms. At 1 ms per document it recovered both missed deliveries. Peak outstanding work at 1 ms fell from 1,025 to 145 jobs, and both alerts arrived before the end of the stream.

## Replay results

The 4 ms run pools the eight aligned and shifted stable, abrupt, recurring, and noisy streams. The shifted streams have a 13-document offset. The 1 ms and 10 ms runs use the shifted noisy stream. All runs used 25-document classification chunks and the same expected drift boundaries.

| Arrival interval | Replay | Prediction p95 (ms) | Accuracy | Delivered misses / false alarms | Undelivered alerts | Matched resets | Mean reset delay (documents / ms) | Peak outstanding jobs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4 ms | Prior anytime | 614.64 | 85.68% | 8 / 4 | 4 | 2 | 46.0 / 1,025.12 | 773 |
| 4 ms | Updated anytime | 4.20 | 92.43% | 0 / 0 | 0 | 10 | 56.3 / 230.87 | 77 |
| 4 ms | Synchronous rerun | 1,063.79 | 92.91% | 0 / 0 | 0 | 10 | 53.2 / 682.97 | — |
| 1 ms | Prior anytime | 1,787.89 | 72.11% | 2 / 0 | 2 | 0 | — | 1,025 |
| 1 ms | Updated anytime | 47.64 | 90.39% | 0 / 0 | 0 | 2 | 36.0 / 78.78 | 145 |
| 1 ms | Synchronous rerun | 5,034.71 | 91.60% | 0 / 0 | 0 | 2 | 24.0 / 2,607.23 | — |
| 10 ms | Prior anytime | 5.83 | 91.40% | 0 / 0 | 0 | 2 | 25.5 / 268.15 | 17 |
| 10 ms | Updated anytime | 5.40 | 91.53% | 0 / 0 | 0 | 2 | 24.5 / 257.47 | 8 |
| 10 ms | Synchronous rerun | 3.49 | 91.60% | 0 / 0 | 0 | 2 | 24.0 / 245.39 | — |

Reset delay starts at the true drift boundary and averages only matched resets. The prior 4 ms mean covers two matches and the new one covers ten. At 1 ms the two resets took effect 46 and 26 documents after their boundaries, with 22 and 2 documents of delay beyond the detector's source positions. Peak outstanding jobs includes work the worker finished before the replay thread collected it. A burst still queued work at 1 ms, and the queue drained in time for both resets.

## Implementation and verification

- The worker updates a rolling matrix of document dot products as each document arrives. Expressing each arithmetic centroid as coefficients on its member documents lets the worker reuse those products for both clustering and the paper's directed drift score. The reference sparse fit resolves close assignment ties and verifies candidate alerts. The background replay still processes every eligible pair in source order.
- The replay caches up to 512 encoded texts. Probase also uses bounded posting counts to start sense-similarity joins with the shorter list when the counts distinguish them. This reduces stalls when concepts appear for the first time.
- The 25- and 100-document detectors still use stride 1, the inclusive 0.8 threshold, and a single 100-document cooldown. The rerun verified 25,676 individual window checks per mode. The largest absolute score difference from the synchronous reference was \(1.89 \times 10^{-15}\). Every emitted and suppressed alert matched exactly. The synchronous replay also reproduced all archived source scores and prediction events after excluding timing fields.
- The input and truth hashes and replay settings matched the archived run. The local Probase index metadata matched apart from recorded free disk space. All 24 unit tests passed, including coverage for empty windows, the exact threshold, sparse fallback, and reset models.

The full per-stream metrics and score audit are in [results.json](results.json). The previous anytime results are in the [ADM-style rerun results](../adm-style-rerun/anytime-comparison/results.json).
