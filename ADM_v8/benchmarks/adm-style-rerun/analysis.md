# ADM-style verification

ConceptStream’s Python modules, experiments, and test helpers use ADM_v7-style camelCase names and explicit procedural control flow. Compatibility aliases keep the earlier public Python names available. The command-line options and JSON schemas continue to use their documented names.

The clean index rebuild scanned 13,949,064 source relationships. Its 2,088,643 stored edges and 9,279 sense assignments matched the original row for row. Name, exclusion, scope, and representative posting tables also matched. The package built successfully and all 23 unit tests passed. [Index parity](index-parity.json) · [Rebuild manifest](index-build.json)

The 80 independent validation replays reproduced all original event digests and metrics across both alignments and both chunk sizes. The independent dense implementation recalculated all 148 noisy-stream scores using the rebuilt Probase index. The maximum difference was `3.33e-16`, and every threshold decision agreed. [Aligned replays](../validation-aligned/summary.json) · [Shifted replays](../validation-offset/summary.json) · [Equation audit](equation-audit.json)

## Experiment parity

| Workflow | Result |
| --- | --- |
| Four drift traces | Event logs matched byte for byte |
| Overlapping windows | All 96 configurations matched |
| Combined window fusion | All 24 detector comparisons matched |
| Combined CLI and classification | Eight detection runs and 16 classification runs reproduced their original alerts, resets, predictions, and metrics |
| Pooled voting | Correct counts and tie counts agreed at both chunk sizes |
| Anytime replay | All 20 replays reproduced the detector scores and source alert decisions |

The timed anytime replay still showed a latency and delivery tradeoff. The table reports fresh measurements. Delivered misses and false alarms refer to alerts that reached the classifier, using the original 200-document matching window.

| Load | Replay | P95 prediction latency | Accuracy | Delivered misses | Delivered false alarms |
| --- | --- | ---: | ---: | ---: | ---: |
| Eight streams at 4 ms | Synchronous | 2,515 ms | 92.91% | 0 | 0 |
| Eight streams at 4 ms | Anytime | 615 ms | 85.68% | 8 | 4 |
| Shifted noisy at 1 ms | Synchronous | 6,777 ms | 91.60% | 0 | 0 |
| Shifted noisy at 1 ms | Anytime | 1,788 ms | 72.11% | 2 | 0 |
| Shifted noisy at 10 ms | Synchronous | 3.86 ms | 91.60% | 0 | 0 |
| Shifted noisy at 10 ms | Anytime | 5.83 ms | 91.40% | 0 | 0 |

At 4 ms, matched resets averaged 53.2 documents in the synchronous replay and 46 documents in the anytime replay. Those averages cover ten and two changes respectively. Both modes preserved all ten source detections. [Timed results and reset delays](anytime-comparison/results.json)
