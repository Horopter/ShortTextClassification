# Classification replay with combined drift resets

The combined detector found all ten planted changes across the eight saved streams with zero false alarms. It emitted the same alerts and suppressed the same 24 repeats as the drift-only detector, at both classification chunk sizes. Every emitted alert reset the ensemble once.

## Accuracy and drift results

Accuracy is the share of all scored predictions that were correct in the named streams. The original and combined replay use the same classification chunk size and score exactly the same documents. The detector always uses 25- and 100-document window pairs at stride 1 in the combined runs.

| Streams | Classification chunk | Original accuracy | Combined accuracy | Original misses | Combined misses | False alarms, both modes | Original mean delay | Combined mean delay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned | 25 | 91.46% | 92.43% | 2 | 0 | 0 | 24 | 53.2 |
| Shifted | 25 | 84.85% | 93.40% | 5 | 0 | 0 | — | 53.2 |
| All eight | 25 | 88.14% | 92.91% | 7 | 0 | 0 | 24 | 53.2 |
| Aligned | 100 | 76.78% | 85.16% | 2 | 0 | 0 | 99 | 53.2 |
| Shifted | 100 | 55.16% | 85.31% | 5 | 0 | 0 | — | 53.2 |
| All eight | 100 | 65.92% | 85.23% | 7 | 0 | 0 | 99 | 53.2 |

Delay is measured in documents from each planted change to the first matching alert. The original replay detected three changes at each chunk size. The combined replay detected all ten, so the mean covers a larger set. For the three changes both 25-document replays detected, mean delay went from 24 to 23.3 documents. For the three changes both 100-document replays detected, it went from 99 to 72.7 documents.

In the shifted noisy stream, accuracy went from 72.11% to 91.60% with 25-document classification chunks, and from 36.52% to 66.60% with 100-document chunks. At both sizes the combined detector caught the two changes after 24 documents each. Both stable streams retained 100% accuracy and had zero alerts.

## Reset timing and verification

For each record, classification runs before the label reaches the combined detector. An emitted alert replaces the ensemble with the model fitted to the winning detector window. That model serves the next prediction. The replay drops the pending ordinary training batch through the alert. It then trains at the original classification chunk boundaries on records that arrived after the alert. The fallback label counts restart from the winning window.

Both detector sizes use the paper’s score and 0.8 threshold. The first qualifying alert starts a 100-document cooldown. Further alerts within that interval are logged as suppressed. For both replay modes, evaluation used the same 200-document alert matching limit. The checks matched every emitted and suppressed event against the saved combined detector results and verified that the next prediction used the reset model.

The [per-stream metrics](results.json) link back to the saved input digests and record the exact matched boundaries. See [the CLI command](../../README.md#use-combined-alerts-during-classification) for reproduction.
