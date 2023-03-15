# Anytime classification replay

The timed experiment uses 25-document classification chunks, the same saved inputs and Probase index, and the same two detector window sizes. The eight stable, abrupt, recurring, and noisy streams run at one document every 4 milliseconds. The shifted noisy stream also runs at 1 and 10 milliseconds per document. Each timed process runs separately. The order of the two modes alternates across the eight-stream comparison.

Synchronous replay fits and scores both detector windows on the replay thread. Anytime replay submits the same labeled documents to a single background worker after predicting each document. The worker processes all checks in order at stride 1, with the paper’s score, a threshold of 0.8, and a 100-document cooldown. The experiment checks each score, emitted alert, and suppressed alert for equality between modes. It also checks the alerts against the prior combined detector run.

Prediction latency is measured from the scheduled arrival to the prediction, including time waiting behind earlier records. Resets take effect when the replay can apply the completed check. An alert that completes after the last prediction is recorded as undelivered. Delivered misses and false alarms use the positions where the alert reached the classifier, with the same 200-document limit in both modes. A late alert can only match the change in its original source interval. Reset delay starts at the planted boundary and ends when the ensemble is replaced. Averages include matched resets only.

## Results

| Load | Replay | P95 prediction latency | Accuracy | Delivered misses | Delivered false alarms | Mean matched reset delay |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| All eight streams at 4 ms | Synchronous | 2,871 ms | 92.91% | 0 of 10 | 0 | 53.2 documents, 1,414 ms |
| All eight streams at 4 ms | Anytime | 449 ms | 86.09% | 8 of 10 | 4 | 46 documents, 731 ms |
| Shifted noisy at 1 ms | Synchronous | 7,902 ms | 91.60% | 0 of 2 | 0 | 24 documents, 4,075 ms |
| Shifted noisy at 1 ms | Anytime | 2,603 ms | 72.11% | 2 of 2 | 0 | — |
| Shifted noisy at 10 ms | Synchronous | 69 ms | 91.60% | 0 of 2 | 0 | 24 documents, 315 ms |
| Shifted noisy at 10 ms | Anytime | 81 ms | 90.46% | 0 of 2 | 0 | 35.5 documents, 554 ms |

The detector produced identical scores in both modes. It detected all planted changes at their source positions with zero source false alarms. At 4 ms, anytime replay took four alerts too late to count for their original changes and drained four after the final prediction. Its detector queue reached 794 outstanding jobs. At 1 ms, both alerts were undelivered before input ended.

For the two changes matched by both modes at 4 ms, synchronous replay reset after a mean of 24 documents and 708 ms. Anytime replay reset after 46 documents and 731 ms. The table’s full-mode means cover different sets of changes.

## Reproduce

```sh
python3 -m experiments.compare_anytime --output runs/anytime-recheck
```

[Results and pooled latency percentiles](results.json) · [CLI documentation](../../README.md#anytime-replay)
