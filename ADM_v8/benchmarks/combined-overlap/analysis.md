# Combining 25- and 100-document sliding pairs

At stride 1, the combined detector caught all five changes in the shifted streams. Each window size alone caught three. The aligned streams showed the same counts and delays. The stable streams produced zero alerts.

## Results per alignment

The table applies separately to the aligned streams and the streams shifted by 13 documents. Each alignment has five planted changes across the abrupt, recurring, and noisy streams.

| Detector | Detections | Misses | False alarms | Mean delay on detected changes | Raw alerts suppressed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 25-document pairs | 3 | 2 | 0 | 23.3 documents | 3 |
| 100-document pairs | 3 | 2 | 0 | 96.3 documents | 8 |
| 25- and 100-document pairs | **5** | **0** | **0** | **53.2 documents** | **12** |

The means describe different detected sets. For changes that a single size detected, the combined detector emitted at the same time or earlier.

## Combined alerts on the shifted streams

All positions are zero-based. The indicated window supplied the emitted alert.

| Stream | Change | Alert | Window | Score | Delay |
| --- | ---: | ---: | ---: | ---: | ---: |
| Abrupt | 513 | 611 | 100 | 0.8104 | 98 |
| Recurring | 513 | 611 | 100 | 0.8104 | 98 |
| Recurring | 1013 | 1035 | 25 | 0.8834 | 22 |
| Noisy | 513 | 537 | 25 | 0.9346 | 24 |
| Noisy | 1013 | 1037 | 25 | 0.9060 | 24 |

## Method

Each size scored two back-to-back windows at every document position. Both used the paper’s current-to-previous score and 0.8 threshold. The experiment merged the saved per-window alerts in timestamp order. This replay is equivalent to running the two independent detectors together because scoring and fitting never depend on whether an alert is emitted. [Original overlap experiment](../overlap-comparison/analysis.md)

The first alert was emitted immediately. Alerts fewer than 100 documents after that emission were suppressed without extending the cooldown. At the same timestamp the 25-document alert came first. Suppression relied on timestamps alone. This rule could merge distinct detections less than 100 documents apart. The planted changes in these streams were 500 documents apart.

The same cooldown and 200-document matching limit were used for all three rows. The scoring used the first eligible alert after each change, ending its matching period at the next change. All matched alerts arrived within 98 documents. Source input digests were checked against the saved streams before merging.

Reproduce with `python3 -m experiments.combine_overlap --runs benchmarks --overlap benchmarks/overlap-comparison/results.json --output runs/combined-overlap-recheck.json`. The [raw comparison](results.json) includes the emitted and suppressed alerts for every stream and detector.
