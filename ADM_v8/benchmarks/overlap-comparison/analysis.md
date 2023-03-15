# Overlapping drift checks

Sliding a pair of back-to-back 25-document windows by one document caught both shifted changes in the noisy stream. Each alert arrived 24 documents after the start of the new topic. Directly comparing successive overlapping windows missed both changes at every tested stride.

## Shifted noisy stream

| Window | Comparison | Stride | Misses out of 2 | False alarms | Duplicate alerts | Mean delay in documents |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 25 | Original disjoint | 25 | 2 | 0 | 0 | — |
| 25 | Consecutive overlapping windows | 1 | 2 | 0 | 0 | — |
| 25 | Sliding back-to-back pair | 5 | 2 | 0 | 0 | — |
| 25 | Sliding back-to-back pair | 1 | **0** | 0 | 1 | **24** |
| 100 | Original disjoint | 100 | 2 | 0 | 0 | — |
| 100 | Consecutive overlapping windows | 1 | 2 | 0 | 0 | — |
| 100 | Sliding back-to-back pair | 1 | 2 | 0 | 0 | — |

The 25-document, stride-1 pairs fired at zero-based positions 537 and 1037 for boundaries 513 and 1013. The two scores were approximately 0.9346 and 0.9060. At the first alert, the left window covered documents 488–512 and the right window covered 513–537. An additional alert at 538 matched the already detected boundary and counted as a duplicate. The method made 1,464 comparisons on this stream, versus 59 for the original 25-document run.

## All four shifted streams

| Window | Comparison | Misses out of 5 | False alarms | Duplicate alerts | Mean delay on detected changes |
| ---: | --- | ---: | ---: | ---: | ---: |
| 25 | Original disjoint | 5 | 0 | 0 | — |
| 25 | Consecutive overlapping, stride 1 | 5 | 0 | 0 | — |
| 25 | Sliding back-to-back pair, stride 1 | 2 | 0 | 3 | 23.3 |
| 100 | Original disjoint | 5 | 0 | 0 | — |
| 100 | Consecutive overlapping, stride 1 | 5 | 0 | 0 | — |
| 100 | Sliding back-to-back pair, stride 1 | 2 | 0 | 8 | 96.3 |

The 25-document pairs detected two noisy changes and one recurring change. The 100-document pairs detected the clean abrupt change and both clean recurring changes. The stable controls produced zero alerts. Across all aligned and shifted configurations, there were zero false alarms under the existing matching rule. Delay averages cover detected changes, which differ across configurations.

## Method

Each comparison fits the same label-informed chunk model and computes the paper’s current-to-previous score, one minus the mean of each current center’s best cosine match. The threshold stays at 0.8. Consecutive rolling windows share documents inside each comparison. Sliding back-to-back pairs share documents across checks while the two samples inside a check stay disjoint. This lets one comparison place the split at the change itself. Coarser strides can skip that split. [ICDM paper, Section III.C](https://doi.org/10.1109/ICDM.2016.0128)

Both methods used the saved stable, abrupt, recurring, and noisy streams at offsets 0 and 13, the same Probase index and entropy cutoff, and clustering seed 42. A separate seeded random sequence per window phase let the phase-zero disjoint replay reproduce the original scores and decisions. Only full windows were compared. Each alert was timestamped at the end of the current window. The same per-size matching limit of two window lengths was used. The first eligible alert counted as a detection, further alerts in the same matching interval counted as duplicates, and alerts outside matching intervals counted as false alarms.

Run the experiment from the workspace with `python3 -m experiments.compare_overlap --runs benchmarks --output runs/overlap-recheck.json`. The [full results](results.json) contain all 96 configurations, their alert timestamps and scores, and baseline verification against the saved replays.
