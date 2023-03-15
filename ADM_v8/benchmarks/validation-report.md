# ConceptStream independent validation

This replay uses generated labeled texts and the concept index derived from the local Probase dumps.

The build scanned 13,949,064 relationship rows and retained 2,088,643 unique edges for a 12-term lookup vocabulary. The resulting index occupied 313.1 MB and took 118.0 seconds to build. The build process reached 362.3 MB peak resident memory. The aligned validation process reached 110.8 MB.

Each configuration ran five times and produced identical event logs on all five runs. Segments contain 500 documents. The noisy stream has 25 off-topic documents per segment. Offset 13 prepends 13 records of the opening topic while keeping the underlying topic rows fixed.

| Offset | Stream | Chunk | Accuracy | Detected | Missed | False alarms | Mean delay |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | stable | 25 | 100.0% | 0 | 0 | 0 | n/a |
| 0 | stable | 100 | 100.0% | 0 | 0 | 0 | n/a |
| 0 | abrupt | 25 | 87.2% | 0 | 1 | 0 | n/a |
| 0 | abrupt | 100 | 88.9% | 1 | 0 | 0 | 99 |
| 0 | recurring | 25 | 89.8% | 1 | 1 | 0 | 24 |
| 0 | recurring | 100 | 85.7% | 2 | 0 | 0 | 99 |
| 0 | noisy | 25 | 87.4% | 2 | 0 | 0 | 24 |
| 0 | noisy | 100 | 36.9% | 0 | 2 | 0 | n/a |
| 13 | stable | 25 | 100.0% | 0 | 0 | 0 | n/a |
| 13 | stable | 100 | 100.0% | 0 | 0 | 0 | n/a |
| 13 | abrupt | 25 | 86.1% | 0 | 1 | 0 | n/a |
| 13 | abrupt | 100 | 45.2% | 0 | 1 | 0 | n/a |
| 13 | recurring | 25 | 81.6% | 0 | 2 | 0 | n/a |
| 13 | recurring | 100 | 35.4% | 0 | 2 | 0 | n/a |
| 13 | noisy | 25 | 72.1% | 0 | 2 | 0 | n/a |
| 13 | noisy | 100 | 36.5% | 0 | 2 | 0 | n/a |

Mean delay is measured in documents. The matching window extends up to two processing chunks after each true change, and stops at the next change.

At offset 13 with 100-document chunks, the abrupt change is at document index 513. The next two checks scored 0.5035 and 0.0312, both below the paper’s 0.8 threshold. The first check included both old and new material. The subsequent chunk could match its new topic against a center already present in the mixed chunk.

## Voting sensitivity

- With 25-document chunks, equal model voting scored 87.4% and produced 75 tied class scores. Pooling the five closest recorded centers scored 92.5% on the same replay.
- With 100-document chunks, equal model voting scored 36.9% and produced 500 tied class scores. Pooling the five closest recorded centers scored 80.7% on the same replay.

The pooled analysis re-scores saved predictions. The drift detector uses adjacent cluster centers, so this comparison changes only classification scores.

[Aligned runs](validation-aligned/summary.json) · [Offset runs](validation-offset/summary.json)
