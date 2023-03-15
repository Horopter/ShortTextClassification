# Why shifted topic boundaries missed drift

The 13-document offset moved the planted changes to zero-based positions 513 and 1013. Those positions fell inside processing chunks at both chunk sizes. The detector made no alerts anywhere in either shifted noisy run.

## The paper’s score

Section III.C, page 1011, compares adjacent chunks. Equation 2 sums the dot products of the shared senses and divides by the product of the two full vector norms. The chunk score is one minus the average of the largest cosine in each row of the center-to-center matrix. Rows are current-chunk centers, and columns are previous-chunk centers. The mean gives every current center equal weight. The paper flags a score at or above 0.8. [ICDM paper](https://doi.org/10.1109/ICDM.2016.0128)

Consider distinct topic centers A and B with zero cosine similarity. If the previous chunk has only A and the boundary chunk has both A and B, the best matches are 1 and 0. Its score is `1 − (1 + 0) / 2 = 0.5`. If the next chunk has only B, it finds B in the mixed chunk and scores `1 − 1 = 0`. An aligned transition from an A-only chunk to a B-only chunk would score 1.

## Scores around the shifted boundaries

The table lists the first two checks after each planted change. The best cosine values are ordered by current center. Each score is calculated from its corresponding list before rounding.

| Chunk size | Change index | Current chunk | Best cosines | Score |
| ---: | ---: | --- | --- | ---: |
| 25 | 513 | 500–524 | 0.000000, 0.999478 | 0.500261 |
| 25 | 513 | 525–549 | 0.980409, 0.280498 | 0.369547 |
| 25 | 1013 | 1000–1024 | 0.978908, 0.629331 | 0.195881 |
| 25 | 1013 | 1025–1049 | 0.837698, 0.999180 | 0.081561 |
| 100 | 513 | 500–599 | 0.297495, 0.999253 | 0.351626 |
| 100 | 513 | 600–699 | 0.990862, 0.964276 | 0.022431 |
| 100 | 1013 | 1000–1099 | 0.945591, 0.584730 | 0.234839 |
| 100 | 1013 | 1100–1199 | 0.989680, 0.999969 | 0.005175 |

At the first shifted change with 25-document chunks, the boundary chunk contains 13 produce documents and 12 devices documents. Its produce center has a cosine of 0.999478 to the previous produce center. The new devices center has cosine zero. The old-topic match holds the score near 0.5. At the following check, the devices center matches a center in the mixed chunk at 0.980409. The second boundary and the 100-document cases also have at least one strong match, with other partial matches lowering the scores further.

In the aligned 25-document run, the chunks immediately on each side of both planted boundaries each had one center. The scores were 0.934613 and 0.905995. With 100-document chunks, both aligned boundary checks had two centers and scored 0.343967 and 0.309528. The generated 5% off-topic examples can give an adjacent chunk a candidate match even when the planted boundary aligns with the chunk boundary.

## Verification

An independent dense implementation refit the chunk centers from the same input features, checked their labels and membership counts, and recalculated Equation 2 by iterating over senses and concepts. All 148 drift scores across the four noisy replays matched the saved scores within `3.4e-16`. Every threshold decision agreed. Reversing the two arguments for the shifted boundary checks also left the listed comparisons below 0.8.

The score calculation follows the paper’s formula. The code exposes the pairwise cosines and the row maxima with `run --trace-drift`. A regression test covers both chunk sizes with aligned and shifted orthogonal topics. The four traced runs preserve the original predictions, alerts, and metrics.

[Equation audit](equation-audit.json) · [Shifted 25-document trace](offset-25/events.jsonl) · [Shifted 100-document trace](offset-100/events.jsonl)
