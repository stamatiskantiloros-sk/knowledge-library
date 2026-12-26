# When does a better detector get worse on small objects?

**An exploratory audit of 124 detector rows across seven COCO validation tables**

A detector with higher overall average precision (AP) scored lower on small
objects in **33 of 400** comparisons in four held-out tables. In the subset
where the overall lead was **at least 4.8 AP points**, we found **zero
reversals in 97 comparisons**. We fixed that cutoff using three development
tables before examining the four test tables.

The cost of that apparent reliability is coverage. The rule says nothing
about 303 of the 400 comparisons. One table contributed 72 of the 97 tests.
For anyone choosing a detector for small targets, the practical result is
to check the small-object metric directly.

![Eligible comparisons and reversals at each cutoff from 0.1 to 6.0 AP points. At 4.8 there are 97 eligible comparisons and no reversals.](coverage.svg)

The sweep illustrates sensitivity after observing the data. The vertical line
marks the single fitted cutoff evaluated prospectively in this run.

## How a counterexample set the prediction

Consider [DETR, Table 1, p. 9](https://arxiv.org/pdf/2005.12872v3#page=9).
Faster R-CNN FPN reports 40.2 overall AP and 24.2 small-object AP.
DETR-DC5-R101 reports 44.9 and 23.7. The overall lead of **4.7 points**
accompanies a **0.5-point loss** on small objects. An earlier reading of
DETR suggested this question, so the paper belongs in development.

For each pair in one table, let Δ be the higher overall AP minus the lower,
and let δ be the small-object AP difference in the same direction. Discard
ties in overall AP. Test the implication

> If Δ ≥ m, then δ ≥ 0.

A reversal has δ < 0. On a grid of tenths, the smallest positive cutoff
consistent with the development data is 0.1 plus the largest Δ among
reversals, using zero if there are none. Every smaller positive grid value
includes the worst reversal. The next tick excludes it and every smaller
one. This argument establishes minimality on the observed development
tables. A cutoff can satisfy the implication simply by excluding all pairs,
so we count coverage separately.

| Development source | Rows | Incoming m | Reversals / eligible | Outgoing m |
| --- | ---: | ---: | ---: | ---: |
| [DETR, T1 p. 9](https://arxiv.org/pdf/2005.12872v3#page=9) | 10 | 0.1 | 17 / 42 | 4.8 |
| [Deformable DETR, T1 p. 8](https://arxiv.org/pdf/2010.04159v4#page=8) | 8 | 4.8 | 0 / 12 | 4.8 |
| [Conditional DETR, T1 p. 6](https://arxiv.org/pdf/2108.06152v3#page=6) | 24 | 4.8 | 0 / 72 | 4.8 |

The next two tables left the cutoff unchanged. The stopping rule and the
three-paper development allowance both bound the run at this point.
The fourth candidate remained unread. At the final cutoff, **2 + 12 + 72
= 86** development comparisons remained. The [frozen record](freeze.json)
identifies the witness, decisions and data digests.

## What happened on the four reserved papers?

We used the first eligible main-text comparison table in each paper on
COCO val2017, taking overall box AP and small-object box AP (AP<sub>S</sub>).
We kept comparisons within a table and used the printed scores. Before
forming test pairs we removed rows whose two scores matched a development
row, then kept the first occurrence of each score pair in each test table.
This conservative screen can discard distinct systems with coincident scores.

| Test source | Rows before → after | Reversals / positive gains | Reversals / gains ≥ 4.8 | Eligible with all rows |
| --- | ---: | ---: | ---: | ---: |
| [DAB-DETR, T2 p. 9](https://arxiv.org/pdf/2201.12329v4#page=9) | 27 → 16 | 9 / 119 | No eligible pair | 4 |
| [DN-DETR, T1 p. 7](https://arxiv.org/pdf/2203.01305v3#page=7) | 22 → 12 | 7 / 65 | 0 / 2 | 7 |
| [DINO, T1 p. 12](https://arxiv.org/pdf/2203.03605v4#page=12) | 8 → 8 | 1 / 28 | 0 / 23 | 23 |
| [RT-DETR, T2 p. 7](https://arxiv.org/pdf/2304.08069v3#page=7) | 25 → 20 | 16 / 188 | 0 / 72 | 124 |
| **Total** | **82 → 56** | **33 / 400** | **0 / 97** | **158** |

Keeping every numeric row gave 0 reversals in 158 eligible comparisons.
The prespecified check for losses of at least 0.2 points also gave zero
at the frozen cutoff. Across all 400 reference comparisons there was one
tie on small objects. The full [test record](result.json) gives counts and
witnesses separately for each table.

**One reversal worth inspecting.** In [RT-DETR, Table 2](https://arxiv.org/pdf/2304.08069v3#page=7),
RT-DETR R50 leads YOLOv7-L by 53.1 − 51.2 = 1.9 overall AP points. On
small objects the scores are 34.8 and 35.2, a loss of 0.4. This was the
largest reversed overall gain in the filtered test data. A cutoff of 2.0
would therefore look successful in hindsight. It already fails on the
development example above.

### Sensitivity checks after the test

* The smallest change in small-object AP among the 97 eligible pairs was
  **+2.2 points**. Removing RT-DETR's entire table left 25 eligible pairs.
* Collapsing repeated comparisons across papers by both endpoints' scores
  left 372 distinct comparisons and 32 reversals. All 97 eligible pairs
  remained distinct under this check.
* Thirty of the 33 reversals in the reference set lost at least 0.2 points.
  This checks sensitivity to one printed tick. Run-to-run variation is unknown.

### What the observations establish

This is a finite audit of reported results. The papers are a convenience
sample from a related model family. They share images, architectures, and
baselines. A single detector contributes many pairs. The counts cannot be
treated as independent trials or used to estimate a population failure
probability. Training schedules, backbones and compute differ. The
comparison describes published rankings and cannot isolate a causal effect.
The split separates the reading and fitting stages. Publication dates and
paper revisions overlap. A test on unrelated families and benchmarks
would provide stronger evidence about generalization.

## Reproduce the audit

Run from the repository root with Python 3.11 or newer. The first command
uses only the standard library and local data. The second writes a new
CSV with all 400 pairs and their source locations.

```sh
python3 experiments/coco-transfer/run.py
python3 experiments/coco-transfer/run.py --pairs comparisons.csv
```

For an independent check against the PDFs, download the seven linked
versions above and name each file by its unversioned number, for example
`2005.12872.pdf`. With Poppler's `pdftotext` on PATH, run

```sh
python3 experiments/coco-transfer/run.py --pdf-dir /path/to/papers
```

The [source records](data/) contain the PDF SHA-256, version, physical
page, table and ordered labels. Each score is in tenths of a point. CSV
gains and changes use the same units. Labels are shortened for readability.
Leading numbers in the DAB-DETR and DN-DETR files indicate printed row
order, distinguishing repeated names. The DINO table omits small-object
scores for Deformable DETR and HTC. The RT-DETR table omits them for
YOLOv5-L and YOLOv5-X. These four rows were excluded without imputation.

PDF mode discards both stored score columns, checks file identity, and
[extracts the table again](../../src/knowlib/research/coco.py). The reviewed
labels and page choices are inputs. It compares all 248 recovered scores
with the saved values. The [loop](../../src/knowlib/research/loop.py) checks
each [pair enumeration](../../src/knowlib/research/threshold.py) against
a separate [sorted sweep](../../src/knowlib/research/threshold_check.py).
The script verifies the [protocol](protocol.md) and [plan](plan.json)
digests, reconstructs the development record before reading held-out
observations, then checks the final report. The Git history records the
protocol and freeze in separate local commits made before publication.
This is an internal audit trail without external preregistration.
