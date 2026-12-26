# Does an overall AP gain protect small objects?

## Scope and order

This is an exploratory falsification study. An earlier review of DETR had already
suggested a tradeoff. Use DETR for development only. The other papers were
chosen by name and family, without screening their tables for this run.
The ordered IDs, role split, resource budget and patience are in plan.json.
The local protocol lock covers these two files. It records a design decision
and makes revisions detectable. It provides no external preregistration.

Spend one unit per paper inspected. Reserve all four holdout units from the
start. In development, inspect the first affordable paper in list order.
Stop if the list or available budget runs out, two consecutive inspected
papers leave the margin unchanged, or the margin exceeds the score range.
No replacements. A paper with no eligible table uses one unit and cannot
change the margin. A missing file or extraction error pauses the experiment.
Freeze the margin before opening holdout tables. Evaluate every holdout at
that one margin even after a failure.

## Sampling and computation

Take the first main-text cross-method comparison table in each paper with
at least two detector rows giving numeric overall box AP and small-object
box AP on COCO validation 2017. Use the validation block if splits are
combined. Include all such rows regardless of backbone, training budget,
extra data, or model family. Exclude ablations of one method, test-dev,
mask metrics, missing coordinates and other splits. Do not combine rows
from different tables. Record exclusions and physical page numbers.

Work on the printed one-decimal grid. Start at m = 0.1 AP points. For each
unordered within-table pair with different overall AP, the higher overall
AP row is the winner. The rule predicts that if the gain is at least m,
then the winner has at least as high small-object AP. Equality passes.
A strictly lower small-object AP falsifies the rule. In development raise
m to 0.1 above the largest violating gain seen so far, never lower it.
Report the largest gain witness, breaking ties by larger loss and then
alphabetical winner and loser labels.

Primary holdout test removes any row with the same (AP, small-object AP)
as a development row, then keeps only the first occurrence of each
coordinate pair within that table. With fewer than two rows or zero
eligible pairs record no test. One violation anywhere refutes the frozen
prediction. Otherwise distinguish zero coverage from survival on the
observed pairs. Report both counts and eligible denominators by table.
Secondary checks use the complete holdout tables and the primary subset
with a minimum loss of 0.2 points to screen out one-tick reversals.
Report the unfiltered 0.1 rule as a reference. These counts are descriptive.
Rows, datasets and training procedures recur. Pairs are dependent.
No inference about causation, unseen systems or statistical significance.
