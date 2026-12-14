# EOPT-154D — local rank-first and D-optimal block experiment design

Use a fixed weighted training Jacobian and candidate experiment blocks in
the same declared optimizer coordinates. Each block contains already
whitened response derivatives and a positive integer declared cost.
The method treats a candidate as indivisible, not independent sensors.
Candidates must be specified at a common point and without using holdout
data to fit the training model. No candidate response or Jacobian is
fabricated by this module; the caller supplies them.

At each iteration use the existing column-pivoted Householder QR to
recompute data-only rank and prior-augmented rank for every affordable,
unselected block. The prior is a nonnegative diagonal precision in the
same coordinates. While augmented rank is deficient, choose the block
with the greatest augmented-rank increase; ties prefer lower cost and
then input order. Report no log-determinant increment in that case.
This rank-first heuristic is not a minimum-cost rank-completion solver.
Once augmented rank is full, choose the largest marginal log determinant
gain per unit declared cost, recomputed after every accepted block.
With augmented QR scale s and triangular factor R, log determinant
of the precision is 2 sum(log(abs(R_jj)) + log(s)).
Reject relative numerical rank regression and significant negative gain.
No explicit normal matrix or inverse is used for scoring.

Budgets: maximum total declared cost, number of selected blocks, and
QR factorization count. The last includes two QR factorizations per
assessed design (data and augmented). If a candidate scan is interrupted
by the factorization limit, do not commit its provisional selection.
Stop on no affordable block, no rank gain, no material D gain, all
selected, selection limit or factorization limit. Limits are 64 columns,
128 candidates, 100,000 data cells across baseline and candidates and
4,096 QR factorizations. This is a small dense reference, not a scalable
distributed design or guaranteed global optimum. Candidate costs are
not measured runtime. No new solver call, scheduler action or automatic
experiment is performed. The data rank is local numerical rank at the
declared tolerance, not structural identifiability; a prior may complete
augmented rank without completing data rank.

Local strict GCC 14.2 C++17 execution against the exact parent headers:
- Rank-first test: data rank 1 -> 3, cost 6, log determinant gain after
  full rank 9.2104403669765169.
- Updated D-gain test: select A then complementary C instead of redundant
  B; gains log(5)=1.6094379124341003 and log(2)=0.69314718055994529;
  12 QR factorizations.
- Prior and singular rank gates, zero gain, integer budget, cost-normalized
  scoring, duplicate directions, partial scan rejection, invalid cost and
  negative prior tested.
Exact source/test blobs:
62796f160f5e46ffda8f37bd1dfa5b6cd369dada /
6fd6d0c1225714bd00b6a0b477fd7eb8fd8c8006.

Register CTest joint_experiment_design. Native candidate construction
from Cardio model scenarios and GUI delivery remain follow-up work;
no additional physical model integration test is claimed here.
Full current-head CI required before merging.
