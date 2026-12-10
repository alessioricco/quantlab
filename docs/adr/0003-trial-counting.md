# 0003 What counts as a trial, and how the count is used

Date: 2026-12-09
Status: accepted

## Context

The methodology says the family trial count is "the number of distinct spec hashes executed in a family" and feeds the multiple-testing adjustment. Implementing the lifecycle raised cases the doc does not settle.

## Decision

1. **Every execution is a ledger row**, written `started` before the engine runs and closed afterwards. Engines refuse real data without a recorded ticket. Rows cannot be deleted, closed rows cannot be changed, and identity fields are immutable; SQLite triggers enforce all three.
2. **Counted kinds.** The family count is the number of distinct spec hashes with kind `backtest`, `forecast` or `adhoc` on exploration data. Rows of kind `baseline` (the comparison the hypothesis names) and `robustness` (checks fixed in the registered plan) are recorded but not counted: they are not opportunities to pick a better-looking result, and robustness checks can only count against a hypothesis.
3. **Failed and cancelled attempts count.** The count is of specs tried, not of successes.
4. **Synthetic and real data are counted separately.** A hypothesis on a synthetic dataset is adjusted by the family's synthetic trials (needed for the known-truth end-to-end tests); status and reports for real research count real data only.
5. **Reuse is scoped to family and kind.** A finished run is returned instead of re-run only if the same spec was already executed in the same family with the same kind. Otherwise a spec first run in another family, or as an uncounted baseline, could be "tried" without entering the count. (This was found by a test during the build.)
6. **The snapshot is part of the spec hash.** The same configuration on new data is a new trial.
7. **Adjustment.** Default Bonferroni on the primary test's p-value with the raw family count (Sidak optional; the effective number of trials from the average correlation of variants is always reported and can be selected in the hypothesis). Deflated Sharpe ratio and White's reality check across the family are reported as supplementary and do not enter the verdict.
8. **Evaluation is one-shot** and frozen with the experiment hash; so is the holdout result. Database triggers reject rewrites.
9. **The power estimate never runs the strategy.** For a Sharpe metric it reads only the sample length; otherwise it runs the baseline.
10. **Moving the holdout boundary** does not retire open hypotheses outright (the design doc says "retires"): they are marked `holdout_partly_exposed`, and their eventual holdout uses only data after the new boundary. Retiring them would discard valid registered work; the event is recorded so reports can state the exposure.

## Alternatives considered

- Count baselines and robustness runs: inflates the count with runs that offer no selection, pushing honest hypotheses toward "inconclusive".
- Global (cross-family) reuse of identical runs: saves compute, opens the loophole in item 5.

## Consequences

- The count is conservative where it matters (variants) and not punitive for planned checks.
- Bonferroni on a single pre-chosen hypothesis is conservative when variants are highly correlated; users can register `trial_count: effective`.
- If a user re-ingests data between a power estimate and an evaluation, both snapshots' runs count. This happened once during the build (H-2026-0001 shows two trials) and was left in the record.

## Addendum, 2026-12-09: forecast hypotheses

A forecast spec evaluates several models at once, so one spec with K candidate models offers K ways to pick a winner. For a forecast hypothesis the trial count is therefore the sum, over the family's distinct counted specs on exploration data, of the number of non-benchmark models in each stored spec (a strategy spec, or a forecast spec holding only its benchmark, counts one). The sum is never below the plain distinct-spec count, which remains what the soft cap uses. A forecast hypothesis itself must contain exactly two models: the benchmark and the one it names. Choice among scoring rules is not counted; registering one score in advance is the control for that.

## Addendum, 2026-12-10: hyperparameter tuning

A model in a forecast spec may carry a `search` (an explicit grid with a hard budget of at most 64 configurations, a cross-validation scheme and a tuning score), and the configuration is then chosen inside each training window by purged k-fold cross-validation with embargo or by a nested walk-forward (`engines/forecast/tuning.py`).

- **A tuned model counts as one selection opportunity, however large its grid.** The configurations it compares are never shown evaluation data: the choice at each refit is a function of the training window alone (the perturbation test checks this bit for bit), so the out-of-sample losses are those of the whole procedure "search this grid, then forecast", and the comparison tests are valid for it. Counting every grid point would push honest tuned models toward "inconclusive" for selection that did not happen.
- **The researcher's choice of search does count.** The grid, the order of its values (it breaks ties), the budget, the scheme, the folds, the embargo and the score are in the spec and its hash, with defaults resolved before hashing. Trying another grid is another spec and another counted trial, like any other hyperparameter change.
- **A spec without a search hashes exactly as before**, so existing trials keep their identity (tested against hashes computed on the earlier code).
- The benchmark cannot be tuned. Squared error cannot be the tuning score for a variance target (as in ADR 0009).
- Evidence that this rule is safe: on a world without return predictability, a gradient-boosted model tuned over four configurations is declared better than zero at no more than the nominal rate under either scheme (`tests/stats_slow/test_calibration_tuning.py`).
