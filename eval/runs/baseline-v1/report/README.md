# Meaning-preservation stress test: `baseline-v1`

Generated 2026-10-06 09:42 UTC from git commit `9c0e38b`.

## Setup

- **Candidates:** 121 identity copies of the source (faithful by construction) from 48 public federal documents in 5 domains.
- **Perturbations:** 1200 edits from 17 operators (seeds [0, 1, 2]); 1044 meaning errors and 156 meaning-preserving controls were verified.
- **Verifiers:** `rules/baseline-v1`.
- **Progress:** all planned verifications finished.
- **Detection** means the Verifier flagged a fact *at the location of the edit*, and had not already flagged that location in the unedited copy. **Any flag** is the looser document-level rate. Intervals are 95% cluster-bootstrap CIs that resample whole source documents.

These are deliberately inserted errors. They are a stress test of the Verifier, not an estimate of how often real rewrites go wrong.

## Verifier summary

| model | Errors detected | Any flag on erroneous copy | False alarm on controls | Flags on faithful copy | Call/schema failures | Mean cost | Median latency |
|---|---|---|---|---|---|---|---|
| rules/baseline-v1 | 76.4% | 79.6% | 12.8% | 3.3% | 0.0% | $0.0000 | 0.0s |

![Recall by error type](recall_by_operator.png)

### Detection by severity

| severity | rules/baseline-v1 |
|---|---|
| critical | 91.8% (88–95) |
| major | 68.1% (64–72) |

### Detection by error type

| operator | rules/baseline-v1 |
|---|---|
| and_or_swap | 0.0% (0–0) n=136 |
| condition_drop | 56.1% (41–72) n=57 |
| date_shift | 94.1% (87–100) n=51 |
| exception_drop | 93.3% (81–100) n=15 |
| list_item_drop | 42.4% (30–54) n=66 |
| modal_flip | 93.3% (87–99) n=90 |
| negation_drop | 74.1% (57–87) n=54 |
| number_change | 98.6% (96–100) n=72 |
| quantifier_change | 83.3% (73–93) n=42 |
| receipt_sent | 100.0% (100–100) n=2 |
| sentence_drop | 93.5% (88–98) n=139 |
| temporal_flip | 94.0% (85–100) n=83 |
| unsupported_addition | 99.6% (99–100) n=237 |

### False alarms on meaning-preserving edits

| operator | rules/baseline-v1 |
|---|---|
| contraction | 6.6% (n=61) |
| date_reformat | 2.9% (n=35) |
| number_words | 71.4% (n=14) |
| paraphrase | 10.9% (n=46) |

## Risk-ranked review queue (Verifier: `rules/baseline-v1`)

Outputs: 369 (92 with an inserted error). Errors were subsampled to a 25% prevalence so that review budgets are meaningful; every model is scored out-of-fold with folds split by source document.

| scorer | AUROC | Avg. precision | Caught at 20% review | Review needed for 90% caught |
|---|---|---|---|---|
| verifier_any_flag | 0.817 (0.766–0.874) | 0.567 | 53.5% (44–62) | 70.1% |
| verifier_flag_frac | 0.818 (0.763–0.876) | 0.571 | 52.4% (43–64) | 70.1% |
| logreg_cheap | 0.777 (0.714–0.842) | 0.711 | 56.5% (46–65) | 72.3% |
| logreg_all | 0.848 (0.787–0.905) | 0.771 | 60.9% (51–70) | 67.0% |
| hgb_all | 0.873 (0.820–0.929) | 0.754 | 60.9% (54–71) | 56.9% |

![Review budget curves](review_budget.png)

Largest standardized logistic-regression coefficients (all features):

| feature | family | std_coef |
|---|---|---|
| v_any_flag | verifier | +1.98 |
| v_changed | verifier | -0.92 |
| numbers_added | change | +0.90 |
| dates_lost | change | -0.83 |
| negation_delta | change | +0.80 |
| length_ratio | change | -0.79 |
| v_missing | verifier | -0.77 |
| src_numbers | source | -0.69 |
| grade_delta | change | -0.62 |
| must_delta | change | +0.55 |

## Calibrated review thresholds (scorer: `hgb_all`)

Over 300 random 50/50 splits by document (calibrate on one half, measure on the other):

| Rule | Observed | Workload | Same rule on 'any flag' |
|---|---|---|---|
| CRC, target miss rate ≤ 10% | mean miss rate 9.0% | reviews 61.6% of outputs | miss 0.0%, reviews 100.0% |
| LTT per output, P(shipped error > 5%) ≤ 10% | bound exceeded in 14.0% of splits | auto-approves 44.6% | exceeded 0.0%, approves 0.0% |
| LTT per document (documents exchangeable) | bound exceeded in 0.0% of splits | auto-approves 0.0% | exceeded 0.0%, approves 0.0% |

![Conformal validity](conformal_validity.png)

Outputs from the same document are correlated, so per-output guarantees can be optimistic; the per-document version is valid under weaker assumptions but needs many more documents before it can approve anything at a strict bound.

## Limitations

- Inserted errors are cleaner than real Writer errors and the rules baseline was designed with them in mind; never compare it to an LLM on this set alone.
- Location matching is heuristic (quote overlap and word overlap); `detections.csv` keeps the matched fact id for audit.
- Model judgments can share failure modes; recall here is not proof of semantic equivalence.
- The code checks and readability estimate are English-only.
