# Clearline evaluation

How much can a document be simplified while keeping its meaning, and which outputs need a human?
This directory turns Clearline's (formerly SimplifyAI) Writer → Verifier → human review workflow into a measurable system:

1. **Benchmark:** 121 excerpts from 48 public U.S. federal guidance pages (financial aid, public benefits, housing, health coverage, taxes).
2. **Error generator:** 13 typed, severity-labelled meaning errors and 4 meaning-preserving controls, inserted with exact offsets so detection can be scored *where the error is*.
3. **Verifier evaluation:** the app's real Verifier prompt and post-processing (`lib/agents.ts`) run against any OpenRouter model, compared with a transparent rules baseline.
4. **Simplicity–accuracy experiment:** every excerpt rewritten at grades 6, 7 and 8 with a basic prompt and the app's preservation-focused prompt.
5. **Risk-ranked review queue:** models that predict which outputs contain an error, compared with the product rule "review anything the Verifier flags", plus **conformal thresholds** that turn a risk score into a review decision with a stated error guarantee.
6. **Verifier panel:** whether different models miss the *same* errors, and the cost/recall frontier of combining them.

## Status

| Piece | State |
|---|---|
| Corpus (121 excerpts, frozen in `data/corpus/corpus.jsonl`) | done |
| Error generator, scorer, rules baseline, risk model, conformal thresholds, reports | done, tested |
| Rules-baseline results | [`runs/baseline-v1/report`](runs/baseline-v1/report/README.md) |
| Free LLM Verifier run (`runs/free-nemotron-v1`, NVIDIA Nemotron 3 Super 120B, `:free`) | started, not finished: most free-tier calls failed, so its results are not published here |
| Paid LLM Verifier panel (`runs/llm-panel-v1`, 6 models) | optional; ~$10 estimated |
| Writer grade × prompt experiment (`runs/writer-v1`) | jobs created; ~$0.40 + verification |
| Human labels for natural Writer errors | sheet export ready; needs reviewers |

The rules-baseline numbers check that the pipeline works and set a floor. They are not results about the LLM Verifier.

## Setup

```sh
cd eval
uv sync                      # Python 3.11+, installs pandas, duckdb, scikit-learn, scipy, matplotlib
uv run pytest                # 29 tests
```

The runner uses the app's Node toolchain (Node 22.13+, `npm ci` at the repo root).

## Free LLM run (no credits needed)

`runs/free-nemotron-v1` checks one free model against the rules baseline on a balanced sample: one
excerpt from each of the 48 documents, 4 edits each (150 meaning errors, 41 controls), 239 calls.

1. Create a free account at openrouter.ai and an API key. Put `OPENROUTER_API_KEY=...` in the repo-root `.env` (git-ignored).
2. If calls fail with a privacy or data-policy error, allow providers that may log prompts in
   OpenRouter's privacy settings. The texts are public federal guidance.
3. From `eval/`, run once a day until it reports `remaining=0` (or add `--wait` and leave the computer awake):

   ```sh
   node --env-file=../.env runner/run-jobs.mjs runs/free-nemotron-v1
   uv run simplify-eval report free-nemotron-v1
   ```

The runner prints today's free-request count, paces itself under the per-minute limit, and stops cleanly at the daily
cap (50 requests a day for accounts that have bought less than $10 of credit, 1,000 otherwise, per OpenRouter's docs
as of October 2026). Progress is saved after every call, and the report can be regenerated at any point.

## Workflow

```sh
# Experiment 1: Verifier recall on known errors
uv run simplify-eval synth llm-panel-v1 --seeds 0 \
  --verifiers rules/baseline-v1 openai/gpt-4.1-mini openai/gpt-6-luna google/gemini-3.8-flash \
              deepseek/deepseek-v4.1-flash qwen/qwen3.8-flash anthropic/claude-sonnet-5.5
uv run simplify-eval rules llm-panel-v1            # free, local
uv run simplify-eval estimate llm-panel-v1         # spend estimate from OpenRouter's public price list
node --env-file=../.env runner/run-jobs.mjs runs/llm-panel-v1 --max-cost 12   # from eval/
uv run simplify-eval report llm-panel-v1           # → runs/llm-panel-v1/report/README.md

# Experiment 2: simplicity–accuracy tradeoff
uv run simplify-eval writer writer-v1              # 121 excerpts × {basic, clearline} × grades {6,7,8}
node --env-file=../.env runner/run-jobs.mjs runs/writer-v1 --max-cost 2
uv run simplify-eval verify-writer writer-v1 --verifiers rules/baseline-v1 openai/gpt-4.1-mini
uv run simplify-eval rules writer-v1
node --env-file=../.env runner/run-jobs.mjs runs/writer-v1 --max-cost 3
uv run simplify-eval labels export writer-v1 --sample 150   # blind sheet for human reviewers
uv run simplify-eval report writer-v1 --labels runs/writer-v1/labels/*.csv

# Synthetic errors on real Writer outputs (harder than identity copies)
uv run simplify-eval synth writer-errors-v1 --base run:writer-v1 --verifiers openai/gpt-4.1-mini

# Everything in one SQL database
uv run simplify-eval warehouse                     # → warehouse.duckdb
```

The runner caches every response by request hash (`.cache/`), resumes interrupted runs, retries rate limits, records cost, latency and a hash of the system prompt for each call, and stops at `--max-cost`.

## Design notes

**Ground truth by construction.** The default candidate is an identity copy of the source, so the only meaning change is the inserted one and every flag is attributable. Running the same operators on real Writer outputs (`--base run:writer-v1`) gives a harder, more realistic set. Inserted errors are reported separately from naturally occurring ones.

**Localized detection.** An error counts as caught only if the Verifier flags a fact at the edit, matched through quotation overlap on the output side or the replaced/deleted text on the source side, *and* did not already flag that spot in the unedited copy. The document-level "any flag" rate is reported alongside it. `detections.csv` keeps the matched fact id for auditing.

**Uncertainty that respects the data.** Excerpts from one page are correlated, so all intervals are cluster-bootstrap CIs that resample source documents, and all model training splits by document.

**Calibrated review decisions.** Conformal risk control picks a review threshold so that, in expectation, no more than α of erroneous outputs skip review. Learn-then-test picks the largest auto-approve set whose shipped-error rate is at most α with probability 1 − δ. Both are checked empirically over repeated document-level splits. In the baseline run, the per-output version exceeded its bound more often than the nominal δ, and the per-document version was valid but too conservative to approve anything with 48 documents. That gap is one reason the corpus should grow.

**Operators.** Critical: date shift, number change, must↔may, negation removal, exception (“unless…”) removal, received↔sent, before↔after / at least↔at most. Major: condition removal, scope (all→some), and↔or, list item removal, sentence removal, unsupported claim. Controls: contraction, paraphrase, date reformat, numeral spelled out.

## Layout

```
data/corpus/        sources.json (URLs, drop list) · corpus.jsonl (frozen excerpts)
simplify_eval/      corpus · perturb · baseline_verifier · experiment · score · stats
                    features · risk (incl. conformal) · ensemble · writer_analysis · labels · report · warehouse · cli
runner/run-jobs.mjs LLM job runner (imports lib/agents.ts)
runs/<experiment>/  config · bases · perturbations · results · report/
tests/              pytest suite
```

## Limits

- The corpus is federal web guidance in English; state forms, PDFs and other languages are not covered yet.
- Synthetic errors are cleaner than real ones; the rules baseline was written with them in mind.
- Verifier judgments are model outputs, not proof of equivalence; human labels are the reference for natural errors.
- Readability and the code checks are English-only estimates.
