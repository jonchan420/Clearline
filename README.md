# Clearline

**Make it clear. Keep it true.** A document workspace for plain-language rewriting, translation, independently generated fact checks, and human correction.

## Run locally

Requires Node 22.13+.

```sh
npm ci
npm run dev
```

Open the local URL printed by the server. Production build: `npm run build`. Type check: `npx tsc --noEmit`. Behavioral checks: `node scripts/test-agents.mjs`.

On Windows, if your npm shim cannot find its own files, invoke the installed npm CLI directly, for example:

```powershell
node 'C:/Program Files/nodejs/node_modules/npm/bin/npm-cli.js' run dev
```

## What works

- Plain English, targeting grades 6–8; translation plus simplification in Spanish, Vietnamese, Haitian Creole, French, Arabic, Chinese, Hindi, and Portuguese.
- Side-by-side source and output with clickable fact evidence, an exhaustive-instruction fact verifier, search and category filters.
- An English and Spanish prepared FAFSA example that works with no credentials. Its 14 evidence mappings are explicitly labeled as prepared data.
- Live Writer and Verifier requests through a server endpoint using OpenRouter chat completions with strict structured outputs. They use separate contexts; the verifier checks the original source independently of the writer's reasoning.
- Exact-quotation validation in code, including rejection of invented source or output evidence.
- Editing invalidates all prior judgments. Re-checking can run a new live semantic review, or explicitly limited quote checks in example mode.
- Human findings with reviewer name, language, date, original mistake, correction, and source/output snapshots in the JSON record. No human review is pre-claimed.
- A controlled Meaning Lab injects a changed deadline, a may/must swap, or a receipt/sending error. These are labeled seeded exercises, never passed off as organic human discoveries.
- Browser speech synthesis, copy, text import (.txt/.md), pasted excerpts, and review exports as text or JSON.
- Responsive desktop/mobile layouts, keyboard-accessible dialogs, and a feature-detected read-only WebMCP fact-ledger tool.

## Live agents

Open **Agent settings → Use live agents**. The host must configure its OpenRouter credential in the backend before live requests can run. The app uses the fixed server-side model `openai/gpt-4.1-mini`; no provider key or model input is exposed in the browser. Run **Transform document** to invoke the Writer, followed by the Verifier. Each transformation makes two billable model calls; re-checking makes one.

The source and transformed document are sent to OpenRouter only when you choose live mode and run an action. Use public documents or text you are authorized to share. The browser never receives or submits the host's provider key.

### Host configuration

For a generic Node-style host, set `OPENROUTER_API_KEY` in the server environment. For Cloudflare Workers, store it as a Wrangler secret, for example `wrangler secret put OPENROUTER_API_KEY`, and expose the binding through the host's runtime environment. Never commit the value or place it in client-exposed variables.

Reference: [OpenRouter API documentation](https://openrouter.ai/docs/api-reference/overview).

## Two-minute demo

1. Open the prepared FAFSA example. Compare the estimated source grade with the plain-language version.
2. Click the June 30 deadline highlight. Follow the exact source and output quotations.
3. Choose Translate + simplify → Spanish → Transform document. Inspect the same deadline in Spanish. The interface correctly does not assign an English readability score to Spanish.
4. Open Stress test and inject “Keep the date. Lose the meaning.” The number is unchanged, but the application must be received, not merely sent.
5. Ask a real teammate to inspect the result and record their finding under Human review. Do not call a seeded scenario a genuine human-discovered model mistake.
6. Edit the sentence, save it, and re-check. Export the full review packet for the judges.

## Source and fidelity

The prepared sample reproduces selected passages from page 1 of the official [2026–27 FAFSA form](https://studentaid.gov/sites/default/files/2026-27-fafsa-form.pdf), U.S. Department of Education. Descriptive headings were added separately. The [final-form release](https://fsapartners.ed.gov/knowledge-center/library/electronic-announcements/2025-11-17/final-2026-27-fafsa-pdf-form-fafsa-form-incarcerated-students-and-fafsa-submission-summary) was published November 17, 2025; source checked September 18, 2026. This translates a specific dated excerpt, not all current FAFSA guidance. The Spanish example is AI-prepared, not an official or human-certified translation.

An implementation review caught the prepared English draft narrowing “secondary school” to “high school.” It was corrected to preserve the source's scope. This was an agent review, not a human finding, and is not represented as one in the app.

## Limits and transparency

- Independent model calls can share failure modes. Fact coverage and matching are model judgments, not a mathematical proof of equivalence.
- The verifier is instructed to inventory every atomic source fact and check for unsupported additions. Exact-quote code validates its citations but cannot establish semantic correctness or guarantee inventory completeness.
- Readability uses a local Flesch–Kincaid estimate and heuristic syllable counting, not the Python textstat library. It is English-only, approximate, and not a measure of accuracy. The target is a prompt constraint; inspect the measured result. The prepared example has a fixed level regardless of the live target selector.
- There is no claim of human or bilingual approval. A real teammate must supply that review.
- Documents are in tab memory, not durable account storage. Refreshing/closing the page resets them. Export first. Text input supports excerpts up to 24,000 characters. PDFs need text copied from the PDF.
- Tests use stubbed provider responses to validate orchestration, schemas, error handling, evidence checks, and request boundaries. A real paid model call requires the host's OpenRouter secret; no paid live call was made during this build.

## Architecture

`app/page.tsx` is the review workspace. `lib/clearline.ts` holds the source, prepared fixtures, readability estimate, and deterministic evidence checks. `lib/agents.ts` defines schemas, separated agent prompts, the fixed OpenRouter call, and response validation. `app/api/agents/route.ts` enforces same-origin requests, size limits, input schemas, no-cache responses, and safe error messages. The Vinext/Vite build emits a Cloudflare-compatible worker with static assets for Sites hosting.
