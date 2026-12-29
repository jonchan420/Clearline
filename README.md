# SimplifyAI (Clearline)

Make it clear. Keep it true.

![Demo: an English document is translated and simplified into Spanish, then fact-checked](docs/demo.gif)

*30-second cut of the hackathon demo; the model wait is sped up 12x. [Watch as MP4](docs/demo.mp4).*

SimplifyAI is a document workspace for plain-language rewriting, translation, source-fidelity checking, and human correction. Our team built and presented it during the Tapia hackathon.

This is a public copy of our private team repository, which was set up by [@achoi51](https://github.com/achoi51). It preserves the team’s work and gives me a place to keep developing the project.

## Team

Built by Team D at the Capital One GenAI Hackathon, Tapia Conference 2026:

- Jonathan Chan, Baruch College
- Joseph Crubaugh, Berea College
- Adam Choi, RPI
- Aarti Kumari, UMass Amherst
- Tasmiya Fathima, UMass Amherst
- Dillon Santana, Georgia College & State University
- Parker Frassrand, Georgia College & State University
- Aibiike Shainazarova, National Louis University

## My contribution

During the hackathon, I contributed across AI integration, backend development, testing, and the team’s presentation:

- **OpenRouter integration:** Helped connect the AI agents to the app through OpenRouter and connect the provider credits needed to run live model requests, bringing AI rewriting and verification into the application workflow.
- **Backend development:** Contributed to the server-side implementation supporting the app’s AI workflow.
- **Test-case development:** Helped develop test cases to evaluate application behavior and support the team’s validation work.
- **Technical presentation:** Helped put together the team’s presentation, communicating the product’s purpose, AI workflow, and approach to checking whether rewritten documents preserve the original meaning.

SimplifyAI was a team effort. The features and code below describe the shared project, not work I completed alone.

## Hackathon presentation and recorded demo

Our Team D slides used FAFSA instructions to explain the problem: dense official documents can be difficult to understand, and a clearer rewrite must preserve deadlines, requirements, and other facts. We presented a Writer, a separate Verifier, a fact ledger, and a final human review step. The slides named GPT-6 Astra and OpenRouter as the development stack. The team reports switching to Astra midway through development and using more than 20 million tokens at a cost of around $100 in AI agent credits. The current checked-in backend separately configures `openai/gpt-4.1-mini` through OpenRouter; that setting does not establish which model powered the recorded demo.

In the 99-second recording, the app ran locally at `localhost:5173` with an imported, 963-word English terms-and-conditions document. The presenter selected **Translate + simplify → Spanish**, enabled live agents, and ran the transformation. The app showed the Writer working, followed by source-fidelity checks, then displayed the Spanish result beside the English original with linked passage highlights.

The dashboard reported **18 of 19 fidelity checks accounted for**, with **one item needing closer human review**, demonstrating the human checkpoint in the workflow. The recording shows translation, side-by-side evidence review, and a flagged verifier finding. The FAFSA slide example and the recorded terms-and-conditions demo are distinct.

The recording captures an earlier version: its reading assessment was unavailable and its external fact check did not finish. The current checkout estimates English readability locally and verifies rewritten text against its source; it has no separate external fact-check service. For translated output, the dashboard now shows the English source's estimated reading grade and explicitly calls for bilingual review. A failed Verifier request now preserves the Writer output, displays verification as pending, and can be retried with **Re-check facts**. These changes do not retroactively change the recording's results.

This account is based on the team's review of `Team D slides simplifyai.pptx` and `2026-09-18 16-58-40.mkv`. The team also reports that a reviewer who speaks Russian and Hindi helped human-verify the data during development; specific findings and review coverage are not recorded in this repository.

## Development after the hackathon

I’m using this repository for continued work. Completed changes:

- Preserve the Writer's output when verification fails, show a pending status, and allow verification to be retried without rerunning the Writer.
- Display the English source's estimated reading grade during translation review, with a clear language limitation.
- Add regression tests for failed Writer/Verifier requests, pending-to-verified transitions, and retention of flagged evidence.
- Add an evaluation pipeline in [`eval/`](eval/README.md) that measures how well the Verifier catches meaning errors and which outputs need human review. It includes:
  - a frozen benchmark of 121 excerpts from 48 public federal guidance pages;
  - a generator of 13 typed meaning errors and 4 meaning-preserving controls;
  - a rules-based baseline verifier;
  - a job runner that reuses the app's own prompts and evidence checks with any OpenRouter model;
  - a risk-ranked review queue with conformal (statistically calibrated) review thresholds;
  - a DuckDB results warehouse.

  Only the [rules-baseline run](eval/runs/baseline-v1/report/README.md) has complete results. It is a floor for comparison, not a measure of the LLM Verifier. The LLM runs are not finished.

<!-- Example:
- October 2026: Added PDF text extraction and tests for scanned documents.
-->

## Run locally

Requires Node 22.13+.

```sh
npm ci
npm run dev
```

Open the local URL printed by the server.

Other commands:

```sh
npm run build
npx tsc --noEmit
node scripts/test-agents.mjs
```

On Windows, if your npm shim cannot find its own files, invoke the installed npm CLI directly:

```powershell
node 'C:/Program Files/nodejs/node_modules/npm/bin/npm-cli.js' run dev
```

## What works

- Plain English rewriting targeting grades 6–8, plus translation and simplification in Spanish, Vietnamese, Haitian Creole, French, Arabic, Chinese, Hindi, and Portuguese.
- Side-by-side source and output with clickable fact evidence, an instruction-based fact verifier, and search and category filters.
- A prepared English and Spanish FAFSA example that works without credentials. Its 14 evidence mappings are labeled as prepared data.
- Live Writer and Verifier requests through a server endpoint using OpenRouter chat completions with structured outputs. The agents receive separate contexts. The Verifier checks the original source independently of the Writer’s reasoning.
- Code checks that downgrade findings with missing or nonmatching quotation evidence to `uncertain` for review.
- Editing that invalidates earlier judgments. Re-checking can run a new live review or limited quotation checks in example mode.
- Human review records with a reviewer name, language, date, mistake, correction, and source and output snapshots in the exported JSON. The app does not claim that human review occurred before someone records it.
- A Meaning Lab that injects a changed deadline, a may/must swap, or a receipt/sending error. These are labeled exercises.
- Browser speech synthesis, copy, text import (.txt and .md), pasted excerpts, and review exports as text or JSON.
- Responsive desktop and mobile layouts, keyboard-accessible dialogs, and a feature-detected read-only WebMCP fact-ledger tool.

## Live agents

Open **Agent settings → Use live agents**. The host must configure an OpenRouter credential in the backend before live requests can run. The app uses the fixed server-side model `openai/gpt-4.1-mini`; the browser does not expose a provider key or model setting.

Run **Transform document** to invoke the Writer and then the Verifier. Each transformation makes two billable model calls. Re-checking makes one.

The source and transformed document are sent to OpenRouter only when you choose live mode and run an action. Use public documents or text you are authorized to share. The browser never receives or submits the host’s provider key.

### Host configuration

For a Node-style host, set `OPENROUTER_API_KEY` in the server environment. For Cloudflare Workers, store it as a Wrangler secret, for example:

```sh
wrangler secret put OPENROUTER_API_KEY
```

Expose the binding through the host’s runtime environment. Never commit the value or place it in client-exposed variables.

See the [OpenRouter API documentation](https://openrouter.ai/docs/api-reference/overview).

## Two-minute demo

1. Open the prepared FAFSA example. Compare the estimated source grade with the plain-language version.
2. Click the June 30 deadline highlight. Follow the exact source and output quotations.
3. Choose **Translate + simplify → Spanish → Transform document**. Inspect the deadline in Spanish. The interface does not assign an English readability score to Spanish.
4. Open **Stress test** and inject “Keep the date. Lose the meaning.” The date stays the same, but the application must be received, not merely sent.
5. Ask a teammate to inspect the result and record their finding under **Human review**. A seeded exercise should not be described as a mistake discovered by a human reviewer.
6. Edit the sentence, save it, and re-check. Export the review packet.

## Source and fidelity

The prepared sample reproduces selected passages from page 1 of the official [2026–27 FAFSA form](https://studentaid.gov/sites/default/files/2026-27-fafsa-form.pdf), published by the U.S. Department of Education. Descriptive headings were added separately. The [final-form release](https://fsapartners.ed.gov/knowledge-center/library/electronic-announcements/2025-11-17/final-2026-27-fafsa-pdf-form-fafsa-form-incarcerated-students-and-fafsa-submission-summary) was published November 17, 2025. The team checked the source on September 18, 2026.

This example translates a specific, dated excerpt. It does not represent all current FAFSA guidance. The Spanish example is AI-prepared, not an official or human-certified translation.

An implementation review caught an English draft that narrowed “secondary school” to “high school.” The wording was corrected to preserve the source’s scope. This was an agent review, not a human finding.

## Limits and transparency

- Independent model calls can share failure modes. Fact coverage and matching are model judgments, not proof that the two documents mean exactly the same thing.
- The Verifier is instructed to inventory each source fact and check for unsupported additions. Code validates its quotations but cannot establish semantic correctness or guarantee complete coverage.
- Readability uses a local Flesch–Kincaid estimate and heuristic syllable counting. It is English-only, approximate, and does not measure accuracy. The grade target is a prompt constraint; check the measured result. The prepared example has a fixed level regardless of the live target selector.
- The team-reported human review does not establish approval of every output or language. Each new result needs its own review and recorded findings.
- Documents stay in tab memory, not durable account storage. Refreshing or closing the page resets them. Export your work first.
- Text input supports excerpts up to 24,000 characters. For PDFs, copy the text into the app.
- Tests use stubbed provider responses to check orchestration, schemas, errors, evidence, and request boundaries. These tests do not establish live model quality or confirm which provider/model powered the recorded demo.

## Architecture

`app/page.tsx` contains the review workspace. `lib/clearline.ts` contains the source, prepared examples, readability estimate, and evidence checks. `lib/agents.ts` defines schemas, separate agent prompts, the OpenRouter call, and response validation. `app/api/agents/route.ts` checks requests, size limits, and input schemas and returns safe error messages.

The Vinext/Vite build emits a Cloudflare-compatible worker with static assets for Sites hosting.
