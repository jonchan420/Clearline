#!/usr/bin/env node
// Runs an experiment's LLM jobs through the app's own prompts and post-processing (lib/agents.ts).
//
//   node --env-file=../.env runner/run-jobs.mjs runs/<experiment> [--max-cost 5] [--concurrency 4]
//        [--delay ms] [--wait] [--models a,b] [--limit N] [--dry-run] [--no-cache]
//
// Jobs come from <experiment>/jobs.jsonl and results are appended to <experiment>/results.jsonl, so an
// interrupted run resumes where it stopped. Responses are cached by request hash in eval/.cache, so a
// rerun or rescoring never pays twice. Models named rules/* are scored by the Python baseline and
// skipped here; models named stub/* use a deterministic offline fake for plumbing tests.
//
// Free models (ids ending in :free) are rate-limited per minute and per day. For them the runner
// defaults to one request at a time with a pause between calls, stops cleanly when the daily cap is
// reached (rerun later to resume), or with --wait sleeps until the limit resets and carries on.
import {createHash} from 'node:crypto';
import {existsSync} from 'node:fs';
import {appendFile, mkdir, readFile, writeFile} from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import ts from 'typescript';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const args = process.argv.slice(2);
const flag = (name, fallback) => {const i = args.indexOf(`--${name}`); return i < 0 ? fallback : args[i + 1];};
const has = name => args.includes(`--${name}`);
const valued = new Set(['--max-cost', '--concurrency', '--models', '--limit', '--delay']);
const expDir = path.resolve(args.find((a, i) => !a.startsWith('--') && !valued.has(args[i - 1])) || '');
if (!existsSync(path.join(expDir, 'jobs.jsonl'))) {console.error(`No jobs.jsonl in ${expDir}`); process.exit(2);}
const maxCost = Number(flag('max-cost', '5'));
const limit = Number(flag('limit', 'Infinity'));
const onlyModels = flag('models', '')?.split(',').filter(Boolean);
const waitForReset = has('wait');
const cacheDir = path.join(root, 'eval/.cache/openrouter');
const PRIVACY_HINT = 'No provider for this model matched your OpenRouter privacy settings, or the model id is wrong. Free models often need "allow providers that may log prompts" at https://openrouter.ai/settings/privacy (the benchmark texts are public federal guidance).';

async function loadLib() {
  const dir = path.join(root, '.sites-runtime/eval-modules');
  await mkdir(dir, {recursive: true});
  for (const name of ['clearline', 'agents']) {
    const source = (await readFile(path.join(root, `lib/${name}.ts`), 'utf8')).replaceAll("from './clearline'", "from './clearline.mjs'");
    const out = ts.transpileModule(source, {compilerOptions: {target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ES2022}}).outputText;
    await writeFile(path.join(dir, `${name}.mjs`), out);
  }
  return import(pathToFileURL(path.join(dir, 'agents.mjs')));
}

const readJsonl = async file => existsSync(file) ? (await readFile(file, 'utf8')).split('\n').filter(Boolean).map(l => JSON.parse(l)) : [];
const sha = text => createHash('sha256').update(text).digest('hex');
const sleep = ms => new Promise(r => setTimeout(r, ms));
const fatal = message => Object.assign(new Error(message), {fatal: true});

function stubResponse(body) {
  const user = JSON.parse(body.messages[1].content);
  const paras = user.source.split(/\n\s*\n/).filter(Boolean);
  if (!user.candidate) return {sections: paras.map((text, i) => ({title: `Part ${i + 1}`, text}))};
  const output = user.candidate.map(s => s.text).join('\n\n');
  const facts = paras.map((p, i) => {
    const first = p.split(/(?<=[.!?])\s/)[0];
    const present = output.includes(first);
    return {id: `F${i + 1}`, category: 'instruction', label: first.slice(0, 80), sourceQuote: first, outputQuote: present ? first : '', status: present ? 'matched' : 'missing', explanation: 'Offline stub: exact first-sentence match only.', section: i};
  });
  return {facts, notes: ['Offline stub verifier, not a model.']};
}

// Milliseconds until a rate limit resets, from OpenRouter's headers when present.
function resetWait(response) {
  const reset = Number(response.headers.get('x-ratelimit-reset'));
  if (reset > 1e12) return Math.max(0, reset - Date.now());
  const retryAfter = Number(response.headers.get('retry-after'));
  return retryAfter > 0 ? retryAfter * 1000 : null;
}

async function rateLimited(wait, attempt) {
  // Short waits are the per-minute limit; long or repeated ones mean the daily cap.
  const daily = (wait ?? 0) > 120000 || (wait === null && attempt >= 5);
  if (!daily) {await sleep((wait ?? 2 ** attempt * 5000) + Math.random() * 1000); return;}
  const until = new Date(Date.now() + (wait ?? 3600000));
  if (!waitForReset) throw fatal(`Rate limit reached (for free models, the daily cap). Rerun after ${until.toISOString()} to resume, or pass --wait.`);
  console.log(`Rate limit reached; waiting until ${until.toISOString()} (keep the computer awake).`);
  await sleep((wait ?? 3600000) + 60000);
}

async function callProvider(body, cacheKey, useCache) {
  const file = path.join(cacheDir, `${cacheKey}.json`);
  if (useCache && existsSync(file)) return {...JSON.parse(await readFile(file, 'utf8')), cached: true};
  const started = Date.now();
  let json, status = 200;
  if (body.model.startsWith('stub/')) json = {choices: [{message: {content: JSON.stringify(stubResponse(body))}}], usage: {prompt_tokens: 0, completion_tokens: 0, cost: 0}};
  else {
    const key = process.env.OPENROUTER_API_KEY;
    if (!key) throw fatal('OPENROUTER_API_KEY is not set. Put it in the repo-root .env and run node --env-file=../.env …');
    for (let attempt = 0, limited = 0; ; attempt++) {
      let response;
      try {
        response = await fetch('https://openrouter.ai/api/v1/chat/completions', {method: 'POST', headers: {'Content-Type': 'application/json', Authorization: `Bearer ${key}`, 'HTTP-Referer': 'https://clearline.app', 'X-Title': 'Clearline evaluation'}, body: JSON.stringify(body), signal: AbortSignal.timeout(300000)});
      } catch (error) {
        if (attempt < 4) {await sleep(2 ** attempt * 2000 + Math.random() * 1000); continue;}
        throw error;
      }
      const text = await response.text();
      try {json = JSON.parse(text);} catch {json = undefined;}
      status = Number(json?.error?.code) || response.status;
      if (response.ok && json && !json.error) break;
      const message = json?.error?.message || text.slice(0, 300);
      if (status === 401 || status === 402) throw fatal(`OpenRouter returned ${status} (key or credits): ${message}`);
      if (status === 404 || /data policy|privacy/i.test(message)) throw fatal(`${PRIVACY_HINT} (${status}: ${message})`);
      if (status === 429) {await rateLimited(resetWait(response), limited++); attempt = -1; continue;}
      if (!(status >= 500 || json?.error) || attempt >= 4) throw Object.assign(new Error(`OpenRouter returned ${status}: ${message}`), {status});
      await sleep(2 ** attempt * 2000 + Math.random() * 1000);
    }
  }
  const record = {response: json, latency_ms: Date.now() - started, status, fetched_at: new Date().toISOString()};
  if (useCache) {await mkdir(cacheDir, {recursive: true}); await writeFile(file, JSON.stringify(record));}
  return {...record, cached: false};
}

async function freeQuota() {
  const key = process.env.OPENROUTER_API_KEY;
  if (!key) return null;
  try {
    const response = await fetch('https://openrouter.ai/api/v1/key', {headers: {Authorization: `Bearer ${key}`}, signal: AbortSignal.timeout(20000)});
    return response.ok ? (await response.json()).data?.free_model_daily_requests ?? null : null;
  } catch {
    return null;
  }
}

const agents = await loadLib();
const jobs = await readJsonl(path.join(expDir, 'jobs.jsonl'));
const resultsFile = path.join(expDir, 'results.jsonl');
const done = new Set((await readJsonl(resultsFile)).filter(r => r.ok || r.error_kind === 'schema').map(r => r.job_id));
const todo = jobs.filter(j => !done.has(j.job_id) && !j.model.startsWith('rules/') && (!onlyModels?.length || onlyModels.includes(j.model))).slice(0, limit);
const byModel = todo.reduce((m, j) => ({...m, [j.model]: (m[j.model] || 0) + 1}), {});
console.log(`${jobs.length} jobs, ${done.size} done, ${todo.length} to run`, byModel);
const usesFree = todo.some(j => j.model.endsWith(':free'));
// Free models allow about 20 requests a minute: default to one call at a time, ~3.2 s apart.
const concurrency = Number(flag('concurrency', usesFree ? '1' : '4'));
const delayMs = Number(flag('delay', usesFree ? '3200' : '0'));
if (usesFree) {
  const quota = await freeQuota();
  console.log(quota ? `Free-model requests today (UTC): ${JSON.stringify(quota)}` : 'Free-model quota: unavailable (no key yet, or not reported).');
  console.log(`Pacing: concurrency ${concurrency}, ${delayMs} ms between calls.`);
}
if (has('dry-run') || !todo.length) process.exit(0);

let spent = 0, finished = 0, failed = 0, stopped = false, writes = Promise.resolve();
const write = rec => (writes = writes.then(() => appendFile(resultsFile, JSON.stringify(rec) + '\n')));

// Returns true when a network call was made (so the caller paces the next one).
async function runJob(job) {
  const body = {...agents.makeAgentRequest(job.request, {model: job.model, writer: job.writer}), usage: {include: true}, provider: {require_parameters: true}};
  const promptSha = sha(body.messages[0].content).slice(0, 12);
  const base = {job_id: job.job_id, model: job.model, writer: job.writer || null, action: job.request.action, prompt_sha: promptSha};
  let call;
  try {
    call = await callProvider(body, sha(JSON.stringify(body) + `#${job.sample || 0}`), !has('no-cache'));
  } catch (error) {
    if (error.fatal) {stopped = true; console.error(error.message);}
    else failed++;
    if (!error.fatal) await write({...base, ok: false, error_kind: 'provider', error: error.message, finished_at: new Date().toISOString()});
    return !error.fatal;
  }
  const usage = call.response.usage || {};
  if (!call.cached) spent += Number(usage.cost || 0);
  const meta = {...base, latency_ms: call.latency_ms, cached: call.cached, provider: call.response.provider || null, usage: {prompt_tokens: usage.prompt_tokens, completion_tokens: usage.completion_tokens, cost: usage.cost ?? null}, finished_at: new Date().toISOString()};
  let raw;
  try {
    raw = agents.extractAgentOutput(call.response);
    const result = agents.finishAgent(job.request, structuredClone(raw));
    finished++;
    await write({...meta, ok: true, result, raw});
  } catch (error) {
    failed++;
    await write({...meta, ok: false, error_kind: 'schema', error: String(error.message).slice(0, 500), raw: raw ?? null});
  }
  return !call.cached;
}

const queue = [...todo];
const t0 = Date.now();
let lastReport = 0;
await Promise.all(Array.from({length: Math.max(1, concurrency)}, async () => {
  while (queue.length && !stopped) {
    if (spent >= maxCost) {stopped = true; console.error(`Stopped: spend $${spent.toFixed(4)} reached --max-cost ${maxCost}.`); break;}
    const job = queue.shift();
    const called = await runJob(job);
    if (stopped && !called) queue.unshift(job);
    const n = finished + failed;
    if (n !== lastReport && (n % 10 === 0 || usesFree)) {
      lastReport = n;
      console.log(`${n}/${todo.length}  ok=${finished} failed=${failed}  spent=$${spent.toFixed(4)}  ${((Date.now() - t0) / 1000).toFixed(0)}s`);
    }
    if (called && delayMs && queue.length && !stopped) await sleep(delayMs);
  }
}));
await writes;
console.log(`Done: ok=${finished} failed=${failed} spent=$${spent.toFixed(4)} remaining=${queue.length}`);
process.exit(stopped && queue.length ? 3 : 0);
