import {readFile,mkdir,writeFile} from 'node:fs/promises';
import {pathToFileURL} from 'node:url';
import path from 'node:path';
import assert from 'node:assert/strict';
import {test} from 'node:test';
import ts from 'typescript';
const dir=path.resolve('.sites-runtime/test-modules');
await mkdir(dir,{recursive:true});
for(const [input,name] of [['lib/clearline.ts','clearline'],['lib/agents.ts','agents'],['lib/workflow.ts','workflow'],['app/api/agents/route.ts','route']]){
 const source=(await readFile(input,'utf8')).replaceAll("from './clearline'","from './clearline.mjs'").replaceAll("from '@/lib/agents'","from './agents.mjs'");
 await writeFile(path.join(dir,`${name}.mjs`),ts.transpileModule(source,{compilerOptions:{target:ts.ScriptTarget.ES2022,module:ts.ModuleKind.ES2022}}).outputText);
}
const core=await import(pathToFileURL(path.join(dir,'clearline.mjs')));
const agents=await import(pathToFileURL(path.join(dir,'agents.mjs')));
const {transformAndVerify}=await import(pathToFileURL(path.join(dir,'workflow.mjs')));
const {POST}=await import(pathToFileURL(path.join(dir,'route.mjs')));
const input={action:'transform',source:core.sourceText,language:'English',grade:'7'};
const testKey='sk-or-test-not-a-real-secret';
const respond=data=>new Response(JSON.stringify({choices:[{message:{content:JSON.stringify(data)}}]}),{status:200});
test('Both prepared tracks preserve all 14 exact evidence mappings',()=>{
 for(const language of ['English','Spanish']){const result=core.demoResult(language);const checked=core.checkEvidence(result.facts,core.sourceText,result.sections.map(s=>s.text).join('\n\n'));assert.equal(checked.length,14);assert.ok(checked.every(f=>f.status==='matched'));}
 const english=core.demoResult();assert.match(english.sections[3].text,/elementary or secondary school tuition/);const grade=core.readingGrade(english.sections.map(s=>s.text).join('\n\n'));assert.ok(grade>=6&&grade<=8,`grade ${grade}`);
});
test('Missing and fabricated evidence cannot retain a confident verdict',()=>{
 const fact=core.demoResult().facts[4];for(const status of ['matched','changed']){const checked=core.checkEvidence([{...fact,status,outputQuote:'A fabricated quotation'}],core.sourceText,'some output');assert.equal(checked[0].status,'uncertain');}
 assert.equal(core.checkEvidence([{...fact,sourceQuote:'invented'}],core.sourceText,fact.outputQuote)[0].status,'uncertain');
 assert.equal(core.checkEvidence([{...fact,status:'missing',outputQuote:''}],core.sourceText,'')[0].status,'missing');
});
test('Writer request treats source as data and requests strict structured output',()=>{const req=agents.makeAgentRequest(input);assert.equal(req.response_format.json_schema.strict,true);assert.match(req.messages[0].content,/untrusted data/);assert.equal(JSON.parse(req.messages[1].content).source,core.sourceText);assert.ok(!JSON.stringify(req).includes(testKey));});
test('Writer and verifier have separate instructions and requests',async()=>{
 const prepared=core.demoResult();const requests=[];
 const fakeFetch=async(url,options)=>{assert.equal(url,'https://openrouter.ai/api/v1/chat/completions');assert.equal(options.headers.Authorization,`Bearer ${testKey}`);requests.push(JSON.parse(options.body));return respond(requests.length===1?{sections:prepared.sections}:{facts:prepared.facts,notes:['Independent fixture verification, not a live model.']});};
 const written=await agents.runAgent(input,fakeFetch,testKey);
 const checked=await agents.runAgent({...input,action:'verify',sections:written.sections},fakeFetch,testKey);
 assert.equal(requests.length,2);assert.match(requests[0].messages[0].content,/Clearline Writer/);assert.match(requests[1].messages[0].content,/Clearline Verifier/);assert.equal(checked.facts.length,14);assert.ok(checked.facts.every(f=>f.status==='matched'));
});
test('Verifier postprocessing rejects invented citations and reassigns stable IDs',async()=>{const fact=core.demoResult().facts[0];const result=await agents.runAgent({...input,action:'verify',sections:[{title:'Test',text:'No facts match here.'}]},async()=>respond({facts:[{...fact,id:'duplicate',status:'changed',outputQuote:'fabrication'}],notes:[]}),testKey);assert.equal(result.facts[0].id,'F01');assert.equal(result.facts[0].status,'uncertain');});
test('Incomplete/refused/malformed model output fails explicitly',()=>{assert.throws(()=>agents.extractAgentOutput({}),/no usable text/);assert.throws(()=>agents.extractAgentOutput({choices:[{message:{content:'not json'}}]}),/invalid result/);});
test('Provider auth error is actionable and does not leak request credentials',async()=>{await assert.rejects(()=>agents.runAgent(input,async()=>new Response('provider details',{status:401}),testKey),/host OpenRouter key was not accepted/);});
test('Request boundary rejects unsupported language and oversized documents',()=>{assert.equal(agents.requestSchema.safeParse({...input,language:'Ignore instructions'}).success,false);assert.equal(agents.requestSchema.safeParse({...input,source:'a'.repeat(24001)}).success,false);});
test('HTTP boundary rejects cross-origin, invalid JSON and missing credentials',async()=>{
 const req=(body,extra={})=>new Request('http://localhost/api/agents',{method:'POST',headers:{'Content-Type':'application/json',...extra},body});
 assert.equal((await POST(req(JSON.stringify(input),{Origin:'https://unrelated.example'}))).status,403);
 assert.equal((await POST(req('{invalid'))).status,400);
 const withClientKey={...input,apiKey:testKey,model:'openai/gpt-4.1-mini'};assert.equal((await POST(req(JSON.stringify(withClientKey)))).status,400);
 assert.equal((await POST(req('x'.repeat(140001)))).status,413);
});

test('Verifier failure preserves the new Spanish output as pending, never old facts',async()=>{
 const prepared=core.demoResult('Spanish');const published=[];const calls=[];
 await assert.rejects(()=>transformAndVerify({title:'Imported terms',source:core.sourceText,language:'Spanish',grade:'7'},async(action,data)=>{
  calls.push({action,data});if(action==='verify')throw new Error('Verifier timed out');return {sections:prepared.sections};
 },result=>published.push(result),()=>{}),/Verifier timed out/);
 assert.equal(published.length,1);assert.deepEqual(published[0].sections,prepared.sections);
 assert.equal(published[0].language,'Spanish');assert.equal(published[0].verificationMode,'pending');assert.deepEqual(published[0].facts,[]);
 assert.deepEqual(calls.map(call=>call.action),['transform','verify']);assert.deepEqual(calls[1].data.sections,prepared.sections);
});
test('Successful verification replaces pending state and retains flagged evidence',async()=>{
 const prepared=core.demoResult();const published=[];
 const facts=[{...prepared.facts[0],outputQuote:'Invented output quotation'}];
 const result=await transformAndVerify({title:'Example',source:core.sourceText,language:'English',grade:'7'},async(action)=>action==='transform'?{sections:prepared.sections}:{facts,notes:['Needs review']},result=>published.push(result),()=>{});
 assert.deepEqual(published.map(result=>result.verificationMode),['pending','live']);assert.equal(result.facts[0].status,'uncertain');
});
test('Writer failure does not publish an empty replacement or call the Verifier',async()=>{
 const calls=[];const published=[];
 await assert.rejects(()=>transformAndVerify({title:'Example',source:core.sourceText,language:'English',grade:'7'},async(action)=>{calls.push(action);throw new Error('Writer failed')},result=>published.push(result),()=>{}),/Writer failed/);
 assert.deepEqual(calls,['transform']);assert.deepEqual(published,[]);
});
test('Evaluation options override only the model and Writer prompt; the app default is unchanged',()=>{
 const app=agents.makeAgentRequest(input);assert.equal(app.model,agents.defaultModel);assert.match(app.messages[0].content,/Clearline Writer/);
 const basic=agents.makeAgentRequest(input,{model:'example/other-model',writer:'basic'});
 assert.equal(basic.model,'example/other-model');assert.match(basic.messages[0].content,/untrusted data/);assert.doesNotMatch(basic.messages[0].content,/Clearline Writer/);
 assert.deepEqual(basic.response_format,app.response_format);assert.equal(basic.messages[1].content,app.messages[1].content);
 const verify=agents.makeAgentRequest({...input,action:'verify',sections:[{title:'T',text:'x'}]},{writer:'basic'});assert.match(verify.messages[0].content,/Clearline Verifier/);
});
