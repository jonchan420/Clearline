import {checkEvidence, type Result, type Section, type Fact} from './clearline';

type AgentCall = (action:string, data:Record<string,unknown>) => Promise<{sections:Section[];facts:Fact[];notes:string[]}>;

// Publish the Writer result before verification so a failed check cannot lose it.
export async function transformAndVerify(
 input:{title:string;source:string;language:string;grade:string},
 callAgent:AgentCall,
 publish:(result:Result)=>void,
 progress:(message:string)=>void,
){
 progress('Agent 1 is rewriting your document…');
 const written=await callAgent('transform',{source:input.source,language:input.language,grade:input.grade});
 const candidate:Result={title:input.title,sections:written.sections,facts:[],language:input.language,mode:'live',verificationMode:'pending',notes:['Source-fidelity verification has not completed. Re-check facts before relying on this output.']};
 publish(candidate);
 progress('Agent 2 is checking source fidelity…');
 const verified=await callAgent('verify',{source:input.source,sections:written.sections,language:input.language});
 const result:Result={...candidate,facts:checkEvidence(verified.facts,input.source,written.sections.map(s=>s.text).join('\n\n')),notes:verified.notes,verificationMode:'live'};
 publish(result);
 return result;
}
