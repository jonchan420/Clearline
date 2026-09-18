import {requestSchema,runAgent} from '@/lib/agents';
export async function POST(request:Request){
 const headers={'Cache-Control':'no-store','Content-Type':'application/json'};
 const fail=(error:string,status=400)=>Response.json({error},{status,headers});
 const origin=request.headers.get('origin');
 if(origin&&origin!==new URL(request.url).origin)return fail('Cross-origin requests are not allowed.',403);
 if(!request.headers.get('content-type')?.includes('application/json'))return fail('Send a JSON request.',415);
 if(Number(request.headers.get('content-length')||0)>140000)return fail('Document is too large.',413);
 try{const text=await request.text();if(text.length>140000)return fail('Document is too large.',413);let body;try{body=JSON.parse(text)}catch{return fail('Invalid JSON request.');}const parsed=requestSchema.safeParse(body);if(!parsed.success)return fail('Check your document, language, and source text. Source text must contain 80–24,000 characters.');const result=await runAgent(parsed.data);return Response.json(result,{headers});}
 catch(error){if(error instanceof Error&&['TimeoutError','AbortError'].includes(error.name))return fail('The agent took too long. Try a shorter document excerpt.',504);if(error instanceof Error&&error.name==='ZodError')return fail('The agent returned an incomplete fact structure. Try again with a shorter excerpt.',502);return fail(error instanceof Error?error.message:'The request failed. Please try again.',502);}
}
