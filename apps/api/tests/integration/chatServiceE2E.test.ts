/** Explicit gate: real Node HTTP -> authenticated Uvicorn -> FTS -> durable
 * grounded run -> Express SSE -> the actual browser protocol reader.
 */
import { randomUUID } from "node:crypto";
import { sql } from "drizzle-orm";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { closeDb } from "../../src/db/client";
import { withTenant } from "../../src/db/withTenant";
import { readChatStream, type StreamProgress } from "../../../web/src/lib/chat-stream";
import { bearer } from "../helpers/testApp";
import { answerFor, messages, newConversation, QUESTION, until, world, type TestCorpus, type World } from "../helpers/day13E2E";

describe.skipIf(process.env.ASSAY_SERVICE_E2E !== "1")("Day 13 real private-service path", () => {
  let w: World, a: TestCorpus, b: TestCorpus;
  beforeAll(async () => {
    w = await world();
    a = await w.seed(14); b = await w.seed(21);
  },60_000);
  afterAll(async () => { try { await w?.stop(); } finally { await closeDb(); } },30_000);

  function send(c: TestCorpus,cid: string,body: {id: string;content: string;pipeline: {topK: number}}, signal?: AbortSignal) {
    return fetch(w.url+messages(c,cid), {method:"POST",headers:{...bearer(c.user),"Content-Type":"application/json"},
      body:JSON.stringify(body),signal:signal??AbortSignal.timeout(45_000)});
  }
  const input = (content = QUESTION) => ({id:randomUUID(),content,pipeline:{topK:3}});
  async function ask(c: TestCorpus,cid: string,body: ReturnType<typeof input>, progress?: (p: StreamProgress)=>void) {
    const res = await send(c,cid,body);
    expect(res.status).toBe(200);
    return readChatStream(res,body.id,progress);
  }
  async function saved(c: TestCorpus,cid: string,mid: string) {
    const res = await w.app.http.get(messages(c,cid)+"/"+mid).set(bearer(c.user));
    expect(res.status).toBe(200);
    return res.body;
  }
  async function rows(c: TestCorpus,query: ReturnType<typeof sql>): Promise<Record<string,any>[]> {
    const result = await withTenant(c.ws,tx=>tx.execute(query));
    return (result as unknown as {rows:Record<string,any>[]}).rows;
  }

  it("streams real retrieval/verification steps and publishes a matching durable answer and accounting", async () => {
    const cid = await newConversation(w.app,a), body = input();
    const progress: StreamProgress[] = [];
    const r = await ask(a,cid,body,p=>progress.push(p));
    expect(r.kind).toBe("completed");
    if (r.kind !== "completed") throw new Error("Expected verified completion");
    expect(r.answer).toBe(answerFor(14));
    expect(r.completion).toMatchObject({grounded:true,status:"complete",priceKnown:false,replayed:false});
    expect(r.citations).toMatchObject([{ordinal:1,documentId:a.doc,chunkId:a.chunk,filename:a.filename,page:3,snippet:a.source}]);
    expect(progress.at(-1)?.steps.map(s=>s.node)).toEqual(expect.arrayContaining(["retrieve","generate","verify","finalize"]));
    expect(progress.every(p=>!Object.hasOwn(p,"answer")&&!Object.hasOwn(p,"citations"))).toBe(true);
    const turn = await saved(a,cid,body.id);
    expect(turn).toMatchObject({messageId:r.completion.messageId,answer:r.answer,status:"complete",
      final:{runId:r.completion.runId,grounded:true},citations:r.citations});
    const dbRun = (await rows(a,sql`SELECT source,status,grounded,conversation_id,message_id,answer,input_tokens,output_tokens
      FROM query_runs WHERE id=${r.completion.runId}`))[0]!;
    expect(dbRun).toMatchObject({source:"chat",status:"succeeded",grounded:true,conversation_id:cid,message_id:turn.messageId,answer:r.answer});
    const calls = await rows(a,sql`SELECT purpose,input_tokens,output_tokens,price_known FROM llm_calls WHERE run_id=${r.completion.runId}`);
    expect(calls.map(c=>c.purpose).sort()).toEqual(["classify","generate","grade","rewrite","verify"]);
    expect(calls.every(c=>c.price_known===false)).toBe(true);
    expect(dbRun.input_tokens).toBe(calls.reduce((sum,c)=>sum+Number(c.input_tokens),0));
    expect(dbRun.output_tokens).toBe(calls.reduce((sum,c)=>sum+Number(c.output_tokens),0));
    expect((await rows(a,sql`SELECT count(*)::int AS n FROM run_steps WHERE run_id=${r.completion.runId}`))[0]!.n).toBeGreaterThan(0);
  });

  it("replays the exact terminal response without another linked run; conflicting input is rejected", async () => {
    const cid = await newConversation(w.app,a), body = input(), first = await ask(a,cid,body);
    const replay = await ask(a,cid,body);
    expect(first.kind).toBe("completed"); expect(replay.kind).toBe("completed");
    if (first.kind!=="completed"||replay.kind!=="completed") throw new Error("Expected terminal replay");
    expect(replay.answer).toEqual(first.answer);
    expect(replay.completion).toEqual({...first.completion,replayed:true});
    expect((await rows(a,sql`SELECT count(*)::int AS n FROM query_runs WHERE message_id=${first.completion.messageId}`))[0]!.n).toBe(1);
    expect((await send(a,cid,{...body,content:"Different question"})).status).toBe(422);
  });

  it("refuses insufficient evidence and never publishes fabricated citations", async () => {
    const cid = await newConversation(w.app,a), body = input("What color is the moon base?");
    const r = await ask(a,cid,body);
    expect(r.kind).toBe("completed");
    if (r.kind!=="completed") throw new Error("Expected a saved refusal");
    expect(r.completion.status).toBe("refused");
    expect(r.completion.grounded).not.toBe(true);
    expect(r.citations).toEqual([]);
    expect(await saved(a,cid,body.id)).toMatchObject({status:"refused",citations:[]});
  });

  it("identical question in two tenants returns only its own source and private conversation is inaccessible", async () => {
    const cid = await newConversation(w.app,b), body = input(), r = await ask(b,cid,body);
    expect(r.kind).toBe("completed");
    if (r.kind!=="completed") throw new Error("Expected tenant B answer");
    expect(r.answer).toBe(answerFor(21));
    expect(r.citations).toMatchObject([{documentId:b.doc,chunkId:b.chunk,filename:b.filename}]);
    expect(JSON.stringify(r)).not.toContain(a.doc);
    expect((await w.app.http.get(messages(b,cid)+"/"+body.id).set(bearer(a.user))).status).toBe(404);
  });

  it("disconnecting the public subscriber does not cancel durable verification", async () => {
    const cid = await newConversation(w.app,a), body = input("Slow fixture: how many days do refunds take?");
    const disconnect = new AbortController();
    const result = readChatStream(await send(a,cid,body,disconnect.signal),body.id,p=>{
      if (p.runId) disconnect.abort();
    }).then(()=>false,()=>true);
    expect(await result).toBe(true);
    const turn = await until(()=>saved(a,cid,body.id),t=>t.status==="complete"||t.status==="failed"||t.status==="refused","detached completion",20_000);
    expect(turn).toMatchObject({status:"complete",answer:answerFor(14),final:{grounded:true}});
  });

  it("explicit cancellation stops the actual private run and never emits an answer", async () => {
    const cid = await newConversation(w.app,a), body = input("Slow fixture: refunds cancellation");
    let runId: string|null = null;
    const stream = ask(a,cid,body,p=>{ if(p.runId) runId=p.runId; });
    // Attach rejection handler immediately to avoid an unhandled rejection while polling.
    void stream.catch(()=>undefined);
    try {
      await until(async()=>runId,Boolean,"run admission",10_000);
      const res = await w.app.http.post(messages(a,cid)+"/"+body.id+"/cancel").set(bearer(a.user)).send({});
      expect(res.status).toBe(202);
      expect(res.body).toEqual({status:"requested"});
      const r = await stream;
      expect(r).toMatchObject({kind:"failed",problem:{code:"cancelled",recorded:true}});
      expect(await saved(a,cid,body.id)).toMatchObject({status:"failed",answer:"",citations:[]});
      const run = await until(async()=>(await rows(a,sql`SELECT status,error,answer FROM query_runs WHERE id=${runId}`))[0],
        value=>value?.status==="failed","private cancellation persistence",15_000);
      expect(run).toMatchObject({status:"failed",error:"cancelled",answer:null});
    } finally { await stream.catch(()=>undefined); }
  });
});
