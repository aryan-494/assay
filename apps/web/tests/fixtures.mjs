export const WS = "f0000000-0000-4000-8000-000000000001";
export const CID = "f0000000-0000-4000-8000-000000000002";
export const MID = "f0000000-0000-4000-8000-000000000003";
export const ASSISTANT = "f0000000-0000-4000-8000-000000000004";
export const RUN = "f0000000-0000-4000-8000-000000000005";
export const USER = "f0000000-0000-4000-8000-000000000006";
export const OTHER = "f0000000-0000-4000-8000-000000000007";
export const CITE = { ordinal: 1, chunkId: "f0000000-0000-4000-8000-000000000008",
  documentId: "f0000000-0000-4000-8000-000000000009", filename: "policy.pdf", page: 3,
  snippet: "Refunds within 14 days.", score: 0.5 };
export const ANSWER = "Refunds are available within 14 days [1]. ✅";
export const META = { runId: RUN, grounded: true, refusalReason: null, regenerations: 0, route: "in_scope",
  truncated: false, latencyMs: 150, costUsd: 0, priceKnown: false };
export const ACCEPTED = { messageId: ASSISTANT, userMessageId: MID, replayed: false };
export const COMPLETED = { ...META, messageId: ASSISTANT, userMessageId: MID, status: "complete", replayed: false };
export const PROBLEM = { type: "urn:assay:problem:llm_timeout", title: "Timed Out", status: 504,
  detail: "The language model timed out.", code: "llm_timeout", messageId: ASSISTANT, userMessageId: MID, recorded: true };
export const TURN = { userMessageId: MID, messageId: ASSISTANT, conversationId: CID, question: "Refund policy?",
  answer: ANSWER, status: "complete", createdAt: "2026-01-01T00:00:00Z", errorCode: null, final: META, citations: [CITE] };
export const WORKSPACE = { id: WS, name: "Workspace", slug: "workspace", role: "owner", settings: {}, createdAt: "2026-01-01T00:00:00Z" };
export const CONVERSATION = { id: CID, title: "Refund policy", createdAt: TURN.createdAt, updatedAt: TURN.createdAt };
export const SESSION = (token = "head.old.signature", id = USER) => ({
  accessToken: token, tokenType: "Bearer", expiresIn: 900, user: { id, email: "test@example.test", displayName: "Test User" },
});
export const frames = (replayed = false) => [
  ["message.accepted", { ...ACCEPTED, replayed }],
  ...(replayed ? [] : [["run.started", { runId: RUN, cache: "none" }],
    ["step.started", { node: "classify" }], ["step.completed", { node: "classify", durationMs: 5, summary: {} }],
    ["step.started", { node: "finalize" }], ["step.completed", { node: "finalize", durationMs: 5, summary: {} }]]),
  ["token", { text: ANSWER }], ["citations", [CITE]],
  ["message.completed", { ...COMPLETED, replayed }],
];
export const wire = events => events.map(([name, data], i) => "id: " + (i + 1) + "\nevent: " + name + "\ndata: " + JSON.stringify(data) + "\n\n").join("");
export const sse = events => new Response(wire(events), { headers: { "Content-Type": "text/event-stream; charset=utf-8" } });
export const response = (value, status = 200) => new Response(JSON.stringify(value), { status, headers: { "Content-Type": "application/json" } });
export const deferred = () => { let resolve, reject; const promise = new Promise((r, j) => { resolve = r; reject = j; }); return { promise, resolve, reject }; };
