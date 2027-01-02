import assert from "node:assert/strict";
import { test } from "node:test";
import { BrowserApi, ApiError } from "../src/lib/api-client.ts";
import { parseCaseDetail, parseDatasetDetail, parseDatasetSummary, parseCasePage, parseProblems } from "../src/lib/eval-contract.ts";
import {
  canonicalJson, checklistComplete, checklistPayload, draftChanged, freezeReadiness, sha256Hex, suggestLineage, validateDraft, verifyGoldenExport,
  typeDistribution, reviewedShare, problemLabel, allEvidenceValid,
} from "../src/lib/eval-logic.ts";
import { queryKeys } from "../src/lib/query-keys.ts";
import { uiError } from "../src/lib/ui-errors.ts";
import { WS, USER, SESSION, response } from "./fixtures.mjs";

const DS = "e0000000-0000-4000-8000-000000000001";
const CASE = "e0000000-0000-4000-8000-000000000002";
const DOC = "e0000000-0000-4000-8000-000000000003";
const H = "a".repeat(64);
const counts = (t = 3, p = 1, a = 1, r = 1) => ({ total: t, pending: p, approved: a, rejected: r });
const summary = (o = {}) => ({ id: DS, name: "cand-1", description: null, kind: "synthetic", frozenAt: null, createdAt: "2027-01-01T00:00:00.000Z",
  lineage: null, version: null, sourceDatasetId: null, counts: counts(), ...o });
const detail = (o = {}) => ({ id: DS, name: "cand-1", description: null, kind: "synthetic", createdAt: "2027-01-01T00:00:00.000Z", frozenAt: null, lineage: null,
  version: null, sourceDatasetId: null, snapshotSha256: null, approvalSnapshot: H, generation: null, golden: null, goldenDescendants: [],
  stats: { ...counts(), byType: { single_hop: { total: 2, approved: 1 }, multi_hop: { total: 0, approved: 0 }, unanswerable: { total: 1, approved: 0 } } }, ...o });
const evidence = (o = {}) => ({ id: "7", documentId: DOC, filename: "policy.txt", parseVersion: "p1", charStart: 10, charEnd: 20, text: "abcdefghij",
  status: "valid", before: "xx", after: "yy", ...o });
const caseDetail = (o = {}) => ({ id: CASE, datasetId: DS, caseType: "single_hop", question: "What is the refund window?", referenceAnswer: "14 days",
  reviewStatus: "pending", revision: 1, reviewedBy: null, reviewedAt: null, evidenceCount: 1, createdAt: "2027-01-01T00:00:00.000Z", datasetFrozen: false,
  datasetKind: "synthetic", reviewNote: null, reviewChecklist: null, sourceCaseId: null, evidenceShapeProblem: null, evidence: [evidence()],
  provenance: { promptVersion: "v1", generatedAt: null, generator: { provider: "p", model: "m" }, criticModel: { provider: null, model: null },
    critic: { reason: "ok", answerable: true }, support: {}, retrieval: {}, dedup: { nearestSimilarity: 0.4 }, corpusVersionStart: 3, corpusVersionAtPersist: 3 }, ...o });

test("dataset and case contracts accept the server shape and reject drift", () => {
  assert.equal(parseDatasetSummary(summary()).counts.total, 3);
  assert.equal(parseDatasetDetail(detail()).stats.byType.single_hop.approved, 1);
  assert.equal(parseCaseDetail(caseDetail()).evidence[0].status, "valid");
  assert.throws(() => parseDatasetSummary({ ...summary(), extra: 1 }));
  assert.throws(() => parseDatasetSummary(summary({ counts: counts(3, 1, 1, 0) })), "counts must add up");
  assert.throws(() => parseDatasetSummary(summary({ kind: "trusted" })));
  assert.throws(() => parseDatasetDetail(detail({ approvalSnapshot: "nothex" })));
  assert.throws(() => parseCaseDetail(caseDetail({ reviewStatus: "done" })));
  assert.throws(() => parseCaseDetail(caseDetail({ evidence: [] })), "evidence list must match evidenceCount");
  assert.throws(() => parseCaseDetail(caseDetail({ evidence: [evidence({ status: "unknown" })] })));
  assert.throws(() => parseCaseDetail(caseDetail({ evidence: [evidence({ charEnd: 10 })] })), "empty span");
  assert.throws(() => parseCasePage({ items: [], nextCursor: null, extra: 1 }));
  assert.deepEqual(parseProblems([{ caseId: CASE, problem: "duplicate_question" }]), [{ caseId: CASE, problem: "duplicate_question" }]);
  assert.throws(() => parseProblems([{ caseId: "nope" }]));
});

test("evidence text is plain data: markup in the stored text survives as text, not structure", () => {
  const c = parseCaseDetail(caseDetail({ evidence: [evidence({ text: "<img src=x onerror=alert(1)>", before: "<b>", after: "" })] }));
  assert.equal(c.evidence[0].text, "<img src=x onerror=alert(1)>");
});

test("checklist: approval payload exists only when every item is ticked, and carries nothing else", () => {
  assert.equal(checklistComplete("single_hop", { questionClear: true }), false);
  const all = { questionClear: true, answerCorrect: true, evidenceValid: true, typeCorrect: true, junk: true };
  assert.deepEqual(checklistPayload("single_hop", all), { questionClear: true, answerCorrect: true, evidenceValid: true, typeCorrect: true });
  assert.throws(() => checklistPayload("single_hop", { ...all, evidenceValid: false }));
  assert.equal(checklistComplete("unanswerable", { questionClear: true, genuinelyUnanswerable: true, typeCorrect: true }), true);
  assert.equal(checklistComplete("unanswerable", { questionClear: true, answerCorrect: true, evidenceValid: true, typeCorrect: true }), false);
});

test("draft validation mirrors the server limits", () => {
  const ok = { question: "What is the refund window?", referenceAnswer: "14 days", caseType: "single_hop", reviewNote: "" };
  assert.deepEqual(validateDraft("single_hop", ok, 1), {});
  assert.ok(validateDraft("single_hop", { ...ok, question: "Short?" }, 1).question);
  assert.ok(validateDraft("single_hop", { ...ok, question: "line one\nline two is here" }, 1).question);
  assert.ok(validateDraft("single_hop", { ...ok, referenceAnswer: " " }, 1).referenceAnswer);
  assert.ok(validateDraft("single_hop", { ...ok, caseType: "multi_hop" }, 1).caseType);
  assert.ok(validateDraft("multi_hop", { ...ok, caseType: "single_hop" }, 2).caseType);
  assert.ok(validateDraft("unanswerable", { ...ok, caseType: "unanswerable" }, 0).referenceAnswer);
  assert.deepEqual(validateDraft("unanswerable", { ...ok, referenceAnswer: "", caseType: "unanswerable" }, 0), {});
  assert.equal(draftChanged(ok, { ...ok, question: "  What is the refund window?  " }), false);
  assert.equal(draftChanged(ok, { ...ok, referenceAnswer: "15 days" }), true);
});

test("freeze readiness: role, state, approvals and the 40-60 recommendation", () => {
  const d = parseDatasetDetail(detail());
  assert.equal(freezeReadiness(d, "member").canFreeze, false);
  const r = freezeReadiness(d, "admin");
  assert.equal(r.canFreeze, true);
  assert.ok(r.warnings.some(w => w.includes("recommended")), "below 40 is flagged, not hidden");
  assert.ok(r.warnings.some(w => w.includes("pending")));
  assert.equal(freezeReadiness(parseDatasetDetail(detail({ stats: { ...counts(1, 1, 0, 0), byType: { single_hop: { total: 1, approved: 0 }, multi_hop: { total: 0, approved: 0 }, unanswerable: { total: 0, approved: 0 } } } })), "owner").canFreeze, false);
  assert.equal(freezeReadiness(parseDatasetDetail(detail({ frozenAt: "2027-01-02T00:00:00.000Z" })), "owner").canFreeze, false);
  assert.equal(freezeReadiness(parseDatasetDetail(detail({ kind: "golden" })), "owner").canFreeze, false);
  assert.equal(suggestLineage("Cand 1 (Q&A)!"), "cand-1-q-a");
  assert.equal(suggestLineage("!!"), "golden-set");
  assert.equal(typeDistribution(d).find(t => t.type === "single_hop").total, 2);
  assert.ok(Math.abs(reviewedShare(d) - 2 / 3) < 1e-9);
  assert.equal(problemLabel("__proto__"), "needs attention");
  assert.equal(allEvidenceValid([evidence(), evidence({ status: "text_mismatch" })]), false);
});

const fakeApi = async (handler) => {
  const api = new BrowserApi({ authLock: op => op(), fetch: async (path, init) => {
    if (path === "/v1/auth/login") return response(SESSION());
    return handler(path, init);
  } });
  await api.login({ email: "test@example.test", password: "test-only-pass" });
  return api;
};

test("client sends bounded, validated evaluation requests and checks ids in responses", async () => {
  const calls = [];
  const api = await fakeApi(async (path, init) => {
    calls.push({ path, init });
    if (path.includes("/cases/" + CASE + "/approve")) return response(caseDetail({ reviewStatus: "approved", reviewedBy: USER, reviewedAt: "2027-01-02T00:00:00.000Z", revision: 2, reviewChecklist: { questionClear: true } }));
    if (path.includes("/cases/" + CASE)) return response(caseDetail({ id: init.method === "PATCH" ? CASE : CASE }));
    if (path.includes("/cases?")) return response({ items: [], nextCursor: null });
    if (path.endsWith("/golden")) return response({ id: DS, name: "core-v1", version: 1, caseCount: 2, lineage: "core", sourceDatasetId: DS, snapshotSha256: H }, 201);
    return response(detail());
  });
  await api.evalDataset(WS, DS);
  await api.evalCases(WS, DS, { status: "pending", type: "multi_hop", cursor: "a b" });
  assert.match(calls[1].path, /limit=25&status=pending&type=multi_hop&cursor=a%20b$/);
  await api.editCase(WS, DS, CASE, { revision: 1, question: "A new question here?" });
  assert.equal(calls[2].init.method, "PATCH");
  const appr = await api.approveCase(WS, DS, CASE, { revision: 1, checklist: { questionClear: true } });
  assert.equal(appr.reviewStatus, "approved");
  await api.promoteDataset(WS, DS, { lineage: "core", approvalSnapshot: H, expectedApproved: 2 });
  const promote = calls.at(-1);
  assert.equal(JSON.parse(promote.init.body).confirm, true);
  await assert.rejects(async () => api.evalDataset(WS, "not-a-uuid"));
  await assert.rejects(async () => api.editCase(WS, DS, CASE, { revision: 0 }));
  await assert.rejects(() => api.evalCase(WS, DS, "e0000000-0000-4000-8000-0000000000ff"), "a response for another case is refused");
});

test("API errors carry only validated detail: stale revision, problem lists", async () => {
  const api = await fakeApi(async path => path.endsWith("/approve")
    ? response({ code: "stale_revision", currentRevision: 7, detail: "<script>" }, 409)
    : response({ code: "cases_not_eligible", problems: [{ caseId: CASE, problem: "duplicate_question" }, { caseId: "bad" }] }, 409));
  const stale = await api.approveCase(WS, DS, CASE, { revision: 1, checklist: {} }).catch(e => e);
  assert.ok(stale instanceof ApiError);
  assert.equal(stale.currentRevision, 7);
  assert.match(uiError(stale), /changed/i);
  const bad = await api.promoteDataset(WS, DS, { lineage: "core", approvalSnapshot: H, expectedApproved: 1 }).catch(e => e);
  assert.equal(bad.code, "cases_not_eligible");
  assert.deepEqual(bad.problems, [], "a malformed problem list is dropped, not half-trusted");
});

test("golden export is verified against its own hash before the browser may save it", async () => {
  const body = { format: "assay.golden", formatVersion: 1, dataset: { name: "core-v1", caseCount: 1 }, documents: [], cases: [{ id: CASE, question: "Q?" }] };
  const file = { ...body, contentSha256: await sha256Hex(canonicalJson(body)) };
  const text = JSON.stringify(file, null, 2) + "\n";
  const ok = await verifyGoldenExport(text);
  assert.equal(ok.text, text, "the exact bytes are kept");
  assert.equal(ok.caseCount, 1);
  await assert.rejects(() => verifyGoldenExport(text.replace("Q?", "Q!")), "tampered content");
  await assert.rejects(() => verifyGoldenExport(JSON.stringify({ ...file, formatVersion: 2 })));
  await assert.rejects(() => verifyGoldenExport(JSON.stringify({ ...file, dataset: { name: "../x", caseCount: 1 } })));
  await assert.rejects(() => verifyGoldenExport("not json"));
  const api = await fakeApi(async () => new Response(text, { headers: { "Content-Type": "application/json; charset=utf-8" } }));
  assert.equal((await api.exportGolden(WS, DS)).name, "core-v1");
  const html = await fakeApi(async () => new Response(text, { headers: { "Content-Type": "text/html" } }));
  await assert.rejects(() => html.exportGolden(WS, DS));
});

test("evaluation caches are keyed by account and workspace", () => {
  const a = queryKeys.evalCase(USER, WS, DS, CASE), b = queryKeys.evalCase("other", WS, DS, CASE);
  assert.notDeepEqual(a, b);
  for (const k of [queryKeys.evalDatasets(USER, WS), queryKeys.evalDataset(USER, WS, DS), queryKeys.evalCases(USER, WS, DS, "", "")]) {
    assert.deepEqual(k.slice(0, 4), ["account", USER, "workspace", WS]);
  }
});
