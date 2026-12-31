import assert from "node:assert/strict";
import { test } from "node:test";
import { BrowserApi } from "../src/lib/api-client.ts";
import { WS, CID, MID, USER, OTHER, SESSION, WORKSPACE, CONVERSATION, TURN, frames, sse, response, deferred } from "./fixtures.mjs";
const lock = operation => operation();
const authPath = action => "/v1/auth/" + action;
const unauthorized = () => response({ code: "unauthorized" }, 401);
const basic = (handler, token = "head.old.signature") => new BrowserApi({ authLock: lock, fetch: async (path, init) => {
  if (path === authPath("login")) return response(SESSION(token));
  return handler(path, init);
} });
const login = api => api.login({ email: "test@example.test", password: "test-only-pass" });
const input = { id: MID, content: "Refund policy?", pipeline: { topK: 3 } };

test("register/login use fixed same-origin JSON paths, CSRF header and never send bearer", async () => {
  const calls = [];
  const api = new BrowserApi({ authLock: lock, fetch: async (path, init) => {
    calls.push({ path, init });
    return response(SESSION());
  } });
  assert.equal(api.user, null);
  await api.register({ email: "test@example.test", password: "test-only-pass", displayName: "Test User", role: "owner" });
  await login(api);
  assert.equal(api.user.id, USER);
  assert.equal("accessToken" in api.user, false);
  for (const call of calls) {
    assert.equal(call.init.credentials, "same-origin");
    assert.equal(call.init.redirect, "error");
    assert.equal(call.init.cache, "no-store");
    assert.equal(call.init.headers.Authorization, undefined);
    assert.equal(call.init.headers["X-Requested-With"], "assay-web");
  }
  assert.equal(calls[0].path, authPath("register"));
  assert.equal(calls[1].path, authPath("login"));
  assert.deepEqual(Object.keys(JSON.parse(calls[0].init.body)).sort(), ["displayName", "email", "password"]);
});
test("restore coalesces concurrent calls and exposes no access token", async () => {
  let calls = 0;
  const gate = deferred();
  const api = new BrowserApi({ authLock: lock, fetch: async (path, init) => {
    calls++; assert.equal(path, authPath("refresh")); assert.equal(init.headers.Authorization, undefined);
    await gate.promise;
    return response(SESSION());
  } });
  const a = api.restore(), b = api.restore(); gate.resolve();
  assert.equal((await a).id, USER);
  assert.equal((await b).id, USER);
  assert.equal(calls, 1);
  assert.equal((await api.restore()).id, USER);
  assert.equal(calls, 1);
});
test("missing refresh cookie means signed out; network errors remain distinguishable", async () => {
  const signedOut = new BrowserApi({ authLock: lock, fetch: async () => unauthorized() });
  assert.equal(await signedOut.restore(), null);
  assert.equal(signedOut.user, null);
  const offline = new BrowserApi({ authLock: lock, fetch: async () => { throw new Error("private transport info"); } });
  await assert.rejects(offline.restore(), e => e.code === "network_unavailable" && !e.message.includes("private"));
});
test("concurrent 401s share one refresh and resend exactly once with the replacement bearer", async () => {
  const gate = deferred(), entered = deferred(), calls = [];
  let refreshes = 0;
  const api = basic(async (path, init) => {
    calls.push({ path, auth: init.headers.Authorization });
    if (path === authPath("refresh")) {
      ++refreshes; entered.resolve(); await gate.promise; return response(SESSION("head.new.signature"));
    }
    if (init.headers.Authorization === "Bearer head.old.signature") return unauthorized();
    assert.equal(init.headers.Authorization, "Bearer head.new.signature");
    return response({ workspaces: [WORKSPACE] });
  });
  await login(api);
  const a = api.workspaces(), b = api.workspaces();
  await entered.promise;
  gate.resolve();
  assert.equal((await a)[0].id, WS);
  assert.equal((await b)[0].id, WS);
  assert.equal(refreshes, 1);
  assert.equal(calls.filter(c => c.auth === "Bearer head.old.signature").length, 2);
  assert.equal(calls.filter(c => c.auth === "Bearer head.new.signature").length, 2);
});
test("a pre-admission chat 401 retries identical JSON including the client message ID", async () => {
  const sent = [];
  let refreshes = 0;
  const api = basic(async (path, init) => {
    if (path === authPath("refresh")) { ++refreshes; return response(SESSION("head.new.signature")); }
    sent.push({ path, body: init.body, authorization: init.headers.Authorization });
    return sent.length === 1 ? unauthorized() : sse(frames());
  });
  await login(api);
  const result = await api.ask(WS, CID, { ...input, userId: OTHER, model: "not-allowed" });
  assert.equal(result.kind, "completed");
  assert.equal(sent.length, 2);
  assert.equal(refreshes, 1);
  assert.equal(sent[0].body, sent[1].body);
  assert.deepEqual(JSON.parse(sent[0].body), input);
  assert.equal(sent[0].path, "/v1/workspaces/" + WS + "/conversations/" + CID + "/messages");
});
test("second 401 stops; no refresh loop", async () => {
  let tries = 0, refreshes = 0;
  const api = basic(async path => {
    if (path === authPath("refresh")) { refreshes++; return response(SESSION("head.new.signature")); }
    tries++; return unauthorized();
  });
  await login(api);
  await assert.rejects(api.workspaces(), e => e.status === 401);
  assert.equal(tries, 2);
  assert.equal(refreshes, 1);
  assert.equal(api.user, null);
});
test("refresh of another account never retries the original workspace operation", async () => {
  let calls = 0;
  const api = basic(async path => {
    if (path === authPath("refresh")) return response(SESSION("head.new.signature", OTHER));
    calls++; return unauthorized();
  });
  await login(api);
  await assert.rejects(api.workspaces(), e => e.code === "session_changed");
  assert.equal(calls, 1);
  assert.equal(api.user, null);
});
test("logout waits for outstanding cookie rotation without restoring old memory state", async () => {
  const gate = deferred(), entered = deferred(), order = [];
  const api = new BrowserApi({ authLock: lock, fetch: async path => {
    order.push(path);
    if (path === authPath("refresh")) { entered.resolve(); await gate.promise; return response(SESSION()); }
    assert.equal(path, authPath("logout"));
    return new Response(null, { status: 204 });
  } });
  const restoring = api.restore();
  const rejected = assert.rejects(restoring, e => e.code === "session_changed");
  await entered.promise;
  const logout = api.logout();
  assert.equal(api.user, null);
  gate.resolve();
  await rejected; await logout;
  assert.equal(api.user, null);
  assert.deepEqual(order, [authPath("refresh"), authPath("logout")]);
});
test("logout aborts admitted browser requests; explicit cancel is a distinct endpoint", async () => {
  let signal, cancelled = false;
  const entered = deferred();
  const api = basic(async (path, init) => {
    if (path === authPath("logout")) return new Response(null, { status: 204 });
    if (path.endsWith("/cancel")) { cancelled = true; return response({ status: "requested" }, 202); }
    signal = init.signal; entered.resolve();
    return new Promise((_, reject) => signal.addEventListener("abort", () => reject(signal.reason), { once: true }));
  });
  await login(api);
  assert.equal(await api.cancel(WS, CID, MID), "requested");
  assert.equal(cancelled, true);
  cancelled = false;
  const pending = api.ask(WS, CID, input);
  const rejected = assert.rejects(pending, e => e.code === "session_changed");
  await entered.promise;
  await api.logout(); await rejected;
  assert.equal(signal.aborted, true);
  assert.equal(cancelled, false);
});
test("one caller abort during shared refresh does not cancel rotation or the other caller", async () => {
  const entered = deferred(), gate = deferred();
  let refreshCount = 0;
  const api = basic(async (path, init) => {
    if (path === authPath("refresh")) { refreshCount++; entered.resolve(); await gate.promise; return response(SESSION("head.new.signature")); }
    return init.headers.Authorization === "Bearer head.old.signature" ? unauthorized() : response({ workspaces: [] });
  });
  await login(api);
  const abort = new AbortController();
  const a = api.workspaces(abort.signal), b = api.workspaces();
  const rejected = assert.rejects(a);
  await entered.promise; abort.abort(); await rejected;
  gate.resolve();
  assert.deepEqual(await b, []);
  assert.equal(refreshCount, 1);
});
test("network error, HTTP conflict and truncated SSE never trigger an automatic resubmission", async () => {
  for (const handler of [
    async () => { throw new Error("private provider text"); },
    async () => response({ code: "message_in_progress", detail: "private provider text" }, 409),
    async () => sse(frames().slice(0, -1)),
  ]) {
    let count = 0;
    const api = basic(async (...args) => { count++; return handler(...args); });
    await login(api);
    await assert.rejects(api.ask(WS, CID, input), e => !e.message.includes("private provider"));
    assert.equal(count, 1);
  }
});
test("workspace, conversation and paired message DTOs validated by identity", async () => {
  const paths = [];
  const base = "/v1/workspaces/" + WS + "/conversations";
  const api = basic(async (path, init) => {
    paths.push(path);
    if (path === "/v1/workspaces") return init.method === "POST" ? response(WORKSPACE, 201) : response({ workspaces: [WORKSPACE] });
    if (path === base) return response(CONVERSATION, 201);
    if (path === base + "?limit=50") return response({ items: [CONVERSATION] });
    if (path === base + "/" + CID) return response(CONVERSATION);
    if (path.endsWith("/messages?limit=20")) return response({ items: [TURN] });
    if (path.endsWith("/messages/" + MID)) return response(TURN);
    throw new Error("unexpected path");
  });
  await login(api);
  assert.equal((await api.workspaces())[0].id, WS);
  assert.equal((await api.createWorkspace("Workspace")).role, "owner");
  assert.equal((await api.createConversation(WS)).title, CONVERSATION.title);
  assert.equal((await api.conversations(WS))[0].id, CID);
  assert.equal((await api.conversation(WS, CID)).id, CID);
  assert.equal((await api.turns(WS, CID))[0].answer, TURN.answer);
  assert.equal((await api.turn(WS, CID, MID)).userMessageId, MID);
  const before = paths.length;
  assert.throws(() => api.conversations("https://external.example"));
  assert.equal(paths.length, before);
  const foreign = basic(async () => response({ ...TURN, conversationId: OTHER }));
  await login(foreign);
  await assert.rejects(foreign.turn(WS, CID, MID));
});
test("invalid session response and failed logout do not publish a local session", async () => {
  const invalid = basic(async () => response(SESSION("header injection\r\n")), "header injection\r\n");
  await assert.rejects(login(invalid));
  assert.equal(invalid.user, null);
  const api = basic(async () => { throw new Error("unavailable"); });
  await login(api);
  await assert.rejects(api.logout(), e => e.code === "network_unavailable");
  assert.equal(api.user, null);
});
test("session change rejects a response from the old authentication epoch", async () => {
  const entered = deferred(), gate = deferred();
  const api = basic(async path => {
    if (path === authPath("logout")) return new Response(null, { status: 204 });
    entered.resolve(); await gate.promise; return response({ workspaces: [WORKSPACE] });
  });
  await login(api);
  const old = api.workspaces();
  const rejected = assert.rejects(old, e => e.code === "session_changed");
  await entered.promise;
  await api.logout(); gate.resolve(); await rejected;
  assert.equal(api.user, null);
});
