import assert from "node:assert/strict";
import { createServer } from "node:http";
import { once } from "node:events";
import { loadOptionalChatConfig } from "../../src/config/chat";
import { probeAiHealth } from "../../src/integrations/aiHealth";

const access = "test-public-access-key-only-123456789";
const secret = "test-private-service-key-only-123456789";
const valid = { AI_SERVICE_URL: "http://127.0.0.1:8100/", INTERNAL_JWT_SECRET: secret };
const config = (extra = {}) => loadOptionalChatConfig(access, { ...valid, ...extra });
function rejected(extra, key) {
  assert.throws(() => config(extra), err => {
    assert.ok(err.message.includes(key));
    assert.ok(!err.message.includes(secret));
    assert.ok(!err.message.includes(access));
    return true;
  });
}
export function registerChatConfigTests(test) {
  test("chat is off without a URL, including an internal secret alone", () => {
    assert.equal(loadOptionalChatConfig(access, {}), null);
    assert.equal(loadOptionalChatConfig(access, { INTERNAL_JWT_SECRET: secret }), null);
    assert.equal(config({ AI_SERVICE_URL: " " }), null);
  });
  test("safe defaults and explicit HTTPS origin", () => {
    const c = config({ AI_SERVICE_URL: "https://ai.example.test/" });
    assert.equal(c.serviceUrl, "https://ai.example.test");
    assert.equal(c.internalSecret, secret);
    assert.equal(c.issuer, "assay-api");
    assert.equal(c.audience, "assay-ai");
    assert.equal(c.capacity, 4);
    assert.ok(c.heartbeatMs <= c.leaseMs / 3);
    assert.ok(c.totalTimeoutMs >= c.connectTimeoutMs);
  });
  test("missing, short, whitespace and reused access secret are rejected", () => {
    for (const value of [undefined, "", " ".repeat(40), "x".repeat(31), access])
      rejected({ INTERNAL_JWT_SECRET: value }, "INTERNAL_JWT_SECRET");
    assert.equal(config({ INTERNAL_JWT_SECRET: "é".repeat(16) }).internalSecret, "é".repeat(16));
  });
  test("rejects credentials, paths, non-http schemes and normalized malformed URLs", () => {
    for (const url of ["file:///tmp/a", "ftp://example.test", "https://user:pw@ai.test",
      "https://@ai.test", "http://ai%2etest", "https://ai.test/path", "https://ai.test/a/..", "https://ai.test/?", "https://ai.test/#",
      "https://ai.test\\", "http://ai.\ttest", " http://ai.test", "http:///ai.test", "http://"])
      rejected({ AI_SERVICE_URL: url }, "AI_SERVICE_URL");
  });
  test("labels, integers and relationships fail closed", () => {
    for (const v of ["NaN", "-1", "1.5", "1e3", "Infinity", "0", "129", " 2"]) rejected({ CHAT_CAPACITY: v }, "CHAT_CAPACITY");
    rejected({ INTERNAL_JWT_ISSUER: "bad label" }, "INTERNAL_JWT_ISSUER");
    rejected({ INTERNAL_JWT_AUDIENCE: "x".repeat(129) }, "INTERNAL_JWT_AUDIENCE");
    rejected({ AI_TOTAL_TIMEOUT_MS: "100" }, "AI_TOTAL_TIMEOUT_MS");
    rejected({ CHAT_CAPACITY: "1" }, "CHAT_CAPACITY");
    rejected({ CHAT_HEARTBEAT_MS: "41000" }, "CHAT_HEARTBEAT_MS");
    rejected({ CHAT_SHUTDOWN_GRACE_MS: "7001" }, "CHAT_SHUTDOWN_GRACE_MS");
    rejected({ RATE_LIMIT_CHAT_PER_MIN: "0" }, "RATE_LIMIT_CHAT_PER_MIN");
  });
  test("accepts explicit bounded overrides", () => {
    const c = config({ CHAT_CAPACITY: "2", CHAT_PER_WORKSPACE: "2", AI_CONNECT_TIMEOUT_MS: "1000",
      AI_STREAM_IDLE_TIMEOUT_MS: "2000", AI_TOTAL_TIMEOUT_MS: "3000", CHAT_SHUTDOWN_GRACE_MS: "0" });
    assert.equal(c.totalTimeoutMs, 3000);
    assert.equal(c.capacity, 2);
    assert.equal(c.shutdownGraceMs, 0);
  });
  test("readiness checks transport only and refuses redirects and stalls", async () => {
    let mode = "ok";
    const calls = [];
    const server = createServer((req, res) => {
      calls.push({ url: req.url, method: req.method, auth: req.headers.authorization });
      if (mode === "stall") return;
      if (mode === "redirect") res.writeHead(302, { Location: "/other" }).end();
      else res.writeHead(mode === "ok" ? 200 : 503).end();
    });
    server.listen(0, "127.0.0.1");
    await once(server, "listening");
    const url = "http://127.0.0.1:" + server.address().port;
    try {
      assert.equal(await probeAiHealth(url), true);
      mode = "down"; assert.equal(await probeAiHealth(url), false);
      mode = "redirect"; assert.equal(await probeAiHealth(url), false);
      mode = "stall"; assert.equal(await probeAiHealth(url, 150), false);
      assert.equal(calls.length, 4);
      assert.ok(calls.every(c => c.url === "/healthz" && c.method === "GET" && c.auth === undefined));
    } finally {
      const closed = once(server, "close");
      server.close();
      server.closeAllConnections();
      await closed;
    }
  });
}
