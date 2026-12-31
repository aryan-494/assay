import { test } from "node:test";
import assert from "node:assert/strict";
import { apiOrigin } from "../config/api-origin.mjs";
import { queryKeys } from "../src/lib/query-keys.ts";
import { uiError } from "../src/lib/ui-errors.ts";
import { ApiError } from "../src/lib/api-client.ts";
import { USER, OTHER, WS, CID, MID } from "./fixtures.mjs";

test("Next proxy origin defaults to the existing Express service and accepts explicit HTTP(S) origins", () => {
  assert.equal(apiOrigin(), "http://127.0.0.1:4000");
  assert.equal(apiOrigin("https://api.example.test:8443/"), "https://api.example.test:8443");
  assert.equal(apiOrigin("http://[::1]:4000/"), "http://[::1]:4000");
});

test("Next proxy rejects credentials, insecure schemes, path normalization and control characters without leaking values", () => {
  for (const invalid of [
    "ftp://example.test", "file:///tmp/example", "//example.test", "https://user:sensitive@example.test",
    "https://example.test/path", "https://example.test/a/..", "https://example.test?", "https://example.test/#",
    "https://@example.test", "http://example%2etest", " http://example.test", "http://exam\tple.test", "http:///example.test",
  ]) assert.throws(() => apiOrigin(invalid), error => !error.message.includes("sensitive") && error.message.includes("ASSAY_API_ORIGIN"));
});

test("Next config forwards only /v1 paths to the fixed operator origin with no public secret", async () => {
  const before = process.env.ASSAY_API_ORIGIN;
  process.env.ASSAY_API_ORIGIN = "http://127.0.0.1:4900";
  try {
    const { default: config } = await import("../next.config.mjs");
    assert.deepEqual(await config.rewrites(), [{ source: "/v1/:path*", destination: "http://127.0.0.1:4900/v1/:path*" }]);
    assert.equal(config.poweredByHeader, false);
    assert.equal(config.env, undefined);
    assert.ok((await config.headers())[0].headers.some(h => h.key === "X-Content-Type-Options" && h.value === "nosniff"));
  } finally {
    if (before === undefined) delete process.env.ASSAY_API_ORIGIN;
    else process.env.ASSAY_API_ORIGIN = before;
  }
});

test("protected query keys separate account, workspace, and conversation identities", () => {
  assert.notDeepEqual(queryKeys.workspaces(USER), queryKeys.workspaces(OTHER));
  assert.notDeepEqual(queryKeys.conversations(USER, WS), queryKeys.conversations(OTHER, WS));
  assert.notDeepEqual(queryKeys.conversations(USER, WS), queryKeys.conversations(USER, OTHER));
  assert.notDeepEqual(queryKeys.turns(USER, WS, CID), queryKeys.turns(USER, WS, MID));
  assert.notDeepEqual(queryKeys.turns(USER, WS, CID), queryKeys.turns(OTHER, WS, CID));
});

test("UI errors expose safe public guidance and never arbitrary exception text", () => {
  assert.equal(uiError(new ApiError(429, "daily_budget_exceeded")), "This workspace has reached its daily answer budget.");
  assert.equal(uiError(new ApiError(401, "invalid_credentials")), "The email or password is incorrect.");
  assert.ok(!uiError(new Error("private text")).includes("private text"));
  assert.ok(!uiError(new ApiError(502, "private_detail")).includes("private_detail"));
  assert.ok(!uiError(new ApiError(500, "constructor")).includes("native code"));
});
