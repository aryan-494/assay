import { test } from "node:test";
import assert from "node:assert/strict";
import { normalizeInput, sanitizeHistory, normalizedEvidence } from "../../src/modules/chat/chat.text.ts";

test("wire-compatible codepoint limits, controls and whitespace", () => {
  assert.equal(normalizeInput("  x\r\n😀  ", 10), "x\n😀");
  assert.equal(normalizeInput("😀".repeat(8000), 8000), "😀".repeat(8000));
  assert.equal(normalizeInput("😀".repeat(8001), 8000), null);
  for (const value of ["  ", "a\0", "a\ud800", "a\u202e", "a\u2028", "a\u000b", "a\u007f"]) {
    assert.equal(normalizeInput(value, 100), null);
  }
  assert.equal(normalizeInput("\ufeffx", 3), "\ufeffx");
});
test("stored history and evidence agree with Python Unicode policy", () => {
  assert.equal(sanitizeHistory("  🧑‍💻\r\nA\u202e\u2028\0 "), "🧑💻\nA");
  assert.equal(sanitizeHistory("😀".repeat(1001)), "😀".repeat(1000));
  assert.equal(sanitizeHistory("\u200d\u2029"), "");
  assert.equal(normalizedEvidence("  Refund\r\n\t within\u00a030 days. \u202e"), "Refund within 30 days.");
});
