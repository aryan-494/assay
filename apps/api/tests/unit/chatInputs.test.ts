import { randomUUID } from "node:crypto";
import { describe, expect, it } from "vitest";
import { sendMessageBody, createConversationBody } from "../../src/modules/chat/chat.schemas";
import { normalizeInput, sanitizeHistory, normalizedEvidence } from "../../src/modules/chat/chat.text";

describe("chat request boundary", () => {
  it("normalizes newlines, trims, defaults top-k, preserves emoji", () => {
    const id = randomUUID();
    expect(sendMessageBody.parse({ id: id.toUpperCase(), content: "  refund\r\n😀?  " }))
      .toEqual({ id, content: "refund\n😀?", topK: 5 });
  });
  it.each([0, 21, 1.5, "5", null, true])("rejects invalid topK %s", topK => {
    expect(sendMessageBody.safeParse({ id: randomUUID(), content: "hi", pipeline: { topK } }).success).toBe(false);
  });
  it.each(["workspaceId", "userId", "history", "index_config_id", "model", "verify"])("rejects caller option %s", field => {
    expect(sendMessageBody.safeParse({ id: randomUUID(), content: "hi", [field]: "x" }).success).toBe(false);
    expect(sendMessageBody.safeParse({ id: randomUUID(), content: "hi", pipeline: { topK: 5, [field]: "x" } }).success).toBe(false);
  });
  it.each(["  ", "\0x", "a\u202eb", "a\u2028b", "a\ud800", "a\u007fb", "a\u000bb"])("rejects invalid text %#", content => {
    expect(sendMessageBody.safeParse({ id: randomUUID(), content }).success).toBe(false);
  });
  it("rejects nil ID and enforces code point limits", () => {
    expect(sendMessageBody.safeParse({ id: "00000000-0000-0000-0000-000000000000", content: "hi" }).success).toBe(false);
    expect(normalizeInput("😀".repeat(8000), 8000)).toHaveLength(16000);
    expect(normalizeInput("😀".repeat(8001), 8000)).toBeNull();
  });
  it("normalizes titles without multiline content", () => {
    expect(createConversationBody.parse({ title: "  My refund chat  " }).title).toBe("My refund chat");
    expect(createConversationBody.safeParse({ title: "x\ny" }).success).toBe(false);
  });
  it("sanitizes history without splitting emoji and mirrors Python's whitespace", () => {
    expect(sanitizeHistory("  🧑‍💻\r\nA\u202e\u2028\u0000 ")).toBe("🧑💻\nA");
    expect(Array.from(sanitizeHistory("😀".repeat(1001))).length).toBe(1000);
    expect(normalizeInput("\ufeffx", 3)).toBe("\ufeffx");
    expect(normalizedEvidence("  Refund\r\n\t within\u00a030 days. \u202e")).toBe("Refund within 30 days.");
  });
});
