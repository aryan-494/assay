import { describe, expect, it } from "vitest";
import { approvalSnapshot, canonicalJson, canonicalPretty, CodePointText, questionKey, sha256Hex } from "../../src/modules/eval/eval.canonical";
import { approveBody, editCaseBody, promoteBody } from "../../src/modules/eval/eval.schemas";
import { evidenceShapeProblem } from "../../src/modules/eval/eval.repo";

describe("questionKey", () => {
  // Expected values were produced by the worker's own normalize_query (apps/ai agent.structured) for the same inputs.
  const parity: Array<[string, string]> = [
    ["  Hello   World!! ", "hello world"], ["Straße?", "strasse"], ["ＦＵＬＬ　width text.", "full width text"],
    ["İstanbul nedir?", "i̇stanbul nedir"], ["What is the REFUND policy?;", "what is the refund policy"],
    ["tab\tand\nnewline ...", "tab and newline"], ["Ünïcödé café ?", "ünïcödé café"], ["ΣΊΣΥΦΟΣ sigma.", "σίσυφοσ sigma"],
    ["ǅ ligature ﬁne ﬂow", "dž ligature fine flow"], ["?!.", ""], ["x", "x"],
  ];
  it.each(parity)("matches the worker normalisation for %j", (input, expected) => {
    expect(questionKey(input)).toBe(expected);
  });
});

describe("canonical JSON and snapshots", () => {
  it("sorts keys recursively, drops undefined, keeps arrays ordered and is independent of insertion order", () => {
    const a = { b: 1, a: { d: [3, { y: 1, x: 2 }], c: null }, u: undefined };
    const b = { a: { c: null, d: [3, { x: 2, y: 1 }] }, b: 1 };
    expect(canonicalJson(a)).toBe('{"a":{"c":null,"d":[3,{"x":2,"y":1}]},"b":1}');
    expect(canonicalJson(a)).toBe(canonicalJson(b));
    expect(canonicalPretty(a)).toBe(JSON.stringify(JSON.parse(canonicalJson(a)), null, 2) + "\n");
  });
  it("rejects values that cannot be represented exactly", () => {
    expect(() => canonicalJson({ n: NaN })).toThrow();
    expect(() => canonicalJson({ f: () => 1 })).toThrow();
  });
  it("snapshot is order independent and changes with any id or revision", () => {
    const rows = [{ id: "b", revision: 2 }, { id: "a", revision: 1 }];
    const base = approvalSnapshot(rows);
    expect(approvalSnapshot([...rows].reverse())).toBe(base);
    expect(approvalSnapshot([{ id: "b", revision: 3 }, { id: "a", revision: 1 }])).not.toBe(base);
    expect(approvalSnapshot([{ id: "b", revision: 2 }])).not.toBe(base);
    expect(base).toBe(sha256Hex("a:1\nb:2"));
  });
});

describe("CodePointText", () => {
  it("slices by code points so offsets survive astral characters", () => {
    const t = new CodePointText("a🚚b🚚c");
    expect(t.length).toBe(5);
    expect(t.slice(1, 4)).toBe("🚚b🚚");
    expect(t.slice(-3, 2)).toBe("a🚚");
    expect(t.slice(4, 99)).toBe("c");
    expect(t.slice(3, 3)).toBe("");
    expect(new CodePointText("plain").slice(1, 3)).toBe("la");
  });
});

describe("request schemas", () => {
  it("trims, bounds and rejects control characters and unknown keys", () => {
    expect(editCaseBody.parse({ revision: 1, question: "  What is the policy?  " }).question).toBe("What is the policy?");
    for (const bad of [{ revision: 0, question: "What is the policy?" }, { revision: 1 }, { revision: 1, question: "x".repeat(501) },
      { revision: 1, question: "line\nbreak in question" }, { revision: 1, caseType: "unanswerable" }, { revision: 1, referenceAnswer: "a".repeat(1501) },
      { revision: 1.5, question: "What is the policy?" }, { revision: 1, question: "What is the policy?", reviewedBy: "x" }]) {
      expect(editCaseBody.safeParse(bad).success, JSON.stringify(bad).slice(0, 60)).toBe(false);
    }
    expect(editCaseBody.safeParse({ revision: 1, referenceAnswer: "multi\nline answer is fine" }).success).toBe(true);
    expect(approveBody.safeParse({ revision: 1, checklist: { a: true } }).success).toBe(true);
    expect(approveBody.safeParse({ revision: 1, checklist: {}, extra: 1 }).success).toBe(false);
  });
  it("promotion needs a literal confirm, a sane lineage and a snapshot hash", () => {
    const ok = { lineage: "core-golden", approvalSnapshot: "a".repeat(64), expectedApproved: 40, confirm: true };
    expect(promoteBody.safeParse(ok).success).toBe(true);
    for (const bad of [{ ...ok, confirm: false }, { ...ok, lineage: "-x-" }, { ...ok, lineage: "UPPER" }, { ...ok, approvalSnapshot: "zz" }, { ...ok, expectedApproved: 0 }]) {
      expect(promoteBody.safeParse(bad).success).toBe(false);
    }
  });
  it("evidence shape rules per case type", () => {
    expect(evidenceShapeProblem("single_hop", 1)).toBeNull();
    expect(evidenceShapeProblem("single_hop", 2)).not.toBeNull();
    expect(evidenceShapeProblem("multi_hop", 1)).not.toBeNull();
    expect(evidenceShapeProblem("multi_hop", 3)).toBeNull();
    expect(evidenceShapeProblem("unanswerable", 0)).toBeNull();
    expect(evidenceShapeProblem("unanswerable", 1)).not.toBeNull();
  });
});
