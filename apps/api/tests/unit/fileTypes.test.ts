import { describe, expect, it } from "vitest";
import { contentMatchesKind, kindFromFilename, sanitizeFilename } from "../../src/lib/fileTypes";
import { docx, pdf, text } from "../helpers/files";

describe("sanitizeFilename", () => {
  it.each([
    ["report.pdf", "report.pdf"],
    ["../../etc/passwd.txt", "passwd.txt"],
    ["C:\\Users\\me\\notes.md", "notes.md"],
    ["  spaced name.txt  ", "spaced name.txt"],
    ["résumé 日本語.md", "résumé 日本語.md"],
  ])("%s -> %s", (input, out) => expect(sanitizeFilename(input)).toBe(out));

  it("strips control characters and bidi overrides used to fake extensions", () => {
    expect(sanitizeFilename("inv\u202Efdp.exe")).toBe("invfdp.exe");
    expect(sanitizeFilename("a\u0000b\nc.txt")).toBe("abc.txt");
  });
  it("returns null when nothing usable remains", () => {
    for (const n of ["", "   ", ".", "..", "a/", "/", "\u202E"]) expect(sanitizeFilename(n)).toBeNull();
  });
  it("caps length at 255 but keeps the extension", () => {
    const out = sanitizeFilename("x".repeat(400) + ".pdf")!;
    expect(out.length).toBe(255);
    expect(out.endsWith(".pdf")).toBe(true);
  });
});

describe("kindFromFilename", () => {
  it.each([
    ["a.pdf", "pdf"], ["A.PDF", "pdf"], ["a.docx", "docx"], ["a.md", "md"], ["a.markdown", "md"], ["a.txt", "txt"], ["a.b.txt", "txt"],
  ])("%s -> %s", (n, k) => expect(kindFromFilename(n)).toBe(k));
  it.each(["a.exe", "a.doc", "a.html", "a.pdf.exe", "noext", ".pdf", "trailingdot.", "a.svg"])("rejects %s", (n) =>
    expect(kindFromFilename(n)).toBeNull(),
  );
});

describe("contentMatchesKind", () => {
  it("pdf: needs %PDF- near the start", () => {
    expect(contentMatchesKind("pdf", pdf())).toBe(true);
    expect(contentMatchesKind("pdf", Buffer.concat([Buffer.alloc(500, 0x20), pdf()]))).toBe(true); // header after leading junk is legal
    expect(contentMatchesKind("pdf", Buffer.concat([Buffer.alloc(2000, 0x20), pdf()]))).toBe(false);
    expect(contentMatchesKind("pdf", text("hello"))).toBe(false);
    expect(contentMatchesKind("pdf", Buffer.alloc(0))).toBe(false);
  });
  it("docx: needs a ZIP header and an Office part name", () => {
    expect(contentMatchesKind("docx", docx())).toBe(true);
    expect(contentMatchesKind("docx", Buffer.concat([Buffer.from([0x50, 0x4b, 0x03, 0x04]), Buffer.from("random.bin")]))).toBe(false); // plain zip
    expect(contentMatchesKind("docx", Buffer.from("[Content_Types].xml but not a zip"))).toBe(false);
    expect(contentMatchesKind("docx", pdf())).toBe(false);
  });
  it("md/txt: UTF-8 without NUL bytes", () => {
    for (const k of ["md", "txt"] as const) {
      expect(contentMatchesKind(k, text("# Title\n\nsome ünïcödé 日本語"))).toBe(true);
      expect(contentMatchesKind(k, Buffer.from([0x68, 0x00, 0x69]))).toBe(false); // NUL = binary (also UTF-16)
      expect(contentMatchesKind(k, Buffer.from([0xff, 0xfe, 0xfd]))).toBe(false); // invalid UTF-8
    }
  });
  it("md/txt: tolerates a multi-byte character cut off at the sniff boundary", () => {
    const full = text("日本語");
    expect(contentMatchesKind("txt", full.subarray(0, full.length - 1))).toBe(true);
  });
  it("rejects an executable renamed to any allowed type", () => {
    const exe = Buffer.from([0x4d, 0x5a, 0x90, 0x00, 0x03, 0x00, 0x00, 0x00]); // "MZ" header
    for (const k of ["pdf", "docx", "md", "txt"] as const) expect(contentMatchesKind(k, exe)).toBe(false);
  });
});
