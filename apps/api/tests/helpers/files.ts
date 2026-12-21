import { createHash, randomBytes } from "node:crypto";

export const sha256Hex = (b: Buffer) => createHash("sha256").update(b).digest("hex");

/** Minimal bytes that pass the PDF header check. `tag` makes each file unique. */
export const pdf = (tag = "x", extra = 0) =>
  Buffer.concat([Buffer.from(`%PDF-1.7\n% ${tag}\n1 0 obj\n<<>>\nendobj\n%%EOF\n`), randomBytes(extra)]);

/** A ZIP local-file header naming the standard first OOXML part. Enough for the first-line DOCX check. */
export const docx = (tag = "x") =>
  Buffer.concat([Buffer.from([0x50, 0x4b, 0x03, 0x04, 0x14, 0, 0, 0, 0, 0]), Buffer.from("[Content_Types].xml"), Buffer.from(tag)]);

export const text = (s: string) => Buffer.from(s, "utf8");

/** Unique small text file. */
export const uniqueText = () => text(`# Notes\n\nUnique content ${randomBytes(8).toString("hex")}\n`);
