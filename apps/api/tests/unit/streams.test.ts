import { createHash } from "node:crypto";
import { Readable, Writable, pipeline } from "node:stream";
import { describe, expect, it } from "vitest";
import { HashAndLimit, SniffGate } from "../../src/lib/streams";

const collect = (stream: Readable) =>
  new Promise<Buffer>((resolve, reject) => {
    const chunks: Buffer[] = [];
    stream.on("data", (c) => chunks.push(c)).on("end", () => resolve(Buffer.concat(chunks))).on("error", reject);
  });

const run = (parts: Buffer[], ...transforms: Array<SniffGate | HashAndLimit>) =>
  new Promise<void>((resolve, reject) => {
    const sink = new Writable({ write: (_c, _e, cb) => cb() });
    pipeline([Readable.from(parts), ...transforms, sink], (err) => (err ? reject(err) : resolve()));
  });

describe("HashAndLimit", () => {
  it("hashes and counts exactly what passed through, across chunk boundaries", async () => {
    const data = Buffer.from("the quick brown fox jumps over the lazy dog".repeat(1000));
    const h = new HashAndLimit(1_000_000, () => new Error("big"));
    const out = collect(Readable.from([data.subarray(0, 7), data.subarray(7, 5000), data.subarray(5000)]).pipe(h));
    expect((await out).equals(data)).toBe(true);
    expect(h.bytes).toBe(data.length);
    expect(h.digest().toString("hex")).toBe(createHash("sha256").update(data).digest("hex"));
  });

  it("aborts with the supplied error the moment the limit is crossed", async () => {
    const h = new HashAndLimit(10, () => new Error("too big"));
    await expect(run([Buffer.alloc(6), Buffer.alloc(6), Buffer.alloc(100)], h)).rejects.toThrow("too big");
    expect(h.bytes).toBeLessThanOrEqual(12); // stopped at the second chunk; the third was never counted
  });

  it("allows a file of exactly the limit", async () => {
    const h = new HashAndLimit(10, () => new Error("too big"));
    await run([Buffer.alloc(10)], h);
    expect(h.bytes).toBe(10);
  });
});

describe("SniffGate", () => {
  it("lets the check see the first N bytes, then passes the whole stream through unchanged", async () => {
    let seen = Buffer.alloc(0);
    const gate = new SniffGate((head) => { seen = Buffer.from(head); }, 8);
    const data = Buffer.from("0123456789abcdefghij");
    const out = await collect(Readable.from([data.subarray(0, 3), data.subarray(3, 6), data.subarray(6)]).pipe(gate));
    expect(seen.toString()).toBe("01234567");
    expect(out.equals(data)).toBe(true);
  });

  it("checks a stream shorter than N at its end", async () => {
    let seen = "";
    const gate = new SniffGate((head) => { seen = head.toString(); }, 1024);
    const out = await collect(Readable.from([Buffer.from("tiny")]).pipe(gate));
    expect(seen).toBe("tiny");
    expect(out.toString()).toBe("tiny");
  });

  it("checks an empty stream (with an empty head)", async () => {
    let called = false;
    await run([], new SniffGate(() => { called = true; }, 16));
    expect(called).toBe(true);
  });

  it("rejects the stream when the check throws, and releases nothing downstream", async () => {
    const received: Buffer[] = [];
    const gate = new SniffGate(() => { throw new Error("nope"); }, 4);
    await expect(
      new Promise<void>((resolve, reject) => {
        const sink = new Writable({ write: (c, _e, cb) => { received.push(c); cb(); } });
        pipeline(Readable.from([Buffer.from("abcdefgh")]), gate, sink, (e) => (e ? reject(e) : resolve()));
      }),
    ).rejects.toThrow("nope");
    expect(received).toHaveLength(0);
  });
});
