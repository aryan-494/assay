import { createHash } from "node:crypto";
import { Transform, type TransformCallback } from "node:stream";

/**
 * Buffers the first `sniffBytes` of a stream, lets `check` inspect them (it throws to reject),
 * then passes everything through unchanged. Streams shorter than `sniffBytes` are checked at the end.
 */
export class SniffGate extends Transform {
  private chunks: Buffer[] = [];
  private size = 0;
  private released = false;

  constructor(
    private readonly check: (head: Buffer) => void,
    private readonly sniffBytes: number,
  ) {
    super();
  }

  override _transform(chunk: Buffer, _enc: BufferEncoding, cb: TransformCallback): void {
    if (this.released) return cb(null, chunk);
    this.chunks.push(chunk);
    this.size += chunk.length;
    if (this.size >= this.sniffBytes) return this.release(cb);
    cb();
  }

  override _flush(cb: TransformCallback): void {
    if (!this.released) return this.release(cb);
    cb();
  }

  private release(cb: TransformCallback): void {
    const all = Buffer.concat(this.chunks);
    this.chunks = [];
    this.released = true;
    try {
      this.check(all.subarray(0, this.sniffBytes));
    } catch (err) {
      return cb(err as Error);
    }
    this.push(all);
    cb();
  }
}

/**
 * Computes SHA-256 and counts bytes while data flows through, and aborts the stream with `onTooLarge()`
 * the moment the limit is crossed, so an oversized upload is never fully read or stored.
 */
export class HashAndLimit extends Transform {
  private readonly hash = createHash("sha256");
  bytes = 0;

  constructor(
    private readonly maxBytes: number,
    private readonly onTooLarge: () => Error,
  ) {
    super();
  }

  override _transform(chunk: Buffer, _enc: BufferEncoding, cb: TransformCallback): void {
    this.bytes += chunk.length;
    if (this.bytes > this.maxBytes) return cb(this.onTooLarge());
    this.hash.update(chunk);
    cb(null, chunk);
  }

  /** Valid once the stream has ended. */
  digest(): Buffer {
    return this.hash.copy().digest();
  }
}
