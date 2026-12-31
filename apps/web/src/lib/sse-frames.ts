/** Strict dialect of SSE emitted by the public Assay chat API.
 * Browser-safe mirror of apps/api/src/lib/sse.ts; no Node imports.
 *
 * The producer emits one id, one event and one JSON data line per frame,
 * plus keep-alive comments. Accept LF and CRLF, reject everything else.
 * Work in bytes until a complete frame is available, so split UTF-8 code
 * points are safe and input cannot induce quadratic string concatenation.
 */
export const MAX_SSE_FRAME_BYTES = 1024 * 1024;
export const MAX_SSE_STREAM_BYTES = 4 * 1024 * 1024;

export class SseProtocolError extends Error {
  constructor() {
    super("Invalid chat event stream.");
    this.name = "SseProtocolError";
  }
}

export type SseFrame =
  | { kind: "heartbeat" }
  | { kind: "event"; id: number; name: string; data: string };

export class SseDecoder {
  private readonly buffer = new Uint8Array(MAX_SSE_FRAME_BYTES);
  private readonly utf8 = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });
  private used = 0;
  private lineStart = 0;
  private total = 0;
  private ended = false;
  private reading = false;

  /** Yields at most one decoded frame at a time, even for coalesced chunks. */
  *push(chunk: Uint8Array): IterableIterator<SseFrame> {
    if (this.ended || this.reading || !(chunk instanceof Uint8Array)) throw new SseProtocolError();
    this.total += chunk.byteLength;
    if (this.total > MAX_SSE_STREAM_BYTES) throw new SseProtocolError();
    this.reading = true;
    try {
      let offset = 0;
      while (offset < chunk.length) {
        const newline = chunk.indexOf(10, offset);
        const end = newline < 0 ? chunk.length : newline + 1;
        const size = end - offset;
        if (this.used + size > MAX_SSE_FRAME_BYTES) throw new SseProtocolError();

        this.buffer.set(chunk.subarray(offset, end), this.used);
        this.used += size;
        offset = end;

        if (newline < 0) continue;
        let lineLength = this.used - this.lineStart - 1;
        if (lineLength > 0 && this.buffer[this.used - 2] === 13) lineLength--;
        if (lineLength !== 0) {
          this.lineStart = this.used;
          continue;
        }

        const frame = this.decodeFrame();
        this.used = 0;
        this.lineStart = 0;
        yield frame;
      }
    } finally {
      this.reading = false;
    }
  }

  finish(): void {
    if (this.ended || this.reading || this.used !== 0) throw new SseProtocolError();
    this.ended = true;
  }

  private decodeFrame(): SseFrame {
    let text: string;
    try {
      text = this.utf8.decode(this.buffer.subarray(0, this.used)).replaceAll("\r\n", "\n");
    } catch {
      throw new SseProtocolError();
    }

    if (text === ": keep-alive\n\n") return { kind: "heartbeat" };
    const match = /^id: ([1-9][0-9]{0,8})\nevent: ([a-z][a-z0-9._]{0,31})\ndata: ([^\r\n]+)\n\n$/.exec(text);
    if (!match || match[0] !== text) throw new SseProtocolError();
    return { kind: "event", id: Number(match[1]), name: match[2]!, data: match[3]! };
  }
}
