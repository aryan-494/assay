/** Browser SSE output, not the upstream reader. Disconnect never cancels AI. */
import type { ServerResponse } from "node:http";

export type PublicEventName = "message.accepted" | "run.started" | "step.started" | "step.completed" |
  "token" | "citations" | "message.completed" | "error";
export interface ChatSink {
  open(): void;
  send(name: PublicEventName, data: unknown): Promise<boolean>;
  end(): void;
}

const KEEPALIVE = ": keep-alive\n\n";
const MAX_FRAME_BYTES = 1024 * 1024;
const NAMES = new Set(["message.accepted", "run.started", "step.started", "step.completed", "token", "citations", "message.completed", "error"]);

export function encodePublicFrame(sequence: number, name: PublicEventName, data: unknown): string {
  if (!Number.isSafeInteger(sequence) || sequence < 1 || sequence > 999_999_999 || !NAMES.has(name)) throw new Error("Invalid public SSE frame");
  const json = JSON.stringify(data);
  if (json === undefined) throw new Error("Invalid public SSE payload");
  const frame = `id: ${sequence}\nevent: ${name}\ndata: ${json}\n\n`;
  if (Buffer.byteLength(frame, "utf8") > MAX_FRAME_BYTES) throw new Error("Public SSE frame too large");
  return frame;
}

/** One sequential application producer plus optional keepalive. No queue of
 * buffered application events. Stalled sockets are shed, not allowed to pin
 * the model call or the database transaction.
 */
export class BrowserChannel implements ChatSink {
  private readonly res: ServerResponse;
  private readonly writeTimeoutMs: number;
  private readonly keepAliveMs: number;
  private seq = 0;
  private opened = false;
  private ended = false;
  private gone = false;
  private sending = false;
  private outstanding: Promise<boolean> | null = null;
  private abandonWrite: (() => void) | undefined;
  private timer: ReturnType<typeof setInterval> | undefined;
  constructor(res: ServerResponse, writeTimeoutMs = 3000, keepAliveMs = 15_000) {
    if (![writeTimeoutMs, keepAliveMs].every(n => Number.isSafeInteger(n) && n > 0 && n <= 60_000)) throw new Error("Invalid SSE output timeouts");
    this.res = res;
    this.writeTimeoutMs = writeTimeoutMs;
    this.keepAliveMs = keepAliveMs;
    this.gone = res.destroyed || res.writableEnded;
    res.on("close", this.onClose);
    res.on("error", this.onError);
  }
  get closed() { return this.gone || this.ended; }

  private markGone() {
    this.gone = true;
    clearInterval(this.timer);
    this.abandonWrite?.();
  }
  private readonly onClose = () => {
    this.markGone();
    this.res.off("close", this.onClose);
    this.res.off("error", this.onError);
  };
  private readonly onError = () => {
    this.markGone();
    // Do not pass the error to destroy: it could be emitted after cleanup.
    try { this.res.destroy(); } catch { /* response already gone */ }
  };

  private drop() {
    this.markGone();
    try { this.res.destroy(); } catch { /* response already gone */ }
  }

  open(): void {
    if (this.opened || this.closed) return;
    this.opened = true;
    try {
      this.res.statusCode = 200;
      this.res.setHeader("Content-Type", "text/event-stream; charset=utf-8");
      this.res.setHeader("Cache-Control", "no-store, no-transform");
      this.res.setHeader("X-Accel-Buffering", "no");
      this.res.flushHeaders();
      if (this.closed) return;
      this.timer = setInterval(() => {
        if (!this.closed && !this.sending && !this.outstanding) void this.write(KEEPALIVE);
      }, this.keepAliveMs);
      this.timer.unref();
    } catch { this.drop(); }
  }

  async send(name: PublicEventName, data: unknown): Promise<boolean> {
    if (this.closed) return false;
    if (this.sending) { this.drop(); return false; }  // misuse: never queue indefinitely
    this.sending = true;
    try {
      // At most one ping can already be waiting for drain.
      if (this.outstanding) await this.outstanding;
      if (this.closed) return false;
      this.open();
      if (this.closed) return false;
      return await this.write(encodePublicFrame(++this.seq, name, data));
    } catch {
      this.drop();
      return false;
    } finally { this.sending = false; }
  }

  private write(frame: string): Promise<boolean> {
    if (this.closed) return Promise.resolve(false);
    try {
      if (this.res.write(frame)) return Promise.resolve(!this.closed);
    } catch {
      this.drop();
      return Promise.resolve(false);
    }
    // write(false) means Node accepted the frame into its bounded buffer.
    // Wait until it drains, closes, or times out; do not write that frame again.
    if (this.closed) return Promise.resolve(false);
    let resolveWrite!: (ok: boolean) => void;
    const promise = new Promise<boolean>(resolve => { resolveWrite = resolve; });
    this.outstanding = promise;
    let timeout: ReturnType<typeof setTimeout> | undefined;
    const done = (ok: boolean) => {
      if (this.outstanding !== promise) return;
      this.outstanding = null;
      this.abandonWrite = undefined;
      clearTimeout(timeout);
      this.res.off("drain", drained);
      resolveWrite(ok);
    };
    const drained = () => done(!this.closed);
    this.abandonWrite = () => done(false);
    this.res.once("drain", drained);
    timeout = setTimeout(() => this.drop(), this.writeTimeoutMs);
    timeout.unref();
    if (this.closed || this.res.destroyed) done(false);
    return promise;
  }

  end(): void {
    if (this.ended) return;
    this.ended = true;
    clearInterval(this.timer);
    // Never leave an undrained heartbeat buffered when the producer finishes.
    if (this.outstanding) this.drop();
    if (!this.gone) {
      try { this.res.end(); } catch { this.drop(); }
    }
  }
}
