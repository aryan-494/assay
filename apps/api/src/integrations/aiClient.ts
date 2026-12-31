/** Authenticated, bounded client for the private verified query service.
 *
 * The caller owns the turn's AbortSignal. Ordinary browser disconnect
 * MUST NOT abort that signal: the later API service still drains upstream.
 */
import type { AiCallContext, AiQueryRequest, createQuerySigner } from "./internalQuery";
import { SseDecoder, SseProtocolError } from "../lib/sse";
import {
  InternalEventValidator, InternalProtocolError, queryRunIdFor,
  type InternalEvent, type InternalTerminal,
} from "./internalEvents";

export type AiFailureKind =
  | "unavailable" | "rejected" | "conflict" | "invalid" | "bad_gateway"
  | "aborted" | "timeout" | "protocol" | "truncated";

export class AiUpstreamError extends Error {
  readonly kind: AiFailureKind;
  readonly status: number | null;
  readonly retryAfterSeconds: number | null;

  constructor(kind: AiFailureKind, status: number | null = null, retryAfterSeconds: number | null = null) {
    super("Internal answer service call failed.");
    this.name = "AiUpstreamError";
    this.kind = kind;
    this.status = status;
    this.retryAfterSeconds = retryAfterSeconds;
  }
}

export interface AiStream {
  /** Single-consumer stream. Final/error appears only after clean EOF. */
  events: AsyncIterable<InternalEvent>;
  /** Idempotent cancellation/release, including if consumption never began. */
  close(): void;
}

export interface AiClient {
  open(request: AiQueryRequest, context: AiCallContext, signal: AbortSignal): Promise<AiStream>;
}

export interface AiClientOptions {
  serviceUrl: string;
  sign: ReturnType<typeof createQuerySigner>;
  connectTimeoutMs?: number;
  idleTimeoutMs?: number;
  totalTimeoutMs?: number;
}

export type FetchLike = (input: string, init: RequestInit) => Promise<Response>;

const noop = () => undefined;

function validMs(value: number, max: number): boolean {
  return Number.isSafeInteger(value) && value > 0 && value <= max;
}

function internalUrl(value: string): string {
  let url: URL;
  try {
    url = new URL(value);
  } catch {
    throw new Error("Invalid AI service URL.");
  }
  if ((url.protocol !== "http:" && url.protocol !== "https:") ||
      url.username || url.password || url.search || url.hash || url.pathname !== "/") {
    throw new Error("Invalid AI service URL.");
  }
  return new URL("/internal/v1/query/stream", url).href;
}

function httpFailure(response: Response): AiUpstreamError {
  const status = response.status;
  const retry = response.headers.get("retry-after") ?? "";
  const seconds = /^[0-9]{1,4}$/.test(retry) && Number(retry) <= 3600 ? Number(retry) : null;
  if (status === 409) return new AiUpstreamError("conflict", status);
  if (status === 400 || status === 404 || status === 413 || status === 415 || status === 422) {
    return new AiUpstreamError("invalid", status);
  }
  if (status === 401 || status === 403) return new AiUpstreamError("rejected", status);
  if (status === 408 || status === 504) return new AiUpstreamError("timeout", status);
  if (status === 429 || status === 503) return new AiUpstreamError("unavailable", status, seconds);
  return new AiUpstreamError("bad_gateway", status);
}

/** Race each awaited I/O against cancellation, even if an injected fetch
 * implementation or ReadableStream neglects to propagate AbortSignal.
 * Rejection from a losing promise is handled, never left unobserved.
 */
async function abortable<T>(promise: Promise<T>, signal: AbortSignal): Promise<T> {
  let listener: (() => void) | undefined;
  try {
    return await Promise.race([
      promise,
      new Promise<never>((_, reject) => {
        listener = () => reject(new AiUpstreamError("aborted"));
        if (signal.aborted) listener();
        else signal.addEventListener("abort", listener, { once: true });
      }),
    ]);
  } finally {
    if (listener) signal.removeEventListener("abort", listener);
  }
}

export function createAiClient(options: AiClientOptions, fetchImpl: FetchLike = fetch): AiClient {
  const url = internalUrl(options.serviceUrl);
  const connectMs = options.connectTimeoutMs ?? 70_000;
  const idleMs = options.idleTimeoutMs ?? 25_000;
  const totalMs = options.totalTimeoutMs ?? 90_000;
  if (typeof options.sign !== "function" || !validMs(connectMs, 610_000) ||
      !validMs(idleMs, 610_000) || !validMs(totalMs, 620_000) ||
      connectMs > totalMs || idleMs > totalMs) {
    throw new Error("Invalid AI client timeouts or signer.");
  }

  return {
    async open(request, context, parentSignal): Promise<AiStream> {
      if (parentSignal.aborted) throw new AiUpstreamError("aborted");
      let expectedRun: string;
      try {
        expectedRun = queryRunIdFor(context.workspaceId, context.requestId);
      } catch {
        throw new AiUpstreamError("invalid");
      }

      const controller = new AbortController();
      const started = performance.now();
      const deadline = started + totalMs;
      const headerDeadline = started + connectMs;
      let reason: "aborted" | "timeout" | null = null;
      let closed = false;
      let reader: ReadableStreamDefaultReader<Uint8Array> | undefined;
      let responseBody: ReadableStream<Uint8Array> | null = null;
      let connectTimer: ReturnType<typeof setTimeout> | undefined;
      let totalTimer: ReturnType<typeof setTimeout> | undefined;

      const abort = (why: "aborted" | "timeout") => {
        if (!controller.signal.aborted) {
          reason = why;
          controller.abort();
        }
      };
      function checkTime(until = deadline): void {
        if (performance.now() >= until) abort("timeout");
        if (controller.signal.aborted) throw new AiUpstreamError(reason ?? "aborted");
      }
      const parentAbort = () => abort("aborted");
      parentSignal.addEventListener("abort", parentAbort, { once: true });
      // Parent might have aborted between the initial check and listener installation.
      if (parentSignal.aborted) parentAbort();

      const close = (): void => {
        if (closed) return;
        closed = true;
        clearTimeout(connectTimer);
        clearTimeout(totalTimer);
        parentSignal.removeEventListener("abort", parentAbort);
        abort("aborted");
        if (reader) {
          // Do not await a hostile stream cancellation hook.
          void reader.cancel().catch(noop);
          try { reader.releaseLock(); } catch { /* a pending read will reject */ }
        } else if (responseBody) {
          void responseBody.cancel().catch(noop);
        }
        responseBody = null;
      };

      controller.signal.addEventListener("abort", close, { once: true });

      const fail = (error: unknown, fallback: AiFailureKind): AiUpstreamError => {
        if (reason) return new AiUpstreamError(reason);
        if (error instanceof AiUpstreamError) return error;
        if (error instanceof SseProtocolError || error instanceof InternalProtocolError) {
          return new AiUpstreamError("protocol");
        }
        return new AiUpstreamError(fallback);
      };

      if (controller.signal.aborted) {
        close();
        throw new AiUpstreamError(reason ?? "aborted");
      }

      // Total deadline covers signing, connection, reading, and any time
      // paused by downstream backpressure. No automatic retries.
      totalTimer = setTimeout(() => abort("timeout"), totalMs);
      totalTimer.unref();
      connectTimer = setTimeout(() => abort("timeout"), connectMs);
      connectTimer.unref();

      try {
        let signed: Awaited<ReturnType<typeof options.sign>>;
        try {
          signed = await abortable(options.sign(request, context), controller.signal);
        } catch (error) {
          throw fail(error, "invalid");
        }
        const { body, token } = signed;
        checkTime(headerDeadline);

        const pending = fetchImpl(url, {
          method: "POST",
          headers: {
            Authorization: "Bearer " + token,
            "Content-Type": "application/json",
            Accept: "text/event-stream",
            "Accept-Encoding": "identity",
          },
          // Copy bytes without reserializing: the JWT binds their SHA-256.
          body: new Uint8Array(body),
          redirect: "error",
          cache: "no-store",
          signal: controller.signal,
        });
        // fetch is expected to support abort. Also dispose of a response that
        // arrives late from a non-cooperative injected implementation.
        void pending.then(res => {
          if (controller.signal.aborted) void res.body?.cancel().catch(noop);
        }, noop);

        const res = await abortable(pending, controller.signal);
        clearTimeout(connectTimer);
        responseBody = res.body;
        if (controller.signal.aborted) void responseBody?.cancel().catch(noop);
        checkTime(headerDeadline);
        if (res.status !== 200) throw httpFailure(res);
        const contentType = res.headers.get("content-type") ?? "";
        const encoding = res.headers.get("content-encoding") ?? "identity";
        if (res.redirected || !/^text\/event-stream(?:\s*;\s*charset\s*=\s*utf-8)?$/i.test(contentType.trim()) ||
            encoding.trim().toLowerCase() !== "identity" || !res.body) {
          throw new AiUpstreamError("bad_gateway", res.status);
        }
        const input = res.body.getReader();
        reader = input;
        let consumed = false;

        async function* readEvents(): AsyncGenerator<InternalEvent> {
          const decoder = new SseDecoder();
          const validator = new InternalEventValidator(expectedRun);
          let terminal: InternalTerminal | null = null;
          try {
            while (true) {
              checkTime();
              // Idle is time waiting for upstream bytes, not time spent
              // waiting for the future downstream socket/persistence.
              const readDeadline = Math.min(deadline, performance.now() + idleMs);
              const idleTimer = setTimeout(() => abort("timeout"), idleMs);
              idleTimer.unref();
              let item: ReadableStreamReadResult<Uint8Array>;
              try {
                item = await abortable(input.read(), controller.signal);
              } finally {
                clearTimeout(idleTimer);
              }
              checkTime(readDeadline);
              if (item.done) {
                decoder.finish();
                if (!validator.hasTerminal || terminal === null) throw new AiUpstreamError("truncated");
                validator.finish();
                checkTime();
                close();
                yield terminal;
                return;
              }
              for (const frame of decoder.push(item.value)) {
                checkTime();
                const event = validator.accept(frame);
                if (!event) continue;
                if (event.name === "final" || event.name === "error") {
                  terminal = event;
                } else {
                  yield event;
                }
              }
            }
          } catch (error) {
            throw fail(error, "unavailable");
          } finally {
            close();
          }
        }

        return {
          events: {
            [Symbol.asyncIterator]() {
              if (consumed || closed) throw new AiUpstreamError(reason ?? "aborted");
              consumed = true;
              return readEvents();
            },
          },
          close,
        };
      } catch (error) {
        const failure = fail(error, "unavailable");
        close();
        throw failure;
      }
    },
  };
}
