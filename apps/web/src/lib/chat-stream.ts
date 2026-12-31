import { check, parseChatEvent, ProtocolError, uuid, verifyAnswer, type ChatEvent, type Citation,
  type Completion, type Step, type StreamProblem } from "./chat-contract.ts";
import { SseDecoder, type SseFrame } from "./sse-frames.ts";

export interface StreamProgress {
  userMessageId: string; messageId: string | null; runId: string | null; replayed: boolean;
  steps: Step[];
}
export type StreamResult =
  | { kind: "completed"; completion: Completion; answer: string; citations: Citation[] }
  | { kind: "failed"; problem: StreamProblem };
const MAX_EVENTS = 520;

/** Sequence and identity checks are independent of JSON shape checks.
 * Never hand staged token text/citations to React. Only clean EOF after a
 * matching completion permits publication. On interruption, read the durable
 * turn or replay the same user message ID; never invent a successful result.
 */
export class ChatStream {
  private readonly expected: string;
  private seq = 0;
  private accepted: Extract<ChatEvent, { name: "message.accepted" }>["data"] | null = null;
  private runId: string | null = null;
  private steps: Step[] = [];
  private openStep = false;
  private finalized = false;
  private token: string | null = null;
  private citations: Citation[] | null = null;
  private terminal: StreamResult | null = null;

  constructor(userMessageId: string) { this.expected = uuid(userMessageId); }
  progress(): StreamProgress {
    return { userMessageId: this.expected, messageId: this.accepted?.messageId ?? null, runId: this.runId,
      replayed: this.accepted?.replayed ?? false, steps: this.steps.map(s => ({ ...s })) };
  }
  accept(frame: SseFrame): void {
    check(!this.terminal);
    if (frame.kind === "heartbeat") { check(this.accepted !== null); return; }
    check(frame.id === ++this.seq && frame.id <= MAX_EVENTS);
    const event = parseChatEvent(frame.name, frame.data);
    if (event.name === "message.accepted") {
      check(this.seq === 1 && this.accepted === null && event.data.userMessageId === this.expected &&
        event.data.messageId !== this.expected);
      this.accepted = event.data;
      return;
    }
    check(this.accepted !== null);
    const replay = this.accepted.replayed;
    switch (event.name) {
      case "run.started":
        check(!replay && this.runId === null && this.token === null && this.steps.length === 0);
        this.runId = event.data.runId;
        break;
      case "step.started":
        check(!replay && this.runId !== null && !this.openStep && !this.finalized && this.token === null);
        this.steps.push({ node: event.data.node, durationMs: null });
        this.openStep = true;
        break;
      case "step.completed": {
        check(!replay && this.openStep && this.token === null);
        const step = this.steps.at(-1);
        check(step?.node === event.data.node);
        step.durationMs = event.data.durationMs;
        this.openStep = false;
        this.finalized = event.data.node === "finalize";
        break;
      }
      case "token":
        check(this.token === null && this.citations === null && !this.openStep &&
          (replay || (this.runId !== null && this.finalized)));
        this.token = event.data.text;
        break;
      case "citations":
        check(this.token !== null && this.citations === null);
        this.citations = event.data;
        break;
      case "message.completed":
        check(this.token !== null && this.citations !== null && event.data.messageId === this.accepted.messageId &&
          event.data.userMessageId === this.expected && event.data.replayed === replay &&
          (replay || event.data.runId === this.runId));
        verifyAnswer(event.data.status, this.token, this.citations, event.data);
        this.terminal = { kind: "completed", completion: event.data, answer: this.token, citations: this.citations };
        break;
      case "error":
        check(event.data.messageId === this.accepted.messageId && event.data.userMessageId === this.expected);
        // The API may report a failure after an interrupted publication;
        // discard any staged text and rely on authoritative GET for recovery.
        this.token = null;
        this.citations = null;
        this.terminal = { kind: "failed", problem: event.data };
        break;
    }
  }
  finish(): StreamResult { check(this.terminal !== null); return this.terminal; }
}

/** The caller supplies a fetch response tied to its own AbortSignal. A caller
 * cancellation only disconnects the browser; explicit cancel is a separate API.
 */
export async function readChatStream(response: Response, userMessageId: string,
  onProgress: (progress: StreamProgress) => void = () => undefined): Promise<StreamResult> {
  const decoder = new SseDecoder(), stream = new ChatStream(userMessageId);
  if (response.status !== 200 || !/^text\/event-stream(?:\s*;|$)/i.test(response.headers.get("content-type") ?? "") || !response.body) {
    void response.body?.cancel().catch(() => undefined);
    throw new ProtocolError();
  }
  const reader = response.body.getReader();
  let ended = false;
  try {
    for (;;) {
      const next = await reader.read();
      if (next.done) { ended = true; break; }
      for (const frame of decoder.push(next.value)) {
        stream.accept(frame);
        if (frame.kind === "event" && ["message.accepted", "run.started", "step.started", "step.completed"].includes(frame.name))
          onProgress(stream.progress());
      }
    }
    decoder.finish();
    return stream.finish();
  } finally {
    if (!ended) void reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
}
