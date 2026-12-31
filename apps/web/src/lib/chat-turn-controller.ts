import { ApiError, type BrowserApi, type SendInput } from "./api-client.ts";
import { check, parseTurn, uuid, type Turn } from "./chat-contract.ts";
import type { StreamProgress, StreamResult } from "./chat-stream.ts";
import { uiError } from "./ui-errors.ts";

export const MAX_QUESTION_CHARS = 8000;
const EDGE_SPACE = /^[\p{White_Space}\u001c-\u001f]+|[\p{White_Space}\u001c-\u001f]+$/gu;
const CONTROLS = /[\u0000-\u0008\u000b-\u001f\u007f-\u009f\u202a-\u202e\u2066-\u2069\u2028\u2029\ud800-\udfff]/u;

/** Match the public API's code-point and whitespace rules, including emoji. */
export function normalizeQuestion(value: string): string | null {
  if (value.length > MAX_QUESTION_CHARS * 2) return null;
  const text = value.replace(/\r\n?/g, "\n");
  if (CONTROLS.test(text) || Array.from(text).length > MAX_QUESTION_CHARS) return null;
  const normalized = text.replace(EDGE_SPACE, "");
  return normalized.trim() ? normalized : null;
}

type Transport = Pick<BrowserApi, "ask" | "turn" | "cancel">;
export const isActiveTurn = (turn: Turn) => turn.status === "pending" || turn.status === "streaming";
export interface Attempt {
  readonly request: Readonly<{ id: string; content: string; pipeline: Readonly<{ topK: number }> }>;
  readonly createdAt: string;
  readonly phase: "sending" | "uncertain" | "waiting" | "settled";
  readonly progress: StreamProgress | null;
  readonly acceptedMessageId: string | null;
  readonly turn: Turn | null;
  readonly notice: string | null;
  readonly notFound: boolean;
}
interface StopState {
  readonly mid: string;
  readonly phase: "requesting" | "requested" | "already_terminal" | "error";
  readonly notice: string;
}
export interface ChatSnapshot {
  readonly attempt: Attempt | null;
  readonly checking: boolean;
  readonly stop: StopState | null;
}
export const EMPTY_CHAT: ChatSnapshot = Object.freeze({ attempt: null, checking: false, stop: null });

function resultTurn(result: StreamResult, attempt: Attempt, cid: string): Turn | null {
  const common = { userMessageId: attempt.request.id, conversationId: cid,
    question: attempt.request.content, createdAt: attempt.createdAt };
  if (result.kind === "failed") {
    if (!result.problem.recorded) return null;
    check(result.problem.userMessageId === common.userMessageId);
    return parseTurn({ ...common, messageId: result.problem.messageId, status: "failed",
      answer: "", citations: [], final: null, errorCode: result.problem.code });
  }
  const { messageId, userMessageId, status, replayed: _replayed, ...final } = result.completion;
  check(userMessageId === common.userMessageId);
  return parseTurn({ ...common, messageId, status, answer: result.answer,
    citations: result.citations, final, errorCode: null });
}

/** A conversation-scoped state machine. The HTTP client already validates
 * SSE and DTOs. No automatic POST retry, new ID on reconnect, or storage of
 * drafts/credentials. Dispose disconnects subscribers, not server work.
 */
export class ChatTurnController {
  private state: ChatSnapshot = EMPTY_CHAT;
  private history: readonly Turn[] = [];
  private delivery: AbortController | null = null;
  private read: AbortController | null = null;
  private stop: AbortController | null = null;
  private disposed = false;

  private readonly api: Transport;
  private readonly ws: string;
  private readonly cid: string;
  private readonly publish: (snapshot: ChatSnapshot) => void;
  private readonly refresh: () => void;
  constructor(api: Transport, ws: string, cid: string,
    publish: (snapshot: ChatSnapshot) => void, refresh: () => void = () => undefined) {
    this.api = api; this.ws = ws; this.cid = cid;
    this.publish = publish; this.refresh = refresh;
  }

  get snapshot(): ChatSnapshot { return this.state; }
  private update(patch: Partial<ChatSnapshot>): void {
    if (this.disposed) return;
    this.state = { ...this.state, ...patch };
    this.publish(this.state);
  }
  private current(turn: Turn, attempt: Attempt): boolean {
    return turn.conversationId === this.cid && turn.userMessageId === attempt.request.id &&
      turn.question === attempt.request.content &&
      (!attempt.acceptedMessageId || turn.messageId === attempt.acceptedMessageId);
  }
  private durable(attempt: Attempt): Turn | undefined {
    return this.history.find(t => this.current(t, attempt) && !isActiveTurn(t));
  }
  canStart(): boolean {
    const a = this.state.attempt;
    return !this.disposed && !this.delivery && !this.read && !this.stop &&
      !this.history.some(isActiveTurn) &&
      (!a || (a.phase === "settled" && !!this.durable(a)));
  }

  /** The latest validated list is authoritative. A lagging active row must
   * not replace a terminal stream or exact status response. */
  observeHistory(history: readonly Turn[]): void {
    if (this.disposed) return;
    this.history = history;
    const a = this.state.attempt;
    let next = a;
    if (a && a.phase !== "sending" && a.phase !== "settled") {
      const found = history.find(t => this.current(t, a));
      if (found) next = { ...a, phase: isActiveTurn(found) ? "waiting" : "settled",
        turn: found, acceptedMessageId: found.messageId, notice: null, notFound: false };
    }
    const stop = this.state.stop;
    const terminal = stop && (history.some(t => t.userMessageId === stop.mid && !isActiveTurn(t)) ||
      (next?.request.id === stop.mid && next.phase === "settled"));
    if (next !== a || terminal) this.update({ attempt: next, stop: terminal ? null : stop });
  }

  start(input: SendInput): boolean {
    if (!this.canStart()) return false;
    const content = normalizeQuestion(input.content), topK = input.pipeline?.topK ?? 5;
    if (!content || !Number.isInteger(topK) || topK < 1 || topK > 20) return false;
    const request = Object.freeze({ id: uuid(input.id), content, pipeline: Object.freeze({ topK }) });
    if (this.history.some(t => t.userMessageId === request.id)) return false;
    const attempt: Attempt = { request, createdAt: new Date().toISOString(), phase: "sending",
      progress: null, acceptedMessageId: null, turn: null, notice: null, notFound: false };
    void this.deliver(attempt);
    return true;
  }

  retry(): boolean {
    const a = this.state.attempt;
    if (this.disposed || this.delivery || this.read || this.stop || a?.phase !== "uncertain") return false;
    // Only explicit user action can trigger this; body and UUID are immutable.
    void this.deliver({ ...a, phase: "sending", notice: null, notFound: false, progress: null, turn: null });
    return true;
  }

  private async deliver(attempt: Attempt): Promise<void> {
    const controller = new AbortController();
    this.delivery = controller;
    this.update({ attempt, stop: null });
    try {
      const result = await this.api.ask(this.ws, this.cid, attempt.request, progress => {
        if (this.disposed || this.delivery !== controller) return;
        const current = this.state.attempt!;
        check(progress.userMessageId === current.request.id &&
          (!current.acceptedMessageId || progress.messageId === current.acceptedMessageId));
        this.update({ attempt: { ...current, progress, acceptedMessageId: progress.messageId ?? current.acceptedMessageId } });
      }, controller.signal);
      if (this.disposed || this.delivery !== controller) return;
      const current = this.state.attempt!;
      const turn = resultTurn(result, current, this.cid);
      check(!turn || this.current(turn, current));
      this.update({ attempt: { ...current, turn, acceptedMessageId: turn?.messageId ?? current.acceptedMessageId,
        phase: turn ? "settled" : "uncertain",
        notice: turn ? null : "The answer status is uncertain. Check the saved turn before retrying." } });
    } catch (err) {
      if (this.disposed || this.delivery !== controller) return;
      this.update({ attempt: { ...this.state.attempt!, phase: "uncertain",
        notice: uiError(err, "The connection ended before the answer was confirmed.") } });
    } finally {
      if (this.delivery === controller) {
        this.delivery = null;
        if (!this.disposed) {
          this.observeHistory(this.history);
          this.refresh();
        }
      }
    }
  }

  async checkStatus(): Promise<void> {
    const a = this.state.attempt;
    if (this.disposed || this.delivery || this.read || !a) return;
    const controller = new AbortController();
    this.read = controller;
    this.update({ checking: true });
    try {
      const turn = await this.api.turn(this.ws, this.cid, a.request.id, controller.signal);
      if (this.disposed || this.read !== controller) return;
      check(this.current(turn, a));
      const current = this.state.attempt!;
      if (current.phase === "settled" && isActiveTurn(turn)) return;
      this.update({ attempt: { ...current, turn, acceptedMessageId: turn.messageId,
        phase: isActiveTurn(turn) ? "waiting" : "settled",
        notice: null, notFound: false } });
    } catch (err) {
      if (this.disposed || this.read !== controller) return;
      const current = this.state.attempt!;
      // 404 is not proof of non-admission. Never silently replace the ID.
      if (current.phase !== "settled") this.update({ attempt: { ...current,
        notice: uiError(err, "Unable to read the saved turn."), notFound: current.phase === "uncertain" &&
          !current.acceptedMessageId && err instanceof ApiError && err.status === 404 } });
    } finally {
      if (this.read === controller) {
        this.read = null;
        if (!this.disposed) {
          this.update({ checking: false });
          this.observeHistory(this.history);
          this.refresh();
        }
      }
    }
  }

  /** Explicitly return to the draft only after an unsuccessful exact read.
   * The UI explains that this neither proves absence nor cancels server work. */
  returnToDraft(): SendInput | null {
    const a = this.state.attempt;
    if (this.disposed || this.delivery || this.read || this.stop || a?.phase !== "uncertain" || !a.notFound) return null;
    this.update({ attempt: null });
    return a.request;
  }

  async cancel(mid: string): Promise<void> {
    const a = this.state.attempt;
    const matching = a?.request.id === mid ? a : null;
    if (this.disposed || this.stop || (matching && matching.phase === "settled") ||
      this.state.stop?.mid === mid && this.state.stop.phase !== "error") return;
    const known = this.history.some(t => t.userMessageId === mid && isActiveTurn(t)) ||
      !!(matching && (matching.phase === "waiting" || matching.phase === "sending" && matching.progress?.messageId));
    if (!known) return;
    const controller = new AbortController();
    this.stop = controller;
    this.update({ stop: { mid, phase: "requesting", notice: "Requesting cancellation…" } });
    try {
      const status = await this.api.cancel(this.ws, this.cid, mid, controller.signal);
      if (this.disposed || this.stop !== controller) return;
      this.update({ stop: { mid, phase: status, notice: status === "requested"
        ? "Cancellation requested. Waiting for the saved status."
        : "The answer has already finished. Refreshing its status." } });
    } catch (err) {
      if (this.disposed || this.stop !== controller) return;
      this.update({ stop: { mid, phase: "error", notice: uiError(err, "Unable to request cancellation.") } });
    } finally {
      if (this.stop === controller) {
        this.stop = null;
        if (!this.disposed) { this.observeHistory(this.history); this.refresh(); }
      }
    }
  }

  dispose(): void {
    this.disposed = true;
    this.delivery?.abort();
    this.read?.abort();
    this.stop?.abort();
  }
}

export interface ThreadItem { turn: Turn | null; attempt: Attempt | null; id: string }
/** Keep a single bubble pair per user UUID; server terminal rows take
 * precedence. A validated stream result bridges a lagging history read. */
export function threadItems(history: readonly Turn[], attempt: Attempt | null): ThreadItem[] {
  const items: ThreadItem[] = history.map(turn => ({ turn, attempt: null, id: turn.userMessageId }));
  if (!attempt) return items;
  const index = items.findIndex(item => item.id === attempt.request.id);
  const saved = items[index]?.turn ?? null;
  const matches = !saved || (saved.question === attempt.request.content &&
    (!attempt.acceptedMessageId || saved.messageId === attempt.acceptedMessageId));
  // A conflicting UUID must not associate a different question with this trace.
  if (!matches) return items;
  const turn = saved && !isActiveTurn(saved) ? saved
    : attempt.turn && !isActiveTurn(attempt.turn) ? attempt.turn : saved ?? attempt.turn;
  const item = { turn, attempt, id: attempt.request.id };
  if (index < 0) items.push(item); else items[index] = item;
  return items;
}
