/** Coordinates a verified stream with durable message transitions.
 * No network I/O occurs inside repository transactions.
 */
import { AppError } from "../../lib/errors";
import { AiUpstreamError, type AiClient, type AiStream } from "../../integrations/aiClient";
import { InternalProtocolError, type InternalTerminal } from "../../integrations/internalEvents";
import type { ChatSink, PublicEventName } from "./chat.channel";
import { ChatRegistry, ChatRegistryError, type AbortReason, type ChatLease, type Cancellation } from "./chat.registry";
import type { Admission, ChatActor, TurnView, TurnIdentity } from "./chat.repo";
import type * as repo from "./chat.repo";
import type { SendMessage } from "./chat.schemas";

export type ChatPersistence = Pick<typeof repo, "prepareTurn" | "markStreaming" | "heartbeatTurn" | "finishTurn" | "failTurn" | "getTurn">;
type Started = Extract<Admission, { kind: "started" }>;
type ProblemSpec = readonly [status: number, title: string, detail: string];
const PROBLEMS = {
  cancelled: [499, "Cancelled", "The answer was cancelled."],
  server_shutdown: [503, "Service Unavailable", "The server is restarting."],
  deadline_exceeded: [504, "Timed Out", "The answer took too long."],
  upstream_unavailable: [503, "Service Unavailable", "The answer service is unavailable."],
  upstream_truncated: [502, "Bad Gateway", "The answer ended unexpectedly."],
  upstream_protocol_error: [502, "Bad Gateway", "The answer service sent an unusable response."],
  upstream_error: [502, "Bad Gateway", "The answer service could not complete the request."],
  llm_timeout: [504, "Timed Out", "The language model timed out."],
  llm_config: [503, "Service Unavailable", "The language model is unavailable."],
  llm_unavailable: [503, "Service Unavailable", "The language model is unavailable."],
  llm_bad_response: [502, "Bad Gateway", "The language model returned an unusable response."],
  llm_blocked: [422, "Unprocessable Content", "The language model declined the request."],
  evidence_integrity: [502, "Bad Gateway", "The supporting evidence could not be verified."],
  citation_integrity: [502, "Bad Gateway", "The answer's citations could not be verified."],
  run_integrity: [502, "Bad Gateway", "The recorded answer could not be verified."],
  agent_budget_exhausted: [503, "Service Unavailable", "The answer exceeded its execution budget."],
  run_persistence_failed: [503, "Service Unavailable", "The answer run could not be recorded."],
  verification_incomplete: [502, "Bad Gateway", "The answer could not be verified."],
  retrieval_failed: [502, "Bad Gateway", "The supporting documents could not be retrieved."],
  membership_revoked: [403, "Forbidden", "Access to the conversation is no longer available."],
  turn_not_active: [409, "Conflict", "This answer is no longer active."],
  stale_turn: [409, "Conflict", "The earlier answer attempt expired."],
  persistence_failed: [500, "Internal Server Error", "The answer could not be saved."],
  internal_error: [500, "Internal Server Error", "The answer could not be completed."],
} as const satisfies Record<string, ProblemSpec>;
type ProblemCode = keyof typeof PROBLEMS;

function safeCode(value: unknown): ProblemCode {
  if (value === "llm_error") return "upstream_error";
  return typeof value === "string" && Object.hasOwn(PROBLEMS, value) ? value as ProblemCode : "upstream_error";
}
function problem(code: ProblemCode, turn: { messageId: string; userMessageId: string }, recorded: boolean) {
  const [status, title, detail] = PROBLEMS[code];
  return { type: "urn:assay:problem:" + code, status, title, detail, code,
    messageId: turn.messageId, userMessageId: turn.userMessageId, recorded };
}
class TurnFailure extends Error {
  readonly code: ProblemCode;
  constructor(code: ProblemCode) { super(code); this.code = code; }
}
function failure(error: unknown, reason: AbortReason | null): ProblemCode {
  if (reason) return reason;
  if (error instanceof TurnFailure) return error.code;
  if (error instanceof InternalProtocolError) return "upstream_protocol_error";
  if (error instanceof AiUpstreamError) {
    switch (error.kind) {
      case "aborted": return "cancelled";
      case "timeout": return "deadline_exceeded";
      case "protocol": return "upstream_protocol_error";
      case "truncated": return "upstream_truncated";
      case "unavailable": return "upstream_unavailable";
      default: return "upstream_error";
    }
  }
  if (error instanceof AppError) {
    if (error.status === 403 || error.status === 404) return "membership_revoked";
    if (Object.hasOwn(PROBLEMS, error.code)) return safeCode(error.code);
  }
  return "persistence_failed";
}
function admissionError(error: unknown): AppError {
  if (error instanceof ChatRegistryError) {
    if (error.code === "chat_capacity") return new AppError(429, error.code, "Too Many Requests", "Too many answers are in progress.");
    if (error.code === "message_in_progress") return new AppError(409, error.code, "Conflict", "This message is already being answered.");
    return new AppError(503, error.code, "Service Unavailable", PROBLEMS.server_shutdown[2]);
  }
  if (error instanceof AppError) return error;
  // Never let a Drizzle error carrying question/body parameters escape to logs.
  return new AppError(500, "persistence_failed", "Internal Server Error", "The answer could not be started.");
}
function checkAbort(lease: ChatLease) {
  if (lease.signal.aborted) throw new TurnFailure(lease.reason ?? "cancelled");
}

/** Non-overlapping DB heartbeat. Stop and join before deciding to finalize. */
function heartbeat(persistence: ChatPersistence, actor: ChatActor, identity: TurnIdentity, lease: ChatLease, interval: number) {
  let stopped = false;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let pending: Promise<void> | undefined;
  function schedule() {
    if (stopped || lease.signal.aborted) return;
    timer = setTimeout(() => {
      pending = (async () => {
        try {
          if (!await persistence.heartbeatTurn(actor, identity)) lease.abort("turn_not_active");
        } catch (err) {
          const code = failure(err, null);
          lease.abort(code === "membership_revoked" ? "membership_revoked" : "persistence_failed");
        } finally { schedule(); }
      })();
    }, interval);
    timer.unref();
  }
  schedule();
  return async () => { stopped = true; clearTimeout(timer); await pending; };
}

export interface ChatServiceOptions {
  leaseMs?: number;
  heartbeatMs?: number;
  /** Called only with bounded codes/stages; never pass provider/DB errors or text. */
  onFailure?: (code: ProblemCode, stage: "run" | "cleanup") => void;
}
export class ChatService {
  readonly registry: ChatRegistry;
  private readonly persistence: ChatPersistence;
  private readonly ai: AiClient;
  private readonly leaseMs: number;
  private readonly heartbeatMs: number;
  private readonly onFailure: NonNullable<ChatServiceOptions["onFailure"]>;

  constructor(persistence: ChatPersistence, ai: AiClient, registry = new ChatRegistry(), options: ChatServiceOptions = {}) {
    const leaseMs = options.leaseMs ?? 120_000, heartbeatMs = options.heartbeatMs ?? 15_000;
    if (!Number.isInteger(leaseMs) || leaseMs < 30_000 || leaseMs > 3_600_000 ||
        !Number.isInteger(heartbeatMs) || heartbeatMs < 1 || heartbeatMs > leaseMs / 3) {
      throw new Error("Invalid chat heartbeat/lease");
    }
    this.persistence = persistence;
    this.ai = ai;
    this.registry = registry;
    this.leaseMs = leaseMs;
    this.heartbeatMs = heartbeatMs;
    this.onFailure = options.onFailure ?? (() => undefined);
  }
  private log(code: ProblemCode, stage: "run" | "cleanup") {
    try { this.onFailure(code, stage); } catch { /* diagnostics cannot affect persistence */ }
  }

  /** Authenticated caller must pass the trusted middleware actor. Before
   * admission errors are HTTP problems. After admission all failures are SSE
   * problems and best-effort terminal DB transitions, even if no socket remains.
   */
  async submit(actor: ChatActor, cid: string, input: SendMessage, sink: ChatSink): Promise<void> {
    let lease: ChatLease;
    try { lease = this.registry.reserve(actor, cid, input.id); }
    catch (e) { throw admissionError(e); }
    let admission: Admission | undefined;
    let stream: AiStream | undefined;
    let stopHeartbeat = async () => {};
    let connected = true;
    const emit = async (name: PublicEventName, data: unknown) => {
      if (!connected) return;
      try { connected = await sink.send(name, data); }
      catch { connected = false; }
    };
    const open = () => { try { sink.open(); } catch { connected = false; } };
    const end = () => { try { sink.end(); } catch { /* disconnected */ } };
    async function publish(turn: TurnView, replayed: boolean) {
      if (turn.status === "failed") {
        await emit("error", problem(safeCode(turn.errorCode), turn, true));
      } else {
        // The whole verified answer is intentionally one token event AFTER commit.
        // No draft or unverified response can reach a browser.
        if (!turn.final || (turn.status !== "complete" && turn.status !== "refused")) throw new TurnFailure("run_integrity");
        await emit("token", { text: turn.answer });
        await emit("citations", turn.citations);
        await emit("message.completed", {
          messageId: turn.messageId, userMessageId: turn.userMessageId, status: turn.status,
          runId: turn.final.runId, grounded: turn.final.grounded, refusalReason: turn.final.refusalReason,
          regenerations: turn.final.regenerations, route: turn.final.route, truncated: turn.final.truncated,
          latencyMs: turn.final.latencyMs, costUsd: turn.final.costUsd, priceKnown: turn.final.priceKnown, replayed,
        });
      }
    }
    try {
      checkAbort(lease);
      try { admission = await this.persistence.prepareTurn(actor, cid, input, this.leaseMs); }
      catch (err) { throw admissionError(err); }
      open();
      if (admission.kind === "replay") {
        const turn = admission.turn;
        await emit("message.accepted", { messageId: turn.messageId, userMessageId: turn.userMessageId, replayed: true });
        await publish(turn, true);
        return;
      }
      const started: Started = admission;
      stopHeartbeat = heartbeat(this.persistence, actor, started.identity, lease, this.heartbeatMs);
      await emit("message.accepted", { messageId: started.messageId, userMessageId: input.id, replayed: false });
      checkAbort(lease);
      try {
        stream = await this.ai.open(started.request, { ...actor, requestId: started.identity.requestId }, lease.signal);
      } catch (err) {
        throw new TurnFailure(err instanceof AiUpstreamError ? failure(err, lease.reason) : "upstream_unavailable");
      }
      let seenStart = false;
      let terminal: InternalTerminal | undefined;
      for await (const event of stream.events) {
        checkAbort(lease);
        if (terminal) throw new TurnFailure("upstream_protocol_error");
        if (event.name === "run.started") {
          if (seenStart || event.data.runId !== started.runId) throw new TurnFailure("upstream_protocol_error");
          await this.persistence.markStreaming(actor, started.identity, event.data.runId);
          seenStart = true;
          checkAbort(lease);
          await emit("run.started", event.data);
        } else {
          if (!seenStart) throw new TurnFailure("upstream_protocol_error");
          if (event.name === "step.started" || event.name === "step.completed") {
            await emit(event.name, event.data);
          } else if (event.name === "final" || event.name === "error") {
            terminal = event;
          } else {
            throw new TurnFailure("upstream_protocol_error");
          }
        }
      }
      if (!terminal) throw new TurnFailure("upstream_truncated");
      if (terminal.name === "error") throw new TurnFailure(safeCode(terminal.data.code));
      await stopHeartbeat();
      // Cancellation wins until the DB finalization is entered. Once commit
      // starts, a concurrent Stop must report finishing, not claim cancellation.
      checkAbort(lease);
      if (!lease.beginCommit()) throw new TurnFailure(lease.reason ?? "cancelled");
      const committed = await this.persistence.finishTurn(actor, started.identity, terminal.data);
      await publish(committed, false);
    } catch (error) {
      if (!admission) throw admissionError(error);
      const code = failure(error, lease.reason);
      this.log(code, "run");
      if (admission.kind === "started") {
        try { stream?.close(); } catch { /* always attempt DB cleanup */ }
        await stopHeartbeat();
        let recorded = false;
        try { recorded = await this.persistence.failTurn(actor, admission.identity, code); }
        catch { this.log("persistence_failed", "cleanup"); }
        await emit("error", problem(code, { messageId: admission.messageId, userMessageId: input.id }, recorded));
      } else {
        await emit("error", problem(code, admission.turn, false));
      }
    } finally {
      try { stream?.close(); } catch { /* registry release is mandatory */ }
      await stopHeartbeat();
      if (admission) end();
      lease.release();
    }
  }

  /** Verify the real owned turn before permitting process-local cancellation.
   * A different API replica cannot stop the producer; report that honestly.
   */
  async cancel(actor: ChatActor, cid: string, mid: string): Promise<{ status: Cancellation | "already_terminal" }> {
    let turn: TurnView;
    try { turn = await this.persistence.getTurn(actor, cid, mid); }
    catch (error) { throw admissionError(error); }
    if (turn.status !== "pending" && turn.status !== "streaming") return { status: "already_terminal" };
    return { status: this.registry.cancel(actor, cid, mid) };
  }
}
