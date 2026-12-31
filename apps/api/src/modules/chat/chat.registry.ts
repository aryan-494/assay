/** Process-local admission and cancellation. Durable exclusion lives in PostgreSQL. */
import type { ChatActor } from "./chat.repo";

export type AbortReason = "cancelled" | "server_shutdown" | "membership_revoked" | "persistence_failed" | "turn_not_active";
type RegistryErrorCode = "message_in_progress" | "chat_capacity" | "server_shutdown";
export class ChatRegistryError extends Error {
  readonly code: RegistryErrorCode;
  constructor(code: RegistryErrorCode) { super(code); this.code = code; }
}
export type Cancellation = "requested" | "finishing" | "not_local";

export interface ChatLease {
  readonly signal: AbortSignal;
  readonly reason: AbortReason | null;
  beginCommit(): boolean;
  abort(reason: AbortReason): Cancellation;
  release(): void;
}
interface Entry {
  actor: ChatActor;
  lease: ChatLease;
  done: Promise<void>;
}
export interface RegistryLimits { total: number; perUser: number; perWorkspace: number }

function key(actor: ChatActor, conversationId: string, userMessageId: string) {
  return [actor.workspaceId, actor.userId, conversationId, userMessageId].join(":");
}

export class ChatRegistry {
  private readonly entries = new Map<string, Entry>();
  private readonly limits: RegistryLimits;
  private closing = false;
  constructor(limits: RegistryLimits = { total: 4, perUser: 1, perWorkspace: 2 }) {
    if (![limits.total, limits.perUser, limits.perWorkspace].every(n => Number.isSafeInteger(n) && n > 0 && n <= 128) ||
        limits.perUser > limits.total || limits.perWorkspace > limits.total) throw new Error("Invalid chat concurrency limits");
    this.limits = { ...limits };
  }
  get size() { return this.entries.size; }

  reserve(actor: ChatActor, cid: string, mid: string): ChatLease {
    if (this.closing) throw new ChatRegistryError("server_shutdown");
    const scope = key(actor, cid, mid);
    if (this.entries.has(scope)) throw new ChatRegistryError("message_in_progress");
    let user = 0, workspace = 0;
    for (const entry of this.entries.values()) {
      if (entry.actor.userId === actor.userId) user++;
      if (entry.actor.workspaceId === actor.workspaceId) workspace++;
    }
    if (this.entries.size >= this.limits.total || user >= this.limits.perUser || workspace >= this.limits.perWorkspace) {
      throw new ChatRegistryError("chat_capacity");
    }

    const controller = new AbortController();
    let reason: AbortReason | null = null;
    let state: "active" | "committing" | "released" = "active";
    let resolveDone!: () => void;
    const done = new Promise<void>(resolve => { resolveDone = resolve; });
    const lease: ChatLease = {
      signal: controller.signal,
      get reason() { return reason; },
      beginCommit() {
        if (state !== "active" || controller.signal.aborted) return false;
        state = "committing";
        return true;
      },
      abort(why) {
        if (state === "released") return "not_local";
        if (state === "committing") return "finishing";
        if (!controller.signal.aborted) {
          reason = why;
          controller.abort();
        }
        return "requested";
      },
      release: () => {
        if (state === "released") return;
        state = "released";
        this.entries.delete(scope);
        resolveDone();
      },
    };
    this.entries.set(scope, { actor: { ...actor }, lease, done });
    return lease;
  }

  cancel(actor: ChatActor, cid: string, mid: string): Cancellation {
    return this.entries.get(key(actor, cid, mid))?.lease.abort("cancelled") ?? "not_local";
  }
  stopAccepting() { this.closing = true; }

  /** Let running work finish for a grace interval, then abort noncommitting
   * attempts. Caller owns the outer hard shutdown deadline (including DB I/O).
   */
  async drain(graceMs: number): Promise<void> {
    if (!Number.isSafeInteger(graceMs) || graceMs < 0 || graceMs > 120_000) throw new Error("Invalid chat shutdown grace");
    this.stopAccepting();
    const all = Promise.all([...this.entries.values()].map(e => e.done));
    let timer: ReturnType<typeof setTimeout> | undefined;
    try {
      const expired = new Promise<"expired">(resolve => { timer = setTimeout(() => resolve("expired"), graceMs); });
      if (await Promise.race([all.then(() => "done"), expired]) === "expired") {
        for (const entry of this.entries.values()) entry.lease.abort("server_shutdown");
        await all;
      }
    } finally { clearTimeout(timer); }
  }
}
