/** Same-origin browser API. Tokens live only in this instance; refresh tokens
 * remain HttpOnly /v1/auth cookies. No browser storage, bearer on third-party
 * hosts, redirects, automatic network retries or post-admission retries.
 */
import { array, check, code, integer, parseConversation, parseSession, parseTurn, parseWorkspace,
  ProtocolError, record, string, uuid, type Session, type Turn, type User } from "./chat-contract.ts";
import { parseCaseDetail, parseCasePage, parseDatasetDetail, parseDatasetPage, parseProblems, parsePromoteResult,
  type CaseType, type Problem, type ReviewStatus } from "./eval-contract.ts";
import { verifyGoldenExport } from "./eval-logic.ts";
import { readChatStream, type StreamProgress, type StreamResult } from "./chat-stream.ts";

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  /** Bounded, validated detail the API attaches to some 409s; never raw server text. */
  readonly problems: Problem[];
  readonly currentRevision: number | null;
  constructor(status: number, errorCode: string, extra: { problems?: Problem[]; currentRevision?: number | null } = {}) {
    super("Request could not be completed (" + errorCode + ").");
    this.name = "ApiError"; this.status = status; this.code = errorCode;
    this.problems = extra.problems ?? []; this.currentRevision = extra.currentRevision ?? null;
  }
}
export type Fetcher = (path: string, init: RequestInit) => Promise<Response>;
export type AuthLock = <T>(operation: () => Promise<T>) => Promise<T>;
const defaultLock: AuthLock = async operation => {
  // Rotation is serialized even across same-origin tabs when Web Locks is
  // available. Older browsers still have per-instance single-flight.
  if (typeof navigator !== "undefined" && navigator.locks)
    return await navigator.locks.request("assay-session-rotation", { signal: AbortSignal.timeout(20_000) }, () => operation());
  return operation();
};
const discard = (response: Response) => { void response.body?.cancel().catch(() => undefined); };
const changed = () => new ApiError(401, "session_changed");
const authRequired = () => new ApiError(401, "authentication_required");
const publicPath = (ws: string) => "/v1/workspaces/" + uuid(ws) + "/conversations";
const conversationPath = (ws: string, cid: string) => publicPath(ws) + "/" + uuid(cid);
const messagePath = (ws: string, cid: string, mid?: string) =>
  conversationPath(ws, cid) + "/messages" + (mid === undefined ? "" : "/" + uuid(mid));
const LIMIT = 50;
const TURN_LIMIT = 20;
const MAX_JSON_BYTES = 16 * 1024 * 1024;
const AUTH_TIMEOUT = 15_000;
const REQUEST_TIMEOUT = 20_000;
const STREAM_TIMEOUT = 120_000;

async function json(response: Response): Promise<unknown> {
  if (!/^application\/(?:json|problem\+json)(?:\s*;|$)/i.test(response.headers.get("content-type") ?? "") || !response.body) {
    discard(response); throw new ProtocolError();
  }
  const reader = response.body.getReader(), decoder = new TextDecoder("utf-8", { fatal: true });
  let size = 0, ended = false;
  const parts: string[] = [];
  try {
    for (;;) {
      const chunk = await reader.read();
      if (chunk.done) { ended = true; break; }
      size += chunk.value.byteLength;
      check(size <= MAX_JSON_BYTES);
      parts.push(decoder.decode(chunk.value, { stream: true }));
    }
    parts.push(decoder.decode());
    return JSON.parse(parts.join(""));
  } catch { throw new ProtocolError(); }
  finally {
    if (!ended) void reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
}
/** Bounded text read for downloads whose exact bytes matter (golden export). */
async function bodyText(response: Response, maxBytes: number): Promise<string> {
  if (!/^application\/json(?:\s*;|$)/i.test(response.headers.get("content-type") ?? "") || !response.body) { discard(response); throw new ProtocolError(); }
  const reader = response.body.getReader(), decoder = new TextDecoder("utf-8", { fatal: true });
  let size = 0, ended = false;
  const parts: string[] = [];
  try {
    for (;;) {
      const chunk = await reader.read();
      if (chunk.done) { ended = true; break; }
      size += chunk.value.byteLength;
      check(size <= maxBytes);
      parts.push(decoder.decode(chunk.value, { stream: true }));
    }
    parts.push(decoder.decode());
    return parts.join("");
  } catch { throw new ProtocolError(); }
  finally {
    if (!ended) void reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
}
async function failure(response: Response): Promise<ApiError> {
  // Surface only a bounded machine code; never include raw upstream or
  // authentication payloads in errors, logs, toasts or exception messages.
  let errorCode = "request_failed";
  const extra: { problems?: Problem[]; currentRevision?: number | null } = {};
  try {
    const body = record(await json(response));
    errorCode = code(body.code);
    try { if (body.problems !== undefined) extra.problems = parseProblems(body.problems); } catch { /* ignore malformed detail */ }
    try { if (body.currentRevision !== undefined) extra.currentRevision = integer(body.currentRevision, 1, 1_000_000); } catch { /* ignore */ }
  } catch { /* generic error */ }
  return new ApiError(response.status, errorCode, extra);
}
function items<T>(value: unknown, parse: (v: unknown) => T, limit = LIMIT): T[] {
  return array(record(value, ["items"]).items, limit, parse);
}
function requestSignal(epoch: AbortSignal, caller: AbortSignal | undefined, timeout: number): AbortSignal {
  return AbortSignal.any([epoch, ...(caller ? [caller] : []), AbortSignal.timeout(timeout)]);
}
function awaitSignal<T>(promise: Promise<T>, signal: AbortSignal): Promise<T> {
  if (signal.aborted) return Promise.reject(signal.reason);
  return new Promise<T>((resolve, reject) => {
    const abort = () => { cleanup(); reject(signal.reason); };
    const cleanup = () => signal.removeEventListener("abort", abort);
    signal.addEventListener("abort", abort, { once: true });
    void promise.then(v => { cleanup(); resolve(v); }, err => { cleanup(); reject(err); });
  });
}

export interface LoginInput { email: string; password: string }
export interface RegisterInput extends LoginInput { displayName: string }
export interface SendInput { id: string; content: string; pipeline?: { topK: number } }
export interface BrowserOptions {
  fetch?: Fetcher;
  authLock?: AuthLock;
}
export class BrowserApi {
  private readonly fetcher: Fetcher;
  private readonly lock: AuthLock;
  private session: Session | null = null;
  private epoch = new AbortController();
  private authQueue: Promise<unknown> = Promise.resolve();
  private refreshFlight: { epoch: AbortController; promise: Promise<User | null> } | null = null;
  private listeners = new Set<() => void>();
  constructor(options: BrowserOptions = {}) {
    this.fetcher = options.fetch ?? ((path, init) => fetch(path, init));
    this.lock = options.authLock ?? defaultLock;
  }
  get user(): User | null { return this.session?.user ?? null; }
  subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => { this.listeners.delete(listener); };
  };
  private setSession(session: Session | null) {
    this.session = session;
    for (const listener of this.listeners) {
      try { listener(); } catch { /* an observer cannot change auth state */ }
    }
  }
  private reset() {
    this.epoch.abort(changed());
    this.epoch = new AbortController();
    this.setSession(null);
    return this.epoch;
  }
  private assertEpoch(epoch: AbortController) { if (epoch !== this.epoch) throw changed(); }
  private serialize<T>(action: () => Promise<T>): Promise<T> {
    const pending = this.authQueue.then(() => this.lock(action));
    this.authQueue = pending.catch(() => undefined);
    return pending;
  }
  private async raw(path: string, method: "GET" | "POST" | "PATCH", body: string | undefined,
    signal: AbortSignal, token?: string, auth = false): Promise<Response> {
    // All call sites build a fixed /v1 path; do not accept arbitrary URL input.
    check(path.startsWith("/v1/") && !path.startsWith("//") && !path.includes("\\"));
    const headers: Record<string, string> = { Accept: "application/json, text/event-stream" };
    if (body !== undefined) headers["Content-Type"] = "application/json";
    if (auth) headers["X-Requested-With"] = "assay-web";
    if (token) headers.Authorization = "Bearer " + token;
    signal.throwIfAborted();
    try {
      return await this.fetcher(path, { method, headers, body, credentials: "same-origin",
        cache: "no-store", redirect: "error", signal });
    } catch {
      if (signal.aborted) throw signal.reason;
      throw new ApiError(0, "network_unavailable");
    }
  }
  private authFetch(action: "login" | "register" | "refresh" | "logout", body?: string) {
    return this.raw("/v1/auth/" + action, "POST", body, AbortSignal.timeout(AUTH_TIMEOUT), undefined, true);
  }

  /** Initial page load. Refresh once; 401 means signed out, network errors
   * remain errors rather than silently pretending logout succeeded.
   */
  restore(): Promise<User | null> {
    return this.session ? Promise.resolve(this.session.user) : this.refresh(this.epoch, null);
  }
  private refresh(epoch: AbortController, expectedUser: string | null, rejectedToken?: string): Promise<User | null> {
    this.assertEpoch(epoch);
    if (rejectedToken && this.session && this.session.accessToken !== rejectedToken) {
      if (this.session.user.id !== expectedUser) return Promise.reject(changed());
      return Promise.resolve(this.session.user);
    }
    if (this.refreshFlight?.epoch === epoch) return this.refreshFlight.promise;
    const promise = this.serialize(async () => {
      this.assertEpoch(epoch);
      const response = await this.authFetch("refresh");
      if (epoch !== this.epoch) { discard(response); throw changed(); }
      if (response.status === 401) { discard(response); this.reset(); return null; }
      if (!response.ok) throw await failure(response);
      const next = parseSession(await json(response));
      this.assertEpoch(epoch);
      if (expectedUser !== null && next.user.id !== expectedUser) {
        // Another tab signed in as a different user. Never retry the old
        // workspace operation under a replacement identity.
        this.reset(); throw changed();
      }
      this.setSession(next);
      return next.user;
    });
    this.refreshFlight = { epoch, promise };
    const clear = () => { if (this.refreshFlight?.promise === promise) this.refreshFlight = null; };
    void promise.then(clear, clear);
    return promise;
  }
  private signIn(action: "login" | "register", body: string): Promise<User> {
    const epoch = this.reset();
    return this.serialize(async () => {
      this.assertEpoch(epoch);
      const response = await this.authFetch(action, body);
      if (epoch !== this.epoch) { discard(response); throw changed(); }
      if (!response.ok) throw await failure(response);
      const next = parseSession(await json(response));
      this.assertEpoch(epoch);
      this.setSession(next);
      return next.user;
    });
  }
  login(input: LoginInput) {
    return this.signIn("login", JSON.stringify({ email: input.email, password: input.password }));
  }
  register(input: RegisterInput) {
    return this.signIn("register", JSON.stringify({ email: input.email, password: input.password, displayName: input.displayName }));
  }
  logout(): Promise<void> {
    this.reset(); // abort outstanding browser reads immediately
    return this.serialize(async () => {
      // Complete cookie invalidation even if a later local login was queued.
      const response = await this.authFetch("logout");
      if (response.status !== 204) throw await failure(response);
      discard(response);
    });
  }

  private async authorized(path: string, method: "GET" | "POST" | "PATCH", data?: unknown,
    caller?: AbortSignal, timeout = REQUEST_TIMEOUT): Promise<{ response: Response; epoch: AbortController }> {
    const epoch = this.epoch, session = this.session;
    if (!session) throw authRequired();
    const body = data === undefined ? undefined : JSON.stringify(data);
    const signal = requestSignal(epoch.signal, caller, timeout);
    let response = await this.raw(path, method, body, signal, session.accessToken);
    if (epoch !== this.epoch || signal.aborted) { discard(response); throw signal.reason ?? changed(); }
    if (response.status === 401) {
      discard(response);
      // The sole automatic retry is a 401 HTTP response, before any SSE
      // admission. Caller abort does not cancel a shared refresh rotation.
      const user = await awaitSignal(this.refresh(epoch, session.user.id, session.accessToken), signal);
      if (!user || user.id !== session.user.id || !this.session || signal.aborted) throw signal.reason ?? authRequired();
      this.assertEpoch(epoch);
      const retryToken = this.session.accessToken;
      response = await this.raw(path, method, body, signal, retryToken);
      if (epoch !== this.epoch || signal.aborted) { discard(response); throw signal.reason ?? changed(); }
      if (response.status === 401) {
        discard(response);
        // No refresh loop. Do not clear a newer token from a concurrent refresh.
        if (this.session?.accessToken === retryToken) this.reset();
        throw authRequired();
      }
    }
    if (!response.ok) throw await failure(response);
    return { response, epoch };
  }
  private async data<T>(path: string, method: "GET" | "POST" | "PATCH", body: unknown,
    parse: (v: unknown) => T, signal?: AbortSignal): Promise<T> {
    const result = await this.authorized(path, method, body, signal);
    const value = parse(await json(result.response));
    this.assertEpoch(result.epoch);
    if (signal?.aborted) throw signal.reason;
    return value;
  }
  workspaces(signal?: AbortSignal) {
    return this.data("/v1/workspaces", "GET", undefined,
      v => array(record(v, ["workspaces"]).workspaces, 10_000, parseWorkspace), signal);
  }
  createWorkspace(name: string, signal?: AbortSignal) {
    return this.data("/v1/workspaces", "POST", { name }, parseWorkspace, signal);
  }
  conversations(workspaceId: string, signal?: AbortSignal) {
    return this.data(publicPath(workspaceId) + "?limit=" + LIMIT, "GET", undefined, v => items(v, parseConversation), signal);
  }
  createConversation(workspaceId: string, title?: string, signal?: AbortSignal) {
    return this.data(publicPath(workspaceId), "POST", title === undefined ? {} : { title }, parseConversation, signal);
  }
  conversation(workspaceId: string, cid: string, signal?: AbortSignal) {
    return this.data(conversationPath(workspaceId, cid), "GET", undefined, v => {
      const c = parseConversation(v); check(c.id === cid); return c;
    }, signal);
  }
  turns(workspaceId: string, cid: string, signal?: AbortSignal) {
    return this.data(messagePath(workspaceId, cid) + "?limit=" + TURN_LIMIT, "GET", undefined, v => {
      const turns = items(v, parseTurn, TURN_LIMIT);
      check(turns.every(t => t.conversationId === cid) && new Set(turns.map(t => t.userMessageId)).size === turns.length);
      return turns;
    }, signal);
  }
  turn(workspaceId: string, cid: string, mid: string, signal?: AbortSignal): Promise<Turn> {
    return this.data(messagePath(workspaceId, cid, mid), "GET", undefined, v => {
      const t = parseTurn(v); check(t.conversationId === cid && t.userMessageId === mid); return t;
    }, signal);
  }
  async ask(workspaceId: string, cid: string, input: SendInput,
    onProgress?: (value: StreamProgress) => void, signal?: AbortSignal): Promise<StreamResult> {
    const id = uuid(input.id);
    const content = string(input.content, 16_000, true);
    const pipeline = input.pipeline === undefined ? undefined : { topK: integer(input.pipeline.topK, 1, 20) };
    const result = await this.authorized(messagePath(workspaceId, cid), "POST", { id, content, ...(pipeline ? { pipeline } : {}) }, signal, STREAM_TIMEOUT);
    const outcome = await readChatStream(result.response, id, progress => {
      this.assertEpoch(result.epoch);
      if (signal?.aborted) throw signal.reason;
      onProgress?.(progress);
    });
    this.assertEpoch(result.epoch);
    if (signal?.aborted) throw signal.reason;
    return outcome;
  }
  // ---------------------------------------------------------------- evaluation datasets (Day 15)
  private evalPath(ws: string) { return "/v1/workspaces/" + uuid(ws) + "/eval/datasets"; }
  private casePath(ws: string, ds: string, cid: string, action = "") { return this.evalPath(ws) + "/" + uuid(ds) + "/cases/" + uuid(cid) + action; }
  evalDatasets(ws: string, cursor?: string, signal?: AbortSignal) {
    return this.data(this.evalPath(ws) + "?limit=50" + (cursor ? "&cursor=" + encodeURIComponent(cursor) : ""), "GET", undefined, parseDatasetPage, signal);
  }
  evalDataset(ws: string, ds: string, signal?: AbortSignal) {
    return this.data(this.evalPath(ws) + "/" + uuid(ds), "GET", undefined, v => { const d = parseDatasetDetail(v); check(d.id === ds); return d; }, signal);
  }
  evalCases(ws: string, ds: string, filter: { status?: ReviewStatus; type?: CaseType; cursor?: string } = {}, signal?: AbortSignal) {
    const q = ["limit=25", ...(filter.status ? ["status=" + filter.status] : []), ...(filter.type ? ["type=" + filter.type] : []),
      ...(filter.cursor ? ["cursor=" + encodeURIComponent(filter.cursor)] : [])].join("&");
    return this.data(this.evalPath(ws) + "/" + uuid(ds) + "/cases?" + q, "GET", undefined, v => {
      const p = parseCasePage(v); check(p.items.every(c => c.datasetId === ds)); return p;
    }, signal);
  }
  evalCase(ws: string, ds: string, cid: string, signal?: AbortSignal) {
    return this.data(this.casePath(ws, ds, cid), "GET", undefined, v => {
      const c = parseCaseDetail(v); check(c.id === cid && c.datasetId === ds); return c;
    }, signal);
  }
  private caseWrite(ws: string, ds: string, cid: string, method: "PATCH" | "POST", action: string, body: unknown, signal?: AbortSignal) {
    return this.data(this.casePath(ws, ds, cid, action), method, body, v => {
      const c = parseCaseDetail(v); check(c.id === cid && c.datasetId === ds); return c;
    }, signal);
  }
  editCase(ws: string, ds: string, cid: string, body: { revision: number; question?: string; referenceAnswer?: string | null;
    caseType?: "single_hop" | "multi_hop"; reviewNote?: string | null }, signal?: AbortSignal) {
    integer(body.revision, 1, 1_000_000);
    return this.caseWrite(ws, ds, cid, "PATCH", "", body, signal);
  }
  approveCase(ws: string, ds: string, cid: string, body: { revision: number; checklist: Record<string, boolean>; reviewNote?: string | null }, signal?: AbortSignal) {
    integer(body.revision, 1, 1_000_000);
    return this.caseWrite(ws, ds, cid, "POST", "/approve", body, signal);
  }
  rejectCase(ws: string, ds: string, cid: string, body: { revision: number; reason?: string | null }, signal?: AbortSignal) {
    integer(body.revision, 1, 1_000_000);
    return this.caseWrite(ws, ds, cid, "POST", "/reject", body, signal);
  }
  reopenCase(ws: string, ds: string, cid: string, body: { revision: number }, signal?: AbortSignal) {
    integer(body.revision, 1, 1_000_000);
    return this.caseWrite(ws, ds, cid, "POST", "/reopen", body, signal);
  }
  promoteDataset(ws: string, ds: string, body: { lineage: string; approvalSnapshot: string; expectedApproved: number }, signal?: AbortSignal) {
    return this.data(this.evalPath(ws) + "/" + uuid(ds) + "/golden", "POST", { ...body, confirm: true }, parsePromoteResult, signal);
  }
  /** Returns the exact bytes the server produced, after checking its integrity hash. */
  async exportGolden(ws: string, ds: string, signal?: AbortSignal) {
    const result = await this.authorized(this.evalPath(ws) + "/" + uuid(ds) + "/export", "GET", undefined, signal);
    const raw = await bodyText(result.response, MAX_JSON_BYTES);
    this.assertEpoch(result.epoch);
    if (signal?.aborted) throw signal.reason;
    return verifyGoldenExport(raw);
  }
  cancel(workspaceId: string, cid: string, mid: string, signal?: AbortSignal) {
    return this.data(messagePath(workspaceId, cid, mid) + "/cancel", "POST", {}, v => {
      const status = record(v, ["status"]).status;
      check(status === "requested" || status === "already_terminal");
      return status;
    }, signal);
  }
}
