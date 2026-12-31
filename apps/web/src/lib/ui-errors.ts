import { ApiError } from "./api-client.ts";

const messages: Readonly<Record<string, string>> = {
  network_unavailable: "Cannot reach Assay. Check the connection and try again.",
  authentication_required: "Your session has expired. Sign in again.",
  session_changed: "Your session changed. Please sign in again.",
  invalid_credentials: "The email or password is incorrect.",
  unauthorized: "The email or password is incorrect.",
  email_taken: "An account with this email already exists.",
  email_exists: "An account with this email already exists.",
  validation_failed: "Check the fields and try again.",
  rate_limited: "Too many requests. Wait a moment and try again.",
  daily_budget_exceeded: "This workspace has reached its daily answer budget.",
  not_found: "This resource is unavailable or you do not have access.",
  forbidden: "You do not have permission to perform this action.",
  chat_capacity: "The answer service is busy. Try again shortly.",
  conversation_busy: "An answer is already in progress in this conversation.",
  message_in_progress: "This message is still being answered.",
  message_id_conflict: "The original request differs from the stored message.",
  stream_not_local: "This answer is running on another server. Reload its status.",
  turn_finishing: "The answer is already being saved.",
  index_config_not_found: "This workspace needs a default index recipe.",
  llm_timeout: "The language model took too long to respond.",
  upstream_unavailable: "The answer service is not available right now.",
  server_shutdown: "The answer service is restarting.",
};
export function uiError(error: unknown, fallback = "The request could not be completed. Please try again."): string {
  if (error instanceof ApiError) return Object.hasOwn(messages, error.code) ? messages[error.code]! :
    error.status === 401 ? messages.authentication_required! :
    error.status === 403 ? messages.forbidden! :
    error.status === 404 ? messages.not_found! :
    error.status === 429 ? messages.rate_limited! : fallback;
  if (error instanceof DOMException && error.name === "TimeoutError") return "The request timed out. Check its status before retrying.";
  return fallback;
}
