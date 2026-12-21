import { AppError } from "../../lib/errors";

/** A rejected upload. `status` is 413, 415 or 422 depending on why. */
export class UploadRejectedError extends AppError {
  constructor(status: 413 | 415 | 422 | 400, code: string, detail: string) {
    super(status, code, status === 413 ? "Payload Too Large" : status === 415 ? "Unsupported Media Type" : status === 400 ? "Bad Request" : "Unprocessable Content", detail);
  }
}

export const tooLarge = (maxMb: number) =>
  new UploadRejectedError(413, "payload_too_large", `The file exceeds the ${maxMb} MB upload limit.`);

/** Object storage is down or misconfigured. The original error is kept in `cause` for the server log only. */
export class StorageUnavailableError extends AppError {
  constructor(cause?: unknown) {
    super(503, "storage_unavailable", "Service Unavailable", "File storage is temporarily unavailable. Please retry.");
    if (cause !== undefined) (this as { cause?: unknown }).cause = cause;
  }
}
