/** One error hierarchy, mapped to RFC 9457 problem+json in a single place (middleware/errorHandler.ts). */
export interface FieldError {
  path: string;
  message: string;
  code: string;
}

export class AppError extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    readonly title: string,
    readonly detail?: string,
    readonly extra?: Record<string, unknown>,
  ) {
    super(detail ?? title);
    this.name = new.target.name;
  }
}

export class ValidationError extends AppError {
  constructor(readonly errors: FieldError[]) {
    super(422, "validation_failed", "Request validation failed", "One or more fields are invalid.", { errors });
  }
}
export class BadRequestError extends AppError {
  constructor(code: string, title: string, detail?: string) {
    super(400, code, title, detail);
  }
}
export class UnauthorizedError extends AppError {
  constructor(code = "unauthorized", detail = "Authentication is required or has failed.") {
    super(401, code, "Unauthorized", detail);
  }
}
export class ForbiddenError extends AppError {
  constructor(detail = "You do not have permission to do this.", code = "forbidden") {
    super(403, code, "Forbidden", detail);
  }
}
export class NotFoundError extends AppError {
  constructor(detail = "The requested resource was not found.") {
    super(404, "not_found", "Not Found", detail);
  }
}
export class ConflictError extends AppError {
  constructor(code: string, detail: string) {
    super(409, code, "Conflict", detail);
  }
}
export class TooManyRequestsError extends AppError {
  constructor(detail = "Too many requests. Try again later.") {
    super(429, "rate_limited", "Too Many Requests", detail);
  }
}
