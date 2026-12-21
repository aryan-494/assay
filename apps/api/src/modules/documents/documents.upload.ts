import busboy from "busboy";
import type { Request } from "express";
import { pipeline, type Readable } from "node:stream";
import { contentMatchesKind, kindFromFilename, KIND_TO_MIME, sanitizeFilename, SNIFF_BYTES, ALLOWED_EXTENSIONS, type FileKind } from "../../lib/fileTypes";
import type { ObjectStorage } from "../../lib/storage";
import { HashAndLimit, SniffGate } from "../../lib/streams";
import { StorageUnavailableError, tooLarge, UploadRejectedError } from "./documents.errors";

export interface ReceivedUpload {
  filename: string;
  kind: FileKind;
  mimeType: string;
  sizeBytes: number;
  sha256: Buffer;
  tempKey: string;
}

interface Options {
  storage: ObjectStorage;
  tempKey: string;
  maxBytes: number;
}

// Room for multipart boundaries and the few small fields around the file.
const MULTIPART_OVERHEAD = 64 * 1024;

/**
 * Reads ONE file from a multipart/form-data request and streams it to a temporary storage key while
 * computing its SHA-256, counting bytes and checking its type. Nothing is buffered in memory beyond a few chunks.
 *
 * Resolves only when the whole file is verified and stored. On ANY failure it removes the temp object and rejects with
 * an AppError (413, 415, 422, 400 or 503); the caller never has to clean up after a rejection.
 */
export function receiveUpload(req: Request, opts: Options): Promise<ReceivedUpload> {
  const contentType = req.headers["content-type"] ?? "";
  if (!/^multipart\/form-data\s*;/i.test(contentType)) {
    return Promise.reject(new UploadRejectedError(415, "unsupported_media_type", "Send the file as multipart/form-data with a field named \"file\"."));
  }
  const declared = Number(req.headers["content-length"]);
  const maxMb = Math.round(opts.maxBytes / 1024 / 1024);
  if (Number.isFinite(declared) && declared > opts.maxBytes + MULTIPART_OVERHEAD) {
    return Promise.reject(tooLarge(maxMb)); // refuse before reading a single byte of the body
  }

  return new Promise<ReceivedUpload>((resolve, reject) => {
    let bb: busboy.Busboy;
    try {
      bb = busboy({
        headers: req.headers,
        defParamCharset: "utf8", // file names with accents or non-Latin scripts
        limits: { files: 1, fields: 4, fieldSize: 2048, parts: 8, fileSize: opts.maxBytes + 1 },
      });
    } catch {
      return reject(new UploadRejectedError(400, "malformed_multipart", "The multipart body is malformed."));
    }

    let settled = false;
    let firstError: Error | undefined;
    let work: Promise<ReceivedUpload> | undefined;
    let fileStream: Readable | undefined;

    const finish = (err: Error | undefined, value?: ReceivedUpload) => {
      if (settled) return;
      settled = true;
      if (!err) return resolve(value!);
      req.unpipe(bb);
      fileStream?.destroy(err); // stops the in-flight storage upload
      bb.destroy();
      // Order matters: let the upload settle FIRST, otherwise it could re-create the object right after we delete it.
      // Reject only once cleanup is done, so callers can rely on "rejected means nothing is left behind".
      void (async () => {
        await work?.catch(() => undefined);
        await opts.storage.remove(opts.tempKey).catch(() => undefined);
        reject(err);
      })();
    };
    const fail = (err: Error) => {
      firstError ??= err;
    };

    bb.on("file", (field, file, info) => {
      if (field !== "file") {
        fail(new UploadRejectedError(422, "unexpected_field", 'The file must be sent in a field named "file".'));
        return void file.resume();
      }
      if (work) {
        fail(new UploadRejectedError(422, "too_many_files", "Only one file per request is allowed."));
        return void file.resume();
      }
      const filename = sanitizeFilename(info.filename ?? "");
      if (!filename) {
        fail(new UploadRejectedError(422, "invalid_filename", "The file needs a usable name."));
        return void file.resume();
      }
      const kind = kindFromFilename(filename);
      if (!kind) {
        fail(new UploadRejectedError(415, "unsupported_file_type", `Allowed file types: ${ALLOWED_EXTENSIONS.join(", ")}.`));
        return void file.resume();
      }
      fileStream = file;
      work = streamToStorage(file, filename, kind, opts, maxMb);
      work.catch((err) => {
        fail(err);
        finish(err); // stop at the first problem; do not keep reading a doomed upload
      });
    });

    bb.on("filesLimit", () => fail(new UploadRejectedError(422, "too_many_files", "Only one file per request is allowed.")));
    bb.on("partsLimit", () => fail(new UploadRejectedError(422, "too_many_parts", "Too many form fields.")));
    bb.on("fieldsLimit", () => fail(new UploadRejectedError(422, "too_many_parts", "Too many form fields.")));
    bb.on("error", () => {
      fail(new UploadRejectedError(400, "malformed_multipart", "The multipart body is malformed."));
      finish(firstError);
    });
    req.on("error", () => finish(new UploadRejectedError(400, "upload_aborted", "The upload was interrupted.")));
    req.on("aborted", () => finish(new UploadRejectedError(400, "upload_aborted", "The upload was interrupted.")));

    bb.on("close", () => {
      void (async () => {
        if (settled) return;
        try {
          if (firstError) throw firstError;
          if (!work) throw new UploadRejectedError(422, "file_required", 'No file was sent. Use a multipart field named "file".');
          finish(undefined, await work);
        } catch (err) {
          finish(err as Error);
        }
      })();
    });

    req.pipe(bb);
  });
}

async function streamToStorage(file: Readable & { truncated?: boolean }, filename: string, kind: FileKind, opts: Options, maxMb: number): Promise<ReceivedUpload> {
  const sniff = new SniffGate((head) => {
    if (head.length === 0) throw new UploadRejectedError(422, "empty_file", "The file is empty.");
    if (!contentMatchesKind(kind, head)) {
      throw new UploadRejectedError(415, "content_mismatch", `The file content does not look like a .${filename.split(".").pop()!.toLowerCase()} file.`);
    }
  }, SNIFF_BYTES);
  const hasher = new HashAndLimit(opts.maxBytes, () => tooLarge(maxMb));

  let body!: Readable;
  const pipelineDone = new Promise<void>((res, rej) => {
    body = pipeline(file, sniff, hasher, (err) => (err ? rej(err) : res()));
  });
  const stored = opts.storage.putStream(opts.tempKey, body, { contentType: KIND_TO_MIME[kind] });

  const [piped, put] = await Promise.allSettled([pipelineDone, stored]);
  // Our own validation errors are the real cause; the storage error that follows is only a side effect.
  if (piped.status === "rejected") {
    const err = piped.reason as NodeJS.ErrnoException;
    throw err instanceof Error && err.code === "ERR_STREAM_PREMATURE_CLOSE"
      ? new UploadRejectedError(400, "upload_aborted", "The upload was interrupted.")
      : err;
  }
  if (put.status === "rejected") throw new StorageUnavailableError(put.reason);
  if (file.truncated) throw tooLarge(maxMb);
  if (hasher.bytes === 0) throw new UploadRejectedError(422, "empty_file", "The file is empty.");

  return { filename, kind, mimeType: KIND_TO_MIME[kind], sizeBytes: hasher.bytes, sha256: hasher.digest(), tempKey: opts.tempKey };
}
