import {
  CopyObjectCommand,
  CreateBucketCommand,
  GetObjectCommand,
  DeleteObjectCommand,
  HeadBucketCommand,
  HeadObjectCommand,
  ListObjectsV2Command,
  S3Client,
} from "@aws-sdk/client-s3";
import { Upload } from "@aws-sdk/lib-storage";
import type { Readable } from "node:stream";
import { StorageUnavailableError } from "../modules/documents/documents.errors";

/** The only storage operations the API needs. Implemented for S3/MinIO below and in memory for tests. */
export interface ObjectStorage {
  /** Streams `body` to `key` without knowing its length in advance (multipart under the hood). */
  putStream(key: string, body: Readable, opts: { contentType: string }): Promise<void>;
  /** Server-side copy. Used to publish a verified temp object under its content-addressed key. */
  copy(srcKey: string, dstKey: string): Promise<void>;
  /** Idempotent: removing a missing object is not an error. */
  remove(key: string): Promise<void>;
  exists(key: string): Promise<boolean>;
  /** Keys under `prefix` last modified before `cutoff` (oldest-first order is not guaranteed). */
  listOlderThan(prefix: string, cutoff: Date, limit: number): Promise<string[]>;
  /** Throws if the bucket is unreachable. Backs /readyz. */
  ping(): Promise<void>;
  /** Reads a whole object, never more than `maxBytes` (throws ObjectTooLargeError past it). null when the key does not exist. */
  getBytes(key: string, maxBytes: number): Promise<Buffer | null>;
}

export class ObjectTooLargeError extends Error {
  constructor(readonly maxBytes: number) {
    super(`object is larger than ${maxBytes} bytes`);
    this.name = "ObjectTooLargeError";
  }
}

export interface S3Settings {
  endpoint?: string | undefined;
  region: string;
  bucket: string;
  accessKeyId: string;
  secretAccessKey: string;
  forcePathStyle: boolean;
}

export interface S3Storage extends ObjectStorage {
  /** Creates the bucket when it does not exist. Opt-in (S3_CREATE_BUCKET). */
  ensureBucket(): Promise<void>;
}

const isNotFound = (err: unknown): boolean => {
  const e = err as { name?: string; $metadata?: { httpStatusCode?: number } };
  return e?.name === "NotFound" || e?.name === "NoSuchKey" || e?.name === "NoSuchBucket" || e?.$metadata?.httpStatusCode === 404;
};

export function createS3Storage(settings: S3Settings): S3Storage {
  const client = new S3Client({
    region: settings.region,
    forcePathStyle: settings.forcePathStyle,
    credentials: { accessKeyId: settings.accessKeyId, secretAccessKey: settings.secretAccessKey },
    ...(settings.endpoint ? { endpoint: settings.endpoint } : {}),
    maxAttempts: 3,
  });
  const Bucket = settings.bucket;

  /** Turns any SDK/network error into a 503; the original is attached as `cause` for the log. */
  const guard = async <T>(op: () => Promise<T>): Promise<T> => {
    try {
      return await op();
    } catch (err) {
      throw new StorageUnavailableError(err);
    }
  };

  return {
    async putStream(key, body, { contentType }) {
      // 5 MiB parts, two in flight: at most ~10 MiB buffered per upload, whatever the file size.
      const upload = new Upload({
        client,
        params: { Bucket, Key: key, Body: body, ContentType: contentType },
        partSize: 5 * 1024 * 1024,
        queueSize: 2,
        leavePartsOnError: false,
      });
      body.once("error", () => void upload.abort().catch(() => undefined));
      await upload.done(); // errors propagate unchanged: the caller knows which side failed
    },
    copy: (srcKey, dstKey) =>
      guard(async () => {
        await client.send(new CopyObjectCommand({ Bucket, Key: dstKey, CopySource: `${Bucket}/${srcKey}` }));
      }),
    remove: (key) =>
      guard(async () => {
        await client.send(new DeleteObjectCommand({ Bucket, Key: key }));
      }),
    exists: (key) =>
      guard(async () => {
        try {
          await client.send(new HeadObjectCommand({ Bucket, Key: key }));
          return true;
        } catch (err) {
          if (isNotFound(err)) return false;
          throw err;
        }
      }),
    listOlderThan: (prefix, cutoff, limit) =>
      guard(async () => {
        const keys: string[] = [];
        let token: string | undefined;
        do {
          const page = await client.send(
            new ListObjectsV2Command({ Bucket, Prefix: prefix, ContinuationToken: token }),
          );
          for (const o of page.Contents ?? []) {
            if (o.Key && o.LastModified && o.LastModified < cutoff) keys.push(o.Key);
            if (keys.length >= limit) return keys;
          }
          token = page.IsTruncated ? page.NextContinuationToken : undefined;
        } while (token);
        return keys;
      }),
    ping: () =>
      guard(async () => {
        await client.send(new HeadBucketCommand({ Bucket }));
      }),
    async getBytes(key, maxBytes) {
      let out;
      try {
        out = await client.send(new GetObjectCommand({ Bucket, Key: key }));
      } catch (err) {
        if (isNotFound(err)) return null;
        throw new StorageUnavailableError(err);
      }
      if ((out.ContentLength ?? 0) > maxBytes) {
        (out.Body as Readable | undefined)?.destroy();
        throw new ObjectTooLargeError(maxBytes);
      }
      const chunks: Buffer[] = [];
      let size = 0;
      try {
        for await (const chunk of out.Body as Readable) {
          size += (chunk as Buffer).length;
          if (size > maxBytes) {
            (out.Body as Readable).destroy();
            throw new ObjectTooLargeError(maxBytes);
          }
          chunks.push(chunk as Buffer);
        }
      } catch (err) {
        if (err instanceof ObjectTooLargeError) throw err;
        throw new StorageUnavailableError(err);
      }
      return Buffer.concat(chunks);
    },
    async ensureBucket() {
      try {
        await client.send(new HeadBucketCommand({ Bucket }));
      } catch (err) {
        if (!isNotFound(err)) throw new StorageUnavailableError(err);
        await guard(async () => {
          await client.send(new CreateBucketCommand({ Bucket }));
        });
      }
    },
  };
}
