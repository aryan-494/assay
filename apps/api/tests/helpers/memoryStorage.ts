import type { Readable } from "node:stream";
import { ObjectTooLargeError, type ObjectStorage } from "../../src/lib/storage";
import { StorageUnavailableError } from "../../src/modules/documents/documents.errors";

/** In-memory ObjectStorage for fast API tests, with switches to simulate outages. */
export class MemoryStorage implements ObjectStorage {
  objects = new Map<string, { data: Buffer; contentType: string; modified: Date }>();
  failCopy = false;
  failPing = false;
  /** Keys whose reads fail like an outage (Day 15 evidence checks). */
  failGet = new Set<string>();
  /** Test hook run at the start of every getBytes: lets a test change the world between an evidence check and the write that follows. */
  onGet: ((key: string) => Promise<void> | void) | undefined;
  puts = 0;

  keys(prefix = ""): string[] {
    return [...this.objects.keys()].filter((k) => k.startsWith(prefix)).sort();
  }

  async putStream(key: string, body: Readable, opts: { contentType: string }): Promise<void> {
    this.puts++;
    const chunks: Buffer[] = [];
    for await (const chunk of body) chunks.push(chunk as Buffer); // throws if the body errors: nothing is stored
    this.objects.set(key, { data: Buffer.concat(chunks), contentType: opts.contentType, modified: new Date() });
  }
  async copy(src: string, dst: string): Promise<void> {
    if (this.failCopy) throw new StorageUnavailableError(new Error("simulated outage"));
    const o = this.objects.get(src);
    if (!o) throw new StorageUnavailableError(new Error(`missing source ${src}`));
    this.objects.set(dst, { ...o, modified: new Date() });
  }
  async remove(key: string): Promise<void> {
    this.objects.delete(key);
  }
  async exists(key: string): Promise<boolean> {
    return this.objects.has(key);
  }
  async listOlderThan(prefix: string, cutoff: Date, limit: number): Promise<string[]> {
    return this.keys(prefix).filter((k) => this.objects.get(k)!.modified < cutoff).slice(0, limit);
  }
  async getBytes(key: string, maxBytes: number): Promise<Buffer | null> {
    await this.onGet?.(key);
    if (this.failGet.has(key)) throw new StorageUnavailableError(new Error("simulated outage"));
    const o = this.objects.get(key);
    if (!o) return null;
    if (o.data.length > maxBytes) throw new ObjectTooLargeError(maxBytes);
    return o.data;
  }
  async ping(): Promise<void> {
    if (this.failPing) throw new StorageUnavailableError(new Error("simulated outage"));
  }
}
