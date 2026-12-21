import type { Readable } from "node:stream";
import type { ObjectStorage } from "../../src/lib/storage";
import { StorageUnavailableError } from "../../src/modules/documents/documents.errors";

/** In-memory ObjectStorage for fast API tests, with switches to simulate outages. */
export class MemoryStorage implements ObjectStorage {
  objects = new Map<string, { data: Buffer; contentType: string; modified: Date }>();
  failCopy = false;
  failPing = false;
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
  async ping(): Promise<void> {
    if (this.failPing) throw new StorageUnavailableError(new Error("simulated outage"));
  }
}
