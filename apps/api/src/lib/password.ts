import { argon2id, hash, needsRehash, verify } from "argon2";

export interface HasherOptions {
  memoryCost: number; // KiB
  timeCost: number;
}

export interface PasswordHasher {
  hash(password: string): Promise<string>;
  /** Never throws. A malformed stored hash simply fails verification. */
  verify(storedHash: string, password: string): Promise<boolean>;
  /** True when the stored hash uses weaker parameters than the current settings. */
  needsRehash(storedHash: string): boolean;
  /** Burns the same CPU as a real check, so unknown emails cannot be told apart by response time. */
  verifyDummy(password: string): Promise<void>;
}

export function createPasswordHasher(opts: HasherOptions): PasswordHasher {
  const params = { type: argon2id, memoryCost: opts.memoryCost, timeCost: opts.timeCost, parallelism: 1 } as const;
  let dummy: Promise<string> | undefined;
  return {
    hash: (password) => hash(password, params),
    async verify(storedHash, password) {
      try {
        return await verify(storedHash, password);
      } catch {
        return false;
      }
    },
    needsRehash: (storedHash) => {
      try {
        return needsRehash(storedHash, params);
      } catch {
        return true;
      }
    },
    async verifyDummy(password) {
      dummy ??= hash("assay-dummy-password-for-timing", params);
      await verify(await dummy, password).catch(() => false);
    },
  };
}
