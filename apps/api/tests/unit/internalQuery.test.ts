import { createHash, randomUUID } from "node:crypto";
import { jwtVerify } from "jose";
import { expect, it } from "vitest";
import { createQuerySigner } from "../../src/integrations/internalQuery";

const options = { secret: "t".repeat(48), accessSecret: "u".repeat(48) };
const recipe = { index_config_id: randomUUID(), pipeline_config: { top_k: 3 } };
const ctx = { workspaceId: randomUUID(), userId: randomUUID(), requestId: randomUUID() };

it("binds exact bytes and only uses authenticated identity", async () => {
  const input = { ...recipe, question: "कितने दिन? 🚀", conversation: [], wid: randomUUID() };
  const { body, token } = await createQuerySigner(options)(input, ctx);
  expect(JSON.parse(body.toString())).toEqual({ ...recipe, question: input.question, conversation: [] });
  const { payload } = await jwtVerify(token, Buffer.from(options.secret), {
    issuer: "assay-api", audience: "assay-ai", algorithms: ["HS256"],
  });
  expect(payload).toMatchObject({
    wid: ctx.workspaceId, uid: ctx.userId, rid: ctx.requestId,
    bh: createHash("sha256").update(body).digest("hex"),
  });
  expect(payload.exp! - payload.iat!).toBe(60);
});

it("requires a separate service key", () => {
  for (const secret of ["", "weak", options.accessSecret, " ".repeat(40)]) {
    expect(() => createQuerySigner({ ...options, secret })).toThrow();
  }
});

it("rejects invalid caller identity", async () => {
  await expect(createQuerySigner(options)({ ...recipe, question: "Q", conversation: [] },
    { ...ctx, userId: "" })).rejects.toThrow();
});

it.each([0, 21, 1.5])("rejects invalid top_k %s", async (top_k) => {
  await expect(createQuerySigner(options)({
    ...recipe, question: "Q", conversation: [], pipeline_config: { top_k },
  }, ctx)).rejects.toThrow();
});
