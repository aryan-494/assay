/** Opt-in real Node -> Python loopback contract (scripted pipeline). */
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { randomUUID } from "node:crypto";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";
import { AiUpstreamError, createAiClient } from "../src/integrations/aiClient";
import { queryRunIdFor } from "../src/integrations/internalEvents";
import { createQuerySigner, type AiQueryRequest } from "../src/integrations/internalQuery";

const python = process.env["ASSAY_PYTHON"];
if (!python) throw new Error("Set ASSAY_PYTHON to the optional service environment's Python.");

const script = fileURLToPath(new URL("../../ai/tests/manual/internal_stream_fixture.py", import.meta.url));
const child = spawn(python, [script], {
  shell: false,
  stdio: ["ignore", "pipe", "inherit"],
  env: { PATH: process.env["PATH"], PYTHONUNBUFFERED: "1" },
});
const output = createInterface({ input: child.stdout });
const exited = new Promise<void>(resolve => {
  child.once("exit", () => resolve());
  child.once("error", () => resolve());
});

try {
  const port = await new Promise<number>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error("Loopback fixture did not start.")), 10_000);
    const done = (error: Error | null, value?: number) => {
      clearTimeout(timer);
      if (error) reject(error);
      else resolve(value!);
    };
    child.once("error", () => done(new Error("Could not start loopback fixture.")));
    child.once("exit", () => done(new Error("Loopback fixture exited early.")));
    output.once("line", line => {
      const n = Number(line);
      if (!/^[0-9]+$/.test(line) || !Number.isInteger(n) || n < 1 || n > 65535) {
        done(new Error("Invalid loopback fixture port."));
      } else done(null, n);
    });
  });

  const options = {
    serviceUrl: `http://127.0.0.1:${port}`,
    sign: createQuerySigner({
      secret: "contract-loopback-test-secret-only-123456789",
      accessSecret: "separate-contract-access-key-only-000000000",
    }),
    connectTimeoutMs: 5000, idleTimeoutMs: 5000, totalTimeoutMs: 10_000,
  };
  const context = { workspaceId: randomUUID(), userId: randomUUID(), requestId: randomUUID() };
  const request: AiQueryRequest = {
    question: "Refund कब मिलेगा? 🚀",
    conversation: [{ role: "user", content: "Order 42" }],
    index_config_id: randomUUID(), pipeline_config: { top_k: 3 },
  };

  const stream = await createAiClient(options).open(request, context, new AbortController().signal);
  try {
    let count = 0;
    for await (const event of stream.events) {
      if (count === 0) {
        assert.equal(event.name, "run.started");
        if (event.name === "run.started") assert.equal(event.data.runId, queryRunIdFor(context.workspaceId, context.requestId));
      }
      if (event.name === "final") {
        assert.equal(event.data.runId, queryRunIdFor(context.workspaceId, context.requestId));
        assert.equal(event.data.answer, "Refund within thirty days [1]. 🚀");
        assert.equal(event.data.grounded, true);
        assert.equal(event.data.citations[0]?.filename, "policy-🚀.txt");
        assert.equal(count, 17);
      }
      assert.notEqual(event.name, "error");
      count++;
    }
    assert.equal(count, 18);
  } finally {
    stream.close();
  }

  // The same signed token cannot authorize modified body bytes.
  const tampered = createAiClient({
    ...options,
    sign: async (req, ctx) => {
      const { body, token } = await options.sign(req, ctx);
      return { body: Buffer.concat([body, Buffer.from(" ")]), token };
    },
  });
  await assert.rejects(
    tampered.open(request, { ...context, requestId: randomUUID() }, new AbortController().signal),
    error => error instanceof AiUpstreamError && error.kind === "rejected" && error.status === 401,
  );
  console.log("Node to Python authenticated SSE contract passed (Unicode, run ID, final, citation, tamper rejection)");
} finally {
  output.close();
  child.kill("SIGTERM");
  const killTimer = setTimeout(() => child.kill("SIGKILL"), 3000);
  try {
    await exited;
  } finally {
    clearTimeout(killTimer);
  }
}
