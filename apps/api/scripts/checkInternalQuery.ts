import { randomBytes, randomUUID } from "node:crypto";
import { spawnSync } from "node:child_process";
import { createQuerySigner } from "../src/integrations/internalQuery";

const secret = randomBytes(32).toString("hex");
const ctx = { workspaceId: randomUUID(), userId: randomUUID(), requestId: randomUUID() };
const sign = createQuerySigner({ secret, accessSecret: randomBytes(32).toString("hex") });
const { token, body } = await sign({
  question: "Refund कब मिलेगा? 🚀",
  conversation: [{ role: "user", content: "Order 42" }], index_config_id: randomUUID(), pipeline_config: { top_k: 3 },
}, ctx);
const check = spawnSync(process.env["ASSAY_PYTHON"] || "../ai/.venv/bin/python", ["-c", `
import json, sys
from evalrag_ai.service.auth import verify_internal_token, InternalAuthError
data = json.load(sys.stdin)
body = data["body"].encode("utf-8")
def verify(raw):
    return verify_internal_token(data["token"], secret=data["secret"].encode(), body=raw)
claims = verify(body)
if set(json.loads(body)) != {"question", "conversation", "index_config_id", "pipeline_config"}:
    raise RuntimeError("wire contract mismatch")
if [str(claims.workspace_id), str(claims.user_id), str(claims.request_id)] != data["ids"]:
    raise RuntimeError("identity mismatch")
try:
    verify(body + b" ")
except InternalAuthError:
    pass
else:
    raise RuntimeError("body binding failed")
`], {
  input: JSON.stringify({ secret, token, body: body.toString("utf8"),
    ids: [ctx.workspaceId, ctx.userId, ctx.requestId] }),
  encoding: "utf8", timeout: 15000,
});
if (check.error) throw check.error;
if (check.status !== 0) throw new Error("Python verification failed: " + check.stderr);
console.log("Node to Python signed query passed");
