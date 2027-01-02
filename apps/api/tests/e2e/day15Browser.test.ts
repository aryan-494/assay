/** Opt-in (ASSAY_BROWSER_E2E=1): production Next build + real Chromium + Express + real PostgreSQL.
 * Playwright is installed outside the monorepo (ASSAY_PLAYWRIGHT_MODULE=/abs/path/to/playwright-core/index.mjs).
 * Set ASSAY_CHROME_PATH to use a system Chrome. No model is involved: candidates are seeded rows.
 */
import { spawn, type ChildProcess } from "node:child_process";
import { createServer, type Server } from "node:http";
import { once } from "node:events";
import { readFileSync, mkdirSync } from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import { closeDb } from "../../src/db/client";
import { cleanupTestData } from "../helpers/testApp";
import { evalWorld, TEXT_A, TEXT_B, type EvalWorld } from "../helpers/evalWorld";

const WEB = path.resolve(__dirname, "../../../web");
const base = "http://127.0.0.1:3000";
// Playwright's own `expect` is not available here; these are the few assertions the scenario needs.
const T = { timeout: 10_000, interval: 100 };
const visible = (l: any) => l.waitFor({ state: "visible", timeout: 10_000 });
const disabled = async (l: any) => { await visible(l); await vi.waitFor(async () => expect(await l.isDisabled()).toBe(true), T); };
const count0 = (l: any) => vi.waitFor(async () => expect(await l.count()).toBe(0), T);
const hasText = async (l: any, t: string) => { await visible(l); await vi.waitFor(async () => expect(await l.textContent()).toBe(t), T); };


describe.skipIf(process.env.ASSAY_BROWSER_E2E !== "1")("Day 15 dataset review: production browser acceptance", () => {
  let w: EvalWorld, server: Server, next: ChildProcess, browser: any;
  const shots = process.env.ASSAY_E2E_SHOTS;
  const pageErrors: string[] = [];
  beforeAll(async () => {
    const module = process.env.ASSAY_PLAYWRIGHT_MODULE;
    if (!module || !path.isAbsolute(module)) throw new Error("Set ASSAY_PLAYWRIGHT_MODULE to the isolated playwright-core index.mjs path.");
    const { chromium } = await import(/* @vite-ignore */ pathToFileURL(module).href);
    await cleanupTestData();
    w = await evalWorld();
    server = createServer(w.app.app);
    server.listen(4000, "127.0.0.1");
    await once(server, "listening");
    next = spawn(process.execPath, [path.join(WEB, "node_modules/next/dist/bin/next"), "start", "--hostname", "127.0.0.1", "--port", "3000"],
      { cwd: WEB, env: { ...process.env, NEXT_TELEMETRY_DISABLED: "1", NODE_ENV: "production" }, stdio: "ignore" });
    for (let i = 0; i < 60; i++) {
      if ((await fetch(base + "/login").catch(() => null))?.ok) break;
      await new Promise(r => setTimeout(r, 500));
    }
    browser = await chromium.launch({ headless: true, ...(process.env.ASSAY_CHROME_PATH ? { executablePath: process.env.ASSAY_CHROME_PATH } : {}) });
    if (shots) mkdirSync(shots, { recursive: true });
  }, 120_000);
  afterAll(async () => {
    try { await browser?.close(); next?.kill("SIGTERM"); server?.close(); await cleanupTestData(); } finally { await closeDb(); }
  }, 30_000);

  async function signIn(user: { email: string; password: string }, viewport = { width: 1180, height: 800 }) {
    const context = await browser.newContext({ viewport, acceptDownloads: true });
    const page = await context.newPage();
    page.on("pageerror", (e: Error) => pageErrors.push(e.name + ": " + e.message));
    await page.goto(base + "/login");
    await page.getByLabel("Email", { exact: true }).fill(user.email);
    await page.locator("#password").fill(user.password);
    await page.getByRole("button", { name: "Sign in", exact: true }).click();
    await page.waitForURL("**/workspaces");
    await page.locator(`a.workspace-card[href="/${w.ws}/chat"]`).click();
    await page.getByRole("link", { name: "Evaluation", exact: true }).click();
    await page.waitForURL("**/evaluation");
    return { context, page };
  }
  const shot = async (page: any, name: string) => { if (shots) await page.screenshot({ path: path.join(shots, name), fullPage: true }); };
  const tickAll = async (page: any) => { for (const box of await page.getByRole("checkbox").all()) await box.check(); };

  it("reviews candidates, freezes a golden dataset, exports it, and keeps viewers read-only", async () => {
    const docA = await w.doc(TEXT_A, "policy.txt");
    const docB = await w.doc(TEXT_B, "warranty.txt");
    const ds = await w.dataset("e2e-candidates");
    const q = (n: number) => `What does browser acceptance clause ${n} say?`;
    const c1 = await w.candidate(ds, { question: q(1), answer: "Refunds within 14 days.", quotes: [{ doc: docA, quote: "Refunds are available within 14 days of purchase." }] });
    await w.candidate(ds, { question: q(2), answer: "Five business days.", quotes: [{ doc: docA, quote: "Shipping takes five business days for domestic orders." }] });
    await w.candidate(ds, { type: "multi_hop", question: q(3), answer: "Gift cards and warranty.", quotes: [
      { doc: docA, quote: "Gift cards never expire." }, { doc: docB, quote: "Warranty claims require the original receipt." }] });
    await w.candidate(ds, { type: "unanswerable", question: "What is the airspeed of an unladen swallow here?", answer: null });
    const broken = await w.candidate(ds, { question: q(5), answer: "Support hours.", quotes: [{ doc: docB, quote: "Support is open on weekdays" }] });
    w.storage.objects.set(docB.key, { ...w.storage.objects.get(docB.key)!, data: Buffer.from(TEXT_B.replace("weekdays", "workdays")) });

    const { context, page } = await signIn(w.users.admin);
    await visible(page.getByRole("heading", { name: "Evaluation datasets" }));
    await shot(page, "01-datasets.png");
    await page.getByRole("link", { name: "e2e-candidates" }).click();
    await visible(page.getByRole("heading", { name: "e2e-candidates", level: 1 }));
    await visible(page.getByText("Candidate dataset (untrusted until reviewed)"));
    await visible(page.getByRole("progressbar", { name: "Single-hop" }));
    await shot(page, "02-dataset.png");

    // Evidence that no longer matches is visible, and the case cannot be approved.
    await page.goto(`${base}/${w.ws}/evaluation/${ds}/cases/${broken.id}`);
    await visible(page.getByText("The text at these offsets differs from the stored evidence."));
    await disabled(page.getByRole("button", { name: "Approve", exact: true }));
    await shot(page, "03-broken-evidence.png");

    // A healthy case: the approve button stays disabled until every checklist item is ticked.
    await page.goto(`${base}/${w.ws}/evaluation/${ds}/cases/${c1.id}`);
    await hasText(page.locator("mark"), "Refunds are available within 14 days of purchase.");
    await disabled(page.getByRole("button", { name: "Approve", exact: true }));
    await page.getByLabel("Reference answer", { exact: true }).fill("Refunds are available for 14 days after purchase.");
    await page.getByRole("button", { name: "Save changes" }).click();
    await visible(page.getByText("revision 2"));
    const boxes = await page.getByRole("checkbox").all();
    for (const b of boxes.slice(0, -1)) await b.check();
    await disabled(page.getByRole("button", { name: "Approve", exact: true }));
    await boxes.at(-1)!.check();
    await shot(page, "04-review.png");
    await page.getByRole("button", { name: "Approve", exact: true }).click();
    await page.waitForURL(u => u.pathname.includes("/cases/") && !u.pathname.endsWith(c1.id));

    // Work through the rest of the queue with the same controls.
    for (let i = 0; i < 3; i++) {
      const id = page.url().split("/cases/")[1]!;
      if (id === broken.id) { await page.goto(`${base}/${w.ws}/evaluation/${ds}`); break; }
      await page.getByRole("checkbox").first().waitFor({ state: "visible", timeout: 10_000 });
      await page.waitForTimeout(500);
      await tickAll(page);
      await shot(page, `05-loop-${i}.png`);
      await page.getByRole("button", { name: "Approve", exact: true }).click({ timeout: 8000 });
      await page.waitForFunction((prev: string) => !location.pathname.endsWith(prev) || location.pathname.endsWith(`/evaluation/${prev}`), id);
    }
    await page.goto(`${base}/${w.ws}/evaluation/${ds}/cases/${broken.id}`);
    await page.getByLabel("Reason for rejecting (optional)").fill("source text changed");
    await page.getByRole("button", { name: "Reject", exact: true }).click();
    await page.waitForURL(u => u.pathname.endsWith(`/evaluation/${ds}`));
    const detail = await w.detail(ds);
    expect(detail.stats).toMatchObject({ approved: 4, rejected: 1, pending: 0, total: 5 });

    // Freeze through the confirmation dialog.
    await page.goto(`${base}/${w.ws}/evaluation/${ds}`);
    await visible(page.getByText("Only 4 approved.", { exact: false }));
    await page.getByRole("button", { name: "Freeze as golden dataset…" }).click();
    const dialog = page.getByRole("dialog");
    await visible(dialog);
    const confirm = dialog.getByRole("button", { name: "Freeze dataset" });
    await disabled(confirm);
    await dialog.getByLabel("Golden dataset name").fill("acceptance-set");
    await dialog.getByLabel(/Type .* to confirm/).fill("acceptance-set");
    await shot(page, "05-freeze-dialog.png");
    await confirm.click();
    await page.waitForURL(u => !u.pathname.endsWith(ds) && u.pathname.includes("/evaluation/"));
    await visible(page.getByRole("heading", { name: "acceptance-set-v1", level: 1 }));
    await visible(page.getByText("Frozen and immutable."));
    await shot(page, "06-golden.png");

    // Golden cases are read-only in the UI (and, separately, in the database).
    await page.locator(".eval-case-row").first().click();
    await visible(page.getByText("This case belongs to an immutable dataset and is read-only."));
    await count0(page.getByRole("button", { name: "Approve", exact: true }));
    await disabled(page.getByLabel("Question", { exact: true }));
    await page.goBack();

    // Export: the downloaded file is exactly what the API serves, and it verifies.
    const goldenId = page.url().split("/evaluation/")[1]!;
    const [download] = await Promise.all([page.waitForEvent("download"), page.getByRole("button", { name: "Export golden JSON" }).click()]);
    const file = await download.path();
    const text = readFileSync(file, "utf8");
    const api = await w.app.http.get(`${w.base}/datasets/${goldenId}/export`).set({ Authorization: `Bearer ${w.users.admin.accessToken}` });
    expect(text).toBe(api.text);
    expect(download.suggestedFilename()).toBe("acceptance-set-v1.json");
    await visible(page.getByText("Integrity hash verified"));
    expect(JSON.parse(text).cases).toHaveLength(4);

    // Responsive: no horizontal scrolling on a phone-sized viewport.
    await page.setViewportSize({ width: 390, height: 800 });
    await page.goto(`${base}/${w.ws}/evaluation/${ds}`);
    await visible(page.getByRole("heading", { name: "e2e-candidates", level: 1 }));
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBe(true);
    await shot(page, "07-mobile.png");
    await context.close();

    // A viewer can read everything and change nothing.
    const viewer = await signIn(w.users.viewer);
    await viewer.page.getByRole("link", { name: "e2e-candidates" }).click();
    await disabled(viewer.page.getByRole("button", { name: "Freeze as golden dataset…" }));
    await viewer.page.goto(`${base}/${w.ws}/evaluation/${ds}/cases/${c1.id}`);
    await disabled(viewer.page.getByLabel("Question", { exact: true }));
    await count0(viewer.page.getByRole("button", { name: "Reopen for review" }));
    await viewer.context.close();
    expect(pageErrors).toEqual([]);
  }, 180_000);
});
