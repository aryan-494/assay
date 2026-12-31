/** Opt-in production Next build + Chromium + Express + real Python + PG.
 * Playwright is installed outside the monorepo, not a shipped dependency.
 * Only the LLM is scripted; all browser/API/service contracts are real.
 */
import { spawn, type ChildProcess } from "node:child_process";
import { mkdirSync } from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from "vitest";
import { closeDb } from "../../src/db/client";
import { QUESTION, stopProcess, until, WEB_DIR, world, type TestCorpus, type World } from "../helpers/day13E2E";

describe.skipIf(process.env.ASSAY_BROWSER_E2E !== "1")("Day 13 production browser acceptance", () => {
  let w: World, a: TestCorpus, b: TestCorpus, next: ChildProcess | undefined;
  let browser: any, page: any, context: any;
  const pageErrors: string[] = [];
  const base = "http://127.0.0.1:3000";
  const shots = process.env.ASSAY_E2E_SHOTS;
  beforeAll(async () => {
    const module = process.env.ASSAY_PLAYWRIGHT_MODULE;
    if (!module || !path.isAbsolute(module)) throw new Error("Set ASSAY_PLAYWRIGHT_MODULE to the isolated Playwright index.mjs path.");
    const {chromium} = await import(/* @vite-ignore */ pathToFileURL(module).href);
    w = await world(4000);
    a = await w.seed(14); b = await w.seed(21);
    // The build must use the default local API origin. Refuse to accept
    // a pre-existing process on either port as an E2E success.
    next = spawn(process.execPath,[path.join(WEB_DIR,"node_modules/next/dist/bin/next"),"start","--hostname","127.0.0.1","--port","3000"],{
      cwd:WEB_DIR,env:{...process.env,ASSAY_API_ORIGIN:w.url,NEXT_TELEMETRY_DISABLED:"1",NODE_ENV:"production"},stdio:["ignore","pipe","pipe"],
    });
    let exited = false, ready = false, output = "";
    next.on("error",()=>{exited=true;}); next.on("exit",()=>{exited=true;});
    next.stdout?.on("data",data=>{output=(output+String(data)).slice(-4096); if (/Ready in/i.test(output)) ready=true;});
    next.stderr?.resume();
    await until(async()=>{
      if(exited) throw new Error("Next failed to start. Build the web app and ensure ports 3000/4000 are free.");
      if(!ready) return false;
      return (await fetch(base+"/login",{signal:AbortSignal.timeout(1000)}).catch(()=>null))?.ok===true;
    },Boolean,"production Next readiness",30_000);
    browser = await chromium.launch({headless:true});
    if(shots) mkdirSync(shots,{recursive:true,mode:0o700});
  },90_000);
  beforeEach(async()=>{
    pageErrors.length = 0;
    context = await browser.newContext({viewport:{width:1100,height:760}});
    page = await context.newPage();
    page.on("pageerror",(error: Error)=>pageErrors.push(error.name+": "+error.message));
  });
  afterEach(async()=>{ await context?.close(); context = undefined; });
  afterAll(async()=>{
    try { await context?.close(); await browser?.close(); }
    finally { try { await stopProcess(next); await w?.stop(); } finally { await closeDb(); } }
  },30_000);

  async function login(c: TestCorpus) {
    await page.goto(base+"/login");
    await page.getByLabel("Email",{exact:true}).fill(c.user.email);
    await page.locator("#password").fill(c.user.password);
    await page.getByRole("button",{name:"Sign in",exact:true}).click();
    await page.waitForURL("**/workspaces");
    await page.locator(`a.workspace-card[href="/${c.ws}/chat"]`).waitFor({state:"visible"});
  }
  async function openConversation(c: TestCorpus) {
    await login(c);
    await page.locator(`a.workspace-card[href="/${c.ws}/chat"]`).click();
    await page.getByRole("button",{name:"+ New conversation",exact:true}).last().click();
    await page.locator("#chat-question").waitFor({state:"visible"});
  }
  async function shot(name: string) {
    if(shots) await page.screenshot({path:path.join(shots,name)});
  }

  it("signs in, sends a real verified answer, opens sources, checks mobile reflow and reloads durable history",async()=>{
    await openConversation(a);
    const question = "Slow fixture: " + QUESTION;
    await page.locator("#chat-question").fill(question);
    await page.getByRole("button",{name:"Send",exact:true}).click();
    await page.locator(".chat-steps").waitFor({state:"visible"});
    expect(await page.locator(".chat-answer-text").count()).toBe(0);
    const verified = page.locator(".chat-answer-text");
    await verified.waitFor({state:"visible",timeout:30_000});
    const chip = page.getByRole("button",{name:"Source 1: "+a.filename,exact:true});
    await chip.waitFor();
    expect(await verified.innerText()).toContain("Refunds are issued within 14 days");
    expect(await page.locator(".chat-user").count()).toBe(1);
    await chip.click();
    const panel = page.locator("#conversation-sources");
    await panel.waitFor({state:"visible"});
    expect(await panel.innerText()).toContain(a.source);
    expect(await panel.innerText()).toContain(a.filename);
    expect(await panel.innerText()).toContain("Page 3");
    await shot("day13-desktop.png");
    await page.setViewportSize({width:390,height:780});
    await panel.waitFor({state:"visible"});
    const rects = await page.evaluate(()=>{
      const composer = document.querySelector(".chat-composer")!.getBoundingClientRect();
      const sources = document.querySelector(".citation-panel")!.getBoundingClientRect();
      return {composerBottom:composer.bottom,sourcesTop:sources.top,sourcesBottom:sources.bottom,
        height:innerHeight,width:innerWidth,scrollWidth:document.documentElement.scrollWidth};
    });
    expect(rects.composerBottom).toBeLessThanOrEqual(rects.sourcesTop+1);
    expect(rects.sourcesBottom).toBeLessThanOrEqual(rects.height+1);
    expect(rects.scrollWidth).toBeLessThanOrEqual(rects.width+1);
    await shot("day13-mobile.png");
    await page.getByRole("heading",{name:"Sources",exact:true}).focus();
    await page.keyboard.press("Escape");
    await panel.waitFor({state:"detached"});
    expect(await chip.evaluate((el:HTMLElement)=>document.activeElement===el)).toBe(true);
    const originalUrl = page.url();
    await page.reload();
    await chip.waitFor({state:"visible",timeout:20_000});
    expect(page.url()).toBe(originalUrl);
    expect(await page.locator(".chat-user").count()).toBe(1);
    expect(await page.locator(".chat-question").innerText()).toBe(question);
    expect(await page.locator(".chat-answer-text").innerText()).toContain("Refunds are issued within 14 days");
    // This also proves the short-lived memory access token was restored via cookie.
    expect(pageErrors).toEqual([]);
  },60_000);

  it("explicit Stop records the failed turn, account switch cannot expose the old conversation",async()=>{
    await openConversation(a);
    await page.locator("#chat-question").fill(QUESTION);
    await page.getByRole("button",{name:"Send",exact:true}).click();
    await page.locator(".chat-answer-text").waitFor({state:"visible",timeout:30_000});
    const previous = page.url();
    await page.locator("#chat-question").fill("Slow fixture: refunds cancellation");
    await page.getByRole("button",{name:"Send",exact:true}).click();
    await page.getByRole("button",{name:"Stop",exact:true}).click();
    await page.locator(".chat-assistant .status-pill.danger").last().waitFor({state:"visible",timeout:20_000});
    expect(await page.locator(".chat-answer-text").count()).toBe(1);
    expect(await page.locator(".chat-user").count()).toBe(2);
    await page.getByRole("button",{name:"Sign out",exact:true}).click();
    await page.waitForURL("**/login");
    await login(b);
    await page.goto(previous);
    await page.getByRole("heading",{name:"Workspace not available"}).waitFor({state:"visible"});
    expect(await page.locator(".chat-answer-text").count()).toBe(0);
    expect(await page.locator("#conversation-sources").count()).toBe(0);
    expect(await page.locator("body").innerText()).not.toContain("Refunds are issued within 14 days");
    expect(pageErrors).toEqual([]);
  },60_000);
});
