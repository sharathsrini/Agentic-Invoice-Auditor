// Open the page in Chrome, press every control and look for trouble.
//
//   node tests/check_page.mjs [folder for screenshots]
//
// Needs Playwright (or playwright-core with Chrome installed) and python3.
import { spawn } from "node:child_process";
import { createRequire } from "node:module";
import { mkdirSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";

const require = createRequire(import.meta.url);
function browserPackage() {
  try { return { chromium: require("playwright").chromium, options: {} }; }
  catch { return { chromium: require("playwright-core").chromium, options: { channel: "chrome" } }; }
}
const { chromium, options } = browserPackage();
const root = fileURLToPath(new URL("..", import.meta.url));
const pool = JSON.parse(readFileSync(`${root}playground/data/rounds.json`, "utf8"));
const shots = process.argv[2];
if (shots) mkdirSync(shots, { recursive: true });

const PORT = 8765;
const URL_ = `http://127.0.0.1:${PORT}/`;
const FONTS = ["fonts.googleapis.com", "fonts.gstatic.com"];
const server = spawn("python3", ["-m", "http.server", String(PORT), "--bind", "127.0.0.1", "--directory", `${root}playground`], { stdio: "ignore" });
for (let i = 0; ; i++) {
  try { await fetch(URL_); break; } catch (e) { if (i > 50) throw e; await new Promise((r) => setTimeout(r, 100)); }
}

let checks = 0;
const ok = (value, text) => { checks++; assert.ok(value, text); };
const same = (a, b, text) => { checks++; assert.deepEqual(a, b, text); };

async function open(browser, name, width, height, more = {}) {
  const context = await browser.newContext({ viewport: { width, height }, ...more });
  const page = await context.newPage();
  const trouble = [];
  page.on("console", (m) => { if (["error", "warning"].includes(m.type())) trouble.push(m.text()); });
  page.on("pageerror", (e) => trouble.push(e.message));
  page.on("request", (r) => {
    const host = new URL(r.url()).host;
    if (!r.url().startsWith("data:") && host !== `127.0.0.1:${PORT}` && !FONTS.includes(host)) trouble.push(`request to ${host}`);
  });
  await page.goto(URL_);
  await page.waitForSelector(".row");
  return { page, trouble, press: (locator) => (more.hasTouch ? locator.tap() : locator.click()), context, name };
}

async function layout(page, name, when) {
  const wide = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
  same(wide, 0, `${name}, ${when}: scrolls sideways by ${wide} px`);
  const low = await page.evaluate(() => [...document.querySelectorAll("button, select, a")]
    .filter((b) => b.offsetParent).map((b) => [b.textContent.trim().slice(0, 30), b.getBoundingClientRect().height]).filter(([, h]) => h < 44));
  same(low, [], `${name}, ${when}: lower than 44 px`);
}

/** The round on the screen, found through its invoice number and total. */
async function onScreen(page) {
  const number = await page.locator('[data-row="number"] .cell .num').first().textContent();
  const round = pool.rounds.find((r) => r.invoice.number === number);
  assert.ok(round, `no round with number ${number}`);
  return round;
}
const message = (page) => page.locator("#message").textContent();
const youRow = (page) => page.locator("#scores tbody tr").first().locator("td").allTextContents();

async function playEverything(browser, name, width, height, more) {
  const { page, trouble, press, context } = await open(browser, name, width, height, more);
  const shot = async (what) => { if (shots) await page.screenshot({ path: `${shots}/${name}-${what}.png` }); };
  await page.waitForTimeout(700);
  ok(await page.locator(".row").count() >= 7, "a round is on the screen when the page opens");
  ok((await message(page)).includes("tap that row"), "the first thing to do is said");
  const { top, bottom } = await page.locator("#fine").evaluate((b) => b.getBoundingClientRect().toJSON());
  if (width > 860) ok(top >= 0 && bottom <= height, "the button is on the first screen");
  await layout(page, name, "at the start");
  await shot("1-start");

  const want = { caught: 0, missed: 0, alarms: 0 };
  for (let i = 0; i < 10; i++) {
    const round = await onScreen(page);
    const { wrong, where } = round.truth;
    const before = await message(page);
    const how = i % 5;
    if (how === 0 || how === 1) { // the right answer
      if (wrong) { await press(page.locator(`[data-row="${where}"]`)); want.caught++; }
      else await press(page.locator("#fine"));
    } else if (how === 2) { // all fine, whatever it is
      await press(page.locator("#fine"));
      if (wrong) want.missed++;
    } else if (how === 3) { // the wrong row
      await press(page.locator(`[data-row="${where === "total" ? "bank" : "total"}"]`));
      if (wrong) want.caught++; else want.alarms++;
    } else if (i === 4) { // keyboard: arrow to the first row, Enter
      await page.keyboard.press("ArrowDown");
      await page.keyboard.press("Enter");
      if (wrong) want.caught++; else want.alarms++;
    } else { // keyboard: F
      await page.keyboard.press("f");
      if (wrong) want.missed++;
    }
    const after = await message(page);
    ok(after.length > 10 && after !== before, "a line of text explains what happened");
    ok(!/undefined|null|NaN/.test(await page.locator("body").innerText()), "no broken text");
    if (wrong) same(await page.locator(".row.truth").getAttribute("data-row"), where, "the mistake is marked");
    if (i === 0) { await page.waitForTimeout(300); await layout(page, name, "after an answer"); await shot("2-answer"); }
    if (i < 9) {
      if (i % 2) await page.keyboard.press("n"); else await press(page.locator("#next"));
      ok((await message(page)).startsWith(`Invoice ${i + 2} of 10`), "the next invoice is announced");
    }
  }
  const [, caught, , missed, alarms] = await youRow(page);
  same([caught.split("/")[0], missed, alarms.split("/")[0]].map(Number), [want.caught, want.missed, want.alarms], "the table counts what was played");
  ok((await message(page)).includes("of 10 right"), "the end is announced");
  await layout(page, name, "at the end");
  await page.locator("#scores").scrollIntoViewIfNeeded();
  await shot("3-end");

  for (const dot of [0, 4, 9]) {
    const before = await page.locator(".row").first().textContent() + await message(page);
    await press(page.locator("#dots button").nth(dot));
    same(await page.locator("#dots .now").textContent(), String(dot + 1), "looking back at a round");
    ok(before.length > 0 && (await message(page)).length > 10, "and it is explained again");
  }
  for (const input of ["scan", "pdf"]) {
    const before = await message(page);
    await press(page.locator(`[data-input="${input}"]`));
    same(await page.locator('[data-input][aria-pressed="true"]').getAttribute("data-input"), input, "the switch moves");
    ok((await message(page)).length > 10 && before.length > 10, "with a line of text");
  }
  await press(page.locator("#again"));
  ok((await message(page)).includes("tap that row"), "a new game starts");
  await press(page.locator('[data-input="scan"]'));
  ok((await message(page)).includes("a scan of each invoice"), "the switch says what it did");
  for (const language of ["en", "de", "es", "fr", "all"]) {
    await page.locator("#language").selectOption(language);
    const round = await onScreen(page);
    ok(language === "all" || round.language === language, `invoices are in ${language}`);
    await page.waitForTimeout(400);
    await layout(page, name, `language ${language}`);
    if (language === "de") await shot("4-german");
  }
  if (width < 860) { // the drawing stays at the top while the controls scroll below it
    await page.evaluate(() => scrollTo(0, 400));
    await page.waitForTimeout(100);
    const stage = await page.locator("#stage").evaluate((s) => s.getBoundingClientRect().top);
    ok(Math.abs(stage) <= 12, `the drawing sticks to the top, but it is at ${stage}`);
    await shot("5-scrolled");
  }
  same(trouble, [], `${name}: errors, warnings or foreign requests`);
  await context.close();
}

async function runOutOfTime(browser) {
  const { page, trouble, context } = await open(browser, "timeout", 1360, 820);
  const early = await page.locator("#left").textContent();
  await page.waitForFunction(() => document.getElementById("message").textContent.startsWith("Time is up."), null, { timeout: 40000 });
  ok(early.startsWith("starts in"), "the first clock waits a moment");
  same(trouble, [], "timeout: errors");
  await context.close();
}

async function noMotion(browser) {
  const { page, trouble, context } = await open(browser, "still", 390, 844, { reducedMotion: "reduce" });
  await page.waitForTimeout(200);
  same(await page.locator("#sheets.dealt").count(), 0, "no dealing animation when motion is reduced");
  same(await page.evaluate(() => document.getAnimations().length), 0, "and nothing else moves");
  same(trouble, [], "still: errors");
  await context.close();
}

let browser;
try {
  browser = await chromium.launch(options);
  await Promise.all([
    playEverything(browser, "desktop", 1360, 820, {}),
    playEverything(browser, "phone", 390, 844, { hasTouch: true, isMobile: true }),
    runOutOfTime(browser),
    noMotion(browser),
  ]);
  console.log(`page: ${checks} checks passed at 1360 x 820 and 390 x 844`);
} finally {
  await browser?.close();
  server.kill();
}
