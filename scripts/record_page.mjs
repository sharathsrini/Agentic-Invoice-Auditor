// Record playground/preview.png and assets/page.gif from the real page.
//
//   node scripts/record_page.mjs <empty folder for frames>
//
// Needs Playwright, python3 and ffmpeg.
import { execFileSync, spawn } from "node:child_process";
import { createRequire } from "node:module";
import { readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { pickRounds, verdict, checkInvoice } from "../playground/js/engine.js";

const { chromium } = createRequire(import.meta.url)("playwright");
const root = fileURLToPath(new URL("..", import.meta.url));
const frames = process.argv[2];
const data = JSON.parse(readFileSync(`${root}playground/data/rounds.json`, "utf8"));

// A game that starts with: a mistake the rules catch, one they miss, and a tricky invoice that is fine.
const stopped = (r) => verdict(checkInvoice(r.read, r.delivered, r.order, data.vendors, data.paid, data.limits)).wrong;
const wanted = [(r) => r.truth.wrong && stopped(r), (r) => r.truth.reason === "different_item" && !stopped(r), (r) => Boolean(r.truth.tricky) && !stopped(r)];
let seed = 0;
while (!pickRounds(data.rounds, seed, "en").slice(0, 3).every((r, i) => wanted[i](r))) if (++seed > 3e5) throw new Error("no such game");
const rounds = pickRounds(data.rounds, seed, "en");
console.log("game", seed, rounds.slice(0, 3).map((r) => r.id));

const server = spawn("python3", ["-m", "http.server", "8766", "--bind", "127.0.0.1", "--directory", `${root}playground`], { stdio: "ignore" });
await new Promise((r) => setTimeout(r, 700));
const browser = await chromium.launch();
try {
  // Fix the random number that picks the first game, then choose English.
  const start = async (size) => {
    const page = await browser.newPage(size);
    await page.addInitScript((s) => { Math.random = () => s / 1e9; }, seed - 1 + 0.5);
    await page.goto("http://127.0.0.1:8766/");
    await page.waitForSelector(".row");
    await page.locator("#language").selectOption("en");
    await page.evaluate(() => { scrollTo(0, 0); document.activeElement.blur(); });
    await page.evaluate(() => document.fonts.ready);
    return page;
  };

  const still = await start({ viewport: { width: 1376, height: 688 }, deviceScaleFactor: 2 });
  await still.locator(`[data-row="${rounds[0].truth.where}"]`).click();
  await still.waitForTimeout(500);
  await still.screenshot({ path: `${frames}/preview.png` });
  execFileSync("ffmpeg", ["-y", "-loglevel", "error", "-i", `${frames}/preview.png`, "-vf", "scale=1280:640:flags=lanczos", `${root}playground/preview.png`]);

  const page = await start({ viewport: { width: 1360, height: 700 }, deviceScaleFactor: 1 });
  await page.evaluate(() => {
    const dot = document.createElement("div");
    dot.id = "pointer";
    dot.style.cssText = "position:fixed;z-index:99;width:26px;height:26px;margin:-13px;border-radius:50%;background:#ffb400bb;border:2px solid #fff;left:760px;top:640px;transition:left .5s,top .5s,transform .15s;pointer-events:none";
    document.body.append(dot);
  });
  const list = [];
  let last = performance.now(), n = 0;
  const film = async (ms) => {
    const end = performance.now() + ms;
    while (performance.now() < end) {
      const file = `${frames}/f${String(n++).padStart(4, "0")}.png`;
      await page.screenshot({ path: file });
      const now = performance.now();
      list.push(`file '${file}'\nduration ${((now - last) / 1000).toFixed(3)}`);
      last = now;
    }
  };
  const tap = async (selector) => {
    const box = await page.locator(selector).first().boundingBox();
    const x = box.x + Math.min(box.width * 0.4, 300), y = box.y + box.height / 2;
    await page.evaluate(([x, y]) => { const p = document.getElementById("pointer"); p.style.left = `${x}px`; p.style.top = `${y}px`; }, [x, y]);
    await film(650);
    await page.evaluate(() => { document.getElementById("pointer").style.transform = "scale(.7)"; });
    await film(120);
    await page.locator(selector).first().click();
    await page.evaluate(() => { document.getElementById("pointer").style.transform = ""; });
  };
  await film(1500);
  for (let i = 0; i < 3; i++) {
    await tap(rounds[i].truth.wrong ? `[data-row="${rounds[i].truth.where}"]` : "#fine");
    await film(2600);
    if (i < 2) { await tap("#next"); await film(1500); }
  }
  writeFileSync(`${frames}/list.txt`, `${list.join("\n")}\n`);
  execFileSync("ffmpeg", ["-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", `${frames}/list.txt`, "-vf",
    "fps=10,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle",
    `${root}assets/page.gif`]);
} finally {
  await browser.close();
  server.kill();
}
