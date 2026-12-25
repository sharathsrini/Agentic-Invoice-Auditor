// Drawing and input only. Rules, rounds, scores and sentences live in engine.js.
import { SECONDS, ROUNDS, KIND, checkInvoice, verdict, pickRounds, judge, score, explain, money } from "./engine.js";

const $ = (id) => document.getElementById(id);
const still = matchMedia("(prefers-reduced-motion: reduce)");
const READY = 3; // seconds before the very first clock starts

const data = await (await fetch(new URL("../data/rounds.json", import.meta.url))).json();
const game = { rounds: [], answers: [], at: 0, view: 0, input: "pdf", language: "all", seed: Math.floor(Math.random() * 1e9), left: SECONDS, wait: READY, open: false };

// ------------------------------------------------------------- helpers
function el(tag, className, ...children) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.append(...children.filter((c) => c !== null && c !== undefined));
  return node;
}
const small = (text) => el("small", "", text);
const mono = (text) => el("span", "num", text);

/** What the rules say. On clean PDFs the page works it out itself; for scans it uses the recorded reading. */
function rulesSay(round) {
  if (game.input === "scan") return round.rules.scan;
  return verdict(checkInvoice(round.read, round.delivered, round.order, data.vendors, data.paid, data.limits));
}

// -------------------------------------------------------------- papers
function rowsOf(round) {
  const { invoice, order, delivered, vendor, labels, language } = round;
  const style = invoice.number_style === "other" ? (language === "en" ? "de" : "en") : language;
  const m = (c) => money(c, style), o = (c) => money(c, language);
  const paid = data.paid.filter((p) => p.vendor_id === order.vendor_id).sort((a, b) => (a.date < b.date ? 1 : -1)).slice(0, 2);
  const rows = [
    ["vendor", [el("b", "", invoice.vendor_name)], [small("On our vendor list"), el("span", "", vendor.vendor_name)]],
    ["number", [small(`${invoice.date_text} · ${labels.po} ${invoice.po_number}`), mono(invoice.number)],
      [small("Paid before"), ...paid.map((p) => small(`${p.number} for ${p.po_number}`))]],
    ["currency", [small(labels.currency), mono(invoice.currency)], [small(labels.currency), mono(order.currency)]],
  ];
  invoice.lines.forEach((x, i) => {
    const want = order.lines.find((y) => y.code === x.code);
    const got = delivered.find((y) => y.code === x.code);
    rows.push([`line:${i}`,
      [el("span", "", x.description), small(x.code), mono(`${x.qty} ${x.unit_text} × ${m(x.unit_price)} = ${m(x.total)}`)],
      want ? [el("span", "", want.description), mono(`${want.qty} ${want.unit_text} × ${o(want.unit_price)}`), small(`Delivered: ${got ? got.qty : 0}`)]
        : [small(`${x.code}: no such line`)]]);
  });
  rows.push(
    ["tax", [small(`${labels.tax} ${invoice.tax_rate}% on ${m(invoice.net)}`), mono(m(invoice.tax))], [small(`${labels.tax} ${order.tax_rate}% on ${o(order.net)}`), mono(o(order.tax))]],
    ["total", [small(labels.total), el("b", "num", m(invoice.total))], [small(labels.total), mono(o(order.total))]],
    ["bank", [small(labels.iban), mono(invoice.iban_text)], [small("Account on file"), mono(vendor.iban.replace(/(.{4})(?=.)/g, "$1 "))]],
  );
  return rows;
}

function drawPapers(deal) {
  const round = game.rounds[game.view], answer = game.answers[game.view];
  const sheets = $("sheets");
  const heads = el("div", "heads",
    el("h2", "", round.labels.invoice, small("what they want paid")),
    el("h2", "", round.labels.order, small("and our own records")));
  const rules = answer ? rulesSay(round) : null;
  const rows = rowsOf(round).map(([name, left, right], i) => {
    const b = el("button", "row", el("span", "cell", ...left), el("span", "cell", ...right));
    b.type = "button";
    b.dataset.row = name;
    b.style.setProperty("--i", i);
    b.disabled = Boolean(answer);
    b.addEventListener("click", () => choose({ row: name }));
    if (answer) {
      const tags = el("span", "tags");
      const mine = answer.row === name, truth = round.truth.where === name;
      if (truth) { b.classList.add("truth"); tags.append(el("span", "", "the mistake")); }
      if (mine) { if (!truth) b.classList.add("picked-wrong"); tags.append(el("span", truth ? "you-right" : "you-wrong", "you")); }
      if (rules.row === name) { if (!truth && !mine) b.classList.add("rules-only"); tags.append(el("span", "rules", "rules")); }
      if (tags.childElementCount) b.append(tags);
    }
    return b;
  });
  sheets.classList.remove("dealt");
  sheets.replaceChildren(heads, ...rows);
  if (deal && !still.matches) { void sheets.offsetWidth; sheets.classList.add("dealt"); }
}

// ------------------------------------------------------------ messages
const say = (...parts) => $("message").replaceChildren(...parts);
const HEAD = {
  caught: ["good", "Caught. "], correct: ["good", "Right, all fine. "], missed: ["bad", "Missed. "],
  wrong_place: ["bad", "Something is wrong, but not there. "], false_alarm: ["bad", "False alarm. "],
};

function sayResult(round, answer) {
  const [tone, head] = HEAD[answer.outcome];
  const rules = rulesSay(round);
  let theirs;
  if (!rules.wrong) theirs = round.truth.wrong ? "The rules let it pass." : "The rules also let it pass.";
  else if (!round.truth.wrong) theirs = `The rules raised a false alarm: ${KIND[rules.reason]}.`;
  else if (rules.reason === round.truth.reason) theirs = "The rules caught it.";
  else theirs = `The rules stopped it for another reason: ${KIND[rules.reason]}.`;
  say(el("span", tone, (answer.timeout ? "Time is up. " : "") + head), `${explain(round)} `, el("span", "rules", theirs));
}

// ------------------------------------------------------------- scores
function table(node, head, rows) {
  const tr = (cells, tag, name) => el("tr", name ?? "", ...cells.map((c) => (c instanceof Node ? c : el(tag, "", String(c)))));
  node.replaceChildren(el("thead", "", tr(head, "th")), el("tbody", "", ...rows.map(([name, ...cells]) => tr(cells, "td", name))));
}
const HEADINGS = ["", "caught", "right reason", "missed", "false alarms"];
const line = (name, label, s) => [name, label, `${s.caught}/${s.wrong_invoices}`, s.right_reason, s.missed, `${s.false_alarms}/${s.correct_invoices}`];

function drawScores() {
  const played = game.rounds.filter((_, i) => game.answers[i]);
  const truth = played.map((r) => ({ id: r.id, ...r.truth }));
  const by = (f) => Object.fromEntries(played.map((r, i) => [r.id, f(r, i)]));
  const over = played.length === ROUNDS;
  $("table-title").textContent = over ? "Your ten invoices" : "So far";
  const rows = [
    line("", "You", score(truth, by((r) => game.answers[game.rounds.indexOf(r)]))),
    line("rules", "Rules only", score(truth, by(rulesSay))),
    line("", "Approve everything", score(truth, by(() => ({ wrong: false, reason: null })))),
  ];
  const wanted = game.input === "pdf" ? "pdf" : "scans";
  for (const run of data.models.filter((x) => x.input === wanted)) rows.push(line("rules", run.name, score(truth, run.answers)));
  table($("scores"), HEADINGS, rows);
  $("table-note").textContent = "Caught means the invoice was stopped, even for the wrong reason." +
    (data.models.length ? "" : " No hosted model has been run yet, so none is shown.");
}

function drawAll300() {
  const { pdf, scans } = data.all300;
  const nothing = { ...pdf, caught: 0, right_reason: 0, missed: pdf.wrong_invoices, false_alarms: 0 };
  table($("all300"), HEADINGS, [line("rules", "Rules, clean PDF", pdf), line("rules", "Rules, scan", scans), line("", "Approve everything", nothing),
    ...data.models.map((run) => line("rules", `${run.name}, ${run.input}`, run.score))]);
}

function drawDots() {
  $("dots").replaceChildren(...game.rounds.map((_, i) => {
    const a = game.answers[i];
    const good = a && (a.outcome === "caught" || a.outcome === "correct");
    const b = el("button", [a ? (good ? "good" : "bad") : "", i === game.view ? "now" : ""].join(" ").trim(), String(i + 1));
    b.type = "button";
    b.disabled = !a;
    b.setAttribute("aria-label", `Round ${i + 1}${a ? (good ? ", right" : ", wrong") : ""}`);
    b.addEventListener("click", () => look(i));
    return el("li", "", b);
  }));
}

function drawButtons() {
  const over = game.answers.length === ROUNDS;
  $("fine").hidden = !game.open || game.view !== game.at;
  $("next").hidden = over || !$("fine").hidden;
  $("next").textContent = game.view === game.at && !game.open ? "Next invoice" : "Back to the game";
  $("again").hidden = !over;
}

function draw(deal = false) {
  drawPapers(deal);
  drawDots();
  drawScores();
  drawButtons();
}

// ---------------------------------------------------------------- game
function start() {
  const first = !game.played; // only the very first game opens with an easy one
  Object.assign(game, { rounds: pickRounds(data.rounds, game.seed++, game.language, first), answers: [], at: 0 });
  deal(0);
}

function deal(i) {
  Object.assign(game, { at: i, view: i, left: SECONDS, open: true });
  say(i === 0 ? "Compare the two papers. If something does not fit, tap that row." : `Invoice ${i + 1} of ${ROUNDS}. Tap the mistake, or say all fine.`);
  draw(true);
  drawClock();
}

function choose(choice) {
  if (!game.open || game.view !== game.at) return;
  game.played = true;
  const round = game.rounds[game.at];
  game.open = false;
  game.wait = 0;
  game.answers[game.at] = judge(round.truth, choice);
  draw();
  drawClock();
  sayResult(round, game.answers[game.at]);
  if (game.answers.length === ROUNDS) finish();
  ($("next").hidden ? $("again") : $("next")).focus({ preventScroll: true });
}

function finish() {
  const good = game.answers.filter((a) => a.outcome === "caught" || a.outcome === "correct").length;
  $("message").append(` You got ${good} of ${ROUNDS} right. Tap a number to look at a round again.`);
}

function look(i) {
  if (!game.answers[i]) return;
  game.view = i;
  draw();
  sayResult(game.rounds[i], game.answers[i]);
}

function next() {
  if (game.view !== game.at) {
    game.view = game.at;
    draw();
    if (game.open) say(`Invoice ${game.at + 1} of ${ROUNDS}. Tap the mistake, or say all fine.`);
    else sayResult(game.rounds[game.at], game.answers[game.at]);
  } else if (!game.open && game.answers.length < ROUNDS) deal(game.at + 1);
}

// --------------------------------------------------------------- clock
function drawClock() {
  const seconds = Math.ceil(game.left);
  $("left").textContent = !game.open ? `${seconds} s left` : game.wait > 0 ? `starts in ${Math.ceil(game.wait)}` : String(seconds);
  $("bar").style.transform = `scaleX(${Math.max(0, game.left / SECONDS)})`;
}
let last = performance.now();
function tick(now) {
  const step = Math.min(0.25, (now - last) / 1000); // a hidden tab does not use up time
  last = now;
  if (game.open && game.view === game.at) {
    if (game.wait > 0) game.wait -= step;
    else game.left -= step;
    if (game.left <= 0) { game.left = 0; choose({ timeout: true }); }
    drawClock();
  }
  requestAnimationFrame(tick);
}

// --------------------------------------------------------------- input
$("fine").addEventListener("click", () => choose({ fine: true }));
$("next").addEventListener("click", next);
$("again").addEventListener("click", start);
$("language").addEventListener("change", (e) => { game.language = e.target.value; start(); });
for (const b of document.querySelectorAll("[data-input]")) {
  b.addEventListener("click", () => {
    game.input = b.dataset.input;
    for (const other of document.querySelectorAll("[data-input]")) other.setAttribute("aria-pressed", String(other === b));
    draw();
    const seen = game.answers[game.view];
    if (seen) sayResult(game.rounds[game.view], seen);
    else say(game.input === "scan" ? "The rules now read a scan of each invoice. You still see the clean one." : "The rules now read the clean PDF.");
  });
}
document.addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || e.target.tagName === "SELECT") return;
  if (e.key === "f" || e.key === "F") choose({ fine: true });
  else if (e.key === "n" || e.key === "N") game.answers.length === ROUNDS ? start() : next();
  else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    const rows = [...document.querySelectorAll(".row:not(:disabled)")];
    if (!rows.length) return;
    const at = rows.indexOf(document.activeElement);
    rows[(at + (e.key === "ArrowDown" ? 1 : -1) + rows.length + (at < 0 && e.key === "ArrowUp" ? 1 : 0)) % rows.length].focus();
    e.preventDefault();
  }
});

drawAll300();
start();
requestAnimationFrame((now) => { last = now; tick(now); });
