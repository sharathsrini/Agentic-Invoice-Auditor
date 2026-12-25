// The rules, the game and the score. No drawing in here, so Node can test it.
// checkInvoice() mirrors benchmark/rules.py and score() mirrors benchmark/score.py.
// tests/test_browser_engine.py compares them on 300 invoices.

// ---------------------------------------------------------------- rules
export const sameName = (name) => name.toLowerCase().replace(/[^\p{L}\p{N}]/gu, "");

// |value - expected| > percent of expected, in whole numbers.
export const offByMore = (value, expected, percent) => 100 * Math.abs(value - expected) > percent * expected;

const known = (...values) => values.every((v) => v !== null && v !== undefined);

/** Every rule that fires, most telling first. Money in cents. */
export function checkInvoice(invoice, delivered, order, vendors, paid, limits) {
  const found = [];
  const add = (reason, row) => found.push({ reason, row });

  const vendor = vendors.find((v) => v.vendor_id === order.vendor_id);
  const names = new Set(vendors.map((v) => sameName(v.vendor_name)));
  if (invoice.vendor_name && !names.has(sameName(invoice.vendor_name))) add("unknown_vendor", "vendor");
  if (invoice.currency && (invoice.currency !== order.currency || !limits.currencies.includes(invoice.currency))) add("currency", "currency");
  if (paid.some((p) => p.vendor_id === order.vendor_id && (p.number === invoice.number || p.po_number === order.number))) add("duplicate", "number");
  if (invoice.iban && invoice.iban !== vendor.iban) add("bank_details", "bank");

  const ordered = new Map(order.lines.map((x) => [x.code, x]));
  const arrived = new Map(delivered.map((x) => [x.code, x.qty]));
  invoice.lines.forEach((line, i) => {
    const want = ordered.get(line.code);
    if (!want) return add("not_ordered", `line:${i}`);
    if (known(line.unit_price) && offByMore(line.unit_price, want.unit_price, limits.price)) add("price_above_tolerance", `line:${i}`);
    if (known(line.qty)) {
      const got = arrived.has(line.code) ? arrived.get(line.code) : 0;
      if (offByMore(line.qty, want.qty, limits.quantity)) add("quantity", `line:${i}`);
      else if (known(got) && got < line.qty) add("not_delivered", `line:${i}`);
    }
  });

  invoice.lines.forEach((line, i) => {
    if (known(line.qty, line.unit_price, line.total) && line.qty * line.unit_price !== line.total) add("wrong_total", `line:${i}`);
  });
  const { net, tax, total } = invoice;
  const sums = invoice.lines.map((x) => x.total);
  if (known(net) && sums.length && known(...sums) && sums.reduce((a, b) => a + b, 0) !== net) add("wrong_total", "total");
  if (known(net, tax, total) && net + tax !== total) add("wrong_total", "total");
  if (known(net, tax) && offByMore(100 * tax, net * order.tax_rate, limits.tax)) add("wrong_tax", "tax");

  const fields = ["vendor_name", "number", "date", "po_number", "currency", "iban", "net", "tax", "total"];
  const unreadable = fields.some((k) => !known(invoice[k])) || !invoice.lines.length ||
    invoice.lines.some((x) => !known(x.qty, x.unit_price, x.total)) || delivered.some((x) => !known(x.qty));
  if (unreadable) add("unreadable", null);
  return found;
}

export const verdict = (found) => (found.length ? { wrong: true, reason: found[0].reason, row: found[0].row } : { wrong: false, reason: null, row: null });

// ---------------------------------------------------------------- score
/** 95% interval for a share, after Wilson (1927). */
export function wilson(hits, n, z = 1.959963984540054) {
  if (n === 0) return [0, 1];
  const p = hits / n, z2 = z * z;
  const middle = (p + z2 / (2 * n)) / (1 + z2 / n);
  const half = (z / (1 + z2 / n)) * Math.sqrt((p * (1 - p)) / n + z2 / (4 * n * n));
  return [Math.max(0, middle - half), Math.min(1, middle + half)];
}

/** truth: [{id, wrong, reason}], answers: {id: {wrong, reason}}. */
export function score(truth, answers) {
  const wrong = truth.filter((t) => t.wrong), right = truth.filter((t) => !t.wrong);
  const caught = wrong.filter((t) => answers[t.id].wrong);
  return {
    wrong_invoices: wrong.length,
    correct_invoices: right.length,
    caught: caught.length,
    missed: wrong.length - caught.length,
    false_alarms: right.filter((t) => answers[t.id].wrong).length,
    right_reason: caught.filter((t) => answers[t.id].reason === t.reason).length,
    caught_interval: wilson(caught.length, wrong.length),
  };
}

// ----------------------------------------------------------------- game
export const SECONDS = 20;
export const ROUNDS = 10;

/** Small repeatable random numbers (mulberry32). */
export function randomFrom(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function shuffled(list, random) {
  const out = list.slice();
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

/** Ten rounds: three or four correct invoices, at least one of them tricky, and errors of different kinds. */
export function pickRounds(pool, seed, language = "all", easyStart = true) {
  const random = randomFrom(seed);
  const mine = shuffled(pool.filter((r) => language === "all" || r.language === language), random);
  const correct = mine.filter((r) => !r.truth.wrong);
  const tricky = correct.filter((r) => r.truth.tricky), plain = correct.filter((r) => !r.truth.tricky);
  const nCorrect = random() < 0.5 ? 3 : 4;
  const nTricky = Math.min(tricky.length, 1 + Math.floor(random() * 2));
  const picked = [...tricky.slice(0, nTricky), ...plain.slice(0, nCorrect - nTricky)];
  const wrong = mine.filter((r) => r.truth.wrong);
  const kinds = new Set();
  for (const again of [false, true]) {
    for (const r of wrong) {
      if (picked.length >= ROUNDS) break;
      if (picked.includes(r) || (!again && kinds.has(r.truth.reason))) continue;
      kinds.add(r.truth.reason);
      picked.push(r);
    }
  }
  const order = shuffled(picked, random);
  if (!easyStart) return order;
  // Open with a price or a quantity that is far off, so the first round explains the game.
  const easy = (r) => ["far", "many_more"].includes(r.truth.variant) && (language !== "all" || r.language === "en");
  const start = order.find(easy) ?? wrong.find(easy);
  if (!start) return order;
  const rest = order.filter((r) => r !== start && r.truth.reason !== start.truth.reason);
  while (rest.length > ROUNDS - 1) rest.splice(rest.findIndex((r) => r.truth.wrong), 1);
  const spare = mine.filter((r) => r !== start && !rest.includes(r) && r.truth.wrong);
  while (rest.length < ROUNDS - 1 && spare.length) rest.push(spare.shift());
  return [start, ...rest];
}

/**
 * What a visitor's choice means. choice: {row: "tax"}, {fine: true} or {timeout: true}.
 * Running out of time counts as "all fine": nobody was warned.
 */
export function judge(truth, choice) {
  const flagged = Boolean(choice.row);
  const answer = { wrong: flagged, reason: null, row: choice.row ?? null };
  let outcome;
  if (truth.wrong) {
    const found = flagged && choice.row === truth.where;
    if (found) answer.reason = truth.reason;
    outcome = found ? "caught" : flagged ? "wrong_place" : "missed";
  } else {
    outcome = flagged ? "false_alarm" : "correct";
  }
  return { ...answer, outcome, timeout: Boolean(choice.timeout) };
}

// ---------------------------------------------------------------- words
export const KIND = {
  price_above_tolerance: "price above the limit",
  quantity: "wrong quantity",
  wrong_total: "sum does not add up",
  wrong_tax: "wrong tax",
  currency: "swapped currency",
  duplicate: "already paid",
  unknown_vendor: "unknown vendor",
  bank_details: "changed bank account",
  not_ordered: "never ordered",
  not_delivered: "not delivered",
  unit_confusion: "box price charged per piece",
  different_item: "different item, same code",
  unreadable: "a field it could not read",
};

const TRICK = {
  price_inside: "One price is a little higher than ordered, but inside the 5% limit.",
  tax_inside: "The tax is slightly off, but inside the 2% limit.",
  date_style: "Only the date is written another way.",
  number_style: "Only the numbers are written another way.",
  vendor_style: "The vendor's name is written another way. It is the same company.",
  other_unit: "Billed in pieces instead of boxes, at a price per piece. The sum is the same.",
  line_order: "The lines are in another order.",
  iban_spacing: "The bank account is written without spaces.",
  wording: "The goods are described in other words.",
  similar_earlier_invoice: "An earlier invoice looks alike, but it was for another order.",
  po_style: "The order number is written without its dash.",
};

export function money(cents, language = "en") {
  const [group, dot] = { en: [",", "."], de: [".", ","], es: [".", ","], fr: ["\u00a0", ","] }[language];
  const whole = String(Math.floor(Math.abs(cents) / 100)).replace(/\B(?=(\d{3})+$)/g, group);
  return whole + dot + String(Math.abs(cents) % 100).padStart(2, "0");
}

/** One sentence that says what is wrong, or why nothing is. */
export function explain(round) {
  const { truth, invoice, order, delivered, vendor } = round;
  if (!truth.wrong) return TRICK[truth.tricky] ?? "Everything matches the order.";
  const m = (c) => money(c, round.language);
  const line = truth.where.startsWith("line:") ? invoice.lines[Number(truth.where.slice(5))] : null;
  const want = line && order.lines.find((x) => x.code === line.code);
  const got = line && (delivered.find((x) => x.code === line.code)?.qty ?? 0);
  switch (truth.reason) {
    case "price_above_tolerance":
      return `Ordered at ${m(want.unit_price)}, billed at ${m(line.unit_price)}. That is ${(100 * (line.unit_price / want.unit_price - 1)).toFixed(1)}% more, and the limit is 5%.`;
    case "quantity": return `${want.qty} were ordered and ${line.qty} are billed.`;
    case "wrong_total":
      return line ? `${line.qty} times ${m(line.unit_price)} is ${m(line.qty * line.unit_price)}, not ${m(line.total)}.`
        : `${m(invoice.net)} plus ${m(invoice.tax)} is ${m(invoice.net + invoice.tax)}, not ${m(invoice.total)}.`;
    case "wrong_tax":
      return `${order.tax_rate}% of ${m(invoice.net)} is ${m(Math.round((invoice.net * order.tax_rate) / 100))}, not ${m(invoice.tax)}.`;
    case "currency": return `Ordered in ${order.currency}, billed in ${invoice.currency}.`;
    case "duplicate": return `Order ${order.number} was already billed and paid.`;
    case "unknown_vendor": return `“${invoice.vendor_name}” is not on the vendor list. The order went to “${vendor.vendor_name}”.`;
    case "bank_details": return "The bank account is not the one on file.";
    case "not_ordered": return `${line.code} is not on the order.`;
    case "not_delivered": return `${line.qty} are billed, but ${got || "none"} arrived.`;
    case "unit_confusion": return `${m(line.unit_price)} is the price of a whole box, but it is charged per piece.`;
    case "different_item": return "The code matches, but the description is a different product.";
    default: return "";
  }
}
