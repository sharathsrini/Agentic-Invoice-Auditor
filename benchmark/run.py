"""Run one system over a set and write down what happened.

    python -m benchmark.generate --seed 1
    python -m benchmark.run --system rules-only --seed 1
    python -m benchmark.run --system rules-only --seed 1 --scans
    python -m benchmark.run --system my_module:check --seed 1

Systems that call a paid model run only when their key is in the environment and
you set a spending limit and the prices you pay:

    python -m benchmark.run --system gemini --seed 1 \\
        --max-usd 2 --usd-per-million-in <price> --usd-per-million-out <price>
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

from benchmark.adapters import SYSTEMS, Budget, BudgetReached
from benchmark.dataset import Answer, load_answers, load_cases
from benchmark.score import score

HERE = Path(__file__).parent


def find_system(name: str):
    if name in SYSTEMS:
        return SYSTEMS[name]
    module, _, function = name.partition(":")
    sys.path.insert(0, os.getcwd())
    return getattr(importlib.import_module(module), function), (), False


def percent(share: float) -> str:
    return f"{100 * share:.1f}%"


def report(name: str, s: dict) -> str:
    lo, hi = s["caught_interval"]
    flo, fhi = s["false_alarm_interval"]
    lines = [
        f"{name}: {s['cases']} invoices",
        f"  caught        {s['caught']:>4} of {s['wrong_invoices']}   ({percent(lo)} to {percent(hi)} at 95%)",
        f"  false alarms  {s['false_alarms']:>4} of {s['correct_invoices']}   ({percent(flo)} to {percent(fhi)} at 95%)",
        f"  missed        {s['missed']:>4}",
        f"  right reason  {s['right_reason']:>4} of {s['caught']} caught",
        f"  cost          ${s['cost_usd']:.4f}",
        f"  time          {s['seconds_per_invoice']:.3f} s per invoice",
        "  by kind (caught / right reason / cases):",
    ]
    lines += [f"    {k:<22} {v['caught']:>3} / {v['right_reason']:>3} / {v['cases']:>3}" for k, v in sorted(s["by_kind"].items())]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True, help="one of: " + ", ".join(SYSTEMS) + ", or module:function")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--set", type=Path, default=None, help="folder of a generated set")
    ap.add_argument("--scans", action="store_true", help="give the scans instead of the PDFs")
    ap.add_argument("--first", type=int, default=None, help="only the first N cases, to try things out")
    ap.add_argument("--out", type=Path, default=HERE / "results")
    ap.add_argument("--max-usd", type=float, help="spending limit; needed for paid models")
    ap.add_argument("--usd-per-million-in", type=float)
    ap.add_argument("--usd-per-million-out", type=float)
    args = ap.parse_args()

    function, keys, paid = find_system(args.system)
    if keys and not any(all(os.getenv(k) for k in group) for group in keys):
        print(f"{args.system} was not run: set " + " or ".join(" and ".join(group) for group in keys))
        return 2
    budget = None
    if paid:
        if None in (args.max_usd, args.usd_per_million_in, args.usd_per_million_out):
            print(f"{args.system} was not run: it costs money, so set --max-usd, --usd-per-million-in and --usd-per-million-out")
            return 2
        budget = Budget(args.max_usd, args.usd_per_million_in, args.usd_per_million_out)

    folder = args.set or HERE / "sets" / f"seed-{args.seed}"
    if not (folder / "answers.json").exists():
        print(f"no set in {folder}: run python -m benchmark.generate --seed {args.seed} first")
        return 2
    cases, truth = load_cases(folder, args.scans)[:args.first], load_answers(folder)[:args.first]

    answers: dict[str, Answer] = {}
    stopped = None
    started = time.perf_counter()
    for case in cases:
        try:
            answers[case.id] = function(case, budget) if paid else function(case)
        except BudgetReached as limit:
            stopped = f"spending limit: {limit}"
        except Exception as error:
            if not paid:
                raise
            stopped = f"{case.id}: {error!r}"  # keep what was already paid for
        if stopped:
            break
    seconds = time.perf_counter() - started
    done = [t for t in truth if t["id"] in answers]
    if not done:
        print(f"{args.system} gave no answers. {stopped}")
        return 1
    result = {"system": args.system, "seed": args.seed, "input": "scans" if args.scans else "pdf",
              "model": (os.getenv("GEMINI_CHAT_MODEL") or os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT")) if paid else None,
              "complete": len(done) == 300, "stopped": stopped, "score": score(done, answers, seconds),
              "answers": {k: {n: v for n, v in asdict(a).items() if v} for k, a in answers.items()}}
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.system.replace(':', '.')}-seed-{args.seed}-{result['input']}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(report(f"{args.system} on {result['input']}, seed {args.seed}", result["score"]))
    if stopped:
        print(f"\nSTOPPED after {len(done)} of {len(cases)} invoices. {stopped}\nThis is a partial result and does not go in the table.")
    print(f"\nwritten to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
