"""Count what was caught, what was missed and what was a false alarm.

Catches never travel alone: ``score`` returns false alarms next to them, because
a system that flags everything catches everything.
"""

from __future__ import annotations

import math
import statistics

from benchmark.dataset import Answer


def wilson(hits: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% interval for a share, after Wilson (1927)."""
    if n == 0:
        return 0.0, 1.0
    p, z2 = hits / n, z * z
    middle = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = z / (1 + z2 / n) * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return max(0.0, middle - half), min(1.0, middle + half)


def spread(values: list[float]) -> dict:
    """Mean, lowest, highest and standard deviation (n - 1) over seeds."""
    return {"mean": statistics.fmean(values), "low": min(values), "high": max(values),
            "sd": statistics.stdev(values) if len(values) > 1 else 0.0, "runs": len(values)}


def score(truth: list[dict], answers: dict[str, Answer], seconds: float = 0.0) -> dict:
    """``truth`` is answers.json; ``answers`` maps a case id to an Answer. Every case needs one."""
    wrong = [t for t in truth if t["wrong"]]
    right = [t for t in truth if not t["wrong"]]
    caught = [t for t in wrong if answers[t["id"]].wrong]
    alarms = [t for t in right if answers[t["id"]].wrong]
    reason = [t for t in caught if answers[t["id"]].reason == t["reason"]]
    kinds = {}
    for t in wrong:
        k = kinds.setdefault(t["reason"], {"cases": 0, "caught": 0, "right_reason": 0})
        k["cases"] += 1
        k["caught"] += answers[t["id"]].wrong
        k["right_reason"] += answers[t["id"]].wrong and answers[t["id"]].reason == t["reason"]
    return {
        "cases": len(truth), "wrong_invoices": len(wrong), "correct_invoices": len(right),
        "caught": len(caught), "missed": len(wrong) - len(caught), "false_alarms": len(alarms),
        "right_reason": len(reason),
        "caught_interval": wilson(len(caught), len(wrong)), "false_alarm_interval": wilson(len(alarms), len(right)),
        "false_alarms_by_trick": {name: sum((t["tricky"] or "plain") == name for t in alarms)
                                  for name in sorted({t["tricky"] or "plain" for t in alarms})},
        "by_kind": kinds,
        "cost_usd": sum(answers[t["id"]].cost_usd for t in truth),
        "seconds": seconds, "seconds_per_invoice": seconds / len(truth) if truth else 0.0,
    }
