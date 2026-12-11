"""Run the evaluation set and print scores, per-category results and token usage.

  python evaluate.py          -> writes results.json too
"""
import json
import sys
from collections import defaultdict

from assistant import build_index, respond


def run(eval_path="eval_set.json", use_llm=False):
    index = build_index("docs")
    cases = json.load(open(eval_path, encoding="utf-8"))
    rows = []
    for c in cases:
        r = respond(c["question"], index, use_llm)
        ok = r["status"] == c["expected_status"]
        reason = "" if ok else f"expected status {c['expected_status']}, got {r['status']}"
        if ok and c["expected_status"] == "answered":
            if c["must_contain"] not in r["answer"]:
                ok, reason = False, f"answer missing '{c['must_contain']}'"
            elif r["passages"][0][1]["source"] != c["expected_source"]:
                ok, reason = False, f"wrong source {r['passages'][0][1]['source']}"
        rows.append({"id": c["id"], "category": c["category"], "question": c["question"],
                     "passed": ok, "reason": reason, "status": r["status"],
                     "answer": r["answer"], "tokens": r["tokens"]})
    return rows


def summarise(rows):
    by_cat = defaultdict(lambda: [0, 0])
    for r in rows:
        by_cat[r["category"]][1] += 1
        by_cat[r["category"]][0] += r["passed"]
    passed = sum(r["passed"] for r in rows)
    tin = sum(r["tokens"]["input"] for r in rows)
    tout = sum(r["tokens"]["output"] for r in rows)
    called = sum(1 for r in rows if r["tokens"]["input"] > 0)
    return {"passed": passed, "total": len(rows), "accuracy": round(passed / len(rows), 3),
            "by_category": {k: f"{v[0]}/{v[1]}" for k, v in by_cat.items()},
            "tokens": {"input_total": tin, "output_total": tout, "total": tin + tout,
                       "model_calls_needed": called,
                       "avg_per_answered": round((tin + tout) / called, 1) if called else 0,
                       "source": rows[0]["tokens"]["source"] if called == 0 else
                                 next(r["tokens"]["source"] for r in rows if r["tokens"]["input"])}}


if __name__ == "__main__":
    rows = run()
    for r in rows:
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"{mark}  #{r['id']:<2} [{r['category']}] {r['question']}")
        if not r["passed"]:
            print(f"        -> {r['reason']}")
    s = summarise(rows)
    print(f"\nScore: {s['passed']}/{s['total']} = {s['accuracy']*100:.0f}%")
    for cat, v in s["by_category"].items():
        print(f"  {cat}: {v}")
    t = s["tokens"]
    print(f"\nTokens ({t['source']}): input {t['input_total']}, output {t['output_total']}, "
          f"total {t['total']} across {t['model_calls_needed']} model calls "
          f"(avg {t['avg_per_answered']} per call)")
    json.dump({"summary": s, "cases": rows}, open("results.json", "w", encoding="utf-8"), indent=2)
    print("Saved results.json")
    sys.exit(0 if s["passed"] == s["total"] else 1)
