"""Chat with the grounded assistant.

  python main.py                      -> interactive
  python main.py "What is the fee?"   -> one question
Set ANTHROPIC_API_KEY to let a model write answers (token usage then comes from the API).
"""
import os
import sys

from assistant import build_index, respond


def show(question, index, use_llm):
    r = respond(question, index, use_llm)
    print(f"\nQ: {question}\n[{r['status']}] {r['answer']}")
    for score, p in r["passages"]:
        print(f"   - source: {p['source']} (chunk {p['chunk']}, score {score:.2f})")
    t = r["tokens"]
    print(f"   tokens: input {t['input']}, output {t['output']} ({t['source']})")


if __name__ == "__main__":
    index = build_index("docs")
    use_llm = bool(os.environ.get("ANTHROPIC_API_KEY"))
    print(f"Mode: {'model answers' if use_llm else 'extractive, no API key'}")
    if len(sys.argv) > 1:
        show(" ".join(sys.argv[1:]), index, use_llm)
    else:
        while True:
            q = input("\nAsk a question (blank to quit): ").strip()
            if not q:
                break
            show(q, index, use_llm)
