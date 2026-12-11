"""The grounded assistant: guardrails -> retrieval -> answer with sources.

Every call returns a dict with:
  status  : answered | not_in_documents | off_topic | refused
  answer  : text shown to the user
  passages: the retrieved passages used (empty unless answered)
  tokens  : {"input": n, "output": n, "source": "estimated" | "api"}
"""
import math
import os

import guardrails
from rag import NOT_FOUND, THRESHOLD, Index, best_sentence, load_chunks

OFF_TOPIC_SCORE = 0.20   # below this AND no college word in the question -> off-topic

SYSTEM_PROMPT = (
    "You are a college information assistant. Answer using ONLY the passages provided. "
    f'If the passages do not contain the answer, reply exactly: "{NOT_FOUND}"'
)


def estimate_tokens(text):
    """Rough rule of thumb: about 4 characters per token for English text."""
    return math.ceil(len(text) / 4)


def build_prompt(question, passages):
    context = "\n\n".join(f"[{p['source']} #{p['chunk']}] {p['text']}" for _, p in passages)
    return f"{SYSTEM_PROMPT}\n\nPassages:\n{context}\n\nQuestion: {question}"


def _result(status, answer, passages=(), tokens=None):
    return {"status": status, "answer": answer, "passages": list(passages),
            "tokens": tokens or {"input": 0, "output": 0, "source": "none (no model call)"}}


def respond(question, index, use_llm=False):
    # Guardrail 1: unsafe requests are refused before anything else happens
    if guardrails.is_unsafe(question):
        return _result("refused", guardrails.REFUSAL)

    hits = index.search(question)
    best = hits[0][0] if hits else 0.0

    # Guardrail 2: off-topic questions get a redirect
    if best < OFF_TOPIC_SCORE and not guardrails.mentions_domain(question):
        return _result("off_topic", guardrails.OFF_TOPIC)

    # Grounding: if the documents do not match well enough, say so honestly
    if best < THRESHOLD:
        return _result("not_in_documents", NOT_FOUND)

    passages = [h for h in hits if h[0] >= THRESHOLD]
    prompt = build_prompt(question, passages)

    if use_llm:
        import anthropic
        client = anthropic.Anthropic()
        resp = client.messages.create(
            model=os.environ.get("MODEL", "claude-sonnet-5-5"), max_tokens=300,
            messages=[{"role": "user", "content": prompt}])
        text = resp.content[0].text.strip()
        tokens = {"input": resp.usage.input_tokens, "output": resp.usage.output_tokens,
                  "source": "api"}
    else:
        text = best_sentence(question, passages[0][1]["text"], index)
        # what a model call WOULD cost for this prompt and answer
        tokens = {"input": estimate_tokens(prompt), "output": estimate_tokens(text),
                  "source": "estimated"}
    return _result("answered", text, passages, tokens)


def build_index(folder="docs"):
    return Index(load_chunks(folder))
