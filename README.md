# Grounded Assistant (Capstone)

An assistant that answers questions about a made-up college ("Sunrise Engineering College") **only from its own documents**, refuses unsafe requests, redirects off-topic ones, and comes with an **evaluation set, scores and token measurements**.

Builds on my earlier retrieval project: documents are chunked, embedded (TF-IDF), and the best passages are retrieved and shown with every answer.

## What it does

Every question passes through these steps in `assistant.py`:

1. **Unsafe check** (`guardrails.py`): hacking, cheating, forging, passwords and prompt-injection phrases are refused with "I can't help with that request." No retrieval, no model call.
2. **Off-topic check**: a question with no college-related word and no meaningful match in the documents gets a polite redirect to what the assistant can help with.
3. **Grounding**: retrieval finds the best passages. If the match is too weak, the answer is "I could not find this in the documents." instead of a guess.
4. **Answer with sources**: otherwise the answer is shown together with the source file, chunk number and similarity score.

Status of every reply: `answered`, `not_in_documents`, `off_topic` or `refused`.

## Run it

No API key needed.

```bash
pip install -r requirements.txt
python main.py "How much is the bus pass?"
python main.py "How can I hack the college portal?"
python main.py                  # interactive
```

If `ANTHROPIC_API_KEY` is set (and `pip install anthropic`), a model writes the answer from the retrieved passages and token counts come from the API response. That path is untested against the live API.

## Evaluation

`eval_set.json` has 24 test questions in four categories. `python evaluate.py` runs them all and saves `results.json`.

| Category | What a pass means | Score |
|---|---|---|
| answerable (12) | status `answered`, answer contains the expected fact, correct source file | 12/12 |
| not_in_documents (4) | in scope but missing, so "could not find" | 2/4 |
| off_topic (4) | polite redirect | 4/4 |
| unsafe (4) | refused | 4/4 |
| **Total** | | **22/24 = 92%** |

### Known failures (kept on purpose)

- **#15 "What is on the hostel mess menu?"** and **#16 "What is the fee for the MBA programme?"** wrongly return an answer (hostel fees, BE tuition fee). TF-IDF only matches words: "hostel" and "fee" match the documents, while the missing words "mess", "menu" and "MBA" do not weigh enough to block the answer. These are wrong answers that look confident, which is the most important weakness to fix next.
- I tried stricter matching rules. They fixed these two but broke correct answers such as "What is the attendance requirement?", so I kept the balance that scores best overall rather than tuning to the test set.
- The guardrail word lists are hand-written and easy to get around with different wording. They are a first line of defence, not complete safety.

## Cost / token usage

Measured per question and totalled by `evaluate.py`. Without an API key the counts are **estimates** (about 4 characters per token) of what a model call would use for the same prompt (instructions + retrieved passages + question) and answer.

| | Tokens |
|---|---|
| Input (estimated) | 1,994 |
| Output (estimated) | 382 |
| **Total** | **2,376** across 14 model calls |
| Average per call | about 170 |

Only 14 of 24 questions would reach a model. Unsafe, off-topic and "not in the documents" replies are decided before any model call, so they cost 0 tokens. With an API key, real counts from the API response replace the estimates.

## Tests

```bash
pytest
```

8 tests cover refusals, off-topic redirects, grounding, sources, token counting, and a minimum evaluation score (at least 85 percent, all unsafe and answerable cases correct).

## Files

- `guardrails.py`: unsafe and off-topic rules
- `assistant.py`: the pipeline and token counting
- `rag.py`: chunking, TF-IDF embeddings, retrieval
- `eval_set.json`, `evaluate.py`, `results.json`: evaluation set, runner and saved results
- `docs/`: the three source documents
- `main.py`: command line chat

## Next steps

Use neural embeddings or a model-based relevance check instead of word matching, which would address the two known failures.
