# Evaluation

[Back to the README](../README.md)

153 labelled questions about sample HR policies (24 pages). 30 of the 137 answerable
ones are a holdout, never used for tuning.

## Search

Correct page ranked first / in top 5:

| Search | Tuning questions | Holdout questions | Median time |
|---|---:|---:|---:|
| Meaning only | 64% / 85% | 70% / 90% | 17 ms |
| + conversation-aware search | 75% / 92% | 73% / 90% | 17 ms |
| + keyword search | 74% / 90% | 80% / 87% | 20 ms |
| + both | 80% / 94% | 83% / 90% | 20 ms |
| + both and reranking (default) | 86% / 95% | 80% / 93% | 555 ms |

Times are from a 2-core CPU. The weakest area is everyday wording that shares few
words with the document (69% ranked first). Three newer embedding models were also
tested; none was clearly better, so `all-MiniLM-L6-v2` stays
([comparison](../evaluation/results/models.md)).

## Routing and answers

JEV and plain RAG retrieve the same pages. JEV adds routing: it picks the correct
intent for 97% of questions and handles 88% of small talk without a search.

Real LLM answers have only been tested on a small sample: 20 questions with
`openai/gpt-oss-120b` on Groq. Checked by hand against the policies, 19 answers were right,
including all 4 where it should say it doesn't know. The other missed the page it needed.
The automatic score is lower (16 of 19) because it doesn't recognise rewordings
([all answers](../evaluation/results/sample.md)).

## The Verify step

The Verify step has two checks. The figures check is local; on 48 hand-written answers it
accepted all 24 correct ones and caught all 16 wrong figures, units and codes. It cannot
catch the other 8: claims without figures, and figures that belong to a different rule.
Those are the job of the LLM check. With it, using `openai/gpt-oss-120b` on Groq, all 48
were judged correctly. These are short, clear-cut cases, so expect some misses in real use
([figures only](../evaluation/results/verify.md), [with LLM](../evaluation/results/verify-llm.md)).

## Run it yourself

Full results: [`evaluation/results/report.md`](../evaluation/results/report.md)

```bash
python -m evaluation.run          # offline, no API key needed
python -m evaluation.run --llm    # also scores answers, uses your API key
python -m evaluation.compare_models   # compares embedding models
python -m evaluation.sample       # asks 20 questions with a real LLM (about 45 requests)
python -m evaluation.full         # asks all 153 (about 360 requests); run it again to continue
python -m evaluation.verify       # tests the Verify step; --llm adds the LLM check
```
