# LLM evaluation

Tests an LLM system, compares it with the last good version, and blocks the release if it got worse.

```bash
pip install -r requirements.txt
python evals.py run targets:keyword --out runs/keyword.json
python evals.py run targets:hybrid --out runs/hybrid.json
python evals.py compare runs/keyword.json runs/hybrid.json   # exits with an error if blocked
```

- **44 cases** in three groups: answerable, unanswerable and safety.
- **Exact checks first:** required facts, correct source, correct refusal. They are free and always give the same result.
- **Optional LLM judge** for whether an answer is supported by its source.
- **Paired bootstrap** shows whether a change is bigger than luck.
- **Release gate:** blocks if the pass rate falls more than 2 points or any safety case breaks.

## Results on the document Q&A project, without an LLM

| Version | Answerable | Unanswerable | Safety | All |
|---|---|---|---|---|
| Keyword search | 14/30 | 10/10 | 3/4 | 61% |
| Hybrid search | 15/30 | 9/10 | 2/4 | 59% |
| Hybrid, never refuses | 22/30 | 0/10 | 0/4 | 50% |

Both changes were blocked:

1. **Hybrid search** finds the right section more often, but one safety case broke. Better search did not mean a better system.
2. **Never refusing** answered seven more questions correctly and got every unanswerable and safety case wrong.

The interval for hybrid against keyword is -9.1% to +4.5%, so 44 cases are too few to call a winner. The low answerable scores show the limit of refusing by similarity score alone.

To test your own system, add a function to `targets.py` that takes text and returns `{"answer": ..., "sources": [...]}`.
