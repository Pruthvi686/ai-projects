# Document Q&A (RAG)

Answers questions from company documents, shows which section each answer came from, and says so when the documents have no answer.

```bash
pip install -r requirements.txt
python evaluate.py          # the results below
uvicorn api:app             # then POST {"question": "..."} to /ask
```

1. **Split** the documents by section, so each piece covers one topic.
2. **Search two ways.** BM25 finds exact words. Word vectors in Qdrant find similar meaning.
3. **Combine** both lists with reciprocal rank fusion, which uses only each result's position.
4. **Answer** with an LLM that must cite its sources. An answer with no valid citation is not shown.

Without an LLM configured, it quotes the best section word for word.

## Results

23 sections and 26 test questions, 20 with an answer and 6 without:

| Search | Right section first | In the top 3 | MRR |
|---|---|---|---|
| Keyword | 70% | 75% | 0.725 |
| Vector | 60% | 80% | 0.712 |
| **Hybrid** | **75%** | **90%** | **0.817** |

**What doesn't work well:** deciding when to refuse using only the similarity score. With the threshold chosen on separate questions, it refused 83% of unanswerable questions but answered only 65% of answerable ones. That is why, with an LLM, the model judges the sources and the citation check backs it up.

**Limits:** this is a small, made-up test set, so a few questions move the numbers a lot. The word vectors are simple averages; a sentence embedding model would be the next upgrade.
