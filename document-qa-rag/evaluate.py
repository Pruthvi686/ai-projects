"""Measure retrieval and refusals. The threshold is chosen on dev questions, results come from test questions."""
import numpy as np

from rag import Index, load_chunks, load_questions


def retrieval(index, rows, mode):
    ranks = []
    for r in rows:
        if r["source"]:
            ids = [c.id for c in index.search(r["question"], mode, k=len(index.chunks))[0]]
            ranks.append(ids.index(r["source"]) + 1 if r["source"] in ids else np.inf)
    ranks = np.array(ranks)
    return {"top 1": (ranks == 1).mean(), "top 3": (ranks <= 3).mean(), "MRR": (1 / ranks).mean()}


def refusals(index, rows, threshold):
    """Share of answerable questions kept, and of unanswerable questions refused."""
    kept = {True: [], False: []}
    for r in rows:
        kept[bool(r["source"])].append(index.search(r["question"])[1] >= threshold)
    return np.mean(kept[True]), 1 - np.mean(kept[False])


def choose_threshold(index, rows):
    return max(np.arange(0.3, 0.95, 0.01), key=lambda t: sum(refusals(index, rows, t)))


if __name__ == "__main__":
    index = Index(load_chunks())
    dev, test = load_questions("dev"), load_questions("test")
    print(f"{len(index.chunks)} sections, {len(test)} test questions")
    for mode in ["keyword", "vector", "hybrid"]:
        print(f"{mode:8}", {k: round(float(v), 3) for k, v in retrieval(index, test, mode).items()})
    t = choose_threshold(index, dev)
    answered, refused = refusals(index, test, t)
    print(f"threshold {t:.2f}: answered {answered:.0%} of answerable, refused {refused:.0%} of unanswerable")
