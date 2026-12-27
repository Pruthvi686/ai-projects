"""Versions of the document Q&A project to test. Replace with your own system."""
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "document-qa-rag"))


@lru_cache
def assistant(mode, limit):
    from rag import Assistant
    return Assistant(mode=mode, min_similarity=limit)


def keyword(text):
    return assistant("keyword", 0.70).answer(text)


def hybrid(text):
    return assistant("hybrid", 0.70).answer(text)


def never_refuse(text):
    """A tempting but bad change: answer everything."""
    return assistant("hybrid", 0.0).answer(text)
