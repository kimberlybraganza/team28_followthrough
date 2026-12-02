"""Retrieval over coach/notes/*.md. Starts as simple keyword overlap;
swap for embeddings later if time allows."""
import glob
import os
import re

NOTES_DIR = os.path.join(os.path.dirname(__file__), "notes")


def _chunks():
    for path in glob.glob(os.path.join(NOTES_DIR, "*.md")):
        with open(path) as f:
            for para in f.read().split("\n\n"):
                if para.strip():
                    yield os.path.basename(path), para.strip()


def _words(t):
    return set(re.findall(r"[a-z]+", t.lower()))


def retrieve(query, k=3):
    q = _words(query)
    scored = sorted(_chunks(), key=lambda c: -len(q & _words(c[1])))
    return [{"source": s, "text": t} for s, t in scored[:k]]
