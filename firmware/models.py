"""PLACEHOLDER. Overwritten by ml/src/export.py with the trained classifiers.

Until then, simple rules so the pipeline runs end to end.
"""


def classify_stroke(f):
    return ("unknown", 0.0)


def classify_contact(f):
    # Rule of thumb until trained: clean hits ring in the middle band and die out fast
    if f.get("band_150_300", 0) > 0.25 and f.get("decay_ms", 99) < 30:
        return ("sweet", 0.5)
    return ("mishit", 0.5)
