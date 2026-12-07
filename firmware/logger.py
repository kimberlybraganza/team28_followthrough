"""Offline shot log on flash: one JSON line per shot.

Lines are kept as strings (not parsed) so uploads don't need much RAM."""
import json

PATH = "shots.jsonl"


def append(shot):
    import gc
    gc.collect()
    with open(PATH, "a") as f:
        json.dump(shot, f)          # streams to flash: no 4 KB string in RAM
        f.write("\n")
    gc.collect()


def read_lines():
    try:
        with open(PATH) as f:
            return [line.strip() for line in f if line.strip()]
    except OSError:
        return []


def rewrite(lines):
    """Keep only these lines (the ones that failed to upload)."""
    with open(PATH, "w") as f:
        for line in lines:
            f.write(line + "\n")


def count():
    n = 0
    try:
        with open(PATH) as f:
            for line in f:
                if line.strip():
                    n += 1
    except OSError:
        pass
    return n
