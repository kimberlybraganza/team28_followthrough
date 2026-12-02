"""Offline shot log on flash: one JSON line per shot, cleared after a successful upload."""
import json

PATH = "shots.jsonl"


def append(shot):
    with open(PATH, "a") as f:
        f.write(json.dumps(shot) + "\n")


def read_all():
    try:
        with open(PATH) as f:
            return [json.loads(line) for line in f if line.strip()]
    except OSError:
        return []


def clear():
    with open(PATH, "w"):
        pass
