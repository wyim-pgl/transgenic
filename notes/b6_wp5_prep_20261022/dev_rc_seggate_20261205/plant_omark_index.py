"""Private ID lookup tables for the pinned OMArk 0.5.0 modules used on large projections."""
import hashlib
from pathlib import Path
import sys

SOURCE = {
    "scoring.py": "ba75d63c695a5c766db1da44e654f25840f5d5a211235b4e0cbce2baa4218d57",
    "files.py": "54c0dccf4a6d9661d30a980f85acfe3e9f8d75bb422a1a7fce85af9ecba30dee",
}

# The pinned scorer only appends, checks membership, counts, and searches from nonnegative offsets.
INDEX = '''
from bisect import bisect_left

class _HogPositions:
    def __init__(self):
        self.positions = {}
        self.size = 0

    def append(self, key):
        self.positions.setdefault(key, []).append(self.size)
        self.size += 1

    def __contains__(self, key):
        return key in self.positions

    def count(self, key):
        return len(self.positions.get(key, ()))

    def index(self, key, start):
        items = self.positions.get(key, ())
        pos = bisect_left(items, start)
        if pos == len(items):
            raise ValueError(key)
        return items[pos]
'''


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old}")
    return text.replace(old, new)


def prepare(src, dest):
    files = {}
    for filename, sha in SOURCE.items():
        raw = (src / filename).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f"Different OMArk module: {filename}")
        files[filename] = raw.decode()
    scoring = replace_once(files["scoring.py"], "all_subf = list()", "all_subf = _HogPositions()")
    scoring = replace_once(scoring, "seen_hog_id = list()", "seen_hog_id = set()")
    for name in ("subhog","superhog"):
        scoring = replace_once(scoring, f"seen_hog_id.append({name})", f"seen_hog_id.add({name})")
    files["scoring.py"] = scoring + "\n" + INDEX
    loop = "    for seqid, seq in seqs_by_id.items():"
    files["files.py"] = replace_once(files["files.py"], loop,
        "    not_mapped = set(not_mapped)\n    incorrect_plac = set(incorrect_plac)\n" + loop)
    dest.mkdir()
    for name, text in files.items():
        compile(text, name, "exec")
        (dest / name).write_text(text)


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
