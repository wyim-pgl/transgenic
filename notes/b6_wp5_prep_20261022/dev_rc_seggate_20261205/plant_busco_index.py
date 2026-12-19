"""Make a private, version-checked BUSCO 6.1.0 HMMER reader for large projection sets."""
import hashlib
from pathlib import Path
import sys

ORIGINAL = "aaa518ae30a8bdbb5168ac0800530e9683ae9f4ef7a263a287ae50e466fa37bd"


def grouped(source):
    call = "        target_hits_sorted, hmm_match_lengths = self.sort_hmmer_results(arr)"
    changes = {
        "def sort_hmmer_results(self, arr):": "def sort_hmmer_results(self, arr, target_rows):",
        call: """        target_rows = defaultdict(list)
        for pos, name in enumerate(arr["target_name"]):
            target_rows[name].append(pos)
        target_hits_sorted, hmm_match_lengths = self.sort_hmmer_results(arr, target_rows)""",
    }
    # Build after NumPy has converted the names. Integer selections keep file order, including ties.
    for key in ("match", "target"):
        changes[f'arr[arr["target_name"] == {key}]'] = f"arr[target_rows[{key}]]"
    for original, replacement in changes.items():
        if source.count(original) != 1:
            raise ValueError("Unexpected BUSCO reader")
        source = source.replace(original, replacement)
    compile(source, "hmmer.py", "exec")
    return source


def prepare(src, dest):
    raw = src.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ORIGINAL:
        raise ValueError("BUSCO reader hash mismatch")
    new = grouped(raw.decode())
    with dest.open("x") as f:
        f.write(new)


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
