"""Reconcile the original and retained pairs and primary BAM count against HISAT2."""
from pathlib import Path
import json
import re
import sys


def reconcile(original, summary, report, mapped):
    def count(label):
        matches = re.findall(r"^\s*" + re.escape(label) + r":\s*(\d+)\b", report, re.M)
        if len(matches) != 1:
            raise ValueError(f"Missing or duplicate count: {label}")
        return int(matches[0])

    pairs = count("Total pairs")
    single = count("Total unpaired reads")
    if not (summary["before_filtering"]["total_reads"] == 2*original and
            summary["after_filtering"]["total_reads"] == 2*pairs and 0 < pairs <= original and
            pairs == sum(count(s) for s in ("Aligned concordantly or discordantly 0 time",
                "Aligned concordantly 1 time", "Aligned concordantly >1 times", "Aligned discordantly 1 time")) and
            single == 2*count("Aligned concordantly or discordantly 0 time") and
            single == count("Aligned 0 time") + count("Aligned 1 time") + count("Aligned >1 times") and
            mapped == 2*pairs - count("Aligned 0 time") and mapped > 0 and
            re.search(r"Overall alignment rate:\s*[0-9.]+%\s*$",report)):
        raise ValueError("Archive, cleanup, alignment or primary BAM count mismatch")
    return pairs


if __name__ == "__main__":
    original, mapped = map(int, sys.argv[1:])
    summary = json.loads(Path("fastp.json").read_text())["summary"]
    retained = reconcile(original, summary, Path("alignment.summary").read_text(), mapped)
    print(original, retained, mapped, sep="\t")
