"""Account for every peptide against the frozen OMAmer output and its length filter."""
import hashlib
from pathlib import Path
import sys

# LUCA July 2024 /Index.k and OMAmer 2.1.2 SequenceReader.read, not a score cutoff.
K = 6
INDEX = "c259ac11f2fe04d44b5e031a6ec1b496"


def unsearched(pep, omamer, expected):
    lengths = {}
    md5 = hashlib.md5(usedforsecurity=False)
    with pep.open("rb") as stream:
        for raw in stream:
            md5.update(raw)
            line = raw.decode()
            if line.startswith(">"):
                name = line[1:].split()[0]
                if name in lengths:
                    raise ValueError(f"Repeated input ID {name}")
                lengths[name] = 0
            elif line.strip():
                if not lengths:
                    raise ValueError("Missing FASTA header")
                lengths[name] += len(line.strip())
    if len(lengths) != expected or not all(lengths.values()):
        raise ValueError("Empty peptide or wrong input count")
    short = {name: length for name, length in lengths.items() if length < K}
    if len(short) == expected:
        raise ValueError("No searchable proteins")
    with omamer.open() as stream:
        metadata = {}
        for line in stream:
            if not line.startswith("!"):
                break
            key, value = line[1:].rstrip().split(": ", 1)
            if key in metadata:
                raise ValueError("Repeated metadata")
            metadata[key] = value
        if metadata.get("omamer-version") != "2.1.2" or metadata.get("db-info-database_hash") != INDEX:
            raise ValueError("OMAmer version or database mismatch")
        if metadata.get("query-md5") != md5.hexdigest():
            raise ValueError("Different OMAmer query input")
        columns = line.rstrip("\n").split("\t")
        if len(columns) != len(set(columns)):
            raise ValueError("Repeated OMAmer columns")
        id_col, len_col = columns.index("qseqid"), columns.index("qseqlen")
        for line in stream:
            cells = line.rstrip("\n").split("\t")
            if len(cells) != len(columns):
                raise ValueError("Truncated OMAmer row")
            name = cells[id_col]
            # 2.1.2 get_seqlen() subtracts adjacent offsets, including a one-byte separator.
            if name in short or lengths.pop(name, None) != int(cells[len_col]) - 1:
                raise ValueError(f"Unexpected OMAmer ID or length {name}")
    if lengths != short:
        raise ValueError("Missing searchable peptides")
    return short


if __name__ == "__main__":
    n = int(sys.argv[3])
    skipped = unsearched(Path(sys.argv[1]), Path(sys.argv[2]), n)
    with Path(sys.argv[4]).open("x") as stream:
        stream.write("protein_id\tlength_aa\n")
        for name, length in skipped.items():
            stream.write(f"{name}\t{length}\n")
    print(n-len(skipped))
