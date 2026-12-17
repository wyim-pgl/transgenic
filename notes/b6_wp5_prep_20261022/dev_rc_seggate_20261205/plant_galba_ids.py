"""Build a job-local pygustus copy for GALBA 1.0.11. The image remains read-only."""
import hashlib
from pathlib import Path
import shutil
import sys

SOURCE = "fd6966734efef8ac56356dfd27b77e26a7c941e5296a2d21b3614c54a92e0cde"


def prepare(original, directory):
    code = (original / "gff_methods.py").read_bytes()
    if hashlib.sha256(code).hexdigest() != SOURCE:
        raise ValueError("Unexpected pygustus joiner")
    source = code.decode()
    # Skipping an overlap can leave a local ID larger than the retained count.
    source = source.replace("if int_gid <= len(self.genes):",
                            "if int_gid != len(self.genes) + 1:", 1)
    # Upstream replaces the ID throughout the gene block, including the sequence column.
    source = source.replace("old_id = self.id",
                            'if self.id in self.sequence: raise ValueError("unsafe sequence name")\n'
                            '        old_id = self.id', 1)
    marker = "                file.write(g.txt)"
    check = '''
        if any(g.id != f"g{i}" for i,g in enumerate(self.genes, 1)):
            raise ValueError("Non-unique AUGUSTUS labels")
        if os.environ.get("GALBA_ID_QC"):
            with open(os.environ["GALBA_ID_QC"], "a") as log:
                print(filename, len(self.genes), file=log)
'''
    if source.count(marker) != 1:
        raise ValueError("Unexpected output method")
    dest = directory / "pygustus"
    shutil.copytree(original, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    path = dest / "gff_methods.py"
    path.write_text(source.replace(marker, marker+check))
    print("JOB_LOCAL_JOIN", hashlib.sha256(path.read_bytes()).hexdigest())
    return path


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
