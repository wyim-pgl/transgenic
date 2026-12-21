#!/bin/bash
set -euo pipefail
date -Is
cd "$W/protein_tools"
echo "53adf8307e244c3901e8e432e015f16f895efb777ea1f693e739169e0defb242  LUCA.h5
f29bb38d82489cda30852ce273627bc3260cb75eea7a0b182a666d05221156d5  taxa.sqlite
be38cf023592bd356f3a4efb2b1780a863a832af01cc1343a5cab4a2207c9621  $B/models/Sylvan_20260930_helixer.sif
2e8858510b52917ad8ea09e83aebb19b0551f246b0ec4acc510c2c024069260c  $W/panel/Cro/MP.pep
a8f039d43dc5c8700b319e541f1ce580e1b83fd018eedeeb0c9b989a68cd2d2b  $W/panel/Pse/MP.pep
8a4a89915b61066a1ead328e1e5dfb8cc0206e4a5dcb9e731d01b11b70213921  $W/panel/Vpi/MP.pep
43cfde4e1aa70f0d982fd1a5dd8c1e337ede61123bc4ea6b933d5e937e95d567  $W/panel/Zjp/MP.pep" |sha256sum -c -
date -Is;echo TOOL_DB_FASTA_OK
