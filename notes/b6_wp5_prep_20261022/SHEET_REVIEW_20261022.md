# ONT/PacBio protocol sheet review — 2026-10-22 (for author approval)

Sheets (local = pronghorn `$PREP/inputs/`, byte-identical): `ONT_PROTOCOL.b6_v1.draft.tsv` sha256 e21425e1…, `PACBIO_LIBRARY.b6_v1.draft.tsv` sha256 8de4d583….

## ONT (143 rows, 9 species; Athaliana 42)
- role × protocol: c2_training_eligible cDNA 83 / direct_RNA 42; b1_validation_only cDNA 10; excluded cDNA 4 / direct_RNA 3 / unresolved 1.
- umi_status: absent for all 143. confidence: high 90, medium 52, low 1.
- **Duplicated runs SRR10611193–95 (A-ONT2): not a conflict.** Both rows describe the same reads under two dataset paths. Frozen `DATASET_ROLES.b6_v1.tsv` (sha 36aa934d…, lines 25–27): "excluded_heldout A-ONT2 (canonical copy; training/ont duplicate stays excluded)". Canonical row = `ont/Athaliana_cui2020_PRJNA594286` (c2_training_eligible, A-ONT2, b6_input=true, scope tracks+chains); the `training/ont/...` row stays `excluded`. Both rows record `orientation_audit=FAIL@0.50–0.51` (strand random; hence ONT alignment without `-uf`).
## PacBio (72 rows, 5 species; Athaliana 6 = A-CCS23 b1_validation_only)
- role: c2_training_eligible 49, b1_validation_only 21, excluded 2. No duplicate runs.
## adapter_5c_approved
- Neither sheet has an `adapter_5c_approved` or `primer5_sequence` column; the read-end code (`b6_read_ends.py`, 198ce14) enables adapter-based 5C only when `adapter_5c_approved == "true"` and uses `primer5_sequence` (plan v4:104: author-approved rows only; a validator re-derives 0.1 %).
- Rows whose text says full-length: `training/ont/Athaliana/seed_flcdna_PRJNA1155260` (6, c2_training_eligible), `ont/Athaliana_FLIC_PRJNA1087576` (3, b1_validation_only, scoring only), one S. lycopersicum validation row. B1:623: library labels such as FLNC/"full-length" do not by themselves establish completeness codes.
- **Recommendation:** approve both sheets as drafted, keep the A-ONT2 duplicate as the frozen roles define it, and approve **no** adapter-based 5C rows (no primer sequences are recorded; 5′ completeness then comes from the other WP2c evidence, e.g. CAGE).
