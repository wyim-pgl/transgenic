# A2 run-data manifest (B6, C2)

Look here instead of re-tracing configs. Machine-readable version: `A2_RUN_DATA_MANIFEST.json`
(sha256 4bd44b85…, in `A2_RUN_DATA_MANIFEST.sha256`). Built 2026-11-02 by `make_a2_run_data_manifest.py` from the
copies in `a2_run_data_manifest_inputs_20261102/`; a rebuild from those copies is byte-identical.

## Answer

| Run | Data | Evidence | Updates trained | Jobs (GPU-h) |
|---|---|---|---|---|
| **B6** | the real 9-species corpus (`corpus/b5_full_b6_v1.db`), 196,774 samples per epoch | **ON**: EST/ONT/PacBio/protein tracks + chains | 4,099 → 16,398 (epochs 2–8) | 3459748 (95.09), 3480041 (182.36) |
| **C2** | the same corpus, labels, data order and recipe | **OFF**: all 31 tracks zeroed, chains masked | 4,099 → 8,199 (epochs 2–4) | 3469437 (95.46) |

- C2 is the evidence-off control. It is not a check that the model works. B6 − C2 measures what the evidence adds.
- The two `run_config_b6.json` files differ only in `arm`.
- On their shared epochs 2–4, `data_order.jsonl` gives the same first-1,000 sha256 for both runs.
- The arm presets come from `b6_runtime.py:127-128` at `repo_b6_a2_a4b37ca`:
  - B6: `tracks=draw, chains=draw, evidence=on`.
  - C2: `tracks=zero, chains=masked, evidence=off`.

## Where the data is (hash-bound)

- **Verified record.** The training binding equals this record field by field:
  - path: DeltaAI `b6_prep_20260925/bindings/train_v1.deltaai.verify_record.json`
  - file sha256: a977d04e…
  - `record_sha256`: 56d4849e…
  - It was written by the verify_inputs job, which re-hashed every input.
- **DeltaAI paths** (container view; `/work` = `/work/nvme/bilv/wcyim/transgenic`, `/hdd_prep` = HDD prep):

  | Input | Path |
  |---|---|
  | corpus | `/work/b6_prep_20260925/corpus/b5_full_b6_v1.db` |
  | freeze | `/work/b6_prep_20260925/corpus/freeze.json` |
  | evidence | `/hdd_prep/merged/b6_v1/evidence_c0.db` |
  | obs cache | `/work/b6_prep_20260925/obs_cache/train_v1` |
  | roles | `source_v18/data/manifests/DATASET_ROLES.b6_v1.tsv` |
  | genomes | `/work/genomes/<species>.fa` |

- **pronghorn paths** of the same inputs: `bindings_pronghorn.paths` in the JSON, under `$PREP` and `training_input/genomes/`.
- **Hashes recorded in the JSON:**
  - corpus 6583b1b2…, evidence 22af410f…, cache manifest 11b4c757…, freeze 302f6bbb…;
  - the 9 reference FASTAs and 9 interval manifests.
- **Real evidence.** All 28 (species, source) c0 provenance files were matched by sha256 to pronghorn
  `$PREP/c0/<species>_<source>_*/out*/…c0.db.PROVENANCE.txt` (28/28).
  - Each JSON entry lists the alignment inputs (SRA run IDs for ONT/PacBio).
  - Example molecule counts: Athaliana 118,668,111 (ONT 117,749,795), Osativa 167,957,541.

## Not established

- The meaning of `binding.evlabel = "absent"`.
- The large files (corpus, evidence DB, genomes) were not re-hashed here; their hashes come from the verify record.

## Rebuild

Re-copy the inputs listed in the script docstring (read-only `cat` and `sha256sum`), then:

```
python3 make_a2_run_data_manifest.py <dir> A2_RUN_DATA_MANIFEST.json
```

The script fails closed in four cases:
- B6 and C2 configs differ beyond `arm`;
- the run binding differs from the verify record;
- a c0 provenance file does not match exactly one pronghorn file;
- a copied file's hash changed.
