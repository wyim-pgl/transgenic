## BUSCO & OMArk Proteome Comparison

- BUSCO lineage: `eudicots_odb10` | OMArk DB: `/data/sda1/wyim/data/Deschampsia/omamerdb/LUCA.h5` (taxid: `3702`)

### BUSCO Completeness
| Arm | Primary Genes | C% (cnt) | S% | D% | F% | M% | n |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ref` | 4128 | 16.6% (386) | 15.9% | 0.7% | 0.3% | 83.1% | 2326 |
| `transgenic_v2` | 3401 | 11.0% (257) | 10.4% | 0.6% | 1.0% | 88.0% | 2326 |
| `helixer` | 4186 | 16.5% (383) | 15.8% | 0.7% | 0.5% | 83.0% | 2326 |

### OMArk Quality & Conserved HOGs
| Arm | Proteins | Conserved HOG S% / D%(U%) / M% | Consistent A% (Partial / Frag) | Inconsistent I% | Contamination C% | Unknown U% |
|---|---:|---|---:|---:|---:|---:|
| `ref` | 4128 | 15.47% / 0.79%(0.12%) / 83.74% | 94.28% (2.57% / 0.80%) | 0.44% | 0.00% | 5.28% |
| `transgenic_v2` | 3401 | 15.41% / 0.54%(0.19%) / 84.05% | 86.53% (11.76% / 1.91%) | 0.88% | 0.00% | 12.58% |
| `helixer` | 4186 | 17.31% / 0.88%(0.24%) / 81.80% | 94.39% (3.30% / 2.41%) | 0.48% | 0.00% | 5.14% |

- **Delta (`transgenic_v2 - helixer`):** `{"busco": {"complete_pct": -5.5, "single_pct": -5.4, "duplicated_pct": -0.1, "fragmented_pct": 0.5, "missing_pct": 5.0}, "omark": {"hog_single_pct": -1.9, "hog_dup_pct": -0.34, "hog_missing_pct": 2.25, "consistent_pct": -7.86, "consistent_frag_pct": -0.5, "contamination_pct": 0.0, "unknown_pct": 7.44}}`
- **Delta (`transgenic_v2 - ref`):** `{"busco": {"complete_pct": -5.6, "single_pct": -5.5, "duplicated_pct": -0.1, "fragmented_pct": 0.7, "missing_pct": 4.9}, "omark": {"hog_single_pct": -0.06, "hog_dup_pct": -0.25, "hog_missing_pct": 0.31, "consistent_pct": -7.75, "consistent_frag_pct": 1.11, "contamination_pct": 0.0, "unknown_pct": 7.3}}`
