## BUSCO & OMArk Proteome Comparison

- BUSCO lineage: `eudicots_odb10` | OMArk DB: `/data/sda1/wyim/data/Deschampsia/omamerdb/LUCA.h5` (taxid: `3702`)

### BUSCO Completeness
| Arm | Primary Genes | C% (cnt) | S% | D% | F% | M% | n |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ref` | 4128 | 16.6% (386) | 15.9% | 0.7% | 0.3% | 83.1% | 2326 |
| `transgenic_v2` | 3486 | 15.6% (363) | 15.0% | 0.6% | 0.6% | 83.8% | 2326 |
| `helixer` | 4186 | 16.5% (383) | 15.8% | 0.7% | 0.5% | 83.0% | 2326 |

### OMArk Quality & Conserved HOGs
| Arm | Proteins | Conserved HOG S% / D%(U%) / M% | Consistent A% (Partial / Frag) | Inconsistent I% | Contamination C% | Unknown U% |
|---|---:|---|---:|---:|---:|---:|
| `ref` | 4128 | 15.47% / 0.79%(0.12%) / 83.74% | 94.28% (2.57% / 0.80%) | 0.44% | 0.00% | 5.28% |
| `transgenic_v2` | 3486 | 16.34% / 0.65%(0.13%) / 83.01% | 98.71% (2.32% / 1.55%) | 0.23% | 0.00% | 1.06% |
| `helixer` | 4186 | 17.31% / 0.88%(0.24%) / 81.80% | 94.39% (3.30% / 2.41%) | 0.48% | 0.00% | 5.14% |

- **Delta (`transgenic_v2 - helixer`):** `{"busco": {"complete_pct": -0.9, "single_pct": -0.8, "duplicated_pct": -0.1, "fragmented_pct": 0.1, "missing_pct": 0.8}, "omark": {"hog_single_pct": -0.97, "hog_dup_pct": -0.23, "hog_missing_pct": 1.21, "consistent_pct": 4.32, "consistent_frag_pct": -0.86, "contamination_pct": 0.0, "unknown_pct": -4.08}}`
- **Delta (`transgenic_v2 - ref`):** `{"busco": {"complete_pct": -1.0, "single_pct": -0.9, "duplicated_pct": -0.1, "fragmented_pct": 0.3, "missing_pct": 0.7}, "omark": {"hog_single_pct": 0.87, "hog_dup_pct": -0.14, "hog_missing_pct": -0.73, "consistent_pct": 4.43, "consistent_frag_pct": 0.75, "contamination_pct": 0.0, "unknown_pct": -4.22}}`
