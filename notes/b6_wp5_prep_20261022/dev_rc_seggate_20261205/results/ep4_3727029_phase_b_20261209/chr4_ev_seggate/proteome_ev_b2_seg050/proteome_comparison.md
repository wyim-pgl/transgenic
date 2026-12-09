## BUSCO & OMArk Proteome Comparison

- BUSCO lineage: `eudicots_odb10` | OMArk DB: `/data/sda1/wyim/data/Deschampsia/omamerdb/LUCA.h5` (taxid: `3702`)

### BUSCO Completeness
| Arm | Primary Genes | C% (cnt) | S% | D% | F% | M% | n |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ref` | 4128 | 16.6% (386) | 15.9% | 0.7% | 0.3% | 83.1% | 2326 |
| `transgenic_v2` | 3343 | 11.6% (269) | 11.1% | 0.5% | 1.1% | 87.4% | 2326 |
| `helixer` | 4186 | 16.5% (383) | 15.8% | 0.7% | 0.5% | 83.0% | 2326 |

### OMArk Quality & Conserved HOGs
| Arm | Proteins | Conserved HOG S% / D%(U%) / M% | Consistent A% (Partial / Frag) | Inconsistent I% | Contamination C% | Unknown U% |
|---|---:|---|---:|---:|---:|---:|
| `ref` | 4128 | 15.47% / 0.79%(0.12%) / 83.74% | 94.28% (2.57% / 0.80%) | 0.44% | 0.00% | 5.28% |
| `transgenic_v2` | 3343 | 15.03% / 0.62%(0.25%) / 84.36% | 88.78% (6.94% / 2.57%) | 0.54% | 0.00% | 10.68% |
| `helixer` | 4186 | 17.31% / 0.88%(0.24%) / 81.80% | 94.39% (3.30% / 2.41%) | 0.48% | 0.00% | 5.14% |

- **Delta (`transgenic_v2 - helixer`):** `{"busco": {"complete_pct": -4.9, "single_pct": -4.7, "duplicated_pct": -0.2, "fragmented_pct": 0.6, "missing_pct": 4.4}, "omark": {"hog_single_pct": -2.28, "hog_dup_pct": -0.26, "hog_missing_pct": 2.56, "consistent_pct": -5.61, "consistent_frag_pct": 0.16, "contamination_pct": 0.0, "unknown_pct": 5.54}}`
- **Delta (`transgenic_v2 - ref`):** `{"busco": {"complete_pct": -5.0, "single_pct": -4.8, "duplicated_pct": -0.2, "fragmented_pct": 0.8, "missing_pct": 4.3}, "omark": {"hog_single_pct": -0.44, "hog_dup_pct": -0.17, "hog_missing_pct": 0.62, "consistent_pct": -5.5, "consistent_frag_pct": 1.77, "contamination_pct": 0.0, "unknown_pct": 5.4}}`
