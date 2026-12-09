## BUSCO & OMArk Proteome Comparison

- BUSCO lineage: `eudicots_odb10` | OMArk DB: `/data/sda1/wyim/data/Deschampsia/omamerdb/LUCA.h5` (taxid: `3702`)

### BUSCO Completeness
| Arm | Primary Genes | C% (cnt) | S% | D% | F% | M% | n |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ref` | 4128 | 16.6% (386) | 15.9% | 0.7% | 0.3% | 83.1% | 2326 |
| `transgenic_v2` | 3755 | 16.4% (382) | 15.7% | 0.7% | 0.3% | 83.2% | 2326 |
| `helixer` | 4186 | 16.5% (383) | 15.8% | 0.7% | 0.5% | 83.0% | 2326 |

### OMArk Quality & Conserved HOGs
| Arm | Proteins | Conserved HOG S% / D%(U%) / M% | Consistent A% (Partial / Frag) | Inconsistent I% | Contamination C% | Unknown U% |
|---|---:|---|---:|---:|---:|---:|
| `ref` | 4128 | 15.47% / 0.79%(0.12%) / 83.74% | 94.28% (2.57% / 0.80%) | 0.44% | 0.00% | 5.28% |
| `transgenic_v2` | 3755 | 17.10% / 0.72%(0.14%) / 82.17% | 98.62% (1.84% / 1.57%) | 0.24% | 0.00% | 1.15% |
| `helixer` | 4186 | 17.31% / 0.88%(0.24%) / 81.80% | 94.39% (3.30% / 2.41%) | 0.48% | 0.00% | 5.14% |

- **Delta (`transgenic_v2 - helixer`):** `{"busco": {"complete_pct": -0.1, "single_pct": -0.1, "duplicated_pct": 0.0, "fragmented_pct": -0.2, "missing_pct": 0.2}, "omark": {"hog_single_pct": -0.21, "hog_dup_pct": -0.16, "hog_missing_pct": 0.37, "consistent_pct": 4.23, "consistent_frag_pct": -0.84, "contamination_pct": 0.0, "unknown_pct": -3.99}}`
- **Delta (`transgenic_v2 - ref`):** `{"busco": {"complete_pct": -0.2, "single_pct": -0.2, "duplicated_pct": 0.0, "fragmented_pct": 0.0, "missing_pct": 0.1}, "omark": {"hog_single_pct": 1.63, "hog_dup_pct": -0.07, "hog_missing_pct": -1.57, "consistent_pct": 4.34, "consistent_frag_pct": 0.77, "contamination_pct": 0.0, "unknown_pct": -4.13}}`
