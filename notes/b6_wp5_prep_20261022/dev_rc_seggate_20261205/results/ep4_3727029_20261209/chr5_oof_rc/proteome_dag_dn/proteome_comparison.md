## BUSCO & OMArk Proteome Comparison

- BUSCO lineage: `eudicots_odb10` | OMArk DB: `/data/sda1/wyim/data/Deschampsia/omamerdb/LUCA.h5` (taxid: `3702`)

### BUSCO Completeness
| Arm | Primary Genes | C% (cnt) | S% | D% | F% | M% | n |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ref` | 6318 | 27.6% (641) | 26.7% | 0.9% | 0.5% | 72.0% | 2326 |
| `transgenic_v2` | 5324 | 25.8% (601) | 24.9% | 0.9% | 0.9% | 73.3% | 2326 |
| `helixer` | 6281 | 27.5% (639) | 26.5% | 0.9% | 0.5% | 72.0% | 2326 |

### OMArk Quality & Conserved HOGs
| Arm | Proteins | Conserved HOG S% / D%(U%) / M% | Consistent A% (Partial / Frag) | Inconsistent I% | Contamination C% | Unknown U% |
|---|---:|---|---:|---:|---:|---:|
| `ref` | 6318 | 23.83% / 1.17%(0.14%) / 75.01% | 94.84% (2.06% / 0.52%) | 0.47% | 0.00% | 4.69% |
| `transgenic_v2` | 5324 | 23.93% / 1.00%(0.23%) / 75.07% | 98.59% (2.14% / 1.73%) | 0.39% | 0.00% | 1.01% |
| `helixer` | 6281 | 25.62% / 1.22%(0.27%) / 73.16% | 95.65% (2.88% / 1.70%) | 0.48% | 0.00% | 3.87% |

- **Delta (`transgenic_v2 - helixer`):** `{"busco": {"complete_pct": -1.7, "single_pct": -1.6, "duplicated_pct": 0.0, "fragmented_pct": 0.4, "missing_pct": 1.3}, "omark": {"hog_single_pct": -1.69, "hog_dup_pct": -0.22, "hog_missing_pct": 1.91, "consistent_pct": 2.94, "consistent_frag_pct": 0.03, "contamination_pct": 0.0, "unknown_pct": -2.86}}`
- **Delta (`transgenic_v2 - ref`):** `{"busco": {"complete_pct": -1.8, "single_pct": -1.8, "duplicated_pct": 0.0, "fragmented_pct": 0.4, "missing_pct": 1.3}, "omark": {"hog_single_pct": 0.1, "hog_dup_pct": -0.17, "hog_missing_pct": 0.06, "consistent_pct": 3.75, "consistent_frag_pct": 1.21, "contamination_pct": 0.0, "unknown_pct": -3.68}}`
