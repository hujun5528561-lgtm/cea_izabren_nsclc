# Value-Based Pricing of Izalontamab Brengitecan in Post–Third-Generation EGFR-TKI Non-Small-Cell Lung Cancer in China: A Cost-Utility Analysis With Survival Uncertainty

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB.svg)](requirements.lock)
[![R 4.6](https://img.shields.io/badge/R-4.4%2B%20Cross--Validation-276DC3.svg)](scripts/validate_in_r.R)

**Authors:** Jun Hu\* (ORCID: [0009-0006-8789-081X](https://orcid.org/0009-0006-8789-081X)), Meng Wu  
**Affiliation:** Department of Pharmacy (Clinical Pharmacy), The No.1 People's Hospital of Pinghu, Pinghu, Zhejiang Province, China  
**Correspondence:** Jun Hu (hujun5528561@gmail.com)  

---

## Overview

This repository contains the reproducible modeling code, reconstructed survival data, verified cost/utility inputs, automated audit tests, and cross-platform R validation scripts accompanying our pharmacoeconomic evaluation of **izalontamab brengitecan (iza-bren; BL-B01D1; Yizekang®)** versus platinum–pemetrexed chemotherapy for *EGFR*-mutated advanced non-squamous NSCLC after third-generation EGFR-TKI progression (**PANKU-Lung01**, Hong et al., *The Lancet* 2026;408(10569):2212–2223; https://doi.org/10.1016/S0140-6736(26)02026-X).

- **Methodological Standard:** *China Guideline for Pharmacoeconomic Evaluations (2nd version, 2026; Group Standard `T/CPHARMA 005-2026`, effective October 23, 2026)* — 4.5%/year discount rate; primary WTP benchmark of **2× China 2025 GDP per capita (CNY 199,330/QALY)** flanked by **1× GDP (CNY 99,665)** and **3× GDP (CNY 298,995)** ([Compliance Matrix](manuscript/Guideline_Compliance_TCPHARMA_005_2026.md)).
- **Reporting Standard:** **CHEERS 2022** ([28-Item Checklist](manuscript/CHEERS_2022_Checklist.md)).
- **Official Drug Price Verification:** Iza-bren's listed procurement price (**CNY 6,920 per 120 mg vial**) was verified directly from the Zhejiang Healthcare Security Bureau Official Procurement Platform (`med.ybj.zj.gov.cn`, Product ID `237945`, verified November 27, 2026; watermark-redacted screenshot archived in [`price_evidence_zj_official_redacted.png`](price_evidence_zj_official_redacted.png)).

---

## Repository Contents

```text
cea_izabren_nsclc/
├── data/                                        # Reconstructed KM/IPD & verified 2026 CNY model inputs
│   ├── parameters.csv                           # 30-row primary model parameter table with source traceability (eTable 4)
│   ├── subsequent_therapy.csv                   # Non-mutually-exclusive Table S5 post-progression courses
│   ├── ae_parameters.csv                        # Grade ≥3 TRAE incidence, 2026 CNY costs & disutilities
│   ├── km_*.csv                                 # Vector-digitized PANKU-Lung01 KM coordinates (PFS & OS)
│   └── ipd_*.csv                                # Reconstructed Guyot pseudo-IPD (PFS & OS)
├── scripts/
│   ├── psm_model.py                             # Primary 3-state PSM, 28 survival fits, OWSA, 35 scenarios, 10k PSA, 3×3 matrix
│   ├── advanced_methods.py                      # BIC-BMA/AIC-MA, 2× & 3× GDP EVPI/EVPPI, final-OS EVSI, widened-SE PSA, vial module
│   ├── policy_regime_and_vial_scale.py          # 2D decision-uncertainty regime map & per-patient 40 mg vial savings scale
│   ├── uc_robustness.py                         # Analytic utility floor, 4 PD costing architectures & endpoint-family robustness (eTable 14)
│   ├── validate_in_r.R                          # Independent R cross-platform validation (flexsurv, survival, voi, mgcv, earth)
│   ├── extract_km_from_pdf.py                   # Vector KM extraction & Guyot IPD reconstruction (reads evidence/*.pdf)
│   └── parse_zj_prices.py                       # Provincial listed drug-price summarization
├── tests/
│   └── test_psm_audit.py                        # Automated 14-test verification suite (state conservation, integrals, EVSI, ICER lock)
├── manuscript/
│   ├── CHEERS_2022_Checklist.md                 # CHEERS 2022 reporting checklist (eTable 12)
│   └── Guideline_Compliance_TCPHARMA_005_2026.md # Clause-verified T/CPHARMA 005-2026 compliance matrix (eTable 13)
├── notebooks/
│   └── CEA_Izabren_NSCLC_Colab.ipynb            # End-to-end Google Colab reproduction notebook
├── price_evidence_zj_official_redacted.png      # Redacted Zhejiang NHSA official procurement portal verification
├── requirements.txt                             # Direct Python dependencies
├── requirements.lock                            # Minimal pinned Python dependency lockfile (18 packages)
└── LICENSE                                      # MIT License
```

**Local working directories (excluded via `.gitignore` from the public repository):**
`evidence/` (copyrighted primary trial PDFs and the `T/CPHARMA 005-2026` standard text), `outputs/` (generated CSV tables and 600-DPI PNG figures), and `submission_package*/` (formatted manuscript/ESM bundles).

*Note: Generated result tables and 600-DPI figures (`outputs/`) are excluded from version control to keep the repository lightweight and are regenerated automatically in about 3 minutes by running the commands below. Copyrighted primary trial PDFs and the paywalled guideline PDF are not redistributed; `extract_km_from_pdf.py` reads them from `evidence/` when present.*

---

## Quick Reproduction

### 1. Install Python Dependencies
```bash
pip install -r requirements.lock
```

### 2. Run Full Modeling Pipeline & Automated Tests
```bash
python scripts/parse_zj_prices.py               # optional: rebuild the provincial price summary from the raw schedule
python scripts/extract_km_from_pdf.py           # optional: rebuild KM/IPD from evidence/*.pdf (overwrites data/)
python scripts/psm_model.py
python scripts/advanced_methods.py
python scripts/policy_regime_and_vial_scale.py
python scripts/uc_robustness.py
python tests/test_psm_audit.py -v
```
All tables (`outputs/*.csv`, including `robustness_*.csv` supporting eTable 14) and 600-DPI publication figures (`outputs/fig0_*.png` through `outputs/fig8_*.png`) will be generated automatically, and all **14/14 unit tests** should pass.

> The two optional steps are only needed when the raw price schedule or the source PDFs change; the committed `data/` files are the validated outputs of those steps.

### 3. Optional Cross-Platform R Validation
Requires R (≥4.4) with `survival`, `flexsurv`, `voi`, `mgcv`, and `earth`:
```bash
Rscript scripts/validate_in_r.R
```
Generates `outputs/r_cross_validation_*.csv` (including 28 survival fits, Cox PH checks, both 2× GDP and 3× GDP 5-group EVPPI validations, and the Final-260 EVSI check).

---

## Outputs & Versioning

- **Generated Results:** All model result tables (`outputs/*.csv`) and 600-DPI publication figures (`outputs/fig0_*.png` through `outputs/fig8_*.png`) are generated locally from the source code above; please refer to the accompanying manuscript for full analytical results and interpretation.
- **Archived Submission Codebase:** Archives the complete modeling code, reconstructed KM/IPD survival inputs, provenance-annotated Nov/Oct 2026 CNY parameter tables (reflecting NMPA-approved commercial package insert `S20260049` prepared dose `2.75 mg/kg` = nominal `2.5 mg/kg` + 10% compensation), robustness analysis (`scripts/uc_robustness.py`), automated 14-test audit suite, and cross-platform R validation scripts (`ICER = CNY 722,211/QALY`; 35 deterministic scenarios, incl. nominal `2.5 mg/kg` sensitivity `CNY 660,916/QALY`).
- **Runtime Environment:** Python 3.13 (pinned in [`requirements.lock`](requirements.lock)) and R ≥ 4.4 (`survival`, `flexsurv`, `voi`, `mgcv`, `earth`) for optional cross-platform validation.

---

## License

Released under the [MIT License](LICENSE).
