# -*- coding: utf-8 -*-
"""
Independent Automated Audit & Verification Suite for `cea_izabren_nsclc`.
Prerequisite: run the full modeling pipeline first (`scripts/psm_model.py`,
`scripts/advanced_methods.py`, `scripts/policy_regime_and_vial_scale.py`,
`scripts/uc_robustness.py`) so all required files in `outputs/` are generated.
Compatible with both built-in `unittest` and `pytest`:
  python -m unittest tests/test_psm_audit.py -v
  pytest tests/test_psm_audit.py -v
"""

import os
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(PROJECT_DIR, "scripts")
DATA_DIR = os.path.join(PROJECT_DIR, "data")
OUT_DIR = os.path.join(PROJECT_DIR, "outputs")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import psm_model
import advanced_methods


class TestPsmAuditV6(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.param_df = pd.read_csv(os.path.join(DATA_DIR, "parameters.csv"))
        cls.base_params = {row["param"]: float(row["base"]) for _, row in cls.param_df.iterrows()}
        cls.ae_df = pd.read_csv(os.path.join(DATA_DIR, "ae_parameters.csv"))
        cls.sub_df = pd.read_csv(os.path.join(DATA_DIR, "subsequent_therapy.csv"))
        cls.ae_totals = psm_model.compute_ae_totals(cls.ae_df, include_all_aes=False)
        cls.sub_costs = psm_model.compute_subsequent_cycle_costs(cls.sub_df, discount_rate=cls.base_params["discount_rate"])

        cls.km_raw = {}
        cls.all_models = {}
        for key, km_f, ipd_f in [
            ("pfs_iza", "km_pfs_izabren.csv", "ipd_pfs_izabren.csv"),
            ("pfs_che", "km_pfs_chemo.csv", "ipd_pfs_chemo.csv"),
            ("os_iza", "km_os_izabren.csv", "ipd_os_izabren.csv"),
            ("os_che", "km_os_chemo.csv", "ipd_os_chemo.csv"),
        ]:
            km_df = pd.read_csv(os.path.join(DATA_DIR, km_f))
            ipd_df = pd.read_csv(os.path.join(DATA_DIR, ipd_f))
            cls.km_raw[key] = km_df
            _, mods, _ = psm_model.fit_survival_models(km_df, key, ipd_df)
            cls.all_models[key] = mods

        pfs_fam, _ = psm_model.select_best_joint_family(cls.all_models["pfs_iza"], cls.all_models["pfs_che"], "PFS")
        os_fam, _ = psm_model.select_best_joint_family(cls.all_models["os_iza"], cls.all_models["os_che"], "OS")
        cls.curves = {
            "pfs_iza": cls.all_models["pfs_iza"][pfs_fam],
            "pfs_che": cls.all_models["pfs_che"][pfs_fam],
            "os_iza": cls.all_models["os_iza"][os_fam],
            "os_che": cls.all_models["os_che"][os_fam],
        }

    def test_01_psm_state_probabilities_and_nonnegativity(self):
        res = psm_model.run_psm(self.base_params, self.curves, self.ae_totals, self.sub_costs)
        for arm in ["iza", "che"]:
            pfs = res[f"pfs_{arm}"]
            os_s = res[f"os_{arm}"]
            pd_s = os_s - pfs
            death = 1.0 - os_s
            self.assertTrue(np.all(pfs >= -1e-12) and np.all(pfs <= 1.0 + 1e-12))
            self.assertTrue(np.all(os_s >= -1e-12) and np.all(os_s <= 1.0 + 1e-12))
            self.assertTrue(np.all(pd_s >= -1e-12))
            self.assertTrue(np.all(pfs <= os_s + 1e-12))
            self.assertTrue(np.allclose(pfs + pd_s + death, 1.0, atol=1e-10))
        self.assertGreater(res["cost_iza"], 0)
        self.assertGreater(res["cost_che"], 0)
        self.assertGreater(res["qaly_iza"], 0)
        self.assertGreater(res["qaly_che"], 0)

    def test_02_base_case_reconciliation_2025_discount_and_single_utility_source(self):
        self.assertAlmostEqual(self.base_params["discount_rate"], 0.045, places=9)
        # Single-source Nafees 2017 China paired utilities (PFS 0.804 / PD 0.321)
        self.assertAlmostEqual(self.base_params["u_pfs"], 0.804, places=6)
        self.assertAlmostEqual(self.base_params["u_pd"], 0.321, places=6)
        res = psm_model.run_psm(self.base_params, self.curves, self.ae_totals, self.sub_costs)
        csv_base = pd.read_csv(os.path.join(OUT_DIR, "base_case_results.csv"))
        iza_row = csv_base[csv_base["Strategy"].str.contains("Iza-bren")].iloc[0]
        che_row = csv_base[csv_base["Strategy"].str.contains("Chemo")].iloc[0]
        self.assertLess(abs(res["cost_iza"] - iza_row["Total_Cost_CNY"]), 0.05)
        self.assertLess(abs(res["cost_che"] - che_row["Total_Cost_CNY"]), 0.05)
        self.assertLess(abs(res["icer"] - iza_row["ICER_CNY_per_QALY"]), 0.5)

    def test_03_cell_1b_and_1c_match_table4_drug_cost_zero_mismatch(self):
        mat = pd.read_csv(os.path.join(OUT_DIR, "structural_matrix.csv"))
        vial = pd.read_csv(os.path.join(OUT_DIR, "innovation3_vial_optimization.csv"))
        c1b = mat[mat["Cell_ID"] == "1B"].iloc[0]
        c1c = mat[mat["Cell_ID"] == "1C"].iloc[0]
        r2 = vial[vial["Category"] == "Real_World_StatusQuo"].iloc[0]
        r6 = vial[vial["Strategy"].str.contains(r"120 mg \+ 40 mg")].iloc[0]
        # Exact single-source-of-truth match on iza-bren drug acquisition cost
        self.assertLess(abs(c1b["Drug_Cost_Iza_CNY"] - r2["Discounted_Drug_Cost_CNY"]), 2.0)
        self.assertLess(abs(c1c["Drug_Cost_Iza_CNY"] - r6["Discounted_Drug_Cost_CNY"]), 2.0)

    def test_04_full_pool_psa_zero_sw_and_monotonic_ceac_and_zero_low_wtp_evpi(self):
        ma = pd.read_csv(os.path.join(OUT_DIR, "innovation1_model_averaging.csv"))
        psa_rows = ma[ma["Quad_NE_Pct"].notna()]
        self.assertGreaterEqual(len(psa_rows), 4)
        for _, r in psa_rows.iterrows():
            self.assertEqual(float(r["Quad_SW_Pct"]), 0.0, f"SW quadrant non-zero in {r['Model_Specification']}")
            self.assertLessEqual(float(r["Prob_CE_1xGDP_Pct"]), float(r["Prob_CE_2xGDP_Pct"]) + 1e-9)
            self.assertLessEqual(float(r["Prob_CE_2xGDP_Pct"]), float(r["Prob_CE_3xGDP_Pct"]) + 1e-9)
        evpi = pd.read_csv(os.path.join(OUT_DIR, "innovation2_evpi_curve.csv"))
        low_wtp = evpi[evpi["WTP_CNY_per_QALY"] <= 150000.0]
        self.assertEqual(float(low_wtp["EVPI_Retail_PerPatient_CNY"].max()), 0.0)

    def test_05_psa_fixed_retail_price_and_utility_order(self):
        rng = np.random.default_rng(2026)
        samples = {row["param"]: psm_model.sample_parameter(row, rng, 5000) for _, row in self.param_df.iterrows()}
        self.assertTrue(np.allclose(samples["izabren_price_per_mg"], self.base_params["izabren_price_per_mg"]))
        p_df_extreme = self.param_df.copy()
        p_df_extreme.loc[p_df_extreme["param"] == "u_pd", "base"] = 0.79
        p_df_extreme.loc[p_df_extreme["param"] == "u_pd", "psa_se"] = 0.08
        psa_small = psm_model.run_psa(
            p_df_extreme, self.base_params, self.curves, self.ae_totals, self.sub_costs, n_sim=60, seed=2026
        )
        self.assertEqual(len(psa_small), 60)
        self.assertTrue(np.all(np.isfinite(psa_small["inc_cost"])))
        self.assertTrue(np.all(np.isfinite(psa_small["inc_qaly"])))

    def test_06_voi_sensitivity_bic_d_rejection_log_and_cox_outputs(self):
        voi_s = pd.read_csv(os.path.join(OUT_DIR, "innovation2_voi_sensitivity.csv"))
        self.assertGreaterEqual(len(voi_s), 16)
        self.assertTrue(any("Cell 1B" in s for s in voi_s["BMA_Pool"].unique()))
        evppi_g = pd.read_csv(os.path.join(OUT_DIR, "innovation2_evppi_groups.csv"))
        self.assertIn("Pop5yr_Discounted_Patients", evppi_g.columns)
        wt_df = pd.read_csv(os.path.join(OUT_DIR, "innovation1_akaike_weights.csv"))
        self.assertIn("BIC_d_Weight_Pct", wt_df.columns)
        rp_log = pd.read_csv(os.path.join(OUT_DIR, "innovation1_rp_rejection_log.csv"))
        # Symmetric rejection sampling across all 7 candidate distributions x 4 curves
        self.assertGreaterEqual(len(rp_log), 20)
        cox = pd.read_csv(os.path.join(OUT_DIR, "ipd_cox_verification.csv"))
        pfs_hr = float(cox[cox["Endpoint"].str.contains("PFS")]["Reconstructed_Unstratified_HR"].iloc[0])
        os_hr = float(cox[cox["Endpoint"].str.contains("OS")]["Reconstructed_Unstratified_HR"].iloc[0])
        self.assertTrue(0.38 <= pfs_hr <= 0.45)
        self.assertTrue(0.62 <= os_hr <= 0.70)

    def test_07_advanced_methods_raises_on_missing_upstream_psa(self):
        orig_dir = advanced_methods.PROJECT_DIR
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                advanced_methods.PROJECT_DIR = tmpdir
                with self.assertRaises(FileNotFoundError):
                    advanced_methods.run_innovation1_model_averaging(
                        self.km_raw, self.all_models, self.curves, self.param_df,
                        self.base_params, self.ae_totals, self.sub_costs, n_sim=10
                    )
        finally:
            advanced_methods.PROJECT_DIR = orig_dir

    def test_08_closed_form_exponential_analytical_integral(self):
        """F-10: Independent closed-form geometric-series analytical verification of discounted LYs & QALYs."""
        lam_pfs_i, lam_os_i = 0.08, 0.03
        lam_pfs_c, lam_os_c = 0.15, 0.05
        exp_curves = {
            "pfs_iza": {"name": "Exponential", "func": psm_model.surv_exponential, "params": np.array([np.log(lam_pfs_i)])},
            "os_iza":  {"name": "Exponential", "func": psm_model.surv_exponential, "params": np.array([np.log(lam_os_i)])},
            "pfs_che": {"name": "Exponential", "func": psm_model.surv_exponential, "params": np.array([np.log(lam_pfs_c)])},
            "os_che":  {"name": "Exponential", "func": psm_model.surv_exponential, "params": np.array([np.log(lam_os_c)])},
        }
        p_test = self.base_params.copy()
        p_test["ae_disutility_multiplier"] = 0.0
        res = psm_model.run_psm(p_test, exp_curves, self.ae_totals, self.sub_costs, horizon_years=10.0, cycle_days=21.0)

        # Closed-form trapezoidal discounted geometric series: sum_{k=0}^N w_k * q^k
        # where q = exp(-lam * dt_m) * (1 + r)^(-dt_y)
        N = int(round(10.0 * 365.25 / 21.0))
        dt_y = 21.0 / 365.25
        dt_m = 21.0 / 30.4375
        r = p_test["discount_rate"]

        def exact_trapz_geom(lam):
            q = np.exp(-lam * dt_m) * ((1.0 + r) ** (-dt_y))
            # 0.5*1 + sum_{k=1}^{N-1} q^k + 0.5*q^N = ((1 - q^(N+1))/(1 - q)) - 0.5 - 0.5*q^N
            return (((1.0 - q ** (N + 1)) / (1.0 - q)) - 0.5 - 0.5 * (q ** N)) * dt_y

        ly_os_i_exact = exact_trapz_geom(lam_os_i)
        ly_pfs_i_exact = exact_trapz_geom(lam_pfs_i)
        ly_os_c_exact = exact_trapz_geom(lam_os_c)
        ly_pfs_c_exact = exact_trapz_geom(lam_pfs_c)
        qaly_i_exact = ly_pfs_i_exact * p_test["u_pfs"] + (ly_os_i_exact - ly_pfs_i_exact) * p_test["u_pd"]

        self.assertAlmostEqual(res["ly_iza"], ly_os_i_exact, places=7)
        self.assertAlmostEqual(res["pfs_ly_iza"], ly_pfs_i_exact, places=7)
        self.assertAlmostEqual(res["ly_che"], ly_os_c_exact, places=7)
        self.assertAlmostEqual(res["qaly_iza"], qaly_i_exact, places=7)

    def test_09_extreme_boundary_guards_and_dominance_flag(self):
        """F-10: Verify negative discount_rate guard, zero utility handling, and Dominated quadrant tagging."""
        p_bad = self.base_params.copy()
        p_bad["discount_rate"] = -1.0
        with self.assertRaises(ValueError):
            psm_model.run_psm(p_bad, self.curves, self.ae_totals, self.sub_costs)

        # Swap arms so iza-bren has lower survival at higher cost -> must flag Dominated
        swapped = {
            "pfs_iza": self.curves["pfs_che"], "os_iza": self.curves["os_che"],
            "pfs_che": self.curves["pfs_iza"], "os_che": self.curves["os_iza"],
        }
        res_dom = psm_model.run_psm(self.base_params, swapped, self.ae_totals, self.sub_costs)
        self.assertLess(res_dom["inc_qaly"], 0.0)
        self.assertEqual(res_dom["dominance_status"], "Dominated")

        # Verify cap_to_median_cycles + no_hcc_on_drug=True counts exact 13.0 cycles (never 13.5)
        p_flat = self.base_params.copy()
        p_flat["discount_rate"] = 0.0
        n_cyc = int(round(10.0 * 365.25 / 21.0)) + 1
        ones = np.ones(n_cyc)
        zeros = np.zeros(n_cyc)
        res_cap = psm_model.run_psm(
            p_flat, self.curves, self.ae_totals, self.sub_costs,
            cap_to_median_cycles=True, no_hcc_on_drug=True,
            precomputed_surv=(ones, zeros, ones, ones, zeros, ones),
        )
        expected_13 = 13.0 * (p_flat["izabren_dose_mg_per_kg_cycle"] * p_flat["patient_weight_kg"]
                              * p_flat["izabren_rdi"] * p_flat["izabren_price_per_mg"])
        self.assertAlmostEqual(res_cap["drug_iza"], expected_13, places=4)

    def test_10_rdi_decomposition_identity_and_psa_reproducibility(self):
        """F-01 & F-10: Verify Table S6/S10 RDI decomposition exact identity (f_delay * f_dose == 0.843) & seed reproducibility."""
        vgrid = psm_model.get_cohort_vial_grid()
        self.assertAlmostEqual(vgrid["f_delay"] * vgrid["f_dose"], 0.843, places=6)
        self.assertAlmostEqual(sum(vgrid["p_levels"]), 1.0, places=9)
        p1 = psm_model.run_psa(self.param_df, self.base_params, self.curves, self.ae_totals, self.sub_costs, n_sim=25, seed=99)
        p2 = psm_model.run_psa(self.param_df, self.base_params, self.curves, self.ae_totals, self.sub_costs, n_sim=25, seed=99)
        self.assertTrue(np.allclose(p1["inc_cost"].to_numpy(), p2["inc_cost"].to_numpy(), atol=1e-12))
        self.assertTrue(np.allclose(p1["inc_qaly"].to_numpy(), p2["inc_qaly"].to_numpy(), atol=1e-12))

    def test_11_cell_1b_rdi_upper_bound_no_clipping_and_monotonicity(self):
        """v6.1 (F-01): Verify dynamic Cell 1B billing strictly increases for RDI > f_dose (0.9091 -> 0.96 -> 1.00)."""
        b_843 = psm_model.compute_dynamic_billed_mg_per_infusion(120.0, 65.0, 0.843, use_full_grid=True)
        b_909 = psm_model.compute_dynamic_billed_mg_per_infusion(120.0, 65.0, 0.9091, use_full_grid=True)
        b_960 = psm_model.compute_dynamic_billed_mg_per_infusion(120.0, 65.0, 0.960, use_full_grid=True)
        b_100 = psm_model.compute_dynamic_billed_mg_per_infusion(120.0, 65.0, 1.000, use_full_grid=True)
        self.assertGreater(b_909, b_843)
        self.assertGreater(b_960, b_909 + 5.0)
        self.assertGreater(b_100, b_960 + 5.0)
        owsa_1b = pd.read_csv(os.path.join(OUT_DIR, "owsa_cell1b_results.csv"))
        rdi_row = owsa_1b[owsa_1b["param"] == "izabren_rdi"].iloc[0]
        self.assertGreater(float(rdi_row["icer_high"]), 1000000.0)

    def test_12_ssot_policy_regime_and_voi_cell1b_consistency(self):
        """v6.1 (F-02): Verify SSOT alignment on wastage labels, BIC regime column, and Cell 1B non-drug cost."""
        pg = pd.read_csv(os.path.join(OUT_DIR, "policy_regime_grid.csv"))
        self.assertIn("BIC_BMA_Economic_Regime", pg.columns)
        pkgs = " | ".join(pg["Packaging_Portfolio"].unique())
        self.assertNotIn("33.1%", pkgs)
        self.assertNotIn("13.3%", pkgs)
        self.assertIn("29.0%", pkgs)
        self.assertIn("11.2%", pkgs)
        mat = pd.read_csv(os.path.join(OUT_DIR, "structural_matrix.csv"))
        r1a = mat[mat["Cell_ID"] == "1A"].iloc[0]
        r1b = mat[mat["Cell_ID"] == "1B"].iloc[0]
        # Subsequent ADC 200+100 mg NHC-2020 cost-optimal factor must make Cell 1B non-drug inc cost lower than Cell 1A
        nd_1a = float(r1a["Inc_Cost_CNY"]) - float(r1a["Drug_Cost_Iza_CNY"])
        nd_1b = float(r1b["Inc_Cost_CNY"]) - float(r1b["Drug_Cost_Iza_CNY"])
        self.assertLess(nd_1b, nd_1a)

    def test_13_v7_non_mutually_exclusive_pd_cpi2026_no_weibull_ttd_and_no_national_bia(self):
        """v7.0 Major Revision closure checks (P0-1 through P0-4, Items 5-9)."""
        # 1) Table S5 non-mutually-exclusive: no artificial 2.58% Other_Cytotoxic_Chemo gap row
        self.assertNotIn("Other_Cytotoxic_Chemo", set(self.sub_df["regimen_category"]))
        # 2) Uncensored Weibull TTD removed
        self.assertFalse(hasattr(psm_model, "fit_weibull_ttd_from_iqr"))
        # 3) NBS Healthcare CPI (2021 annual -> Oct 2026 chain x1.0704) unified non-drug service costs
        self.assertAlmostEqual(self.base_params["admin_cost_per_cycle_iza"], 696.0, places=1)
        self.assertAlmostEqual(self.base_params["admin_cost_per_cycle_che"], 428.0, places=1)
        self.assertAlmostEqual(self.base_params["followup_cost_per_cycle"], 1017.0, places=1)
        self.assertAlmostEqual(self.base_params["terminal_care_cost"], 19802.0, places=1)
        # 3b) Nafees 2017 Table 2 & 4 primary PDF verified: actual China n = 76 (75 planned/country)
        u_row = self.param_df[self.param_df["param"] == "u_pfs"].iloc[0]
        self.assertIn("76", str(u_row["source_table"]))
        self.assertIn("75", str(u_row["source_table"]))
        self.assertNotIn("paywalled", str(u_row["conversion"]).lower())
        self.assertNotIn("unverified", str(u_row["conversion"]).lower())
        # 4) Rejection log includes pre/post S(10y) shift diagnostics
        rej = pd.read_csv(os.path.join(OUT_DIR, "innovation1_rp_rejection_log.csv"))
        self.assertIn("Unconstrained_Mean_S10", rej.columns)
        self.assertIn("AbsShift_Mean_S10", rej.columns)
        # 5) Per-patient vial savings scale only (no national billion-CNY BIA file/columns)
        self.assertFalse(os.path.exists(os.path.join(OUT_DIR, "vial_national_savings_scale.csv")))
        vp = pd.read_csv(os.path.join(OUT_DIR, "vial_per_patient_savings_scale.csv"))
        self.assertFalse(any("BillionCNY" in c for c in vp.columns))
        # 6) 95UI column naming & T/CPHARMA 005-2026 2x GDP primary threshold alignment
        ma = pd.read_csv(os.path.join(OUT_DIR, "innovation1_model_averaging.csv"))
        self.assertIn("PSA_ICER_95UI_Low", ma.columns)
        self.assertNotIn("PSA_ICER_95CrI_Low", ma.columns)
        self.assertIn("Max_Vial_2xGDP_CNY", ma.columns)
        wtp_s = pd.read_csv(os.path.join(OUT_DIR, "wtp_threshold_summary.csv"))
        self.assertIn("2x_GDP", set(wtp_s["WTP_Label"]))

    def test_14_v72_evsi_monotonicity_wide_psa_official_price_and_golden_lock(self):
        """v7.3 (P0.1 CPI x1.0704 Golden ICER lock, P0.2 Weight/Dist sensitivity, P0.5 Strong-2015 conditional EVSI incl. Final-260)."""
        # 1) Golden base-case ICER lock (+/- 1 CNY tolerance under NMPA label 2.75 mg/kg + x1.0704 CPI 2021->Oct 2026)
        res = psm_model.run_psm(self.base_params, self.curves, self.ae_totals, self.sub_costs)
        self.assertLess(abs(res["icer"] - 722211.44), 1.0)
        # 2) Official ZJ NHSA price status & redacted evidence image present
        p_row = self.param_df[self.param_df["param"] == "izabren_price_per_mg"].iloc[0]
        self.assertIn("ZJ_NHSA_Official", str(p_row["status"]))
        self.assertTrue(os.path.exists(os.path.join(PROJECT_DIR, "price_evidence_zj_official_redacted.png")))
        # 3) EVSI monotonicity (50% <= 60% <= Final260 <= 70% <= OS EVPPI <= EVPI) at both 2x & 3x GDP boundaries
        evsi = pd.read_csv(os.path.join(OUT_DIR, "innovation2_evsi_final_os.csv"))
        self.assertEqual(len(evsi), 8)
        for bnd, grp in evsi.groupby("Decision_Boundary"):
            vals = grp.sort_values("Additional_OS_Events")["EVSI_PerPatient_CNY"].to_numpy()
            os_evppi = float(grp["OS_EVPPI_PerPatient_CNY"].iloc[0])
            evpi_tot = float(grp["EVPI_PerPatient_CNY"].iloc[0])
            self.assertTrue(vals[0] >= 0.0 and vals[0] <= vals[1] + 1e-6 and vals[1] <= vals[2] + 1e-6 and vals[2] <= vals[3] + 1e-6)
            self.assertLessEqual(vals[3], os_evppi + 1e-6)
            self.assertLessEqual(os_evppi, evpi_tot + 1e-6)
        # 4) Body weight & distribution-form sensitivity rows present in innovation3
        in3 = pd.read_csv(os.path.join(OUT_DIR, "innovation3_vial_optimization.csv"))
        self.assertEqual(int((in3["Category"] == "Sensitivity_WeightDist").sum()), 4)
        # 5) Wide-SE PSA confirms 0% retail CE and OS EVPPI dominance
        wpsa = pd.read_csv(os.path.join(OUT_DIR, "psa_wide_se_sensitivity.csv"))
        self.assertEqual(len(wpsa), 2)
        self.assertTrue(np.all(wpsa["Retail_ProbCE_2xGDP_Pct"] == 0.0))
        self.assertTrue(np.all(wpsa["Retail_ProbCE_3xGDP_Pct"] == 0.0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
