# -*- coding: utf-8 -*-
"""
Price-Agnostic Policy Tools for Pre-Reimbursement HTA (v5.2):
  1. Zero-Guessed-Price National 5-Year Vial-Wastage & 40 mg Dual-Vial Savings Scale
     (Physical vial units avoided, linear elasticity per CNY 1,000/vial, and model-internal
      break-even price anchors — no assumed NRDL negotiated price).
  2. Two-Panel 2D Value-Based Pricing & Decision-Uncertainty Regime Map
     (Hypothetical 120 mg Vial Price x China WTP Threshold, contrasting Current 120 mg
      Single-Use Vial vs 120 + 40 mg Dual-Vial Portfolio under Full-Pool AIC-BMA & BIC-BMA
      10,000-iteration structural+parameter PSA).

Outputs:
  - outputs/vial_national_savings_scale.csv
  - outputs/policy_regime_grid.csv
  - outputs/fig8_policy_regime_map.png
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from psm_model import (
    fit_survival_models,
    select_best_joint_family,
    compute_ae_totals,
    compute_subsequent_cycle_costs,
)
from advanced_methods import run_innovation1_model_averaging

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def build_per_patient_vial_savings_scale(data_dir: str, out_dir: str):
    """
    v7.0 (Option A — No National Budget Impact Extrapolation):
    Compute exploratory per-patient price-agnostic vial-wastage & 40 mg dual-vial savings scale:
      - Reads retail_vial dynamically from data/parameters.csv (SSOT)
      - Exact physical discarded vials avoided per patient (from Table 4 / Cell 1B & 1C exploratory scenarios)
      - Linear per-patient unit-price elasticity per CNY 1,000/vial (valid for any hypothetical vial price)
      - Conditional per-patient evaluations at model-internal break-even price anchors (1.94x & 3x GDP)
        and verified commercial ceiling (CNY 6,920/vial).
      - Strictly per-patient only (no 5-year national billion-CNY BIA extrapolation).
    """
    param_df = pd.read_csv(os.path.join(data_dir, "parameters.csv"))
    base_params = {row["param"]: float(row["base"]) for _, row in param_df.iterrows()}
    retail_vial = float(base_params["izabren_price_per_mg"]) * 120.0

    vial_df = pd.read_csv(os.path.join(out_dir, "innovation3_vial_optimization.csv"))
    mat_df = pd.read_csv(os.path.join(out_dir, "structural_matrix.csv"))

    row_120 = vial_df[vial_df["Category"] == "Real_World_StatusQuo"].iloc[0]
    row_40 = vial_df[vial_df["Strategy"].str.contains("120 mg \\+ 40 mg")].iloc[0]
    row_db = vial_df[vial_df["Category"] == "Clinical_DoseBanding"].iloc[0]

    # Exact physical discounted equivalent 120 mg vials per patient (price-invariant!)
    wasted_vials_120 = float(row_120["Wasted_Cost_PerPatient_CNY"]) / retail_vial
    wasted_vials_40 = float(row_40["Wasted_Cost_PerPatient_CNY"]) / retail_vial
    saved_vials_40 = (float(row_120["Discounted_Drug_Cost_CNY"]) - float(row_40["Discounted_Drug_Cost_CNY"])) / retail_vial
    saved_vials_db = (float(row_120["Discounted_Drug_Cost_CNY"]) - float(row_db["Discounted_Drug_Cost_CNY"])) / retail_vial

    cell_1b = mat_df[mat_df["Cell_ID"] == "1B"].iloc[0]
    cell_1c = mat_df[mat_df["Cell_ID"] == "1C"].iloc[0]

    anchors = [
        ("Unit-Price Linear Scale (Per CNY 1,000/vial — Price-Agnostic)", 1000.0, np.nan),
        ("Exploratory Anchor: Cell 1B 2x GDP Primary Value-Based Ceiling", float(cell_1b["Max_Vial_2xGDP_CNY"]), float(cell_1b["Req_Disc_2xGDP_Pct"])),
        ("Exploratory Anchor: Cell 1C 2x GDP Primary Value-Based Ceiling", float(cell_1c["Max_Vial_2xGDP_CNY"]), float(cell_1c["Req_Disc_2xGDP_Pct"])),
        ("Exploratory Anchor: Cell 1B 3x GDP Upper Value-Based Ceiling", float(cell_1b["Max_Vial_3xGDP_CNY"]), float(cell_1b["Req_Disc_3xGDP_Pct"])),
        ("Exploratory Anchor: Cell 1C 3x GDP Upper Value-Based Ceiling", float(cell_1c["Max_Vial_3xGDP_CNY"]), float(cell_1c["Req_Disc_3xGDP_Pct"])),
        ("Verified Commercial Ceiling Reference (Nov 2026)", retail_vial, 0.0),
    ]

    rows = []
    for label, vprice, disc_pct in anchors:
        waste_120_pt = wasted_vials_120 * vprice
        save_40_pt = saved_vials_40 * vprice
        save_db_pt = saved_vials_db * vprice
        rows.append({
            "Price_Anchor": label,
            "Vial_Price_120mg_CNY": round(vprice, 0),
            "Implied_Reduction_vs_Commercial_Pct": round(disc_pct, 1) if pd.notna(disc_pct) else np.nan,
            "Physical_Discarded_Vials_120mg_PerPt": round(wasted_vials_120, 2),
            "Physical_Discarded_Vials_40mg_PerPt": round(wasted_vials_40, 2),
            "Physical_Saved_Vials_40mg_PerPt": round(saved_vials_40, 2),
            "Wasted_120mg_PerPt_CNY": round(waste_120_pt, 0),
            "Net_Saving_40mg_PerPt_CNY": round(save_40_pt, 0),
            "Net_Saving_DoseBand5pct_PerPt_CNY": round(save_db_pt, 0),
        })

    df_scale = pd.DataFrame(rows)
    out_csv = os.path.join(out_dir, "vial_per_patient_savings_scale.csv")
    df_scale.to_csv(out_csv, index=False)
    # Remove legacy national BIA file if present to avoid contradictory outputs
    legacy_csv = os.path.join(out_dir, "vial_national_savings_scale.csv")
    if os.path.exists(legacy_csv):
        os.remove(legacy_csv)
    print("\n=== Exploratory Per-Patient Vial Wastage & 40 mg Savings Scale (No National BIA) ===")
    print(f"  Physical discarded 120 mg eq vials/pt: {wasted_vials_120:.2f} (120 mg) vs {wasted_vials_40:.2f} (120+40 mg)")
    print(f"  Physical net vials saved by 40 mg vial: {saved_vials_40:.2f} eq vials/pt ({saved_vials_40*120:.1f} mg/pt)")
    print(df_scale[[
        "Price_Anchor", "Vial_Price_120mg_CNY", "Wasted_120mg_PerPt_CNY",
        "Net_Saving_40mg_PerPt_CNY", "Net_Saving_DoseBand5pct_PerPt_CNY"
    ]].to_string(index=False))
    return df_scale


def build_policy_regime_map(data_dir: str, out_dir: str, n_psa: int = 10000):
    """
    Build policy-neutral 2D Value-Based Pricing & Decision-Uncertainty Regime Map
    over full hypothetical vial price [CNY 1,000 - CNY 6,920] x WTP [1x - 3x GDP],
    using exact 10,000-iteration Full-Pool AIC-BMA and Full-Pool BIC-BMA PSA draws
    scaled to real-world NHC-2020/Beta-RDI billing (120 mg vs 120+40 mg).
    """
    specs = [
        ("pfs_iza", "km_pfs_izabren.csv", "ipd_pfs_izabren.csv"),
        ("pfs_che", "km_pfs_chemo.csv", "ipd_pfs_chemo.csv"),
        ("os_iza", "km_os_izabren.csv", "ipd_os_izabren.csv"),
        ("os_che", "km_os_chemo.csv", "ipd_os_chemo.csv"),
    ]
    km_raw, all_models = {}, {}
    for key, km_f, ipd_f in specs:
        km_df = pd.read_csv(os.path.join(data_dir, km_f))
        ipd_df = pd.read_csv(os.path.join(data_dir, ipd_f))
        km_raw[key] = km_df
        _, models_k, _ = fit_survival_models(km_df, key, ipd_df)
        all_models[key] = models_k

    pfs_fam, _ = select_best_joint_family(all_models["pfs_iza"], all_models["pfs_che"], "PFS")
    os_fam, _ = select_best_joint_family(all_models["os_iza"], all_models["os_che"], "OS")
    base_curves = {
        "pfs_iza": all_models["pfs_iza"][pfs_fam],
        "pfs_che": all_models["pfs_che"][pfs_fam],
        "os_iza": all_models["os_iza"][os_fam],
        "os_che": all_models["os_che"][os_fam],
    }
    param_df = pd.read_csv(os.path.join(data_dir, "parameters.csv"))
    base_params = {row["param"]: float(row["base"]) for _, row in param_df.iterrows()}
    ae_df = pd.read_csv(os.path.join(data_dir, "ae_parameters.csv"))
    sub_df = pd.read_csv(os.path.join(data_dir, "subsequent_therapy.csv"))
    ae_totals = compute_ae_totals(ae_df, include_all_aes=False)
    sub_costs = compute_subsequent_cycle_costs(sub_df, discount_rate=base_params["discount_rate"])

    _, _, psa_bundle = run_innovation1_model_averaging(
        km_raw, all_models, base_curves, param_df, base_params, ae_totals, sub_costs, n_sim=n_psa, seed=2026
    )

    # v6.1 (F-02 / F-06): Exact SSOT non-drug net delta (includes BOTH iza-bren and chemo subsequent ADC vial rounding)
    # and dynamic wastage labels & WTP thresholds read from data/parameters.csv & Table 4
    mat_df = pd.read_csv(os.path.join(out_dir, "structural_matrix.csv"))
    row_1a = mat_df[mat_df["Cell_ID"] == "1A"].iloc[0]
    row_1b = mat_df[mat_df["Cell_ID"] == "1B"].iloc[0]
    row_1c = mat_df[mat_df["Cell_ID"] == "1C"].iloc[0]
    d_1a = float(row_1a["Drug_Cost_Iza_CNY"])
    d_1b = float(row_1b["Drug_Cost_Iza_CNY"])
    d_1c = float(row_1c["Drug_Cost_Iza_CNY"])
    non_drug_delta = (float(row_1b["Inc_Cost_CNY"]) - d_1b) - (float(row_1a["Inc_Cost_CNY"]) - d_1a)

    mult_120 = d_1b / d_1a  # Exact Cell 1B / Table 4 Row 2 drug billing ratio
    mult_40 = d_1c / d_1a   # Exact Cell 1C / Table 4 Row 6 drug billing ratio
    retail_vial = base_params["izabren_price_per_mg"] * 120.0  # CNY 6,920

    # Dynamic wastage rates from Table 4 (SSOT — zero hardcoded legacy labels)
    vial_df_t = pd.read_csv(os.path.join(out_dir, "innovation3_vial_optimization.csv"))
    w120_pct = float(vial_df_t[vial_df_t["Category"] == "Real_World_StatusQuo"]["Wastage_Rate_Pct"].iloc[0])
    w40_pct = float(vial_df_t[vial_df_t["Strategy"].str.contains(r"120 mg \+ 40 mg")]["Wastage_Rate_Pct"].iloc[0])

    # Extract Full-Pool AIC-BMA and Full-Pool BIC-BMA PSA arrays (adding exact signed non_drug_delta)
    aic_non_drug = (psa_bundle["struct_inc_c_retail"] - psa_bundle["struct_drug_iza"]) + non_drug_delta
    aic_drug = psa_bundle["struct_drug_iza"]
    aic_q = psa_bundle["struct_inc_q"]

    bic_non_drug = (psa_bundle["bic_inc_c_retail"] - psa_bundle["bic_drug_iza"]) + non_drug_delta
    bic_drug = psa_bundle["bic_drug_iza"]
    bic_q = psa_bundle["bic_inc_q"]

    # Dense 2D grid: Vial price CNY 800..6,920 x WTP CNY 80,000..320,000
    prices = np.linspace(800.0, retail_vial, 95)
    wtps = np.linspace(80000.0, 320000.0, 75)

    def eval_grid(non_drug, drug_base, q_arr, vial_mult):
        p_ce = np.zeros((len(wtps), len(prices)))
        evpi = np.zeros((len(wtps), len(prices)))
        for j, pr in enumerate(prices):
            inc_c = non_drug + drug_base * vial_mult * (pr / retail_vial)
            inmb = wtps[:, None] * q_arr[None, :] - inc_c[None, :]
            p_ce[:, j] = np.mean(inmb > 0.0, axis=1)
            evpi[:, j] = np.mean(np.maximum(0.0, inmb), axis=1) - np.maximum(0.0, np.mean(inmb, axis=1))
        return p_ce, evpi

    pce_aic_120, evpi_aic_120 = eval_grid(aic_non_drug, aic_drug, aic_q, mult_120)
    pce_aic_40, evpi_aic_40 = eval_grid(aic_non_drug, aic_drug, aic_q, mult_40)
    pce_bic_120, _ = eval_grid(bic_non_drug, bic_drug, bic_q, mult_120)
    pce_bic_40, _ = eval_grid(bic_non_drug, bic_drug, bic_q, mult_40)

    # Export key grid summary CSV at standard China WTP milestones (T/CPHARMA 005-2026: 1x, 2x Primary, 3x Upper)
    gdp_3x = float(base_params["wtp_per_qaly"])
    gdp_1x = round(gdp_3x / 3.0, 0)
    gdp_2x = round((gdp_3x / 3.0) * 2.0, 0)

    def classify_regime(pce_pct: float):
        if pce_pct >= 80.0:
            return "Likely Cost-Effective (P>=80%)"
        if pce_pct >= 20.0:
            return "Decision-Uncertainty / MEA-Informative (20%<=P<80%)"
        return "Unlikely Cost-Effective (P<20%)"

    grid_rows = []
    for pkg_lbl, vmult in [
        (f"120 mg Single-Use Vial ({w120_pct:.1f}% waste)", mult_120),
        (f"120 + 40 mg Dual-Vial ({w40_pct:.1f}% waste)", mult_40),
    ]:
        for w_lbl, w_val in [
            (f"1x GDP (CNY {gdp_1x:,.0f})", gdp_1x),
            (f"2x GDP Primary (CNY {gdp_2x:,.0f})", gdp_2x),
            (f"3x GDP Upper (CNY {gdp_3x:,.0f})", gdp_3x),
        ]:
            for pr in [1000, 1500, 2000, 2500, 3000, 3500, 4000, 5000, int(round(retail_vial))]:
                ic_a = aic_non_drug + aic_drug * vmult * (pr / retail_vial)
                inmb_a = w_val * aic_q - ic_a
                pce_a = float(np.mean(inmb_a > 0.0) * 100.0)
                evpi_a = float(np.mean(np.maximum(0.0, inmb_a)) - max(0.0, float(np.mean(inmb_a))))
                ic_b = bic_non_drug + bic_drug * vmult * (pr / retail_vial)
                inmb_b = w_val * bic_q - ic_b
                pce_b = float(np.mean(inmb_b > 0.0) * 100.0)
                evpi_b = float(np.mean(np.maximum(0.0, inmb_b)) - max(0.0, float(np.mean(inmb_b))))
                grid_rows.append({
                    "Packaging_Portfolio": pkg_lbl,
                    "WTP_Benchmark": w_lbl,
                    "Hypothetical_120mg_Vial_Price_CNY": pr,
                    "Reduction_vs_Commercial_Pct": round((1.0 - pr / retail_vial) * 100.0, 1),
                    "BIC_BMA_Prob_CE_Pct": round(pce_b, 2),
                    "BIC_BMA_EVPI_CNY_PerPt": round(evpi_b, 1),
                    "BIC_BMA_Economic_Regime": classify_regime(pce_b),
                    "AIC_BMA_Prob_CE_Pct": round(pce_a, 2),
                    "AIC_BMA_EVPI_CNY_PerPt": round(evpi_a, 1),
                    "AIC_BMA_Economic_Regime": classify_regime(pce_a),
                })
    pd.DataFrame(grid_rows).to_csv(os.path.join(out_dir, "policy_regime_grid.csv"), index=False)

    # Helper: find 50% break-even price at 2x Primary & 3x Upper GDP for clean annotation
    idx_3x = int(np.argmin(np.abs(wtps - gdp_3x)))
    idx_2x = int(np.argmin(np.abs(wtps - gdp_2x)))
    p50_120_3x = float(np.interp(0.5, pce_aic_120[idx_3x, ::-1], prices[::-1]))
    p50_40_3x = float(np.interp(0.5, pce_aic_40[idx_3x, ::-1], prices[::-1]))
    p50_bic_120_3x = float(np.interp(0.5, pce_bic_120[idx_3x, ::-1], prices[::-1]))
    p50_bic_40_3x = float(np.interp(0.5, pce_bic_40[idx_3x, ::-1], prices[::-1]))
    p50_bic_120_2x = float(np.interp(0.5, pce_bic_120[idx_2x, ::-1], prices[::-1]))
    p50_bic_40_2x = float(np.interp(0.5, pce_bic_40[idx_2x, ::-1], prices[::-1]))
    print(f"\n=== 2D Regime Map 50% Break-Even Anchors (Exploratory Vial-Billed BMA) ===")
    print(f"  2x GDP Primary (BIC-BMA): 120 mg = CNY {p50_bic_120_2x:.0f} -> 120+40 mg = CNY {p50_bic_40_2x:.0f} (shift +CNY {p50_bic_40_2x - p50_bic_120_2x:.0f}/vial)")
    print(f"  3x GDP Upper   (BIC-BMA): 120 mg = CNY {p50_bic_120_3x:.0f} -> 120+40 mg = CNY {p50_bic_40_3x:.0f} (shift +CNY {p50_bic_40_3x - p50_bic_120_3x:.0f}/vial)")
    print(f"  3x GDP Upper   (AIC-MA) : 120 mg = CNY {p50_120_3x:.0f} -> 120+40 mg = CNY {p50_40_3x:.0f} (shift +CNY {p50_40_3x - p50_120_3x:.0f}/vial)")

    # --- Plot Publication-Grade 2-Panel 2D Policy Regime Map ---
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.6), sharey=True)
    # 3 policy-neutral economic zones: P(CE) < 0.20 | 0.20 <= P(CE) < 0.80 | P(CE) >= 0.80
    cmap_reg = ListedColormap(["#EED8D8", "#F7E1B5", "#C5E4D6"])
    norm_reg = BoundaryNorm([0.0, 0.20, 0.80, 1.01], cmap_reg.N)

    P_mesh, W_mesh = np.meshgrid(prices, wtps / 1000.0)  # WTP in thousands CNY/QALY

    # Also note Cell 1B/1C wastage dynamically from Table 4 so panel titles are 100% auto-synced
    vial_df_t = pd.read_csv(os.path.join(out_dir, "innovation3_vial_optimization.csv"))
    w120_pct = float(vial_df_t[vial_df_t["Category"] == "Real_World_StatusQuo"]["Wastage_Rate_Pct"].iloc[0])
    w40_pct = float(vial_df_t[vial_df_t["Strategy"].str.contains(r"120 mg \+ 40 mg")]["Wastage_Rate_Pct"].iloc[0])

    # Shade background by Primary NICE TSD 21 Uniform-Prior Full-Pool BIC-BMA (and overlay both BIC-BMA & Frequentist AIC-MA 50% ridges)
    panel_specs = [
        (axes[0], pce_bic_120, pce_aic_120, evpi_aic_120,
         f"A. Exploratory 120 mg Single-Use Vial ({w120_pct:.1f}% Scenario Waste)", False),
        (axes[1], pce_bic_40, pce_aic_40, evpi_aic_40,
         f"B. Theoretical 120 + 40 mg Packaging ({w40_pct:.1f}% Scenario Waste)", True),
    ]

    for ax, pce_a, pce_b, evpi_a, title, is_right in panel_specs:
        ax.pcolormesh(P_mesh, W_mesh, pce_a, cmap=cmap_reg, norm=norm_reg, shading="auto", rasterized=True)

        # Crisp contour lines: 20% & 80% zone boundaries, 50% AIC-BMA peak-EVPI ridge, 50% BIC-BMA ridge
        ax.contour(P_mesh, W_mesh, pce_a, levels=[0.20, 0.80], colors="#7A5B2A", linewidths=0.9, linestyles=":")
        ax.contour(P_mesh, W_mesh, pce_a, levels=[0.50], colors="#1B365D", linewidths=2.2, linestyles="-")
        ax.contour(P_mesh, W_mesh, pce_b, levels=[0.50], colors="#5B2C6F", linewidths=1.8, linestyles="--")

        # Horizontal WTP benchmark lines (1x, 2x Primary [T/CPHARMA 005-2026], 3x Upper)
        for y_k, lbl in [(gdp_1x / 1e3, "1× GDP"), (gdp_2x / 1e3, "2× GDP (Primary)"), (gdp_3x / 1e3, "3× GDP (Upper)")]:
            ax.axhline(y_k, color="#333333", linestyle="-.", linewidth=0.85, alpha=0.65)
            ax.text(6820, y_k + 3.5, lbl, ha="right", va="bottom", fontsize=8.0,
                    color="#222222", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.72))

        # Commercial hospital ceiling vertical marker (placed cleanly between 1x and 1.94x GDP)
        ax.axvline(retail_vial, color="#B22222", linestyle="--", linewidth=1.3, alpha=0.85)
        ax.text(retail_vial - 100, 128, "Commercial Ceiling\n(CNY 6,920)", ha="right", va="center",
                fontsize=7.8, color="#8B0000", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#B22222", alpha=0.88, linewidth=0.65))

        # Clear in-zone labels
        ax.text(880, 265, "Likely\nCost-Effective\n(P ≥ 80%)", ha="left", va="center",
                fontsize=7.8, color="#15573E", fontweight="bold")
        ax.text(4950, 152, "Unlikely Cost-Effective\n(P < 20%; EVPI ≈ 0)", ha="center", va="center",
                fontsize=8.3, color="#7A2E2E", fontweight="bold")

        if not is_right:
            ax.annotate("High Decision-Uncertainty Zone\n(20% ≤ P < 80%; Peak EVPI;\nMature OS Informative)",
                        xy=(2100, 240), xytext=(3300, 245),
                        fontsize=7.9, color="#6B4800", fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF8E7", edgecolor="#C49020", linewidth=0.8),
                        arrowprops=dict(arrowstyle="->", color="#6B4800", lw=1.1))
        else:
            # Show faint reference of Panel A's 50% BIC-BMA frontier so the rightward shift is unmistakable
            ax.contour(P_mesh, W_mesh, pce_bic_120, levels=[0.50], colors="#1B365D", linewidths=1.1, linestyles=":", alpha=0.55)
            ax.annotate("", xy=(p50_bic_40_3x, 307), xytext=(p50_bic_120_3x, 307),
                        arrowprops=dict(arrowstyle="->", color="#1B365D", lw=2.0))
            ax.annotate(
                f"Theoretical 40 mg Shift (3× GDP):\n+CNY {p50_bic_40_3x - p50_bic_120_3x:.0f}/vial (BIC-BMA)\n+CNY {p50_40_3x - p50_120_3x:.0f}/vial (AIC-MA)",
                xy=(p50_bic_40_3x + 30, 305), xytext=(3950, 248),
                ha="left", va="center", fontsize=7.8, color="#1B365D", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#1B365D", alpha=0.92, linewidth=0.8),
                arrowprops=dict(arrowstyle="->", color="#1B365D", lw=1.1, connectionstyle="arc3,rad=-0.15"),
            )

        ax.set_xlim(800, 7050)
        ax.set_ylim(80, 320)
        ax.set_xlabel("Hypothetical 120 mg Equivalent Vial Price (CNY)", fontweight="bold")
        ax.set_title(title, fontweight="bold", pad=26)
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)

        # Secondary top x-axis: Implied % Price Reduction vs CNY 6,920 Commercial Ceiling
        ax_top = ax.twiny()
        ax_top.set_xlim(ax.get_xlim())
        disc_ticks = [80, 70, 60, 50, 40, 20, 0]
        price_ticks = [retail_vial * (1.0 - d / 100.0) for d in disc_ticks]
        ax_top.set_xticks(price_ticks)
        ax_top.set_xticklabels([f"−{d}%" if d > 0 else "0%" for d in disc_ticks], fontsize=8.0, color="#444444")
        ax_top.set_xlabel("Equivalent Reduction vs Commercial Ceiling (%)", fontsize=8.5, color="#444444", labelpad=5)

    axes[0].set_ylabel("Willingness-to-Pay Threshold (Thousand CNY per QALY)", fontweight="bold")

    # Unified clean legend below panels
    legend_handles = [
        Patch(facecolor="#C5E4D6", edgecolor="#7A5B2A", label="Likely Cost-Effective (BIC-BMA P(CE) ≥ 80%)"),
        Patch(facecolor="#F7E1B5", edgecolor="#7A5B2A", label="Decision-Uncertainty Zone (20% ≤ P(CE) < 80%; OS-MEA Informative)"),
        Patch(facecolor="#EED8D8", edgecolor="#7A5B2A", label="Unlikely Cost-Effective (BIC-BMA P(CE) < 20%)"),
        Line2D([0], [0], color="#1B365D", lw=2.2, ls="-", label="Full-Pool Uniform-Prior BIC-BMA 50% Break-Even Ridge (Primary; TSD 21)"),
        Line2D([0], [0], color="#5B2C6F", lw=1.8, ls="--", label="Full-Pool Frequentist AIC-MA 50% Break-Even Ridge (Sensitivity)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=True,
               facecolor="white", edgecolor="#CCCCCC", bbox_to_anchor=(0.5, -0.02), fontsize=8.2)

    plt.tight_layout(rect=[0.0, 0.08, 1.0, 0.98])
    out_png = os.path.join(out_dir, "fig8_policy_regime_map.png")
    plt.savefig(out_png, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 2D Policy Regime Map to: {out_png}")


if __name__ == "__main__":
    data_dir = os.path.join(PROJECT_DIR, "data")
    out_dir = os.path.join(PROJECT_DIR, "outputs")
    build_per_patient_vial_savings_scale(data_dir, out_dir)
    build_policy_regime_map(data_dir, out_dir, n_psa=10000)
