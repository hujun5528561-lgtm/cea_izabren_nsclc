# -*- coding: utf-8 -*-
"""
稳健性分解：生成正文 §3.2 / §4 与 Supplementary eTable 14 的三组结构及参数不变性数字。

输出：
  outputs/robustness_utility_sweep.csv     效用取值扫描（含 u=1.0 解析上界）
  outputs/robustness_pd_costing_arch.csv   进展后成本架构对比（4 种）
  outputs/robustness_endpoint_family.csv   单因子端点族分解（OS / PFS 各 7 族）

用法：python scripts/uc_robustness.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import psm_model as pm  # noqa: E402

DATA = "data"
OUT = "outputs"


def load_base():
    bp = {r["param"]: float(r["base"]) for _, r in pd.read_csv(f"{DATA}/parameters.csv").iterrows()}
    ae = pm.compute_ae_totals(pd.read_csv(f"{DATA}/ae_parameters.csv"), include_all_aes=False)
    sub = pm.compute_subsequent_cycle_costs(
        pd.read_csv(f"{DATA}/subsequent_therapy.csv"), discount_rate=bp["discount_rate"]
    )
    models = {}
    for key, km, ipd in [
        ("pfs_iza", "km_pfs_izabren.csv", "ipd_pfs_izabren.csv"),
        ("pfs_che", "km_pfs_chemo.csv", "ipd_pfs_chemo.csv"),
        ("os_iza", "km_os_izabren.csv", "ipd_os_izabren.csv"),
        ("os_che", "km_os_chemo.csv", "ipd_os_chemo.csv"),
    ]:
        _, m, _ = pm.fit_survival_models(pd.read_csv(f"{DATA}/{km}"), key, pd.read_csv(f"{DATA}/{ipd}"))
        models[key] = m
    pf, _ = pm.select_best_joint_family(models["pfs_iza"], models["pfs_che"], "PFS")
    of, _ = pm.select_best_joint_family(models["os_iza"], models["os_che"], "OS")
    base_curves = {
        "pfs_iza": models["pfs_iza"][pf],
        "pfs_che": models["pfs_che"][pf],
        "os_iza": models["os_iza"][of],
        "os_che": models["os_che"][of],
    }
    return bp, ae, sub, models, pf, of, base_curves


def main():
    os.makedirs(OUT, exist_ok=True)
    bp, ae, sub, models, pf, of, base_curves = load_base()
    base = pm.run_psm(bp, base_curves, ae, sub)
    print(f"[BASE] ICER {base['icer']:,.0f} | inc LY {base['inc_ly']:.4f} | inc QALY {base['inc_qaly']:.4f}")

    # --- 1. 效用扫描 ---
    rows = []
    scenarios = [
        ("Base case (Nafees 2017 China TTO)", 0.804, 0.321),
        ("Chouaid 2013 2nd-line EQ-5D (Scenario 11a)", 0.740, 0.590),
        ("Chouaid 2013 overall NSCLC EQ-5D (Scenario 11b)", 0.700, 0.580),
        ("Shen 2018 overall (0.814) / Liao & Kang 2024 [Goeree 2016] PD (0.674) (Scenario 11c)", 0.814, 0.674),
        ("Liao & Kang 2024 [Goeree 2016] (also Long 2025) combined (PFS 0.789 / PD 0.674)", 0.789, 0.674),
        ("PD only set to 0.674 (PFS unchanged)", 0.804, 0.674),
        ("PD approaching PFS (0.800)", 0.804, 0.800),
        ("PD equal to PFS (0.804)", 0.804, 0.804),
        ("Both utilities 1.0 (absolute bound)", 1.000, 1.000),
    ]
    for label, up, ud in scenarios:
        p = dict(bp)
        p["u_pfs"], p["u_pd"] = up, ud
        r = pm.run_psm(p, base_curves, ae, sub)
        rows.append({
            "Scenario": label, "u_pfs": up, "u_pd": ud,
            "Inc_QALYs": round(r["inc_qaly"], 4), "Inc_Cost_CNY": round(r["inc_cost"], 0),
            "ICER_CNY_per_QALY": round(r["icer"], 0),
            "Multiple_of_2xGDP": round(r["icer"] / 199330.0, 2),
        })
    util_df = pd.DataFrame(rows)
    # 解析下界：增量成本 / 增量生命年（效用=1 时 ICER 的极限）
    analytic_floor = base["inc_cost"] / base["inc_ly"]
    util_df.loc[len(util_df)] = {
        "Scenario": "Analytic floor (inc cost / inc LY)", "u_pfs": np.nan, "u_pd": np.nan,
        "Inc_QALYs": round(base["inc_ly"], 4), "Inc_Cost_CNY": round(base["inc_cost"], 0),
        "ICER_CNY_per_QALY": round(analytic_floor, 0), "Multiple_of_2xGDP": round(analytic_floor / 199330.0, 2),
    }
    util_df.to_csv(f"{OUT}/robustness_utility_sweep.csv", index=False)
    print(f"[UTIL] 解析下界 CNY {analytic_floor:,.0f}/QALY")

    # --- 2. 进展后成本架构 ---
    archs = [
        ("One-off package + continuous BSC (base case)", {}),
        ("Continuous active therapy until death", {"subsequent_mode": "per_cycle_capped", "subsequent_active_cap_cycles": 999}),
        ("Active therapy capped at 12 cycles", {"subsequent_mode": "per_cycle_capped", "subsequent_active_cap_cycles": 12}),
        ("Active therapy capped at 6 cycles (Scenario 3d)", {"subsequent_mode": "per_cycle_capped", "subsequent_active_cap_cycles": 6}),
    ]
    rows = []
    for label, kw in archs:
        r = pm.run_psm(bp, base_curves, ae, sub, **kw)
        rows.append({
            "Architecture": label,
            "Sub_Cost_Iza_CNY": round(r["sub_iza"], 0), "Sub_Cost_Che_CNY": round(r["sub_che"], 0),
            "Inc_Cost_CNY": round(r["inc_cost"], 0), "ICER_CNY_per_QALY": round(r["icer"], 0),
            "Pct_vs_Base": round(100 * (r["icer"] / base["icer"] - 1), 2),
        })
    pd.DataFrame(rows).to_csv(f"{OUT}/robustness_pd_costing_arch.csv", index=False)
    print("[ARCH] 4 种架构已写入")

    # --- 3. 端点族单因子分解 ---
    fams = ["Exponential", "Weibull", "Gamma", "Log-logistic", "Log-normal", "Gompertz", "RP-Spline"]
    rows = []
    for fam in fams:
        cur = {
            "pfs_iza": models["pfs_iza"][pf], "pfs_che": models["pfs_che"][pf],
            "os_iza": models["os_iza"][fam], "os_che": models["os_che"][fam],
        }
        r = pm.run_psm(bp, cur, ae, sub)
        rows.append({
            "Endpoint_Varied": "OS", "Family": fam,
            "Inc_LY": round(r["inc_ly"], 4), "Inc_PFS_LY": round(r["pfs_ly_iza"] - r["pfs_ly_che"], 4),
            "Inc_QALYs": round(r["inc_qaly"], 4), "Inc_Cost_CNY": round(r["inc_cost"], 0),
            "ICER_CNY_per_QALY": round(r["icer"], 0),
        })
    for fam in fams:
        cur = {
            "pfs_iza": models["pfs_iza"][fam], "pfs_che": models["pfs_che"][fam],
            "os_iza": models["os_iza"][of], "os_che": models["os_che"][of],
        }
        r = pm.run_psm(bp, cur, ae, sub)
        rows.append({
            "Endpoint_Varied": "PFS", "Family": fam,
            "Inc_LY": round(r["inc_ly"], 4), "Inc_PFS_LY": round(r["pfs_ly_iza"] - r["pfs_ly_che"], 4),
            "Inc_QALYs": round(r["inc_qaly"], 4), "Inc_Cost_CNY": round(r["inc_cost"], 0),
            "ICER_CNY_per_QALY": round(r["icer"], 0),
        })
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/robustness_endpoint_family.csv", index=False)
    for ep in ("OS", "PFS"):
        s = df[df.Endpoint_Varied == ep]["ICER_CNY_per_QALY"]
        print(f"[{ep}] ICER {s.min():,.0f}–{s.max():,.0f}  跨度 {100*(s.max()/s.min()-1):.0f}%")


if __name__ == "__main__":
    main()
