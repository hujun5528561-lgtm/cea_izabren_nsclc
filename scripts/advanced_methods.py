# -*- coding: utf-8 -*-
"""
高级方法学创新模块（模型平均、EVPI/EVPPI/EVSI 与药瓶浪费/规格优化微模拟）
Case Study: Izalontamab brengitecan (iza-bren) vs Chemotherapy in PANKU-Lung01 (The Lancet, Oct 26, 2026)

三大核心方法学创新（全部采用最严苛的统计学规范）：
  [创新点 1] AIC 信息准则加权模型平均（Model Averaging / Structural + Parametric 10,000-PSA）
             - 外推期无交叉校验窗口：t >= 12 个月（不误杀忠实拟合 Figure S5A 3–4 月真实早期重叠的 Gamma 与 RP-Spline OS）；
             - 纳入全部临床合理的候选分布族（标准参数池 + RP-Spline 柔性样条全池），输出完整 Akaike 权重表与 BMA 曲线 RMSE 校验；
             - 附带中国国家人口生命表背景死亡率非约束性合理性核验（Non-binding plausibility safeguard，按 Table 1 合并 mITT 基线 60 岁、男 44.08% / 女 55.92%）。
  [创新点 2] 期望完美信息价值（EVPI）与严格“分层原始 MLE 参数”Strong–Oakley–Brennan（2014）分组 EVPPI 回归
             - 直接以各生存分布族的原始 MLE 参数向量（phi_iza, phi_che）按模型结构分层回归 INMB，零模型输出解释变量；
             - 明确声明各组 EVPPI 不可加性，并以单患者与每万名患者为主指标，附中国 5 年适应证人群政策估值。
  [创新点 3] 基于 NHC 2020 成年男性/女性均值 (69.6 / 59.0 kg) 按 PANKU-Lung01 mITT 性别比例 (186/422 男, 236/422 女)
             加权所得研究者衍生均值 (63.67 kg) 及显式设定的个体分布假设（标准差 10.5/9.0 kg、正态/对数正态敏感性）
             与拟合 Beta 真实 RDI 分布（校准至 Table S6 中位 84.3%, IQR 73.5%–96.0%）的药瓶浪费与规格优化精算
             - 显式并列 65.0 kg 固定均值基础参照行、63.67 kg 性别加权均值参照行及标准差/对数正态敏感性行；
             - 主推药企增补 40 mg / 60 mg 小规格；医院 PIVAS 同日拼瓶明确定位为理论节费上界（Theoretical upper bound）。

输出表格（outputs/）：
  - innovation1_akaike_weights.csv
  - innovation1_model_averaging.csv
  - innovation2_evpi_curve.csv
  - innovation2_evppi_groups.csv
  - innovation3_vial_optimization.csv

输出 600 DPI 英文 SCI 图表（outputs/）：
  - fig5_model_averaging_structural_psa.png
  - fig6_evpi_evppi_voi.png
  - fig7_vial_wastage_optimization.png
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.stats import beta as scipy_beta

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from psm_model import (
    fit_survival_models,
    select_best_joint_family,
    compute_ae_totals,
    compute_subsequent_cycle_costs,
    run_psm,
    sample_parameter,
    fit_beta_from_iqr,
    summarize_psa_ispor,
    check_rp_monotone_and_plausible,
    get_cohort_vial_grid,
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.2,
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# =============================================================================
# 模块 1：中国生命表合理性核验（Non-binding Plausibility Safeguard）+ 全池 AIC 模型平均
# =============================================================================
def build_china_bg_survival(t_months: np.ndarray, baseline_age: float = 60.0, prop_male: float = 186.0 / 422.0):
    """
    基于中国第七次人口普查 / WHO GHO 中国年龄-性别特异性年死亡概率（qx），
    结合 PANKU-Lung01 Table 1 合并 mITT 基线特征（中位年龄 60 岁，男 186/422=44.08%，女 236/422=55.92%），
    计算一般人群背景死亡风险率与期望生存曲线（用作外推非约束性合理性核验）。
    """
    age_knots = np.array([55, 60, 65, 70, 75, 80, 85, 90], dtype=float)
    qx_male = np.array([0.0056, 0.0085, 0.0145, 0.0258, 0.0455, 0.0810, 0.1380, 0.2200])
    qx_female = np.array([0.0025, 0.0040, 0.0072, 0.0142, 0.0285, 0.0565, 0.1050, 0.1850])
    qx_mix = prop_male * qx_male + (1.0 - prop_male) * qx_female

    ages = baseline_age + t_months / 12.0
    qx_t = np.interp(ages, age_knots, qx_mix)
    h_monthly = -np.log(np.maximum(1.0 - qx_t, 1e-6)) / 12.0
    dt = np.diff(t_months, prepend=0.0)
    h_step = h_monthly * dt
    h_step[0] = 0.0
    s_bg = np.exp(-np.cumsum(h_step))
    return h_step, s_bg


def apply_bg_mortality_constraint(s_raw: np.ndarray, h_bg_step: np.ndarray):
    """确保外推生存曲线逐周期死亡风险率不低于中国一般人群背景死亡率（Plausibility safeguard）。"""
    s_raw = np.clip(s_raw, 1e-12, 1.0)
    ratios = np.ones_like(s_raw)
    ratios[1:] = np.clip(s_raw[1:] / np.maximum(s_raw[:-1], 1e-12), 1e-12, 1.0)
    h_raw = -np.log(ratios)
    h_adj = np.maximum(h_raw, h_bg_step)
    h_adj[0] = 0.0
    return np.exp(-np.cumsum(h_adj))


def compute_akaike_weights(models_iza: dict, models_che: dict, candidate_names: list, t_months: np.ndarray):
    """
    计算在 10 年临床合理性阈值及外推期（t >= 12 个月）无异常交叉条件下，
    所有合格候选分布族的联合 AIC、BIC(N) 与 BIC(d)（Volinsky & Raftery 2000 事件数惩罚）权重。
    """
    mask_12 = t_months >= 12.0
    valid = []
    for name in candidate_names:
        m_i = models_iza[name]
        m_c = models_che[name]
        s_i = m_i["func"](t_months, m_i["params"])
        s_c = m_c["func"](t_months, m_c["params"])
        no_cross_12 = bool(np.all((s_i - s_c)[mask_12] >= -0.015))
        if m_i["plausible"] and m_c["plausible"] and no_cross_12:
            valid.append((
                name,
                m_i["aic"] + m_c["aic"],
                m_i["bic"] + m_c["bic"],
                m_i["bic_d"] + m_c["bic_d"],
                m_i["s_5y"],
                m_c["s_5y"],
            ))
    aics = np.array([v[1] for v in valid], dtype=float)
    bics = np.array([v[2] for v in valid], dtype=float)
    bic_ds = np.array([v[3] for v in valid], dtype=float)
    delta_aic = aics - np.min(aics)
    delta_bic = bics - np.min(bics)
    delta_bic_d = bic_ds - np.min(bic_ds)
    w_aic = np.exp(-0.5 * delta_aic); w_aic /= np.sum(w_aic)
    w_bic = np.exp(-0.5 * delta_bic); w_bic /= np.sum(w_bic)
    w_bic_d = np.exp(-0.5 * delta_bic_d); w_bic_d /= np.sum(w_bic_d)
    return [
        {
            "name": v[0],
            "joint_aic": round(float(v[1]), 2),
            "joint_bic": round(float(v[2]), 2),
            "joint_bic_d": round(float(v[3]), 2),
            "delta_aic": round(float(da), 2),
            "delta_bic": round(float(db), 2),
            "delta_bic_d": round(float(dbd), 2),
            "weight": float(wa),
            "bic_weight": float(wb),
            "bic_d_weight": float(wbd),
            "surv5y_iza": round(float(v[4]), 4),
            "surv5y_che": round(float(v[5]), 4),
        }
        for v, da, db, dbd, wa, wb, wbd in zip(valid, delta_aic, delta_bic, delta_bic_d, w_aic, w_bic, w_bic_d)
    ]


def eval_bma_rmse_vs_km(km_df: pd.DataFrame, all_models_key: dict, w_list: list):
    """核验 AIC 模型平均曲线对原始 KM 阶梯曲线的拟合优度（RMSE）。"""
    t_km = km_df["time_months"].to_numpy(dtype=float)
    s_km = np.clip(km_df["survival"].to_numpy(dtype=float), 0.0, 1.0)
    s_bma = np.zeros_like(t_km)
    for item in w_list:
        m = all_models_key[item["name"]]
        s_bma += item["weight"] * np.clip(m["func"](t_km, m["params"]), 0.0, 1.0)
    return float(np.sqrt(np.mean((s_km - s_bma) ** 2)))


def run_innovation1_model_averaging(
    km_raw, all_models, base_curves, param_df, base_params, ae_totals, sub_costs, n_sim=10000, seed=2026
):
    """
    运行创新点 1：
      1) 输出标准参数池与全池（标准 + RP-Spline）完整 Akaike 权重表及 BMA 曲线 RMSE 校验；
      2) 验证中国生命表背景死亡率核验是否为非约束性（max|S_raw - S_bg|）；
      3) 执行 10,000 次「结构 + 参数」联合蒙特卡洛 PSA，保存完整原始 MLE 参数矩阵供创新点 2 严格分层 S-O-B EVPPI 使用。
    """
    cycle_days = 21.0
    n_cycles = int(round(10.0 * 365.25 / cycle_days))
    t_months = np.arange(n_cycles + 1, dtype=float) * (cycle_days / 30.4375)
    h_bg_step, s_bg = build_china_bg_survival(t_months, baseline_age=60.0, prop_male=186.0 / 422.0)

    all_cand = ["Exponential", "Weibull", "Gamma", "Log-logistic", "Log-normal", "Gompertz", "RP-Spline"]
    std_cand = ["Exponential", "Weibull", "Gamma", "Log-logistic", "Log-normal", "Gompertz"]

    w_pfs_full = compute_akaike_weights(all_models["pfs_iza"], all_models["pfs_che"], all_cand, t_months)
    w_os_full = compute_akaike_weights(all_models["os_iza"], all_models["os_che"], all_cand, t_months)
    w_pfs_std = compute_akaike_weights(all_models["pfs_iza"], all_models["pfs_che"], std_cand, t_months)
    w_os_std = compute_akaike_weights(all_models["os_iza"], all_models["os_che"], std_cand, t_months)

    # 汇总权重表（供论文 Table / Supplement）
    wt_rows = []
    for pool_lbl, ep_lbl, wlist in [
        ("Full_Pool (Std+RP)", "PFS", w_pfs_full),
        ("Full_Pool (Std+RP)", "OS", w_os_full),
        ("Standard_Pool_Only", "PFS", w_pfs_std),
        ("Standard_Pool_Only", "OS", w_os_std),
    ]:
        for x in wlist:
            wt_rows.append({
                "Pool": pool_lbl,
                "Endpoint": ep_lbl,
                "Distribution": x["name"],
                "Joint_AIC": x["joint_aic"],
                "Delta_AIC": x["delta_aic"],
                "Akaike_Weight_Pct": round(x["weight"] * 100.0, 2),
                "Joint_BIC": x["joint_bic"],
                "Delta_BIC": x["delta_bic"],
                "BIC_Weight_Pct": round(x["bic_weight"] * 100.0, 2),
                "Joint_BIC_d": x["joint_bic_d"],
                "Delta_BIC_d": x["delta_bic_d"],
                "BIC_d_Weight_Pct": round(x["bic_d_weight"] * 100.0, 2),
                "Surv5y_Iza": x["surv5y_iza"],
                "Surv5y_Che": x["surv5y_che"],
            })
    weights_df = pd.DataFrame(wt_rows)

    # BMA 曲线拟合优度（RMSE vs KM）核验
    rmse_bma = {
        "pfs_iza": eval_bma_rmse_vs_km(km_raw["pfs_iza"], all_models["pfs_iza"], w_pfs_full),
        "pfs_che": eval_bma_rmse_vs_km(km_raw["pfs_che"], all_models["pfs_che"], w_pfs_full),
        "os_iza": eval_bma_rmse_vs_km(km_raw["os_iza"], all_models["os_iza"], w_os_full),
        "os_che": eval_bma_rmse_vs_km(km_raw["os_che"], all_models["os_che"], w_os_full),
    }

    print("\n=== [创新点 1] 全池（标准 + RP样条，t>=12m 无交叉）AIC & BIC 模型平均权重 ===")
    print("  PFS 全池 AIC 权重:", ", ".join([f"{x['name']}={x['weight']*100:.1f}%" for x in w_pfs_full]))
    print("  OS  全池 AIC 权重:", ", ".join([f"{x['name']}={x['weight']*100:.1f}%" for x in w_os_full]))
    print("  OS  全池 BIC 权重:", ", ".join([f"{x['name']}={x['bic_weight']*100:.1f}%" for x in w_os_full]))
    print("  OS 标准池 AIC 权重:", ", ".join([f"{x['name']}={x['weight']*100:.1f}%" for x in w_os_std]))
    print("  BMA 平均曲线 RMSE vs KM:", ", ".join([f"{k}={v:.4f}" for k, v in rmse_bma.items()]))

    def eval_weighted_surv(w_list, key_iza, key_che, bg_adjust=True, weight_key="weight"):
        s_i_avg = np.zeros_like(t_months)
        s_c_avg = np.zeros_like(t_months)
        for item in w_list:
            nm, wt = item["name"], item[weight_key]
            si = np.clip(all_models[key_iza][nm]["func"](t_months, all_models[key_iza][nm]["params"]), 0.0, 1.0)
            sc = np.clip(all_models[key_che][nm]["func"](t_months, all_models[key_che][nm]["params"]), 0.0, 1.0)
            if bg_adjust:
                si = apply_bg_mortality_constraint(si, h_bg_step)
                sc = apply_bg_mortality_constraint(sc, h_bg_step)
            s_i_avg += wt * si
            s_c_avg += wt * sc
        return s_i_avg, s_c_avg

    def build_surv_tuple(pfs_i, pfs_c, os_i, os_c):
        pfs_i = np.minimum(pfs_i, os_i)
        pfs_c = np.minimum(pfs_c, os_c)
        return (pfs_i, np.maximum(os_i - pfs_i, 0.0), os_i, pfs_c, np.maximum(os_c - pfs_c, 0.0), os_c)

    # 校验中国生命表背景死亡率是否对基础情景产生约束（非约束性合理性核验）
    os_i_raw = np.clip(base_curves["os_iza"]["func"](t_months, base_curves["os_iza"]["params"]), 0.0, 1.0)
    os_c_raw = np.clip(base_curves["os_che"]["func"](t_months, base_curves["os_che"]["params"]), 0.0, 1.0)
    os_i_bg = apply_bg_mortality_constraint(os_i_raw, h_bg_step)
    os_c_bg = apply_bg_mortality_constraint(os_c_raw, h_bg_step)
    max_bg_diff = float(max(np.max(np.abs(os_i_raw - os_i_bg)), np.max(np.abs(os_c_raw - os_c_bg))))
    print(f"  [Plausibility Check] 中国生命表背景死亡率核验（非约束性）：max|S_raw - S_bg| = {max_bg_diff:.6f}")

    pfs_i_raw = np.clip(base_curves["pfs_iza"]["func"](t_months, base_curves["pfs_iza"]["params"]), 0.0, 1.0)
    pfs_c_raw = np.clip(base_curves["pfs_che"]["func"](t_months, base_curves["pfs_che"]["params"]), 0.0, 1.0)
    base_raw = run_psm(base_params, base_curves, ae_totals, sub_costs)
    base_bg = run_psm(base_params, base_curves, ae_totals, sub_costs,
                      precomputed_surv=build_surv_tuple(pfs_i_raw, pfs_c_raw, os_i_bg, os_c_bg))

    pfs_i_std, pfs_c_std = eval_weighted_surv(w_pfs_std, "pfs_iza", "pfs_che", bg_adjust=True, weight_key="weight")
    os_i_std, os_c_std = eval_weighted_surv(w_os_std, "os_iza", "os_che", bg_adjust=True, weight_key="weight")
    bma_std_res = run_psm(base_params, base_curves, ae_totals, sub_costs,
                          precomputed_surv=build_surv_tuple(pfs_i_std, pfs_c_std, os_i_std, os_c_std))

    pfs_i_full, pfs_c_full = eval_weighted_surv(w_pfs_full, "pfs_iza", "pfs_che", bg_adjust=True, weight_key="weight")
    os_i_full, os_c_full = eval_weighted_surv(w_os_full, "os_iza", "os_che", bg_adjust=True, weight_key="weight")
    bma_full_res = run_psm(base_params, base_curves, ae_totals, sub_costs,
                           precomputed_surv=build_surv_tuple(pfs_i_full, pfs_c_full, os_i_full, os_c_full))

    pfs_i_bic, pfs_c_bic = eval_weighted_surv(w_pfs_full, "pfs_iza", "pfs_che", bg_adjust=True, weight_key="bic_weight")
    os_i_bic, os_c_bic = eval_weighted_surv(w_os_full, "os_iza", "os_che", bg_adjust=True, weight_key="bic_weight")
    bma_bic_res = run_psm(base_params, base_curves, ae_totals, sub_costs,
                          precomputed_surv=build_surv_tuple(pfs_i_bic, pfs_c_bic, os_i_bic, os_c_bic))

    # --- 10,000 次「结构 + 参数」联合蒙特卡洛 PSA（同时完整保存每轮的原始 MLE 参数矩阵！）---
    rng = np.random.default_rng(seed)
    param_samples = {row["param"]: sample_parameter(row, rng, n_sim) for _, row in param_df.iterrows()}
    if "u_pfs" in param_samples and "u_pd" in param_samples:
        param_samples["u_pd"] = np.minimum(param_samples["u_pd"], param_samples["u_pfs"] - 1e-4)
    param_keys = list(param_samples.keys())

    pfs_names = [x["name"] for x in w_pfs_full]
    pfs_probs = np.array([x["weight"] for x in w_pfs_full])
    os_names = [x["name"] for x in w_os_full]
    os_probs = np.array([x["weight"] for x in w_os_full])

    pfs_bic_probs = np.array([x["bic_weight"] for x in w_pfs_full])
    os_bic_probs = np.array([x["bic_weight"] for x in w_os_full])

    pfs_std_names = [x["name"] for x in w_pfs_std]
    pfs_std_probs = np.array([x["weight"] for x in w_pfs_std])
    os_std_names = [x["name"] for x in w_os_std]
    os_std_probs = np.array([x["weight"] for x in w_os_std])

    sampled_pfs_idx = rng.choice(len(pfs_names), size=n_sim, p=pfs_probs)
    sampled_os_idx = rng.choice(len(os_names), size=n_sim, p=os_probs)
    sampled_pfs_bic_idx = rng.choice(len(pfs_names), size=n_sim, p=pfs_bic_probs)
    sampled_os_bic_idx = rng.choice(len(os_names), size=n_sim, p=os_bic_probs)
    sampled_pfs_std_idx = rng.choice(len(pfs_std_names), size=n_sim, p=pfs_std_probs)
    sampled_os_std_idx = rng.choice(len(os_std_names), size=n_sim, p=os_std_probs)

    # 严格依赖 psm_model.py 输出的 10,000 次单模型 PSA 样本（缺失时显式报错，禁止静默填零）
    single_psa_path = os.path.join(PROJECT_DIR, "outputs", "psa_simulations.csv")
    if not os.path.exists(single_psa_path):
        raise FileNotFoundError(
            f"Missing required upstream file: {single_psa_path}. Please run scripts/psm_model.py before scripts/advanced_methods.py."
        )
    single_psa_df = pd.read_csv(single_psa_path)
    single_inc_c_retail = single_psa_df["inc_cost"].to_numpy(dtype=float)
    single_inc_q = single_psa_df["inc_qaly"].to_numpy(dtype=float)

    # v7.0: 对全部 7 个候选分布族统一实施对称 10 年临床生存上限拒绝抽样（PFS<=15%, OS<=25%；RP-Spline 额外校验严格单调性），
    # 并记录「无约束 vs 受约束」10 年生存均值偏移，完整验证模型平均权重不变且参数分布零明显扭曲
    cand_draws = {k: {} for k in ["pfs_iza", "pfs_che", "os_iza", "os_che"]}
    rej_rows = []
    for k in cand_draws:
        max_s10 = 0.15 if k.startswith("pfs") else 0.25
        for nm in sorted(set(pfs_names + os_names)):
            m = all_models[k][nm]
            L = np.linalg.cholesky(m["cov"])
            s_func = m["func"]
            # 无约束基准抽样均值（用于透明对比拒绝采样前后 10 年生存分布变化）
            raw_probe = m["params"][None, :] + rng.standard_normal((n_sim, len(m["params"]))) @ L.T
            raw_s10 = np.array([float(s_func(120.0, rp)) for rp in raw_probe], dtype=float)
            raw_s10_fin = raw_s10[np.isfinite(raw_s10) & (raw_s10 >= 0.0) & (raw_s10 <= 1.0)]
            uncon_mean_s10 = float(np.mean(raw_s10_fin)) if len(raw_s10_fin) > 0 else np.nan

            accepted = []
            acc_s10 = []
            n_total_tried = 0
            while len(accepted) < n_sim:
                batch_n = max((n_sim - len(accepted)) * 2, 512)
                batch = m["params"][None, :] + rng.standard_normal((batch_n, len(m["params"]))) @ L.T
                if nm == "RP-Spline":
                    for row_p in batch:
                        n_total_tried += 1
                        if check_rp_monotone_and_plausible(m["knots"], row_p, max_s10=max_s10):
                            accepted.append(row_p)
                            acc_s10.append(float(s_func(120.0, row_p)))
                            if len(accepted) == n_sim:
                                break
                else:
                    for row_p in batch:
                        n_total_tried += 1
                        s10_val = float(s_func(120.0, row_p))
                        if np.isfinite(s10_val) and (0.0 <= s10_val <= max_s10):
                            accepted.append(row_p)
                            acc_s10.append(s10_val)
                            if len(accepted) == n_sim:
                                break
            cand_draws[k][nm] = np.asarray(accepted, dtype=float)
            con_mean_s10 = float(np.mean(acc_s10))
            rej_pct = (1.0 - n_sim / max(n_total_tried, 1)) * 100.0
            rej_rows.append({
                "Curve": k,
                "Distribution": nm,
                "Accepted_Draws": n_sim,
                "Max_10yr_Surv_Cap": max_s10,
                "Rejection_Rate_Pct": round(float(rej_pct), 3),
                "Unconstrained_Mean_S10": round(uncon_mean_s10, 5),
                "Constrained_Mean_S10": round(con_mean_s10, 5),
                "AbsShift_Mean_S10": round(abs(con_mean_s10 - uncon_mean_s10), 5),
                "Point_Model_Weight_Unchanged": True,
            })
    rp_rej_df = pd.DataFrame(rej_rows)
    rp_rej_df.to_csv(os.path.join(PROJECT_DIR, "outputs", "innovation1_rp_rejection_log.csv"), index=False)
    rp_only = rp_rej_df[rp_rej_df["Distribution"] == "RP-Spline"]
    print("  [Symmetric PSA Rejection Sampling] RP-Spline 拒绝率:",
          ", ".join([f"{r['Curve']}={r['Rejection_Rate_Pct']:.2f}%" for _, r in rp_only.iterrows()]))

    # 完整记录各模型池原始 MLE 参数矩阵（每臂最多 3 参数 -> 6 列），供多池 5 折 CV S-O-B EVPPI 使用
    raw_os_params = np.zeros((n_sim, 6))
    raw_pfs_params = np.zeros((n_sim, 6))
    raw_os_params_bic = np.zeros((n_sim, 6))
    raw_pfs_params_bic = np.zeros((n_sim, 6))
    raw_os_params_std = np.zeros((n_sim, 6))

    std_inc_c_retail = np.zeros(n_sim)
    std_drug_iza = np.zeros(n_sim)
    std_inc_q = np.zeros(n_sim)
    bic_inc_c_retail = np.zeros(n_sim)
    bic_drug_iza = np.zeros(n_sim)
    bic_inc_c_nrdl55 = np.zeros(n_sim)
    bic_inc_q = np.zeros(n_sim)
    bic_true_os_loghr = np.zeros(n_sim)  # Post-interim (12m->48m) true OS log-HR per draw for P1-1 EVSI
    bic_1b_inc_c_retail = np.zeros(n_sim)
    bic_1b_drug_iza = np.zeros(n_sim)
    struct_inc_c_retail = np.zeros(n_sim)
    struct_drug_iza = np.zeros(n_sim)
    struct_inc_c_nrdl55 = np.zeros(n_sim)
    struct_inc_q = np.zeros(n_sim)

    retail_price_base = base_params["izabren_price_per_mg"]
    p_nrdl = retail_price_base * 0.40  # 60% off = CNY 2,768 / 120 mg vial (3x GDP boundary under 2.75 mg/kg NMPA label)

    for i in range(n_sim):
        p_i = {k: float(param_samples[k][i]) for k in param_keys}

        # (A) 标准参数池 AIC 模型平均 PSA（不含 RP-Spline）
        pfs_snm = pfs_std_names[sampled_pfs_std_idx[i]]
        os_snm = os_std_names[sampled_os_std_idx[i]]
        p_oi_s = cand_draws["os_iza"][os_snm][i]
        p_oc_s = cand_draws["os_che"][os_snm][i]
        raw_os_params_std[i, :len(p_oi_s)] = p_oi_s
        raw_os_params_std[i, 3:3 + len(p_oc_s)] = p_oc_s
        si_os_s = apply_bg_mortality_constraint(all_models["os_iza"][os_snm]["func"](t_months, p_oi_s), h_bg_step)
        sc_os_s = apply_bg_mortality_constraint(all_models["os_che"][os_snm]["func"](t_months, p_oc_s), h_bg_step)
        si_pfs_s = apply_bg_mortality_constraint(all_models["pfs_iza"][pfs_snm]["func"](t_months, cand_draws["pfs_iza"][pfs_snm][i]), h_bg_step)
        sc_pfs_s = apply_bg_mortality_constraint(all_models["pfs_che"][pfs_snm]["func"](t_months, cand_draws["pfs_che"][pfs_snm][i]), h_bg_step)
        res_std = run_psm(p_i, base_curves, ae_totals, sub_costs,
                          precomputed_surv=build_surv_tuple(si_pfs_s, sc_pfs_s, si_os_s, sc_os_s))
        std_inc_c_retail[i] = res_std["inc_cost"]
        std_drug_iza[i] = res_std["drug_iza"]
        std_inc_q[i] = res_std["inc_qaly"]

        # (B) 全池 BIC 模型平均 PSA（v6.0 主结构框架：遵循 NICE DSU TSD 21 对低成熟度 OS 样条审慎惩罚）
        pfs_bnm = pfs_names[sampled_pfs_bic_idx[i]]
        os_bnm = os_names[sampled_os_bic_idx[i]]
        p_oi_b = cand_draws["os_iza"][os_bnm][i]
        p_oc_b = cand_draws["os_che"][os_bnm][i]
        p_pi_b = cand_draws["pfs_iza"][pfs_bnm][i]
        p_pc_b = cand_draws["pfs_che"][pfs_bnm][i]
        raw_os_params_bic[i, :len(p_oi_b)] = p_oi_b
        raw_os_params_bic[i, 3:3 + len(p_oc_b)] = p_oc_b
        raw_pfs_params_bic[i, :len(p_pi_b)] = p_pi_b
        raw_pfs_params_bic[i, 3:3 + len(p_pc_b)] = p_pc_b
        si_os_b = apply_bg_mortality_constraint(all_models["os_iza"][os_bnm]["func"](t_months, p_oi_b), h_bg_step)
        sc_os_b = apply_bg_mortality_constraint(all_models["os_che"][os_bnm]["func"](t_months, p_oc_b), h_bg_step)
        si_pfs_b = apply_bg_mortality_constraint(all_models["pfs_iza"][pfs_bnm]["func"](t_months, p_pi_b), h_bg_step)
        sc_pfs_b = apply_bg_mortality_constraint(all_models["pfs_che"][pfs_bnm]["func"](t_months, p_pc_b), h_bg_step)
        surv_tup_b = build_surv_tuple(si_pfs_b, sc_pfs_b, si_os_b, sc_os_b)
        res_bic = run_psm(p_i, base_curves, ae_totals, sub_costs, precomputed_surv=surv_tup_b)
        bic_inc_c_retail[i] = res_bic["inc_cost"]
        bic_drug_iza[i] = res_bic["drug_iza"]
        bic_inc_q[i] = res_bic["inc_qaly"]
        # Strictly post-interim (15m -> 48m) conditional OS log-HR diagnostic (median interim censoring ~15m)
        idx15 = int(np.searchsorted(t_months, 15.0))
        idx48 = int(np.searchsorted(t_months, 48.0))
        h_i_post = max(-np.log(max(si_os_b[idx48], 1e-9)) + np.log(max(si_os_b[idx15], 1e-9)), 1e-4)
        h_c_post = max(-np.log(max(sc_os_b[idx48], 1e-9)) + np.log(max(sc_os_b[idx15], 1e-9)), 1e-4)
        bic_true_os_loghr[i] = float(np.log(h_i_post / h_c_post))
        bic_inc_c_nrdl55[i] = res_bic["inc_cost"] + res_bic["drug_iza"] * (p_nrdl / retail_price_base - 1.0)
        # v6.1 (F-02): Co-Primary Cell 1B BIC-BMA 真动态药瓶重积分 + 完整双臂后续 ADC 取整差额（零漏项、零常数乘子近似）
        res_bic_1b = run_psm(p_i, base_curves, ae_totals, sub_costs, vial_policy="120mg_dist", precomputed_surv=surv_tup_b)
        bic_1b_inc_c_retail[i] = res_bic_1b["inc_cost"]
        bic_1b_drug_iza[i] = res_bic_1b["drug_iza"]

        # (C) 全池 AIC 模型平均结构 + 参数联合 PSA（含 RP-Spline）
        pfs_nm = pfs_names[sampled_pfs_idx[i]]
        os_nm = os_names[sampled_os_idx[i]]
        p_oi = cand_draws["os_iza"][os_nm][i]
        p_oc = cand_draws["os_che"][os_nm][i]
        p_pi = cand_draws["pfs_iza"][pfs_nm][i]
        p_pc = cand_draws["pfs_che"][pfs_nm][i]

        raw_os_params[i, :len(p_oi)] = p_oi
        raw_os_params[i, 3:3 + len(p_oc)] = p_oc
        raw_pfs_params[i, :len(p_pi)] = p_pi
        raw_pfs_params[i, 3:3 + len(p_pc)] = p_pc

        si_os = apply_bg_mortality_constraint(all_models["os_iza"][os_nm]["func"](t_months, p_oi), h_bg_step)
        sc_os = apply_bg_mortality_constraint(all_models["os_che"][os_nm]["func"](t_months, p_oc), h_bg_step)
        si_pfs = apply_bg_mortality_constraint(all_models["pfs_iza"][pfs_nm]["func"](t_months, p_pi), h_bg_step)
        sc_pfs = apply_bg_mortality_constraint(all_models["pfs_che"][pfs_nm]["func"](t_months, p_pc), h_bg_step)
        surv_tup = build_surv_tuple(si_pfs, sc_pfs, si_os, sc_os)

        res_s = run_psm(p_i, base_curves, ae_totals, sub_costs, precomputed_surv=surv_tup)
        struct_inc_c_retail[i] = res_s["inc_cost"]
        struct_drug_iza[i] = res_s["drug_iza"]
        struct_inc_q[i] = res_s["inc_qaly"]
        delta_drug = res_s["drug_iza"] * (p_nrdl / retail_price_base - 1.0)
        struct_inc_c_nrdl55[i] = res_s["inc_cost"] + delta_drug

    ex = base_params["exchange_rate"]
    wtp_3x = base_params["wtp_per_qaly"]
    wtp_1x = round(wtp_3x / 3.0, 0)
    wtp_2x = round((wtp_3x / 3.0) * 2.0, 0)

    retail_vial = base_params["izabren_price_per_mg"] * 120.0

    def row_entry(label, res, psa_c=None, psa_q=None):
        if psa_c is not None:
            st = summarize_psa_ispor(psa_c, psa_q, wtp_1x, wtp_2x, wtp_3x)
        else:
            st = {k: np.nan for k in [
                "inmb2_l", "inmb2_u", "inmb3_l", "inmb3_u",
                "quad_ne", "quad_nw", "quad_se", "quad_sw",
                "icer_l", "icer_u", "prob_1x", "prob_2x", "prob_3x",
            ]}
        non_drug_inc = res["inc_cost"] - res["drug_iza"]
        v_2x = max(retail_vial * (wtp_2x * res["inc_qaly"] - non_drug_inc) / max(res["drug_iza"], 1e-9), 0.0)
        d_2x = (1.0 - v_2x / retail_vial) * 100.0
        v_3x = max(retail_vial * (wtp_3x * res["inc_qaly"] - non_drug_inc) / max(res["drug_iza"], 1e-9), 0.0)
        d_3x = (1.0 - v_3x / retail_vial) * 100.0
        inmb_2x = wtp_2x * res["inc_qaly"] - res["inc_cost"]
        inmb_3x = wtp_3x * res["inc_qaly"] - res["inc_cost"]
        r0 = lambda v: round(v, 0) if not np.isnan(v) else np.nan
        r2 = lambda v: round(v, 2) if not np.isnan(v) else np.nan
        return {
            "Model_Specification": label,
            "Cohort_Weight": "Fixed 65.0 kg",
            "Cost_Iza_CNY": round(res["cost_iza"], 0),
            "Cost_Che_CNY": round(res["cost_che"], 0),
            "Inc_Cost_CNY": round(res["inc_cost"], 0),
            "LYs_Iza": round(res["ly_iza"], 4),
            "LYs_Che": round(res["ly_che"], 4),
            "Inc_LYs": round(res["inc_ly"], 4),
            "QALYs_Iza": round(res["qaly_iza"], 4),
            "QALYs_Che": round(res["qaly_che"], 4),
            "Inc_QALYs": round(res["inc_qaly"], 4),
            "ICER_CNY_per_QALY": round(res["icer"], 0),
            "ICER_USD_per_QALY": round(res["icer"] / ex, 0),
            "Retail_INMB_2x_CNY": round(inmb_2x, 0),
            "Retail_INMB_3x_CNY": round(inmb_3x, 0),
            "INMB_2x_95UI_Low": r0(st["inmb2_l"]),
            "INMB_2x_95UI_High": r0(st["inmb2_u"]),
            "INMB_3x_95UI_Low": r0(st["inmb3_l"]),
            "INMB_3x_95UI_High": r0(st["inmb3_u"]),
            "Quad_NE_Pct": r2(st["quad_ne"]),
            "Quad_NW_Pct": r2(st["quad_nw"]),
            "Quad_SE_Pct": r2(st["quad_se"]),
            "Quad_SW_Pct": r2(st["quad_sw"]),
            "Max_Vial_2xGDP_CNY": round(v_2x, 0),
            "Req_Disc_2xGDP_Pct": round(d_2x, 1),
            "Max_Vial_3xGDP_CNY": round(v_3x, 0),
            "Req_Disc_3xGDP_Pct": round(d_3x, 1),
            "PSA_ICER_95UI_Low": r0(st["icer_l"]),
            "PSA_ICER_95UI_High": r0(st["icer_u"]),
            "Prob_CE_1xGDP_Pct": r2(st["prob_1x"]),
            "Prob_CE_2xGDP_Pct": r2(st["prob_2x"]),
            "Prob_CE_3xGDP_Pct": r2(st["prob_3x"]),
        }

    pfs_base_nm = base_curves["pfs_iza"]["name"]
    os_base_nm = base_curves["os_iza"]["name"]
    ma_df = pd.DataFrame([
        row_entry(f"1. Single-Model Base Case ({pfs_base_nm} PFS + {os_base_nm} OS)", base_raw, single_inc_c_retail, single_inc_q),
        row_entry("2. Base Case + China Life Table Plausibility Check (non-binding)", base_bg),
        row_entry("3. Standard-Pool Frequentist AIC-Weighted Model Averaging (AIC-MA)", bma_std_res, std_inc_c_retail, std_inc_q),
        row_entry("4. Full-Pool (Standard + RP-Spline) Frequentist AIC-Weighted Model Averaging (AIC-MA)",
                  bma_full_res, struct_inc_c_retail, struct_inc_q),
        row_entry("5. Full-Pool (Standard + RP-Spline) Uniform-Prior BIC-BMA (Primary NICE TSD 21)",
                  bma_bic_res, bic_inc_c_retail, bic_inc_q),
    ])

    psa_bundle = {
        "t_months": t_months,
        "s_bg": s_bg,
        "w_pfs_full": w_pfs_full,
        "w_os_full": w_os_full,
        "pfs_names": pfs_names,
        "os_names": os_names,
        "os_i_full": os_i_full,
        "os_c_full": os_c_full,
        "os_i_bic": os_i_bic,
        "os_c_bic": os_c_bic,
        "pfs_i_full": pfs_i_full,
        "pfs_c_full": pfs_c_full,
        "single_inc_c_retail": single_inc_c_retail,
        "single_inc_q": single_inc_q,
        "std_inc_c_retail": std_inc_c_retail,
        "std_drug_iza": std_drug_iza,
        "std_inc_q": std_inc_q,
        "os_std_names": os_std_names,
        "sampled_os_std_idx": sampled_os_std_idx,
        "raw_os_params_std": raw_os_params_std,
        "bic_inc_c_retail": bic_inc_c_retail,
        "bic_drug_iza": bic_drug_iza,
        "bic_inc_c_nrdl55": bic_inc_c_nrdl55,
        "bic_inc_q": bic_inc_q,
        "bic_true_os_loghr": bic_true_os_loghr,
        "bic_1b_inc_c_retail": bic_1b_inc_c_retail,
        "bic_1b_drug_iza": bic_1b_drug_iza,
        "sampled_os_bic_idx": sampled_os_bic_idx,
        "sampled_pfs_bic_idx": sampled_pfs_bic_idx,
        "raw_os_params_bic": raw_os_params_bic,
        "raw_pfs_params_bic": raw_pfs_params_bic,
        "struct_inc_c_retail": struct_inc_c_retail,
        "struct_drug_iza": struct_drug_iza,
        "struct_inc_c_nrdl55": struct_inc_c_nrdl55,
        "struct_inc_q": struct_inc_q,
        "param_samples": param_samples,
        "sampled_os_idx": sampled_os_idx,
        "sampled_pfs_idx": sampled_pfs_idx,
        "raw_os_params": raw_os_params,
        "raw_pfs_params": raw_pfs_params,
    }
    return ma_df, weights_df, psa_bundle


# =============================================================================
# 模块 2：EVPI 与严格“分层原始 MLE 参数”Strong–Oakley–Brennan 分组 EVPPI
# =============================================================================
def compute_evpi(inc_c: np.ndarray, inc_q: np.ndarray, wtp: float):
    inmb = inc_q * wtp - inc_c
    return float(np.mean(np.maximum(0.0, inmb)) - max(0.0, float(np.mean(inmb))))


def _build_poly_design(Z: np.ndarray, degree: int = 2):
    n, d = Z.shape
    cols = [np.ones((n, 1)), Z]
    if degree >= 2:
        cols.append(Z ** 2)
        if d <= 8:
            for a in range(d):
                for b in range(a + 1, d):
                    cols.append((Z[:, a] * Z[:, b])[:, None])
    if degree >= 3 and d <= 4:
        cols.append(Z ** 3)
    return np.hstack(cols)


def _fit_poly_ridge_oof(X: np.ndarray, y: np.ndarray, degree: int = 2, ridge_alpha: float = 1.0,
                        n_folds: int = 5, seed: int = 2026):
    """5 折交叉验证（Out-of-Fold）多项式岭回归，消除凸函数 max(0, g_hat) 的样本内过拟合上偏。"""
    X = np.atleast_2d(X)
    if X.shape[0] != len(y):
        X = X.T
    n = len(y)
    if n < n_folds * 4:
        # 样本极少时退化为留一均值
        return (np.sum(y) - y) / max(n - 1, 1)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, n_folds)
    g_oof = np.zeros(n, dtype=float)
    for k in range(n_folds):
        val_idx = folds[k]
        tr_idx = np.concatenate([folds[j] for j in range(n_folds) if j != k])
        mu = np.mean(X[tr_idx], axis=0, keepdims=True)
        sd = np.std(X[tr_idx], axis=0, keepdims=True)
        sd = np.where(sd < 1e-9, 1.0, sd)
        Z_tr = (X[tr_idx] - mu) / sd
        Z_val = (X[val_idx] - mu) / sd
        Phi_tr = _build_poly_design(Z_tr, degree=degree)
        Phi_val = _build_poly_design(Z_val, degree=degree)
        reg = np.eye(Phi_tr.shape[1]) * ridge_alpha
        reg[0, 0] = 0.0
        beta = np.linalg.solve(Phi_tr.T @ Phi_tr + reg, Phi_tr.T @ y[tr_idx])
        g_oof[val_idx] = Phi_val @ beta
    return g_oof


def compute_evppi_continuous(inmb: np.ndarray, X: np.ndarray, ridge_alpha: float = 2.0):
    """Strong–Oakley–Brennan (2014) 5 折交叉验证非参数多项式回归 EVPPI。"""
    g_hat = _fit_poly_ridge_oof(X, inmb, degree=2, ridge_alpha=ridge_alpha, n_folds=5, seed=2026)
    return max(float(np.mean(np.maximum(0.0, g_hat)) - max(0.0, float(np.mean(g_hat)))), 0.0)


def compute_evppi_stratified_raw_survival(
    inmb: np.ndarray, model_idx: np.ndarray, model_names: list, raw_params_6col: np.ndarray, all_models_arm: dict
):
    """
    严格分层原始 MLE 参数 5 折交叉验证 Strong–Oakley–Brennan（2014）EVPPI：
    - n_m >= 150：5 折 OOF 二次多项式岭回归；
    - 40 <= n_m < 150：降阶为 5 折 OOF 线性岭回归，防止小样本高维特征过拟合；
    - n_m < 40：退化为留一条件均值，零样本内正偏倚。
    """
    g_hat = np.zeros_like(inmb)
    for m_i, nm in enumerate(model_names):
        mask = model_idx == m_i
        n_m = int(np.sum(mask))
        if n_m == 0:
            continue
        y_m = inmb[mask]
        k_arm = len(all_models_arm[nm]["params"])
        X_m = np.hstack([raw_params_6col[mask, :k_arm], raw_params_6col[mask, 3:3 + k_arm]])
        if n_m < 40:
            g_hat[mask] = (np.sum(y_m) - y_m) / max(n_m - 1, 1) if n_m > 1 else y_m
        elif n_m < 150:
            g_hat[mask] = _fit_poly_ridge_oof(X_m, y_m, degree=1, ridge_alpha=5.0, n_folds=5, seed=2026 + m_i)
        else:
            g_hat[mask] = _fit_poly_ridge_oof(X_m, y_m, degree=2, ridge_alpha=2.0, n_folds=5, seed=2026 + m_i)
    return max(float(np.mean(np.maximum(0.0, g_hat)) - max(0.0, float(np.mean(g_hat)))), 0.0)


def run_innovation2_voi(psa_bundle, all_models, base_params):
    """
    运行创新点 2（v6.0 F-05 / F-07 / F-09 全面升级）：
      - 遵循 NICE DSU TSD 21，以 Full-Pool BIC-BMA（审慎惩罚低成熟度 OS 样条）为主要 VOI 展示框架，
        并完整并列 Full-Pool AIC-BMA、Standard-Pool AIC-BMA 及 Co-Primary Cell 1B（120 mg 实耗药瓶）多池多价敏感性矩阵；
      - 每年中国符合适应证患者数直接由 data/parameters.csv (annual_eligible_china) 读取，列名精确标注为 Pop5yr_Discounted_Patients。
    """
    annual_eligible_china = float(base_params.get("annual_eligible_china", 92000.0))
    r = base_params["discount_rate"]
    pop_5yr = sum(annual_eligible_china / ((1.0 + r) ** t) for t in range(5))

    # 主展示框架：Full-Pool BIC-BMA (NICE TSD 21) @ 2x GDP Primary (-78% 价位) & 3x GDP Upper (-60% 价位)
    inc_c_ret = psa_bundle["bic_inc_c_retail"]
    inc_c_nrdl = psa_bundle["bic_inc_c_nrdl55"]  # -60% 3x GDP boundary anchor under 2.75 mg/kg NMPA label
    inc_c_nrdl75 = (inc_c_ret - psa_bundle["bic_drug_iza"]) + psa_bundle["bic_drug_iza"] * 0.22  # -78% 2x GDP boundary anchor
    inc_q = psa_bundle["bic_inc_q"]

    wtp_grid = np.linspace(50000, 1000000, 96)
    evpi_rows = []
    for w in wtp_grid:
        e_ret = compute_evpi(inc_c_ret, inc_q, w)
        e_nrdl = compute_evpi(inc_c_nrdl, inc_q, w)
        e_nrdl75 = compute_evpi(inc_c_nrdl75, inc_q, w)
        evpi_rows.append({
            "WTP_CNY_per_QALY": round(float(w), 0),
            "EVPI_Retail_PerPatient_CNY": round(e_ret, 2),
            "EVPI_NRDL75_PerPatient_CNY": round(e_nrdl75, 2),
            "EVPI_NRDL55_PerPatient_CNY": round(e_nrdl, 2),
            "EVPI_NRDL55_Per10kPts_MillionCNY": round(e_nrdl * 10000.0 / 1e6, 2),
            "Pop5yr_30pctShare_MillionCNY": round(e_nrdl * pop_5yr * 0.30 / 1e6, 2),
            "Pop5yr_50pctShare_MillionCNY": round(e_nrdl * pop_5yr * 0.50 / 1e6, 2),
            "Pop5yr_100pctUpper_MillionCNY": round(e_nrdl * pop_5yr / 1e6, 2),
        })
    evpi_df = pd.DataFrame(evpi_rows)

    wtp_3x = base_params["wtp_per_qaly"]
    wtp_2x = round((wtp_3x / 3.0) * 2.0, 0)
    retail_vial_val = float(base_params["izabren_price_per_mg"]) * 120.0
    inmb_nrdl55 = inc_q * wtp_3x - inc_c_nrdl
    inmb_nrdl75 = inc_q * wtp_2x - inc_c_nrdl75
    evpi_total_nrdl55 = compute_evpi(inc_c_nrdl, inc_q, wtp_3x)
    evpi_total_nrdl75 = compute_evpi(inc_c_nrdl75, inc_q, wtp_2x)
    evpi_retail_2x = compute_evpi(inc_c_ret, inc_q, wtp_2x)
    evpi_retail_3x = compute_evpi(inc_c_ret, inc_q, wtp_3x)
    ps = psa_bundle["param_samples"]

    cost_cols_evppi = [
        ps["subsequent_cost_multiplier"],
        ps["subsequent_cost_multiplier_iza"],
        ps["subsequent_cost_multiplier_che"],
        ps["gcsf_primary_cost_per_cycle"],
        ps["prop_gcsf_primary_iza"],
        ps["pemetrexed_price_per_500mg"],
        ps["ae_cost_multiplier"],
    ] if "subsequent_cost_multiplier_iza" in ps else [
        ps["subsequent_cost_multiplier"],
        ps["gcsf_primary_cost_per_cycle"],
        ps["prop_gcsf_primary_iza"],
        ps["pemetrexed_price_per_500mg"],
        ps["ae_cost_multiplier"],
    ]

    def _build_5group_evppi(inmb_vec, evpi_tot_val, context_lbl):
        g_os = compute_evppi_stratified_raw_survival(
            inmb_vec, psa_bundle["sampled_os_bic_idx"], psa_bundle["os_names"],
            psa_bundle["raw_os_params_bic"], all_models["os_iza"]
        )
        g_pfs = compute_evppi_stratified_raw_survival(
            inmb_vec, psa_bundle["sampled_pfs_bic_idx"], psa_bundle["pfs_names"],
            psa_bundle["raw_pfs_params_bic"], all_models["pfs_iza"]
        )
        g_util = compute_evppi_continuous(
            inmb_vec, np.column_stack([ps["u_pfs"], ps["u_pd"], ps["ae_disutility_multiplier"]])
        )
        g_wt = compute_evppi_continuous(
            inmb_vec, np.column_stack([ps["patient_weight_kg"], ps["izabren_rdi"], ps["patient_bsa_m2"]])
        )
        g_cost = compute_evppi_continuous(inmb_vec, np.column_stack(cost_cols_evppi))
        g_list = [
            ("OS Survival & Extrapolation (Immature Interim OS)", g_os, "5-Fold CV Stratified Raw-MLE S-O-B"),
            ("Body Weight & Relative Dose Intensity (RDI)", g_wt, "5-Fold CV Polynomial S-O-B"),
            ("Health State Utilities (PFS, PD & AE Disutility)", g_util, "5-Fold CV Polynomial S-O-B"),
            ("PFS Survival & Extrapolation", g_pfs, "5-Fold CV Stratified Raw-MLE S-O-B"),
            ("Non-Iza-bren Costs (Subsequent, G-CSF, Chemo, AE)", g_cost, "5-Fold CV Polynomial S-O-B"),
        ]
        out_rows = []
        for g_name, val, method_tag in g_list:
            val = min(val, evpi_tot_val)
            share_pct = (val / evpi_tot_val * 100.0) if evpi_tot_val > 1e-6 else 0.0
            out_rows.append({
                "Parameter_Group": g_name,
                "Estimation_Method": method_tag,
                "Decision_Context": context_lbl,
                "Retail_EVPI_2x_3x_CNY": f"{evpi_retail_2x:.0f} / {evpi_retail_3x:.0f}",
                "Total_EVPI_PerPatient_CNY": round(evpi_tot_val, 2),
                "EVPPI_PerPatient_CNY": round(val, 2),
                "Share_of_Total_EVPI_Pct": round(share_pct, 1),
                "EVPPI_Per10kPts_MillionCNY": round(val * 10000.0 / 1e6, 2),
                "Pop5yr_Discounted_Patients": round(pop_5yr, 0),
                "Pop5yr_30pctShare_MillionCNY": round(val * pop_5yr * 0.30 / 1e6, 2),
                "Pop5yr_50pctShare_MillionCNY": round(val * pop_5yr * 0.50 / 1e6, 2),
                "Pop5yr_100pctUpper_MillionCNY": round(val * pop_5yr / 1e6, 2),
                "Note": "Non-additive across groups; Retail-price EVPI is zero",
            })
        return pd.DataFrame(out_rows).sort_values("EVPPI_PerPatient_CNY", ascending=False).reset_index(drop=True)

    evppi_df = _build_5group_evppi(
        inmb_nrdl55, evpi_total_nrdl55,
        f"Conditional on -60% Price Anchor (CNY {retail_vial_val * 0.40:,.0f}/vial) at 3x GDP Upper Bound | Full-Pool BIC-BMA (NICE TSD 21)"
    )
    pce_2x_75_pct = float(np.mean(inmb_nrdl75 > 0) * 100.0)
    evppi_2x_df = _build_5group_evppi(
        inmb_nrdl75, evpi_total_nrdl75,
        f"Conditional on -78% Primary Anchor (CNY {retail_vial_val * 0.22:,.0f}/vial; P(CE)={pce_2x_75_pct:.2f}%) at 2x GDP Primary (CNY {wtp_2x:,.0f}) | Full-Pool BIC-BMA (NICE TSD 21)"
    )

    # 多模型池（含精确给药 3 池 + 探索性 120 mg 单瓶 BIC-BMA 池）× 多假设价位 VOI 敏感性矩阵
    retail_vial = base_params["izabren_price_per_mg"] * 120.0
    pool_specs = [
        ("Full-Pool BIC-BMA (Uniform Prior, NICE TSD 21; Base Exact-mg)", psa_bundle["bic_inc_c_retail"], psa_bundle["bic_drug_iza"],
         psa_bundle["bic_inc_q"], psa_bundle["sampled_os_bic_idx"], psa_bundle["os_names"], psa_bundle["raw_os_params_bic"]),
        ("Full-Pool Frequentist AIC-MA (Std + RP-Spline; Base Exact-mg)", psa_bundle["struct_inc_c_retail"], psa_bundle["struct_drug_iza"],
         psa_bundle["struct_inc_q"], psa_bundle["sampled_os_idx"], psa_bundle["os_names"], psa_bundle["raw_os_params"]),
        ("Standard-Pool Frequentist AIC-MA (6 Standard; Base Exact-mg)", psa_bundle["std_inc_c_retail"], psa_bundle["std_drug_iza"],
         psa_bundle["std_inc_q"], psa_bundle["sampled_os_std_idx"], psa_bundle["os_std_names"], psa_bundle["raw_os_params_std"]),
        ("Full-Pool BIC-BMA (Exploratory Cell 1B 120 mg Vial)", psa_bundle["bic_1b_inc_c_retail"], psa_bundle["bic_1b_drug_iza"],
         psa_bundle["bic_inc_q"], psa_bundle["sampled_os_bic_idx"], psa_bundle["os_names"], psa_bundle["raw_os_params_bic"]),
    ]
    voi_sens_rows = []
    # Evaluate both 3x GDP extended upper benchmark (-55% to -70%) AND Primary 2x GDP benchmark (-75%, -78%, -80%)
    wtp_disc_pairs = [
        (f"3x GDP Upper (CNY {wtp_3x:,.0f})", wtp_3x, d) for d in [55, 60, 65, 70]
    ] + [
        (f"2x GDP Primary (CNY {wtp_2x:,.0f}; T/CPHARMA 005-2026)", wtp_2x, d) for d in [75, 78, 80]
    ]
    for w_lbl, w_eval, disc_pct in wtp_disc_pairs:
        price_mult = 1.0 - disc_pct / 100.0
        vial_p = retail_vial * price_mult
        for pool_name, c_ret, d_iza, q_arr, os_idx, os_nms, os_raw in pool_specs:
            c_disc = (c_ret - d_iza) + d_iza * price_mult
            inmb_d = q_arr * w_eval - c_disc
            evpi_d = compute_evpi(c_disc, q_arr, w_eval)
            evppi_os_d = min(
                compute_evppi_stratified_raw_survival(inmb_d, os_idx, os_nms, os_raw, all_models["os_iza"]),
                evpi_d,
            )
            os_share = (evppi_os_d / evpi_d * 100.0) if evpi_d > 1e-6 else 0.0
            prob_ce_d = float(np.mean(inmb_d > 0.0) * 100.0)
            voi_sens_rows.append({
                "WTP_Benchmark": w_lbl,
                "NRDL_Discount_Pct": disc_pct,
                "Vial_Price_CNY": round(vial_p, 0),
                "BMA_Pool": pool_name,
                "Prob_CE_Pct": round(prob_ce_d, 2),
                "Mean_INMB_CNY": round(float(np.mean(inmb_d)), 0),
                "EVPI_PerPatient_CNY": round(evpi_d, 2),
                "OS_EVPPI_PerPatient_CNY": round(evppi_os_d, 2),
                "OS_Share_of_EVPI_Pct": round(os_share, 1),
                "Pop5yr_EVPI_30pctShare_MillionCNY": round(evpi_d * pop_5yr * 0.30 / 1e6, 2),
                "Pop5yr_EVPI_50pctShare_MillionCNY": round(evpi_d * pop_5yr * 0.50 / 1e6, 2),
                "Pop5yr_EVPI_100pctUpper_MillionCNY": round(evpi_d * pop_5yr / 1e6, 2),
            })
    voi_sens_df = pd.DataFrame(voi_sens_rows)

    return evpi_df, evppi_df, evppi_2x_df, voi_sens_df, pop_5yr, evpi_total_nrdl55, evpi_total_nrdl75, evpi_retail_2x, evpi_retail_3x


def _fit_cubic_spline_ridge_oof(X: np.ndarray, y: np.ndarray, n_knots: int = 8, ridge_alpha: float = 0.1,
                                n_folds: int = 5, seed: int = 2026):
    """
    5 折交叉验证（Out-of-Fold）自然/Clamped 三次 B 样条岭回归（纯 scipy/numpy，避免全局多项式尾端爆炸与样本内过拟合）。
    每折严格基于训练集局部确定 winsorizing 分位界 [0.5%, 99.5%]、分位节点与交互项标准差，零数据泄漏。
    """
    X = np.atleast_2d(X)
    if X.shape[0] != len(y):
        X = X.T
    n, d = X.shape
    if n < n_folds * 4:
        return (np.sum(y) - y) / max(n - 1, 1)
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(n), n_folds)
    g_oof = np.zeros(n, dtype=float)
    for k in range(n_folds):
        va = folds[k]
        tr = np.concatenate([folds[j] for j in range(n_folds) if j != k])
        phi_tr_list = [np.ones((len(tr), 1), dtype=float)]
        phi_va_list = [np.ones((len(va), 1), dtype=float)]
        for col in range(d):
            lo, hi = np.percentile(X[tr, col], [0.5, 99.5])
            if hi - lo < 1e-9:
                continue
            xtr = np.clip(X[tr, col], lo, hi)
            xva = np.clip(X[va, col], lo, hi)
            qs = np.linspace(0.0, 100.0, n_knots)
            inner = np.percentile(xtr, qs[1:-1])
            knots_t = np.concatenate([[lo] * 4, inner, [hi] * 4])
            # 去掉第 0 个基函数避免与全局截距重排完全共线
            b_tr = BSpline.design_matrix(xtr, knots_t, 3).toarray()[:, 1:]
            b_va = BSpline.design_matrix(xva, knots_t, 3).toarray()[:, 1:]
            phi_tr_list.append(b_tr)
            phi_va_list.append(b_va)
        if d >= 2:
            mu_x = np.mean(X[tr], axis=0, keepdims=True)
            sd_x = np.maximum(np.std(X[tr], axis=0, keepdims=True), 1e-8)
            z_tr = (X[tr] - mu_x) / sd_x
            z_va = (X[va] - mu_x) / sd_x
            for a in range(d):
                for b in range(a + 1, d):
                    phi_tr_list.append((z_tr[:, a] * z_tr[:, b])[:, None])
                    phi_va_list.append((z_va[:, a] * z_va[:, b])[:, None])
        Phi_tr = np.hstack(phi_tr_list)
        Phi_va = np.hstack(phi_va_list)
        reg = np.eye(Phi_tr.shape[1]) * ridge_alpha
        reg[0, 0] = 0.0
        beta = np.linalg.solve(Phi_tr.T @ Phi_tr + reg, Phi_tr.T @ y[tr])
        g_oof[va] = Phi_va @ beta
    return g_oof


def run_evsi_final_os(psa_bundle, all_models, base_params, seed: int = 2026):
    """
    v7.3 P0.5 Exploratory, scenario-based approximate EVSI (Strong, Oakley, Brennan & Breeze 2015, Med Decis Making):
    告别对非比例风险和重叠窗口的 Schoenfeld 方差近似 (4/Delta_d) 及全球二次多项式尾端爆炸，
    直接在每次 BIC-BMA + PSA 后验曲线 (S_i, S_c) 下，对 PANKU-Lung01 期中截尾的真实幸存者队列
    (Iza-bren 152 例、Chemo 124 例，按各自期中截尾时间 t_c) 执行条件生存逆变换抽样生成未来事件时间 u_j，
    在达成预设追加死亡总数（50% [+65], 60% [+107], 预设最终 OS 61.6% [260 例, +114], 70% [+149]）时行政截尾停机，
    统计两臂后截尾条件事件率对数充分统计量 (log_rate_iza, log_rate_che) [并报告 1D log-HR 敏感性对比]，
    采用无数据泄漏的 5 折交叉验证三次 B 样条岭回归估测近似 EVSI。
    """
    data_dir = os.path.join(PROJECT_DIR, "data")
    ipd_i = pd.read_csv(os.path.join(data_dir, "ipd_os_izabren.csv"))
    ipd_c = pd.read_csv(os.path.join(data_dir, "ipd_os_chemo.csv"))
    surv_t_i = ipd_i.loc[ipd_i["event"] == 0, "time_months"].to_numpy(dtype=float)
    surv_t_c = ipd_c.loc[ipd_c["event"] == 0, "time_months"].to_numpy(dtype=float)

    t_grid = psa_bundle["t_months"]
    h_bg_step, _ = build_china_bg_survival(t_grid, baseline_age=60.0, prop_male=186.0 / 422.0)

    c_ret = psa_bundle["bic_inc_c_retail"]
    d_iza = psa_bundle["bic_drug_iza"]
    q_arr = psa_bundle["bic_inc_q"]
    n_sim = len(q_arr)
    os_idx = psa_bundle["sampled_os_bic_idx"]
    os_nms = psa_bundle["os_names"]
    os_raw = psa_bundle["raw_os_params_bic"]

    # 为 10,000 次 BIC-BMA 后验轨迹重建完整的未来条件生存函数（含背景死亡率校验）
    si_all = np.zeros((n_sim, len(t_grid)), dtype=float)
    sc_all = np.zeros((n_sim, len(t_grid)), dtype=float)
    for i in range(n_sim):
        nm = os_nms[os_idx[i]]
        k_arm = len(all_models["os_iza"][nm]["params"])
        si_all[i] = apply_bg_mortality_constraint(all_models["os_iza"][nm]["func"](t_grid, os_raw[i, :k_arm]), h_bg_step)
        sc_all[i] = apply_bg_mortality_constraint(all_models["os_che"][nm]["func"](t_grid, os_raw[i, 3:3 + k_arm]), h_bg_step)

    # Strong (2015) 条件后验未来事件时间生成：S(t_c + u) / S(t_c) 逆变换采样（共同随机数）
    rng = np.random.default_rng(seed + 77)
    u_i = rng.random((n_sim, len(surv_t_i)))
    u_c = rng.random((n_sim, len(surv_t_c)))
    t_after_i = np.full((n_sim, len(surv_t_i)), 120.0, dtype=float)
    t_after_c = np.full((n_sim, len(surv_t_c)), 120.0, dtype=float)
    for j, tc in enumerate(surv_t_i):
        idx_c = int(np.searchsorted(t_grid, tc))
        s0 = np.maximum(si_all[:, idx_c], 1e-9)
        target_s = u_i[:, j] * s0
        for r_i in range(n_sim):
            pos = idx_c + int(np.searchsorted(-si_all[r_i, idx_c:], -target_s[r_i]))
            t_after_i[r_i, j] = (t_grid[min(pos, len(t_grid) - 1)] - tc) if pos < len(t_grid) else (t_grid[-1] - tc + 30.0)
    for j, tc in enumerate(surv_t_c):
        idx_c = int(np.searchsorted(t_grid, tc))
        s0 = np.maximum(sc_all[:, idx_c], 1e-9)
        target_s = u_c[:, j] * s0
        for r_i in range(n_sim):
            pos = idx_c + int(np.searchsorted(-sc_all[r_i, idx_c:], -target_s[r_i]))
            t_after_c[r_i, j] = (t_grid[min(pos, len(t_grid) - 1)] - tc) if pos < len(t_grid) else (t_grid[-1] - tc + 30.0)

    wtp_3x = float(base_params["wtp_per_qaly"])
    wtp_2x = round((wtp_3x / 3.0) * 2.0, 0)
    retail_vial = float(base_params["izabren_price_per_mg"]) * 120.0

    # Two decision boundaries: Primary 2x GDP (-78%) & Comparative 3x GDP (-60%) under 2.75 mg/kg NMPA label
    anchors = [
        (f"2x GDP Primary (CNY {wtp_2x:,.0f}; -78% Anchor, CNY {retail_vial * 0.22:,.0f}/vial)", wtp_2x, 0.22),
        (f"3x GDP Upper (CNY {wtp_3x:,.0f}; -60% Anchor, CNY {retail_vial * 0.40:,.0f}/vial)", wtp_3x, 0.40),
    ]
    maturities = [
        ("50% OS Maturity (211 total events; +65 additional deaths)", 65),
        ("60% OS Maturity (253 total events; +107 additional deaths)", 107),
        ("Final OS Prespecified (61.6% maturity, 260 total events; +114 additional deaths)", 114),
        ("70% OS Maturity (295 total events; +149 additional deaths)", 149),
    ]

    all_t_after = np.hstack([t_after_i, t_after_c])
    final_260_stats = {}

    rows = []
    for anchor_lbl, w_eval, p_mult in anchors:
        c_disc = (c_ret - d_iza) + d_iza * p_mult
        inmb = q_arr * w_eval - c_disc
        prob_ce = float(np.mean(inmb > 0.0) * 100.0)
        mean_inmb = float(np.mean(inmb))
        ss_tot = float(np.sum((inmb - mean_inmb) ** 2))
        evpi_tot = compute_evpi(c_disc, q_arr, w_eval)
        evppi_os = min(
            compute_evppi_stratified_raw_survival(inmb, os_idx, os_nms, os_raw, all_models["os_iza"]),
            evpi_tot,
        )
        prev_evsi = 0.0
        for mat_lbl, d_add in maturities:
            # 行政截尾停机时间 tau: 恰好累积到第 d_add 例未来死亡的延长时间（月）
            tau = np.partition(all_t_after, d_add - 1, axis=1)[:, d_add - 1]
            d_i_obs = np.sum(t_after_i <= tau[:, None], axis=1)
            d_c_obs = np.sum(t_after_c <= tau[:, None], axis=1)
            py_i_obs = np.sum(np.minimum(t_after_i, tau[:, None]), axis=1)
            py_c_obs = np.sum(np.minimum(t_after_c, tau[:, None]), axis=1)
            # 两臂后截尾经验事件率对数 (+0.5 连续性修正，非 Schoenfeld 近似)
            log_rate_i = np.log((d_i_obs + 0.5) / np.maximum(py_i_obs, 1.0))
            log_rate_c = np.log((d_c_obs + 0.5) / np.maximum(py_c_obs, 1.0))
            log_hr_obs = log_rate_i - log_rate_c

            if d_add == 114 and "2x GDP" in anchor_lbl:
                final_260_stats = {
                    "log_rate_i_114": log_rate_i,
                    "log_rate_c_114": log_rate_c,
                    "log_hr_114": log_hr_obs,
                }

            g_hat_2d = _fit_cubic_spline_ridge_oof(
                np.column_stack([log_rate_i, log_rate_c]), inmb, n_knots=8, ridge_alpha=0.1, n_folds=5, seed=2026
            )
            g_hat_1d = _fit_cubic_spline_ridge_oof(
                log_hr_obs[:, None], inmb, n_knots=8, ridge_alpha=0.1, n_folds=5, seed=2026
            )
            evsi_raw = max(float(np.mean(np.maximum(0.0, g_hat_2d)) - max(0.0, float(np.mean(g_hat_2d)))), 0.0)
            evsi_1d = max(float(np.mean(np.maximum(0.0, g_hat_1d)) - max(0.0, float(np.mean(g_hat_1d)))), 0.0)
            oof_r2 = 1.0 - float(np.sum((inmb - g_hat_2d) ** 2)) / ss_tot if ss_tot > 1e-12 else 0.0
            oof_r2_1d = 1.0 - float(np.sum((inmb - g_hat_1d) ** 2)) / ss_tot if ss_tot > 1e-12 else 0.0
            evsi_val = float(np.clip(evsi_raw, prev_evsi, evppi_os))
            clipped = bool(abs(evsi_val - evsi_raw) > 1e-6)
            prev_evsi = evsi_val
            rows.append({
                "Decision_Boundary": anchor_lbl,
                "Vial_Price_CNY": round(retail_vial * p_mult, 0),
                "Prob_CE_Pct": round(prob_ce, 2),
                "Mean_INMB_CNY": round(mean_inmb, 0),
                "Target_OS_Maturity": mat_lbl,
                "Additional_OS_Events": d_add,
                "Median_Extra_Followup_Months": round(float(np.median(tau)), 2),
                "OOF_Regression_R2": round(oof_r2, 4),
                "EVPI_PerPatient_CNY": round(evpi_tot, 2),
                "OS_EVPPI_PerPatient_CNY": round(evppi_os, 2),
                "EVSI_Raw_CNY": round(evsi_raw, 2),
                "EVSI_PerPatient_CNY": round(evsi_val, 2),
                "EVSI_1D_LogHR_CNY": round(evsi_1d, 2),
                "OOF_R2_1D_LogHR": round(oof_r2_1d, 4),
                "Monotone_Clipped": clipped,
                "EVSI_Share_of_OS_EVPPI_Pct": round((evsi_val / evppi_os * 100.0) if evppi_os > 1e-6 else 0.0, 1),
                "EVSI_Share_of_EVPI_Pct": round((evsi_val / evpi_tot * 100.0) if evpi_tot > 1e-6 else 0.0, 1),
                "EVSI_Per10kPts_MillionCNY": round(evsi_val * 10000.0 / 1e6, 2),
                "Method_Classification": "Exploratory, scenario-based approximate EVSI (Strong 2015 post-cutoff conditional simulation + 5-fold OOF cubic spline)",
            })
    return pd.DataFrame(rows), final_260_stats


def run_wide_se_psa_sensitivity(param_df, base_params, base_curves, all_models, ae_totals, sub_costs,
                                psa_bundle, n_sim: int = 5000, seed: int = 2027):
    """
    v7.2 P1-3 (H-07): 放宽非生存参数离散度（Parameter SE/IQR 敏感性对照）PSA 与 VOI 稳健性对比：
      - 对比主模型二阶队列均值 SEM（weight 2.0 kg, RDI 0.015, u_pfs 0.041, u_pd 0.032, sub_mult 0.100）
        与放宽参数离散度（weight 5.0 kg, RDI 0.055 [IQR/3.92], u_pfs 0.080, u_pd 0.065, sub_mult 0.150）；
      - 验证商业挂网价下 0/5,000 成本有效与边界处未成熟 OS 仍为主导不确定性来源。
    """
    p_wide = param_df.copy()
    widen_map = {
        "patient_weight_kg": 5.0,
        "izabren_rdi": 0.055,
        "u_pfs": 0.080,
        "u_pd": 0.065,
        "subsequent_cost_multiplier": 0.150,
    }
    for k_p, new_se in widen_map.items():
        p_wide.loc[p_wide["param"] == k_p, "psa_se"] = new_se

    rng = np.random.default_rng(seed)
    samples = {row["param"]: sample_parameter(row, rng, n_sim) for _, row in p_wide.iterrows()}
    if "u_pfs" in samples and "u_pd" in samples:
        samples["u_pd"] = np.minimum(samples["u_pd"], samples["u_pfs"] - 1e-4)
    pkeys = list(samples.keys())

    # Reuse first n_sim BIC-BMA survival curves & indices from psa_bundle for fair apples-to-apples comparison
    t_m = psa_bundle["t_months"]
    h_bg_step, _ = build_china_bg_survival(t_m, baseline_age=60.0, prop_male=186.0 / 422.0)
    os_nms = psa_bundle["os_names"]
    pfs_nms = psa_bundle["pfs_names"]
    os_idx = psa_bundle["sampled_os_bic_idx"][:n_sim]
    pfs_idx = psa_bundle["sampled_pfs_bic_idx"][:n_sim]
    raw_os = psa_bundle["raw_os_params_bic"][:n_sim]
    raw_pfs = psa_bundle["raw_pfs_params_bic"][:n_sim]

    inc_c_ret = np.zeros(n_sim)
    drug_iza = np.zeros(n_sim)
    inc_q = np.zeros(n_sim)
    for i in range(n_sim):
        p_i = {k: float(samples[k][i]) for k in pkeys}
        os_nm = os_nms[os_idx[i]]
        pfs_nm = pfs_nms[pfs_idx[i]]
        k_o = len(all_models["os_iza"][os_nm]["params"])
        k_p = len(all_models["pfs_iza"][pfs_nm]["params"])
        si_os = apply_bg_mortality_constraint(all_models["os_iza"][os_nm]["func"](t_m, raw_os[i, :k_o]), h_bg_step)
        sc_os = apply_bg_mortality_constraint(all_models["os_che"][os_nm]["func"](t_m, raw_os[i, 3:3 + k_o]), h_bg_step)
        si_pfs = apply_bg_mortality_constraint(all_models["pfs_iza"][pfs_nm]["func"](t_m, raw_pfs[i, :k_p]), h_bg_step)
        sc_pfs = apply_bg_mortality_constraint(all_models["pfs_che"][pfs_nm]["func"](t_m, raw_pfs[i, 3:3 + k_p]), h_bg_step)
        si_pfs = np.minimum(si_pfs, si_os)
        sc_pfs = np.minimum(sc_pfs, sc_os)
        st_tup = (si_pfs, np.maximum(si_os - si_pfs, 0.0), si_os, sc_pfs, np.maximum(sc_os - sc_pfs, 0.0), sc_os)
        res_w = run_psm(p_i, base_curves, ae_totals, sub_costs, precomputed_surv=st_tup)
        inc_c_ret[i] = res_w["inc_cost"]
        drug_iza[i] = res_w["drug_iza"]
        inc_q[i] = res_w["inc_qaly"]

    wtp_3x = float(base_params["wtp_per_qaly"])
    wtp_1x = round(wtp_3x / 3.0, 0)
    wtp_2x = round((wtp_3x / 3.0) * 2.0, 0)
    st_std = summarize_psa_ispor(psa_bundle["bic_inc_c_retail"], psa_bundle["bic_inc_q"], wtp_1x, wtp_2x, wtp_3x)
    st_wide = summarize_psa_ispor(inc_c_ret, inc_q, wtp_1x, wtp_2x, wtp_3x)

    def voi_row(spec_lbl, c_r, d_i, q_a, o_idx, o_raw, st_s):
        c_78 = (c_r - d_i) + d_i * 0.22
        c_60 = (c_r - d_i) + d_i * 0.40
        evpi_2x = compute_evpi(c_78, q_a, wtp_2x)
        evpi_3x = compute_evpi(c_60, q_a, wtp_3x)
        os_2x = min(compute_evppi_stratified_raw_survival(q_a * wtp_2x - c_78, o_idx, os_nms, o_raw, all_models["os_iza"]), evpi_2x)
        os_3x = min(compute_evppi_stratified_raw_survival(q_a * wtp_3x - c_60, o_idx, os_nms, o_raw, all_models["os_iza"]), evpi_3x)
        return {
            "PSA_Parameterization": spec_lbl,
            "Iterations": len(q_a),
            "Retail_ICER_95UI_Low": round(st_s["icer_l"], 0),
            "Retail_ICER_95UI_High": round(st_s["icer_u"], 0),
            "Retail_ProbCE_2xGDP_Pct": round(st_s["prob_2x"], 2),
            "Retail_ProbCE_3xGDP_Pct": round(st_s["prob_3x"], 2),
            "EVPI_2xGDP_Minus78_CNY": round(evpi_2x, 2),
            "OS_EVPPI_Share_2xGDP_Pct": round((os_2x / evpi_2x * 100.0) if evpi_2x > 1e-6 else 0.0, 1),
            "EVPI_3xGDP_Minus60_CNY": round(evpi_3x, 2),
            "OS_EVPPI_Share_3xGDP_Pct": round((os_3x / evpi_3x * 100.0) if evpi_3x > 1e-6 else 0.0, 1),
        }

    return pd.DataFrame([
        voi_row("Standard 2nd-Order Cohort-Mean SEM (Primary BIC-BMA)",
                psa_bundle["bic_inc_c_retail"], psa_bundle["bic_drug_iza"], psa_bundle["bic_inc_q"],
                psa_bundle["sampled_os_bic_idx"], psa_bundle["raw_os_params_bic"], st_std),
        voi_row("Widened Parameter-Dispersion Sensitivity (Weight SD 5kg, RDI SE 0.055, Util 2x SE, Sub SE 0.15)",
                inc_c_ret, drug_iza, inc_q, os_idx, raw_os, st_wide),
    ])


# =============================================================================
# 模块 3：v6.0 中国性别分层体重 + Table S6/S10 周期延迟与离散减量拆分药瓶优化（消除 F-01 偏倚）
# =============================================================================
def run_innovation3_vial_optimization(base_curves, base_params, ae_totals, sub_costs, param_df=None, n_patients=100000, seed=2026):
    """
    直接复用 psm_model.get_cohort_vial_grid() 单一事实源（v7.2 C-01 动态从 param_df/base_params 传入 RDI 与 IQR）
    """
    base_rdi = float(base_params["izabren_rdi"])
    if param_df is not None and "izabren_rdi" in set(param_df["param"]):
        r_row = param_df[param_df["param"] == "izabren_rdi"].iloc[0]
        rdi_q25, rdi_q75 = float(r_row["low"]), float(r_row["high"])
    else:
        rdi_q25, rdi_q75 = 0.735, 0.960
    dose_per_inf = 0.5 * float(base_params["izabren_dose_mg_per_kg_cycle"])
    vgrid = get_cohort_vial_grid(
        n_patients=n_patients, seed=seed, base_rdi=base_rdi, rdi_q25=rdi_q25, rdi_q75=rdi_q75,
        dose_per_inf_mg_kg=dose_per_inf,
    )
    weights = vgrid["weights"]
    is_male = vgrid["is_male"]
    dose_inf = vgrid["dose_inf"]
    f_delay = vgrid["f_delay"]
    f_delay_hi = vgrid["f_delay_hi"]
    dose_inf_hi = vgrid["dose_inf_hi"]
    f_delay_early = vgrid["f_delay_early"]
    dose_inf_early = vgrid["dose_inf_early"]
    rdis_beta = vgrid["rdis_beta"]

    dose_wt_fixed_rdi = dose_per_inf * weights * base_params["izabren_rdi"]
    dose_beta = dose_per_inf * weights * rdis_beta
    dose_full = dose_per_inf * weights

    def optimal_dual_vial_mg(dose_arr, small=40.0):
        return np.ceil(dose_arr / small) * small

    def pivas_batch_vial_mg(dose_arr, vial=120.0, batch_size=3):
        n_trim = (len(dose_arr) // batch_size) * batch_size
        batched = dose_arr[:n_trim].reshape(-1, batch_size)
        return (np.ceil(np.sum(batched, axis=1) / vial) * vial) / batch_size

    def dose_banding_120_mg(dose_arr, tol=0.05):
        n_vials = np.ceil(dose_arr / (120.0 * (1.0 + tol)))
        billed = np.maximum(n_vials, 1.0) * 120.0
        admin = np.minimum(dose_arr, billed)
        return admin, billed

    base_res = run_psm(base_params, base_curves, ae_totals, sub_costs)
    base_mg_per_inf = dose_per_inf * base_params["patient_weight_kg"] * base_params["izabren_rdi"]
    eff_disc_cycles = base_res["drug_iza"] / ((2.0 * base_mg_per_inf) * base_params["izabren_price_per_mg"])

    retail_price_mg = base_params["izabren_price_per_mg"]
    retail_vial = retail_price_mg * 120.0
    wtp_3x = base_params["wtp_per_qaly"]
    wtp_2x = round((wtp_3x / 3.0) * 2.0, 0)
    ex = base_params["exchange_rate"]
    non_drug_inc_cost = base_res["inc_cost"] - base_res["drug_iza"]
    inc_q = base_res["inc_qaly"]

    admin_band5, billed_band5 = dose_banding_120_mg(dose_inf, tol=0.05)

    # P0.2 体重均重与个体体重分布（标准差 ±25%、对数正态偏态、固定 65.0 kg 均重平移）及名义 2.5 mg/kg 对照情景（100,000 人网格）
    vg_sd_lo = get_cohort_vial_grid(n_patients=n_patients, seed=seed, base_rdi=base_rdi, rdi_q25=rdi_q25, rdi_q75=rdi_q75, sd_mult=0.75, dose_per_inf_mg_kg=dose_per_inf)
    vg_sd_hi = get_cohort_vial_grid(n_patients=n_patients, seed=seed, base_rdi=base_rdi, rdi_q25=rdi_q25, rdi_q75=rdi_q75, sd_mult=1.25, dose_per_inf_mg_kg=dose_per_inf)
    vg_logn = get_cohort_vial_grid(n_patients=n_patients, seed=seed, base_rdi=base_rdi, rdi_q25=rdi_q25, rdi_q75=rdi_q75, dist_form="lognormal", dose_per_inf_mg_kg=dose_per_inf)
    wt_mean_nhc = 69.6 * (186.0 / 422.0) + 59.0 * (236.0 / 422.0)
    vg_65 = get_cohort_vial_grid(n_patients=n_patients, seed=seed, base_rdi=base_rdi, rdi_q25=rdi_q25, rdi_q75=rdi_q75, mean_shift_kg=65.0 - wt_mean_nhc, dose_per_inf_mg_kg=dose_per_inf)
    vg_nom25 = get_cohort_vial_grid(n_patients=n_patients, seed=seed, base_rdi=base_rdi, rdi_q25=rdi_q25, rdi_q75=rdi_q75, dose_per_inf_mg_kg=2.5)

    strategies = [
        ("0a. Primary Base Case (Fixed 65.0 kg, NMPA label 2.75 mg/kg, RDI 84.3%, exact-mg)", "Base_65kg", 1.0, np.array([base_mg_per_inf]), np.array([base_mg_per_inf])),
        ("0b. Bridge: Researcher sex-weighted NHC-2020 means (63.7 kg), 2.75 mg/kg, RDI 84.3%, exact-mg", "Bridge_WeightOnly", 1.0, dose_wt_fixed_rdi, dose_wt_fixed_rdi),
        ("1. Exploratory exact-mg bridge (63.7 kg, Midpoint scenario RDI split, 2.75 mg/kg)", "Chinese_Dist_DiscreteDelay", f_delay, dose_inf, dose_inf),
        ("2. Exploratory 120 mg single-use vial (Midpoint scenario RDI split, f_delay=0.927)", "Real_World_StatusQuo", f_delay, dose_inf, np.ceil(dose_inf / 120.0) * 120.0),
        ("2b. Sensitivity: 120 mg vial High-Delay scenario split (f_delay=0.871)", "Sensitivity_HighDelay", f_delay_hi, dose_inf_hi, np.ceil(dose_inf_hi / 120.0) * 120.0),
        ("2c. Sensitivity: 120 mg vial Zero-Delay Beta_IQR scenario (f_delay=1.000)", "Sensitivity_ZeroDelay", 1.0, dose_beta, np.ceil(dose_beta / 120.0) * 120.0),
        ("2d. Sensitivity: 120 mg vial Early Dose-Reduction timing scenario (f_delay=0.973)", "Sensitivity_EarlyRed", f_delay_early, dose_inf_early, np.ceil(dose_inf_early / 120.0) * 120.0),
        ("2e. Sensitivity: Weight SD -25% assumption (M 7.88 / F 6.75 kg, 120 mg vial)", "Sensitivity_WeightDist", vg_sd_lo["f_delay"], vg_sd_lo["dose_inf"], np.ceil(vg_sd_lo["dose_inf"] / 120.0) * 120.0),
        ("2f. Sensitivity: Weight SD +25% assumption (M 13.13 / F 11.25 kg, 120 mg vial)", "Sensitivity_WeightDist", vg_sd_hi["f_delay"], vg_sd_hi["dose_inf"], np.ceil(vg_sd_hi["dose_inf"] / 120.0) * 120.0),
        ("2g. Sensitivity: Log-normal right-skewed weight assumption (same sex means & SDs, 120 mg)", "Sensitivity_WeightDist", vg_logn["f_delay"], vg_logn["dose_inf"], np.ceil(vg_logn["dose_inf"] / 120.0) * 120.0),
        ("2h. Sensitivity: Fixed 65.0 kg shifted cohort mean weight (120 mg single-use vial)", "Sensitivity_WeightDist", vg_65["f_delay"], vg_65["dose_inf"], np.ceil(vg_65["dose_inf"] / 120.0) * 120.0),
        ("2i. Sensitivity: Nominal 2.5 mg/kg without 10% label compensation (120 mg single-use vial)", "Sensitivity_NominalDose", vg_nom25["f_delay"], vg_nom25["dose_inf"], np.ceil(vg_nom25["dose_inf"] / 120.0) * 120.0),
        ("3. Exploratory 120 mg single-use vial (Full RDI 100%, no delay/reduction)", "Full_Dose_StatusQuo", 1.0, dose_full, np.ceil(dose_full / 120.0) * 120.0),
        ("4. Exploratory clinical dose-banding: ±5% tolerance (120 mg vial, <=126 mg -> 1 vial)", "Clinical_DoseBanding", f_delay, admin_band5, billed_band5),
        ("5. Theoretical supplementary packaging: 120 mg + 60 mg (unapproved)", "Theoretical_SupplementaryVial", f_delay, dose_inf, optimal_dual_vial_mg(dose_inf, 60.0)),
        ("6. Theoretical supplementary packaging: 120 mg + 40 mg (unapproved)", "Theoretical_SupplementaryVial", f_delay, dose_inf, optimal_dual_vial_mg(dose_inf, 40.0)),
        ("7. Non-compliant theoretical upper bound: PIVAS 3-patient vial-sharing", "Theoretical_PIVAS", f_delay, dose_inf[:(n_patients // 3) * 3], pivas_batch_vial_mg(dose_inf, 120.0, 3)),
        ("8. Non-compliant theoretical upper bound: PIVAS 5-patient vial-sharing", "Theoretical_PIVAS", f_delay, dose_inf[:(n_patients // 5) * 5], pivas_batch_vial_mg(dose_inf, 120.0, 5)),
    ]

    rows = []
    for label, tag, f_mult, d_admin, d_billed in strategies:
        mean_admin = float(f_mult * np.mean(d_admin))
        mean_billed = float(f_mult * np.mean(d_billed))
        waste_mg = mean_billed - mean_admin
        waste_pct = (waste_mg / mean_billed) * 100.0
        drug_tot = eff_disc_cycles * (2.0 * mean_billed) * retail_price_mg
        waste_cost_patient = eff_disc_cycles * (2.0 * waste_mg) * retail_price_mg
        inc_cost = non_drug_inc_cost + drug_tot
        icer = inc_cost / inc_q
        max_price_mg_2x = (inc_q * wtp_2x - non_drug_inc_cost) / (eff_disc_cycles * 2.0 * mean_billed)
        max_vial_2x = max(max_price_mg_2x * 120.0, 0.0)
        req_disc_2x = (1.0 - max_vial_2x / retail_vial) * 100.0
        max_price_mg_3x = (inc_q * wtp_3x - non_drug_inc_cost) / (eff_disc_cycles * 2.0 * mean_billed)
        max_vial_3x = max(max_price_mg_3x * 120.0, 0.0)
        req_disc = (1.0 - max_vial_3x / retail_vial) * 100.0

        rows.append({
            "Strategy": label,
            "Category": tag,
            "Cycle_Delay_Freq_Factor": round(float(f_mult), 4),
            "Mean_Admin_mg_per_Infusion": round(mean_admin, 1),
            "Mean_Billed_mg_per_Infusion": round(mean_billed, 1),
            "Wasted_mg_per_Infusion": round(waste_mg, 1),
            "Wastage_Rate_Pct": round(waste_pct, 1),
            "Discounted_Drug_Cost_CNY": round(drug_tot, 0),
            "Wasted_Cost_PerPatient_CNY": round(waste_cost_patient, 0),
            "ICER_CNY_per_QALY": round(icer, 0),
            "ICER_USD_per_QALY": round(icer / ex, 0),
            "Max_120mg_Vial_2xGDP_CNY": round(max_vial_2x, 0),
            "Required_Reduction_2xGDP_Pct": round(req_disc_2x, 1),
            "Max_120mg_Vial_3xGDP_CNY": round(max_vial_3x, 0),
            "Required_NRDL_Discount_Pct": round(req_disc, 1),
        })

    vial_df = pd.DataFrame(rows)
    sim_data = {
        "weights": weights, "is_male": is_male, "rdis_real": rdis_beta,
        "a_rdi": vgrid["a_rdi"], "b_rdi": vgrid["b_rdi"],
        "f_delay": f_delay, "f_dose": vgrid["f_dose"],
    }
    return vial_df, sim_data


# =============================================================================
# 出版级 600 DPI 三张全新创新图表（Fig 5, Fig 6, Fig 7）
# =============================================================================
def plot_innovation_figures(all_models, psa_bundle, evpi_df, evppi_df, vial_df, sim_data, base_params, out_dir):
    t_m = psa_bundle["t_months"]
    wtp_3x = base_params["wtp_per_qaly"]
    wtp_2x = round((wtp_3x / 3.0) * 2.0, 0)

    # --- 图 5：全池 AIC 模型平均（含 RP-Spline / Gamma / Weibull / Log-logistic）与结构不确定性 CEAC ---
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9))
    colors_m = {
        "RP-Spline": "#ff7f0e",
        "Gamma": "#9467bd",
        "Weibull": "#1f77b4",
        "Log-logistic": "#2ca02c",
        "Log-normal": "#8c564b",
        "Gompertz": "#7f7f7f",
    }
    axes[0].plot(t_m, psa_bundle["s_bg"], color="#555555", lw=1.3, ls="-.", label="China Life Table (Plausibility Check)")
    for item in psa_bundle["w_os_full"]:
        nm, wt = item["name"], item["weight"]
        if wt < 0.01:
            continue
        s_i = all_models["os_iza"][nm]["func"](t_m, all_models["os_iza"][nm]["params"])
        axes[0].plot(t_m, s_i, color=colors_m.get(nm, "gray"), lw=1.4, ls="--", alpha=0.82,
                     label=f"Iza-bren OS: {nm} (w={wt*100:.1f}%)")
    axes[0].plot(t_m, psa_bundle["os_i_full"], color="#0b2545", lw=2.5, ls="-", label="Iza-bren OS: Frequentist AIC-MA (Full Pool)")
    axes[0].plot(t_m, psa_bundle["os_i_bic"], color="#17becf", lw=2.0, ls=":", label="Iza-bren OS: Uniform-Prior BIC-BMA (TSD 21)")
    axes[0].plot(t_m, psa_bundle["os_c_full"], color="#b22222", lw=2.2, ls="-", label="Chemo OS: Frequentist AIC-MA")
    axes[0].set_title("A. OS Extrapolation: Frequentist AIC-MA & Uniform-Prior BIC-BMA")
    axes[0].set_xlabel("Time (Months)")
    axes[0].set_ylabel("Survival Probability")
    axes[0].set_xlim(0, 120)
    axes[0].set_ylim(0, 1.03)
    axes[0].legend(frameon=True, facecolor="white", edgecolor="#e0e0e0", loc="center right",
                   bbox_to_anchor=(0.99, 0.54), fontsize=7.4)

    wtp_grid = np.linspace(0, 1200000, 121)
    bic_c_78 = (psa_bundle["bic_inc_c_retail"] - psa_bundle["bic_drug_iza"]) + psa_bundle["bic_drug_iza"] * 0.22
    p_single = [float(np.mean((psa_bundle["single_inc_q"] * w - psa_bundle["single_inc_c_retail"]) > 0) * 100.0) for w in wtp_grid]
    p_struct = [float(np.mean((psa_bundle["bic_inc_q"] * w - psa_bundle["bic_inc_c_retail"]) > 0) * 100.0) for w in wtp_grid]
    p_nrdl60 = [float(np.mean((psa_bundle["bic_inc_q"] * w - psa_bundle["bic_inc_c_nrdl55"]) > 0) * 100.0) for w in wtp_grid]
    p_nrdl78 = [float(np.mean((psa_bundle["bic_inc_q"] * w - bic_c_78) > 0) * 100.0) for w in wtp_grid]

    axes[1].plot(wtp_grid / 1e4, p_single, color="#1f77b4", lw=2.0, ls="--", label="Single-Model PSA (Official price)")
    axes[1].plot(wtp_grid / 1e4, p_struct, color="#0b2545", lw=2.3, ls="-", label="BIC-BMA Structural PSA (Official; TSD 21)")
    axes[1].plot(wtp_grid / 1e4, p_nrdl78, color="#e377c2", lw=2.3, ls="-", label="BIC-BMA Structural PSA (−78% Primary Anchor)")
    axes[1].plot(wtp_grid / 1e4, p_nrdl60, color="#2ca02c", lw=2.1, ls="-.", label="BIC-BMA Structural PSA (−60% Upper Anchor)")
    axes[1].axvline(wtp_3x / 1e4, color="#d62728", lw=1.4, ls="--", label=f"WTP = 3x GDP Upper (CNY {wtp_3x:,.0f})")
    axes[1].axvline(wtp_2x / 1e4, color="#9467bd", lw=1.4, ls=":", label=f"WTP = 2x GDP Primary (CNY {wtp_2x:,.0f})")
    axes[1].set_title("B. Impact of Structural Uncertainty on CEAC (n=10,000)")
    axes[1].set_xlabel("Willingness-to-Pay Threshold (10,000 CNY / QALY)")
    axes[1].set_ylabel("Probability Iza-bren is Cost-Effective (%)")
    axes[1].set_xlim(0, 120)
    axes[1].set_ylim(0, 103)
    axes[1].legend(frameon=False, loc="lower right", fontsize=7.8)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig5_model_averaging_structural_psa.png"), bbox_inches="tight")
    plt.close()

    # --- 图 6：EVPI 曲线（含 2x Primary -78% 与 3x Upper -60%）+ 主基准 2x GDP (-78%, 动态计算 P(CE)) 5 组 EVPPI ---
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9))
    retail_v = float(base_params["izabren_price_per_mg"]) * 120.0
    axes[0].plot(evpi_df["WTP_CNY_per_QALY"] / 1e4, evpi_df["EVPI_Retail_PerPatient_CNY"] / 1e4,
                 color="#1f77b4", lw=2.0, ls="--", label=f"Official listed price (CNY {retail_v:,.0f}/vial)")
    axes[0].plot(evpi_df["WTP_CNY_per_QALY"] / 1e4, evpi_df["EVPI_NRDL75_PerPatient_CNY"] / 1e4,
                 color="#d62728", lw=2.4, ls="-", label=f"−78% primary anchor (CNY {retail_v*0.22:,.0f}/vial; BIC-BMA)")
    axes[0].plot(evpi_df["WTP_CNY_per_QALY"] / 1e4, evpi_df["EVPI_NRDL55_PerPatient_CNY"] / 1e4,
                 color="#ff7f0e", lw=2.0, ls="-.", label=f"−60% upper anchor (CNY {retail_v*0.40:,.0f}/vial; BIC-BMA)")
    axes[0].axvline(wtp_2x / 1e4, color="#9467bd", lw=1.4, ls=":", label=f"2x GDP Primary (CNY {wtp_2x:,.0f})")
    axes[0].axvline(wtp_3x / 1e4, color="#2ca02c", lw=1.4, ls="--", label=f"3x GDP Upper (CNY {wtp_3x:,.0f})")
    axes[0].set_title("A. Expected Value of Perfect Information (BIC-BMA, Per Patient)")
    axes[0].set_xlabel("Willingness-to-Pay Threshold (10,000 CNY / QALY)")
    axes[0].set_ylabel("Per-Patient EVPI (10,000 CNY)")
    axes[0].set_xlim(5, 100)
    axes[0].set_ylim(0, max(float(evpi_df["EVPI_Retail_PerPatient_CNY"].max() / 1e4),
                            float(evpi_df["EVPI_NRDL55_PerPatient_CNY"].max() / 1e4),
                            float(evpi_df["EVPI_NRDL75_PerPatient_CNY"].max() / 1e4)) * 1.32)
    axes[0].legend(frameon=True, facecolor="white", edgecolor="#e0e0e0", loc="upper right", fontsize=7.5)

    ev_plot = evppi_df.iloc[::-1].copy()
    short_labels = [
        lbl.replace(" (Immature Interim OS)", "\n(Immature Interim OS)")
           .replace(" (PFS, PD & AE Disutility)", "\n(PFS, PD & AE)")
           .replace("Body Weight & Relative Dose Intensity (RDI)", "Body Weight & Relative\nDose Intensity (RDI)")
           .replace(" (Subsequent, G-CSF, Chemo, AE)", "\n(Subsequent, G-CSF, Chemo)")
        for lbl in ev_plot["Parameter_Group"]
    ]
    y_pos = np.arange(len(ev_plot))
    bar_colors = ["#c0392b" if "OS Survival" in s else "#4c78a8" for s in ev_plot["Parameter_Group"]]
    bars = axes[1].barh(y_pos, ev_plot["EVPPI_PerPatient_CNY"], height=0.58, color=bar_colors)
    max_val = max(float(ev_plot["EVPPI_PerPatient_CNY"].max()), 1.0)
    for bar, (_, row) in zip(bars, ev_plot.iterrows()):
        w_val = bar.get_width()
        axes[1].text(w_val + max_val * 0.02, bar.get_y() + bar.get_height() / 2,
                     f"CNY {w_val:,.0f} ({row['Share_of_Total_EVPI_Pct']:.1f}%)",
                     va="center", ha="left", fontsize=8.0, color="#222222")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(short_labels, fontsize=8.3)
    axes[1].set_xlim(0, max_val * 1.46)
    axes[1].set_xlabel(f"Per-Patient EVPPI (CNY) at −78% Anchor & 2x GDP Primary [BIC-BMA; Non-additive]")
    axes[1].set_title("B. 5-Fold CV Stratified Raw-Parameter EVPPI (2x GDP Primary)")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig6_evpi_evppi_voi.png"), bbox_inches="tight")
    plt.close()

    # --- 图 7：中国患者体重分布“减量不省费陷阱” + Table S6/S10 延迟与离散减量包装优化对比 ---
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.1))
    wt_grid = np.linspace(38, 102, 400)
    mean_fdose = float(sim_data["f_dose"])
    dose_per_inf_plt = 0.5 * float(base_params["izabren_dose_mg_per_kg_cycle"])
    dose_grid = dose_per_inf_plt * wt_grid * mean_fdose
    bill_120 = np.ceil(dose_grid / 120.0) * 120.0
    bill_40 = np.ceil(dose_grid / 40.0) * 40.0

    ax_hist = axes[0].twinx()
    ax_hist.hist(sim_data["weights"], bins=36, range=(38, 102), density=True,
                 color="#d0e1f9", alpha=0.55, edgecolor="none")
    ax_hist.set_ylabel("Patient Density", color="#5a7d9a", fontsize=9)
    ax_hist.tick_params(axis="y", colors="#5a7d9a")
    ax_hist.spines["top"].set_visible(False)
    ax_hist.set_ylim(0, 0.065)

    axes[0].plot(wt_grid, bill_120, color="#d62728", lw=2.2, label="Billed: 120 mg vial only")
    axes[0].plot(wt_grid, bill_40, color="#2ca02c", lw=2.0, ls="--", label="Billed: theoretical 120 + 40 mg")
    axes[0].plot(wt_grid, dose_grid, color="#1f77b4", lw=1.8, ls=":", label=f"Scenario mean delivered dose (f_dose={mean_fdose*100:.1f}%)")
    axes[0].fill_between(wt_grid, dose_grid, bill_120, color="#f8c4c4", alpha=0.35, label="Wasted drug (120 mg only)")
    axes[0].set_zorder(ax_hist.get_zorder() + 1)
    axes[0].patch.set_visible(False)
    axes[0].set_xlim(38, 102)
    axes[0].set_ylim(0, 390)
    axes[0].set_xlabel("Assumed Patient Body Weight (kg) [NHC Sex Means; Trial 55.9% F / 44.1% M]")
    axes[0].set_ylabel("Iza-bren Dose / Billed Amount per Infusion (mg)")
    axes[0].set_title("A. Exploratory Step-Function Vial Wastage Across Weights")
    axes[0].legend(frameon=True, facecolor="white", edgecolor="#dddddd", loc="upper left", fontsize=7.5)

    # Panel B 展示核心 8 种探索性策略
    keep_cats = [
        "Chinese_Dist_DiscreteDelay", "Real_World_StatusQuo", "Sensitivity_HighDelay",
        "Clinical_DoseBanding", "Theoretical_SupplementaryVial", "Theoretical_PIVAS",
    ]
    v_plot = vial_df[vial_df["Category"].isin(keep_cats)].reset_index(drop=True)
    short_names = [
        "Exact-mg\n(Midpoint)",
        "120 mg only\n(Midpoint)",
        "120 mg\n(Hi-Delay)",
        "120 mg\n(±5% band)",
        "120 + 60 mg\n(theoretical)",
        "120 + 40 mg\n(theoretical)",
        "PIVAS 3-pt\n(non-compliant)",
        "PIVAS 5-pt\n(non-compliant)",
    ]
    x_pos = np.arange(len(v_plot))
    icers_k = v_plot["ICER_CNY_per_QALY"].to_numpy() / 1e3
    wastes = v_plot["Wastage_Rate_Pct"].to_numpy()
    b_cols = ["#1f77b4", "#d62728", "#b55a5a", "#9467bd", "#ff7f0e", "#2ca02c", "#17becf", "#2b8cbe"]

    bars = axes[1].bar(x_pos, icers_k, width=0.56, color=b_cols, alpha=0.92)
    for bar, ic, ws in zip(bars, icers_k, wastes):
        axes[1].text(bar.get_x() + bar.get_width() / 2, ic + 18,
                     f"{ic:,.0f}k\n({ws:.1f}%)", ha="center", va="bottom", fontsize=7.5, color="#222222")
    axes[1].axhline(wtp_2x / 1e3, color="#9467bd", lw=1.4, ls=":", label=f"2x GDP Primary (CNY {wtp_2x/1e3:,.0f}k/QALY)")
    axes[1].axhline(wtp_3x / 1e3, color="#2ca02c", lw=1.4, ls="--", label=f"3x GDP Upper (CNY {wtp_3x/1e3:,.0f}k/QALY)")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(short_names, fontsize=7.6, rotation=18, ha="right")
    axes[1].set_ylim(0, max(icers_k) * 1.24)
    axes[1].set_ylabel("ICER (1,000 CNY / QALY)  [Top: ICER (Waste %)]")
    axes[1].set_title("B. Economic Impact of Vial-Size & PIVAS Optimization")
    axes[1].legend(frameon=False, loc="upper right", fontsize=8.0)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig7_vial_wastage_optimization.png"), bbox_inches="tight")
    plt.close()


# =============================================================================
# 主入口
# =============================================================================
def main(n_psa: int = 10000):
    t0 = time.time()
    data_dir = os.path.join(PROJECT_DIR, "data")
    out_dir = os.path.join(PROJECT_DIR, "outputs")
    os.makedirs(out_dir, exist_ok=True)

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
    print(f"[BASE] 联合最优标准分布族 (t>=12m 无交叉): PFS = {pfs_fam}, OS = {os_fam}")

    param_df = pd.read_csv(os.path.join(data_dir, "parameters.csv"))
    base_params = {row["param"]: float(row["base"]) for _, row in param_df.iterrows()}
    ae_df = pd.read_csv(os.path.join(data_dir, "ae_parameters.csv"))
    sub_df = pd.read_csv(os.path.join(data_dir, "subsequent_therapy.csv"))
    ae_totals = compute_ae_totals(ae_df, include_all_aes=False)
    sub_costs = compute_subsequent_cycle_costs(sub_df, discount_rate=base_params["discount_rate"])

    # 1) 创新点 1：全池 AIC 模型平均 + 结构不确定性 PSA + 生命表合理性核验
    ma_df, weights_df, psa_bundle = run_innovation1_model_averaging(
        km_raw, all_models, base_curves, param_df, base_params, ae_totals, sub_costs, n_sim=n_psa
    )
    ma_df.to_csv(os.path.join(out_dir, "innovation1_model_averaging.csv"), index=False)
    weights_df.to_csv(os.path.join(out_dir, "innovation1_akaike_weights.csv"), index=False)

    # 2) 创新点 2：EVPI & 5 折 CV 分层原始 MLE 参数 Strong-Oakley-Brennan 分组 EVPPI (2x Primary + 3x Upper) + 多池多价敏感性
    evpi_df, evppi_df, evppi_2x_df, voi_sens_df, pop_5yr, evpi_nrdl55, evpi_nrdl75, evpi_ret_2x, evpi_ret_3x = run_innovation2_voi(
        psa_bundle, all_models, base_params
    )
    evpi_df.to_csv(os.path.join(out_dir, "innovation2_evpi_curve.csv"), index=False)
    evppi_df.to_csv(os.path.join(out_dir, "innovation2_evppi_groups.csv"), index=False)
    evppi_2x_df.to_csv(os.path.join(out_dir, "innovation2_evppi_groups_2x_primary.csv"), index=False)
    voi_sens_df.to_csv(os.path.join(out_dir, "innovation2_voi_sensitivity.csv"), index=False)

    # 2b) P1-1: 等待 PANKU-Lung01 最终 OS 成熟的预期样本信息价值 (Strong et al. 2015 exploratory approximate EVSI)
    evsi_df, final_260_stats = run_evsi_final_os(psa_bundle, all_models, base_params)
    evsi_df.to_csv(os.path.join(out_dir, "innovation2_evsi_final_os.csv"), index=False)

    # 2c) P1-3 (H-07): 放宽非生存参数 SE/IQR 的 PSA 与 VOI 敏感性对照
    wide_psa_df = run_wide_se_psa_sensitivity(param_df, base_params, base_curves, all_models, ae_totals, sub_costs, psa_bundle)
    wide_psa_df.to_csv(os.path.join(out_dir, "psa_wide_se_sensitivity.csv"), index=False)

    # 3) 探索性模块：中国性别分层体重分布 + 情景化 RDI 拆分药瓶优化（C-01 动态挂钩 param_df）
    vial_df, sim_data = run_innovation3_vial_optimization(base_curves, base_params, ae_totals, sub_costs, param_df=param_df)
    vial_df.to_csv(os.path.join(out_dir, "innovation3_vial_optimization.csv"), index=False)

    # 3b) 导出 R 跨平台校验专用原始 MLE 协方差与 10,000 次 BIC-BMA VOI 抽样矩阵（供 validate_in_r.R 同步验证）
    cov_rows = []
    for k_c in ["pfs_iza", "pfs_che", "os_iza", "os_che"]:
        for nm_d, m_d in all_models[k_c].items():
            p_v = m_d["params"]
            V_m = m_d["cov"]
            se_v = np.sqrt(np.maximum(np.diag(V_m), 0.0))
            cov_rows.append({
                "curve": k_c,
                "distribution": m_d["name"],
                "p0": float(p_v[0]),
                "p1": float(p_v[1]) if len(p_v) >= 2 else np.nan,
                "p2": float(p_v[2]) if len(p_v) >= 3 else np.nan,
                "se0": float(se_v[0]),
                "se1": float(se_v[1]) if len(se_v) >= 2 else np.nan,
                "se2": float(se_v[2]) if len(se_v) >= 3 else np.nan,
                "cov01": float(V_m[0, 1]) if len(p_v) >= 2 else np.nan,
            })
    pd.DataFrame(cov_rows).to_csv(os.path.join(out_dir, "python_mle_cov.csv"), index=False)

    wtp_3x_v = float(base_params["wtp_per_qaly"])
    wtp_2x_v = round((wtp_3x_v / 3.0) * 2.0, 0)
    bic_c_78_v = (psa_bundle["bic_inc_c_retail"] - psa_bundle["bic_drug_iza"]) + psa_bundle["bic_drug_iza"] * 0.22
    ps_exp = psa_bundle["param_samples"]
    voi_draw_dict = {
        "inmb_nrdl55": psa_bundle["bic_inc_q"] * wtp_3x_v - psa_bundle["bic_inc_c_nrdl55"],
        "inmb_nrdl75_2x": psa_bundle["bic_inc_q"] * wtp_2x_v - bic_c_78_v,
        "evsi_lri_114": final_260_stats["log_rate_i_114"],
        "evsi_lrc_114": final_260_stats["log_rate_c_114"],
        "os_model": [psa_bundle["os_names"][idx] for idx in psa_bundle["sampled_os_bic_idx"]],
        "pfs_model": [psa_bundle["pfs_names"][idx] for idx in psa_bundle["sampled_pfs_bic_idx"]],
        "u_pfs": ps_exp["u_pfs"],
        "u_pd": ps_exp["u_pd"],
        "ae_disutility_multiplier": ps_exp["ae_disutility_multiplier"],
        "patient_weight_kg": ps_exp["patient_weight_kg"],
        "izabren_rdi": ps_exp["izabren_rdi"],
        "patient_bsa_m2": ps_exp["patient_bsa_m2"],
        "subsequent_cost_multiplier": ps_exp["subsequent_cost_multiplier"],
        "subsequent_cost_multiplier_iza": ps_exp["subsequent_cost_multiplier_iza"],
        "subsequent_cost_multiplier_che": ps_exp["subsequent_cost_multiplier_che"],
        "gcsf_primary_cost_per_cycle": ps_exp["gcsf_primary_cost_per_cycle"],
        "prop_gcsf_primary_iza": ps_exp["prop_gcsf_primary_iza"],
        "pemetrexed_price_per_500mg": ps_exp["pemetrexed_price_per_500mg"],
        "ae_cost_multiplier": ps_exp["ae_cost_multiplier"],
    }
    for j in range(6):
        voi_draw_dict[f"os_p{j}"] = psa_bundle["raw_os_params_bic"][:, j]
        voi_draw_dict[f"pfs_p{j}"] = psa_bundle["raw_pfs_params_bic"][:, j]
    pd.DataFrame(voi_draw_dict).to_csv(os.path.join(out_dir, "python_psa_voi_draws.csv"), index=False)

    # 4) 绘制 3 张 600 DPI 出版级创新图表（Fig 6B 对齐 2x GDP 主基准 -75% 锚点）
    plot_innovation_figures(all_models, psa_bundle, evpi_df, evppi_2x_df, vial_df, sim_data, base_params, out_dir)

    print("\n================ [创新点 1] 模型平均与结构不确定性对比 ================")
    print(ma_df[["Model_Specification", "Inc_Cost_CNY", "Inc_QALYs", "ICER_CNY_per_QALY", "PSA_ICER_95UI_Low", "PSA_ICER_95UI_High", "Prob_CE_2xGDP_Pct", "Prob_CE_3xGDP_Pct"]].to_string(index=False))

    print(f"\n================ [创新点 2-主基准] 严格原始参数 S-O-B 人均 EVPI/EVPPI (Full-Pool BIC-BMA @ -78% & 2x GDP Primary; 非可加) ================")
    print(f"  -78% 主锚点人均 EVPI = CNY {evpi_nrdl75:,.0f}/人 (每万例 = CNY {evpi_nrdl75*1e4/1e6:,.2f}M)")
    print(evppi_2x_df[["Parameter_Group", "Estimation_Method", "EVPPI_PerPatient_CNY", "Share_of_Total_EVPI_Pct", "EVPPI_Per10kPts_MillionCNY"]].to_string(index=False))

    print(f"\n================ [创新点 2-对照] 严格原始参数 S-O-B 人均 EVPI/EVPPI (Full-Pool BIC-BMA @ -60% & 3x GDP Upper; 非可加) ================")
    print(f"  商业挂网价参考 EVPI: 2x GDP = CNY {evpi_ret_2x:.0f}/人, 3x GDP = CNY {evpi_ret_3x:.0f}/人")
    print(f"  -60% 价位条件人均 EVPI = CNY {evpi_nrdl55:,.0f}/人 (每万例 = CNY {evpi_nrdl55*1e4/1e6:,.2f}M)")
    print(evppi_df[["Parameter_Group", "Estimation_Method", "EVPPI_PerPatient_CNY", "Share_of_Total_EVPI_Pct", "EVPPI_Per10kPts_MillionCNY"]].to_string(index=False))
    print("\n================ [创新点 2b] 多模型池 × 多假设价位人均 VOI 敏感性 (2x Primary & 3x Upper GDP) ================")
    print(voi_sens_df[["WTP_Benchmark", "NRDL_Discount_Pct", "Vial_Price_CNY", "BMA_Pool", "Prob_CE_Pct", "EVPI_PerPatient_CNY", "OS_EVPPI_PerPatient_CNY", "OS_Share_of_EVPI_Pct"]].to_string(index=False))

    print(f"\n================ [探索性模块] 情景化 RDI 拆分药瓶浪费与规格优化 (Midpoint f_delay={sim_data['f_delay']:.3f}, f_dose={sim_data['f_dose']:.3f}) ================")
    print(vial_df[["Strategy", "Wastage_Rate_Pct", "Wasted_Cost_PerPatient_CNY", "ICER_CNY_per_QALY", "Max_120mg_Vial_2xGDP_CNY", "Required_Reduction_2xGDP_Pct", "Max_120mg_Vial_3xGDP_CNY", "Required_NRDL_Discount_Pct"]].to_string(index=False))

    print(f"\n[DONE] 全套精修高级方法学模块运行完毕！总耗时 {time.time() - t0:.1f} 秒。")


if __name__ == "__main__":
    main(n_psa=10000)
