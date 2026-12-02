# -*- coding: utf-8 -*-
"""
3-State Partitioned Survival Model (PSM) for Cost-Effectiveness Analysis in China
Case Study: Izalontamab brengitecan (iza-bren / BL-B01D1) vs Platinum-based Chemotherapy
Trial Reference: PANKU-Lung01 (The Lancet, Published Online Oct 26, 2026; DOI: 10.1016/S0140-6736(26)02026-X)

终极 SCI 审稿级核心功能（全面对标 2025 版《中国药物经济学评价指南》及顶刊/高区肿瘤药物经济学标准）：
1. 7 种参数与柔性生存模型（基于全文与附录重建的真实 PFS + OS IPD 精确 MLE 拟合 + 无分层 Cox HR 反向验证）：
   - 6 种标准参数分布：Exponential / Weibull / Gamma / Log-logistic / Log-normal / Gompertz；
   - 1 种柔性样条模型：Royston-Parmar 1-knot 自然三次样条（对数累积风险尺度，Scenario 1 交叉验证）；
   - 自动计算 LogLik / AIC / BIC、5年/10年外推生存率临床合理性校验及数值 Hessian 协方差矩阵。
2. 100% 真实数据驱动（全面对齐 2025 版《中国药物经济学评价指南》）：
   - 4.5%/年基准贴现率（2025 版指南最新推荐；情景分析涵盖 0%、3.0% 与 2020 版指南 5.0%）；
   - 浙江省 2026 年挂网真实中位价与区间 + 宜泽康® 商业自费/申报参考价（6,920 元 / 120 mg 支）；
   - Appendix Table S6 真实相对剂量强度（iza-bren RDI 84.3%, 卡铂 RDI 99.7%）与卡铂/顺铂真实占比（96.17% vs 3.83%）；
   - Appendix Table S5 细分后续治疗比例（含 3G EGFR-TKI、芦康沙妥珠单抗、其他 ADC、依沃西单抗、免疫+化疗、ORIENT-31、BSC）；
   - 正文 Table 3 非重叠 ≥3 级 TRAEs（剔除与粒缺及一级预防 G-CSF 重叠的白细胞减少重复计费，全部 13 项在 Scenario 12 验证）。
3. 3 档中国 WTP 支付意愿阈值（对齐《中国药物经济学评价指南（第2版，2026）》T/CPHARMA 005-2026）：
   - 1x GDP (¥99,665) / 2x GDP (¥199,330，主支付意愿基准；与实证终末期阈值 1.94x GDP ¥193,350 高度一致) / 3x GDP (¥298,995，高创新重症肿瘤扩展上限)。
4. 完整不确定性与拓展分析（严格遵循 ISPOR-SMDM 与 NICE 规范）：
   - 单因素敏感性分析（OWSA 龙卷风图）；
   - 10,000 次蒙特卡洛概率敏感性分析（严格区分二阶队列参数不确定性与一阶个体异质性；新药定价锁定为确定性决策变量；报告 INMB 95% CrI 与四象限占比）；
   - 34 项 SCI 审稿级情景分析（含 RP 柔性样条、NICE TSD 19 疗效衰减与等进展后死亡率、PD 限期 6 周期、短长效 G-CSF 混合/二级预防、输血、5% 旧指南贴现率等）；
   - 3×3 结构决策矩阵（给药暴露 3 档 × 人群分布加权药瓶计费 3 档），协同主分析采用「方案进展前给药 + Table S6/S10 延迟与离散减量拆分 120 mg 单瓶浪费（31.8%）」；
   - PANKU-Lung01 Figure 2B 10 个探索性临床亚组分析（以基础情景 Iza-bren 曲线为锚点进行相对 HR 缩放，确保逻辑闭环）；
   - 全套 5 张 600 DPI 英文出版级图表（含图 0：三状态 PSM 模型结构图）。
"""

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy.optimize import minimize
from scipy.stats import norm, gamma as scipy_gamma, beta as scipy_beta

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# =============================================================================
# 1. 六种标准参数生存分布 + Royston-Parmar (1-knot) 柔性样条模型
# =============================================================================
def _safe_t(t):
    return np.maximum(np.asarray(t, dtype=float), 1e-6)


def surv_exponential(t, p):
    lam = np.exp(np.clip(p[0], -20, 10))
    return np.exp(-lam * _safe_t(t))


def nll_exponential(p, t, ev):
    t = _safe_t(t)
    log_lam = np.clip(p[0], -20, 10)
    lam = np.exp(log_lam)
    return -float(np.sum(ev * log_lam - lam * t))


def surv_weibull(t, p):
    lam = np.exp(np.clip(p[0], -20, 10))
    gam = np.exp(np.clip(p[1], -5, 3))
    return np.exp(-lam * (_safe_t(t) ** gam))


def nll_weibull(p, t, ev):
    t = _safe_t(t)
    log_lam = np.clip(p[0], -20, 10)
    log_gam = np.clip(p[1], -5, 3)
    lam = np.exp(log_lam)
    gam = np.exp(log_gam)
    log_h = log_lam + log_gam + (gam - 1.0) * np.log(t)
    log_s = -lam * (t ** gam)
    return -float(np.sum(ev * log_h + log_s))


def surv_gamma(t, p):
    shape = np.exp(np.clip(p[0], -5, 5))
    scale = np.exp(np.clip(p[1], -5, 10))
    return scipy_gamma.sf(_safe_t(t), a=shape, scale=scale)


def nll_gamma(p, t, ev):
    t = _safe_t(t)
    shape = np.exp(np.clip(p[0], -5, 5))
    scale = np.exp(np.clip(p[1], -5, 10))
    log_f = scipy_gamma.logpdf(t, a=shape, scale=scale)
    log_s = scipy_gamma.logsf(t, a=shape, scale=scale)
    val = np.sum(ev * log_f + (1.0 - ev) * log_s)
    return 1e12 if not np.isfinite(val) else -float(val)


def surv_loglogistic(t, p):
    alpha = np.exp(np.clip(p[0], -10, 10))
    beta = np.exp(np.clip(p[1], -5, 3))
    return 1.0 / (1.0 + (_safe_t(t) / alpha) ** beta)


def nll_loglogistic(p, t, ev):
    t = _safe_t(t)
    log_a = np.clip(p[0], -10, 10)
    log_b = np.clip(p[1], -5, 3)
    alpha = np.exp(log_a)
    beta = np.exp(log_b)
    ratio_b = (t / alpha) ** beta
    log_s = -np.log1p(ratio_b)
    log_h = log_b - log_a + (beta - 1.0) * (np.log(t) - log_a) - np.log1p(ratio_b)
    return -float(np.sum(ev * log_h + log_s))


def surv_lognormal(t, p):
    mu = np.clip(p[0], -10, 10)
    sigma = np.exp(np.clip(p[1], -5, 3))
    z = (np.log(_safe_t(t)) - mu) / sigma
    return 1.0 - norm.cdf(z)


def nll_lognormal(p, t, ev):
    t = _safe_t(t)
    mu = np.clip(p[0], -10, 10)
    log_sig = np.clip(p[1], -5, 3)
    sigma = np.exp(log_sig)
    z = (np.log(t) - mu) / sigma
    log_f = -np.log(t) - log_sig - 0.5 * np.log(2 * np.pi) - 0.5 * (z ** 2)
    log_s = norm.logsf(z)
    return -float(np.sum(ev * log_f + (1.0 - ev) * log_s))


def surv_gompertz(t, p):
    t = _safe_t(t)
    lam = np.exp(np.clip(p[0], -20, 5))
    theta = np.clip(p[1], -0.2, 0.5)
    if abs(theta) < 1e-6:
        H = lam * t
    else:
        H = (lam / theta) * np.expm1(np.clip(theta * t, -50, 50))
    return np.exp(-np.maximum(H, 0.0))


def nll_gompertz(p, t, ev):
    t = _safe_t(t)
    log_lam = np.clip(p[0], -20, 5)
    lam = np.exp(log_lam)
    theta = np.clip(p[1], -0.2, 0.5)
    log_h = log_lam + theta * t
    if abs(theta) < 1e-6:
        H = lam * t
    else:
        H = (lam / theta) * np.expm1(np.clip(theta * t, -50, 50))
    return -float(np.sum(ev * log_h - np.maximum(H, 0.0)))


def check_rp_monotone_and_plausible(knots, p, max_s10: float = 0.25):
    """校验 Royston-Parmar 1-knot 样条参数在 (0, 120] 月内严格单调递增累积风险且 10 年生存率满足临床上限。"""
    k_min, k1, k_max = knots
    lam = (k_max - k1) / max(k_max - k_min, 1e-6)
    t_grid = np.linspace(0.1, 120.0, 240)
    x = np.log(t_grid)
    p1 = np.maximum(x - k1, 0.0)
    pmin = np.maximum(x - k_min, 0.0)
    pmax = np.maximum(x - k_max, 0.0)
    v1 = p1 ** 3 - lam * (pmin ** 3) - (1.0 - lam) * (pmax ** 3)
    dv1 = 3.0 * (p1 ** 2) - 3.0 * lam * (pmin ** 2) - 3.0 * (1.0 - lam) * (pmax ** 2)
    d_eta = p[1] + p[2] * dv1
    if not np.all(np.isfinite(d_eta)) or np.any(d_eta <= 1e-6):
        return False
    eta_end = float(p[0] + p[1] * x[-1] + p[2] * v1[-1])
    if not np.isfinite(eta_end):
        return False
    s10 = float(np.exp(-np.exp(np.clip(eta_end, -30.0, 20.0))))
    return s10 <= max_s10


def make_rp_spline_funcs(knots):
    """构建 Royston-Parmar 1-internal-knot 自然三次样条（对数累积风险尺度，无静默伪平台截平）。"""
    k_min, k1, k_max = knots
    lam = (k_max - k1) / max(k_max - k_min, 1e-6)

    def basis(x):
        p1 = np.maximum(x - k1, 0.0)
        pmin = np.maximum(x - k_min, 0.0)
        pmax = np.maximum(x - k_max, 0.0)
        v1 = p1 ** 3 - lam * (pmin ** 3) - (1.0 - lam) * (pmax ** 3)
        dv1 = 3.0 * (p1 ** 2) - 3.0 * lam * (pmin ** 2) - 3.0 * (1.0 - lam) * (pmax ** 2)
        return v1, dv1

    def surv_rp(t, p):
        t_arr = np.asarray(t, dtype=float)
        is_scalar = t_arr.ndim == 0
        t_safe = _safe_t(np.atleast_1d(t_arr))
        x = np.log(t_safe)
        v1, _ = basis(x)
        eta = np.clip(p[0] + p[1] * x + p[2] * v1, -30.0, 20.0)
        H = np.exp(eta)
        s = np.exp(-H)
        s = np.where(np.atleast_1d(t_arr) <= 1e-9, 1.0, s)
        return float(s[0]) if is_scalar else s

    def nll_rp(p, t, ev):
        t_safe = _safe_t(t)
        x = np.log(t_safe)
        v1, dv1 = basis(x)
        eta = p[0] + p[1] * x + p[2] * v1
        d_eta = p[1] + p[2] * dv1
        # 检查单调性（含样条外推点）
        x_grid = np.linspace(k_min - 0.5, k_max + 2.0, 40)
        _, dv1_g = basis(x_grid)
        if np.any(d_eta <= 1e-6) or np.any((p[1] + p[2] * dv1_g) <= 1e-6):
            return 1e12
        eta_c = np.clip(eta, -30.0, 20.0)
        log_h = eta_c + np.log(d_eta) - x
        ll = np.sum(ev * log_h - np.exp(eta_c))
        return 1e12 if not np.isfinite(ll) else -float(ll)

    return surv_rp, nll_rp


STANDARD_DISTRIBUTIONS = {
    "Exponential": (surv_exponential, nll_exponential, [np.log(0.06)], 1, ["log_lambda"]),
    "Weibull": (surv_weibull, nll_weibull, [np.log(0.05), np.log(1.1)], 2, ["log_lambda", "log_gamma"]),
    "Gamma": (surv_gamma, nll_gamma, [np.log(1.5), np.log(10.0)], 2, ["log_shape", "log_scale"]),
    "Log-logistic": (surv_loglogistic, nll_loglogistic, [np.log(12.0), np.log(1.5)], 2, ["log_alpha", "log_beta"]),
    "Log-normal": (surv_lognormal, nll_lognormal, [np.log(12.0), np.log(0.8)], 2, ["mu", "log_sigma"]),
    "Gompertz": (surv_gompertz, nll_gompertz, [np.log(0.04), 0.02], 2, ["log_lambda", "theta"]),
}


def numerical_hessian_cov(func, x_opt, eps=1e-4):
    """通过中心差分数值计算 Hessian 并求逆，得到 MLE 参数协方差矩阵（正定保护）。"""
    k = len(x_opt)
    H = np.zeros((k, k))
    f0 = func(x_opt)
    for i in range(k):
        ei = np.zeros(k)
        ei[i] = eps
        H[i, i] = (func(x_opt + ei) - 2.0 * f0 + func(x_opt - ei)) / (eps ** 2)
        for j in range(i + 1, k):
            ej = np.zeros(k)
            ej[j] = eps
            val = (
                func(x_opt + ei + ej)
                - func(x_opt + ei - ej)
                - func(x_opt - ei + ej)
                + func(x_opt - ei - ej)
            ) / (4.0 * eps ** 2)
            H[i, j] = H[j, i] = val
    try:
        cov = np.linalg.inv(H)
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals, 1e-10)
        cov = eigvecs @ np.diag(eigvals) @ eigvecs.T
    except np.linalg.LinAlgError:
        cov = np.eye(k) * 1e-4
    return cov


def fit_survival_models(km_df: pd.DataFrame, curve_name: str, ipd_df: pd.DataFrame):
    """
    基于精确重建的 IPD，拟合全部 6 种标准参数分布 + 1 种 Royston-Parmar (1-knot) 柔性样条模型。
    按 AIC + 临床合理性（10 年外推尾部无不合理治愈平台）选出最佳标准参数模型作为基础情景，
    同时保留全部 7 种模型用于敏感性/情景分析（Scenario 1 = RP-Spline）。
    """
    t_km = km_df["time_months"].to_numpy(dtype=float)
    s_km = np.clip(km_df["survival"].to_numpy(dtype=float), 0.0, 1.0)
    t_ipd = ipd_df["time_months"].to_numpy(dtype=float)
    ev_ipd = ipd_df["event"].to_numpy(dtype=float)
    n_ipd = len(t_ipd)
    n_events = max(int(np.sum(ev_ipd > 0.5)), 1)

    all_models = {}
    fit_rows = []
    best_std_model = None
    is_pfs = curve_name.startswith("pfs")

    # 1) 拟合 6 种标准参数分布
    for name, (s_func, nll_func, init_p, k, p_names) in STANDARD_DISTRIBUTIONS.items():
        obj = lambda p: nll_func(p, t_ipd, ev_ipd)
        res = minimize(obj, init_p, method="BFGS")
        if not res.success or not np.isfinite(res.fun):
            res = minimize(obj, init_p, method="Nelder-Mead", options={"maxiter": 6000})
        # 对 Nelder-Mead 结果再用 BFGS 精细化
        res2 = minimize(obj, res.x, method="BFGS")
        if np.isfinite(res2.fun) and res2.fun <= res.fun:
            res = res2

        nll_val = float(res.fun)
        aic = 2.0 * k + 2.0 * nll_val
        bic = k * np.log(n_ipd) + 2.0 * nll_val
        bic_d = k * np.log(n_events) + 2.0 * nll_val
        cov = numerical_hessian_cov(obj, res.x)
        pred_km = s_func(t_km, res.x)
        rmse = float(np.sqrt(np.mean((s_km - pred_km) ** 2)))

        s_1y = float(s_func(12.0, res.x))
        s_2y = float(s_func(24.0, res.x))
        s_5y = float(s_func(60.0, res.x))
        s_10y = float(s_func(120.0, res.x))

        # 临床合理性校验：EGFR-TKI 耐药晚期 NSCLC 的 10 年 PFS 不应 > 10%，10 年 OS 不应 > 20%
        plausible = (s_10y <= 0.10) if is_pfs else (s_10y <= 0.20)

        model_dict = {
            "name": name,
            "func": s_func,
            "params": res.x.copy(),
            "param_names": p_names,
            "cov": cov,
            "aic": aic,
            "bic": bic,
            "bic_d": bic_d,
            "rmse": rmse,
            "method": "IPD_MLE",
            "s_5y": s_5y,
            "s_10y": s_10y,
            "plausible": plausible,
        }
        all_models[name] = model_dict

        fit_rows.append({
            "curve": curve_name,
            "distribution": name,
            "model_class": "Standard_Parametric",
            "k_params": k,
            "LogLik": round(-nll_val, 2),
            "AIC": round(aic, 2),
            "BIC": round(bic, 2),
            "BIC_d": round(bic_d, 2),
            "RMSE_vs_KM": round(rmse, 5),
            "Surv_12m": round(s_1y, 4),
            "Surv_24m": round(s_2y, 4),
            "Surv_60m": round(s_5y, 4),
            "Surv_120m": round(s_10y, 4),
            "Clinically_Plausible": plausible,
        })

        if plausible and (best_std_model is None or aic < best_std_model["aic"]):
            best_std_model = model_dict

    # 兜底：若全部超阈则按最小 AIC
    if best_std_model is None:
        best_std_model = min(all_models.values(), key=lambda m: m["aic"])

    # 2) 拟合 Royston-Parmar (1-knot) 柔性参数样条模型（使用 Weibull 参数作为初值）
    ev_times = t_ipd[ev_ipd > 0.5]
    log_ev = np.log(np.maximum(ev_times, 1e-4))
    knots = (float(np.min(log_ev)), float(np.median(log_ev)), float(np.max(log_ev)))
    surv_rp, nll_rp = make_rp_spline_funcs(knots)
    wb_p = all_models["Weibull"]["params"]
    init_rp = [float(wb_p[0]), float(np.exp(wb_p[1])), 0.0]
    obj_rp = lambda p: nll_rp(p, t_ipd, ev_ipd)
    res_rp = minimize(obj_rp, init_rp, method="Nelder-Mead", options={"maxiter": 8000})
    res_rp2 = minimize(obj_rp, res_rp.x, method="BFGS")
    if np.isfinite(res_rp2.fun) and res_rp2.fun <= res_rp.fun:
        res_rp = res_rp2

    nll_val = float(res_rp.fun)
    k_rp = 3
    aic_rp = 2.0 * k_rp + 2.0 * nll_val
    bic_rp = k_rp * np.log(n_ipd) + 2.0 * nll_val
    bic_d_rp = k_rp * np.log(n_events) + 2.0 * nll_val
    cov_rp = numerical_hessian_cov(obj_rp, res_rp.x)
    rmse_rp = float(np.sqrt(np.mean((s_km - surv_rp(t_km, res_rp.x)) ** 2)))
    s1_rp = float(surv_rp(12.0, res_rp.x))
    s2_rp = float(surv_rp(24.0, res_rp.x))
    s5_rp = float(surv_rp(60.0, res_rp.x))
    s10_rp = float(surv_rp(120.0, res_rp.x))

    all_models["RP-Spline"] = {
        "name": "RP-Spline (1-knot)",
        "func": surv_rp,
        "params": res_rp.x.copy(),
        "param_names": ["gamma0", "gamma1", "gamma2"],
        "knots": knots,
        "cov": cov_rp,
        "aic": aic_rp,
        "bic": bic_rp,
        "bic_d": bic_d_rp,
        "rmse": rmse_rp,
        "method": "IPD_MLE_Spline",
        "s_5y": s5_rp,
        "s_10y": s10_rp,
        "plausible": (s10_rp <= 0.15) if is_pfs else (s10_rp <= 0.25),
    }

    fit_rows.append({
        "curve": curve_name,
        "distribution": "RP-Spline (1-knot)",
        "model_class": "Flexible_Spline",
        "k_params": k_rp,
        "LogLik": round(-nll_val, 2),
        "AIC": round(aic_rp, 2),
        "BIC": round(bic_rp, 2),
        "BIC_d": round(bic_d_rp, 2),
        "RMSE_vs_KM": round(rmse_rp, 5),
        "Surv_12m": round(s1_rp, 4),
        "Surv_24m": round(s2_rp, 4),
        "Surv_60m": round(s5_rp, 4),
        "Surv_120m": round(s10_rp, 4),
        "Clinically_Plausible": all_models["RP-Spline"]["plausible"],
    })

    return best_std_model, all_models, pd.DataFrame(fit_rows)


def select_best_joint_family(models_iza: dict, models_che: dict, endpoint: str):
    """
    遵循 NICE DSU TSD 14 指南：对同一终点的试验组与对照组采用同一参数分布族进行联合选优。
    准则：在满足临床合理性（10年尾部无不合理治愈平台、且在外推期 t>=12 个月内不发生异常交叉；
    注：不因忠实拟合附录 Figure S5A 真实 KM 曲线在 3–4 个月处的微小早期重叠而误杀模型）
    的标准参数分布族中，选择联合 AIC (AIC_iza + AIC_che) 最小者。
    同时输出 t>=6 个月窗口敏感性列以便审稿核查。
    """
    t_chk = np.linspace(0.0, 120.0, 241)
    mask_12 = t_chk >= 12.0
    mask_6 = t_chk >= 6.0
    best_name = None
    best_joint_aic = np.inf
    summary_rows = []

    all_cand_names = list(STANDARD_DISTRIBUTIONS.keys()) + (["RP-Spline"] if "RP-Spline" in models_iza else [])
    for name in all_cand_names:
        m_i = models_iza[name]
        m_c = models_che[name]
        s_i = m_i["func"](t_chk, m_i["params"])
        s_c = m_c["func"](t_chk, m_c["params"])
        diff = s_i - s_c
        no_cross_12 = bool(np.all(diff[mask_12] >= -0.015))
        no_cross_6 = bool(np.all(diff[mask_6] >= -0.015))
        plausible = bool(m_i["plausible"] and m_c["plausible"] and no_cross_12)
        joint_aic = m_i["aic"] + m_c["aic"]
        joint_bic = m_i["bic"] + m_c["bic"]
        joint_bic_d = m_i["bic_d"] + m_c["bic_d"]
        is_std = name in STANDARD_DISTRIBUTIONS
        summary_rows.append({
            "Endpoint": endpoint,
            "Distribution": name,
            "Model_Class": "Standard_Parametric" if is_std else "Flexible_Spline",
            "AIC_Iza": round(m_i["aic"], 2),
            "AIC_Che": round(m_c["aic"], 2),
            "Joint_AIC": round(joint_aic, 2),
            "Joint_BIC": round(joint_bic, 2),
            "Joint_BIC_d": round(joint_bic_d, 2),
            "Surv5y_Iza": round(m_i["s_5y"], 4),
            "Surv5y_Che": round(m_c["s_5y"], 4),
            "MinDiff_Post6m": round(float(np.min(diff[mask_6])), 4),
            "MinDiff_Post12m": round(float(np.min(diff[mask_12])), 4),
            "No_Crossing_Post6m": no_cross_6,
            "No_Crossing_Post12m": no_cross_12,
            "Plausible": plausible,
        })
        if is_std and plausible and joint_aic < best_joint_aic:
            best_joint_aic = joint_aic
            best_name = name

    if best_name is None:
        best_name = min(STANDARD_DISTRIBUTIONS.keys(), key=lambda n: models_iza[n]["aic"] + models_che[n]["aic"])

    return best_name, pd.DataFrame(summary_rows).sort_values("Joint_AIC")


def format_readable_params(model_dict):
    """将对数尺度的 MLE 参数还原为医学统计论文标准展示格式（如 shape/scale/mu/sigma）。"""
    name = model_dict["name"]
    p = model_dict["params"]
    if name == "Exponential":
        return f"rate(lambda)={np.exp(p[0]):.5f}"
    elif name == "Weibull":
        lam, gam = np.exp(p[0]), np.exp(p[1])
        scale = lam ** (-1.0 / gam)
        return f"shape={gam:.4f}, scale={scale:.4f} (lambda={lam:.5f})"
    elif name == "Gamma":
        return f"shape={np.exp(p[0]):.4f}, scale={np.exp(p[1]):.4f}"
    elif name == "Log-logistic":
        return f"scale(alpha)={np.exp(p[0]):.4f}, shape(beta)={np.exp(p[1]):.4f}"
    elif name == "Log-normal":
        return f"meanlog(mu)={p[0]:.4f}, sdlog(sigma)={np.exp(p[1]):.4f}"
    elif name == "Gompertz":
        return f"rate(lambda)={np.exp(p[0]):.5f}, shape(theta)={p[1]:.5f}"
    else:
        return f"g0={p[0]:.4f}, g1={p[1]:.4f}, g2={p[2]:.4f}"


# =============================================================================
# 2. 不良反应与后续治疗明细表自动核算引擎
# =============================================================================
def compute_ae_totals(ae_df: pd.DataFrame, include_all_aes: bool = False):
    sub = ae_df if include_all_aes else ae_df[ae_df["include_base_5pct"] == 1]
    return {
        "ae_cost_iza": float(np.sum(sub["inc_izabren"] * sub["unit_cost_cny"])),
        "ae_cost_che": float(np.sum(sub["inc_chemo"] * sub["unit_cost_cny"])),
        "ae_disu_iza": float(np.sum(sub["inc_izabren"] * sub["disutility"] * (sub["duration_days"] / 365.25))),
        "ae_disu_che": float(np.sum(sub["inc_chemo"] * sub["disutility"] * (sub["duration_days"] / 365.25))),
        "n_ae_included": len(sub),
    }


def compute_subsequent_cycle_costs(sub_df: pd.DataFrame, bsc_only_scenario: bool = False,
                                   exclude_investigational_adc: bool = False,
                                   uniform_course_cycles: float = None,
                                   discount_rate: float = 0.045):
    """
    v7.0 核心重构（P0-2 方案 A）：严格忠实于 Appendix Table S5 (pp. 34-35) 非互斥多线后续治疗定义：
      - Table S5 明确声明患者可接受多种后续治疗并在多个类别重复计数（非互斥，分母为停药患者 n=155 vs n=193）；
      - 根据期望线性可加性 E[sum_k C_k * I_k] = sum_k p_k * E[C_k]（完全不要求类别互斥！），
        将全部 6 个实报活性治疗类构建为退出一线后触发的「一次性非互斥序贯活性疗程包」期望成本（按疗程周期现值因子折算），
        并对全程 PD 状态人周期持续计入不含抗肿瘤药费的基础 BSC 姑息随访费（零重复计费、零无限期高价治疗扭曲）；
      - 同步提供归一化每周期活跃治疗备选值（按 6 类占比归一化至 100% 活跃患者，供 Scenario 3d 限 6 周期敏感性对照）。
    """
    bsc_row = sub_df[sub_df["regimen_category"] == "BSC_only"]
    c_bsc = float(bsc_row["cost_per_cycle_cny"].iloc[0])
    if bsc_only_scenario:
        return {
            "mode_default": "one_off_package",
            "active_items_exact": [],
            "active_items_vial": [],
            "package_iza": 0.0, "package_che": 0.0,
            "package_iza_vial": 0.0, "package_che_vial": 0.0,
            "norm_cycle_iza": 0.0, "norm_cycle_che": 0.0,
            "norm_cycle_iza_vial": 0.0, "norm_cycle_che_vial": 0.0,
            "sub_cost_iza": c_bsc, "sub_cost_che": c_bsc,
            "sub_cost_iza_vial": c_bsc, "sub_cost_che_vial": c_bsc,
            "bsc_cost": c_bsc,
        }

    # NHC 2020 10 万人性别分层体重分布积分的芦康沙妥珠单抗 200 mg + 100 mg 成本最优取整因子（约 1.1809）
    vgrid_adc = get_cohort_vial_grid()
    adc_vial_factor = float(vgrid_adc["sac_tmt_opt_vial_factor"])

    act_rows = sub_df[sub_df["regimen_category"] != "BSC_only"].copy()
    p_bsc_iza = float(bsc_row["prop_izabren_discont"].iloc[0])
    p_bsc_che = float(bsc_row["prop_chemo_discont"].iloc[0])
    p_any_act_iza = max(1.0 - p_bsc_iza, 0.0)
    p_any_act_che = max(1.0 - p_bsc_che, 0.0)

    r_c = ((1.0 + discount_rate) ** (21.0 / 365.25)) - 1.0

    def pv_cycles(L: float, rc: float):
        if L <= 0.0:
            return 0.0
        if abs(rc) < 1e-12:
            return float(L)
        return float((1.0 - (1.0 + rc) ** (-L)) / rc)

    def build_items(vial_round: bool = False):
        items = []
        for _, row in act_rows.iterrows():
            cat = str(row["regimen_category"])
            p_i = float(row["prop_izabren_discont"])
            p_c = float(row["prop_chemo_discont"])
            drug_c = float(row["drug_cost_per_cycle_cny"]) if "drug_cost_per_cycle_cny" in row.index else float(row["cost_per_cycle_cny"])
            iv_c = float(row["iv_admin_per_cycle_cny"]) if "iv_admin_per_cycle_cny" in row.index else 0.0
            if exclude_investigational_adc and cat == "Other_ADC":
                drug_c = 0.0
            if vial_round and cat in (("TROP2_ADC",) if exclude_investigational_adc else ("TROP2_ADC", "Other_ADC")):
                drug_c = drug_c * adc_vial_factor
            c_cyc = drug_c + iv_c
            L_cyc = float(uniform_course_cycles) if uniform_course_cycles is not None else float(row["mean_course_cycles"])
            items.append((cat, p_i, p_c, c_cyc, L_cyc))
        return items

    items_exact = build_items(vial_round=False)
    items_vial = build_items(vial_round=True)

    def summarize_items(items):
        pkg_i = sum(p_i * c_cyc * pv_cycles(L_cyc, r_c) for _, p_i, _, c_cyc, L_cyc in items)
        pkg_c = sum(p_c * c_cyc * pv_cycles(L_cyc, r_c) for _, _, p_c, c_cyc, L_cyc in items)
        # 备选归一化每周期活跃费（用于 Scenario 3d：将 6 个非互斥类比例归一化至 100% 活跃患者，再乘接受任何活性治疗比例）
        sum_pi = sum(p_i for _, p_i, _, _, _ in items)
        sum_pc = sum(p_c for _, _, p_c, _, _ in items)
        norm_i = (p_any_act_iza / sum_pi) * sum(p_i * c_cyc for _, p_i, _, c_cyc, _ in items) if sum_pi > 1e-9 else 0.0
        norm_c = (p_any_act_che / sum_pc) * sum(p_c * c_cyc for _, _, p_c, c_cyc, _ in items) if sum_pc > 1e-9 else 0.0
        return float(pkg_i), float(pkg_c), float(norm_i), float(norm_c)

    pkg_i, pkg_c, norm_i, norm_c = summarize_items(items_exact)
    pkg_iv, pkg_cv, norm_iv, norm_cv = summarize_items(items_vial)

    return {
        "mode_default": "one_off_package",
        "active_items_exact": items_exact,
        "active_items_vial": items_vial,
        "package_iza": pkg_i,
        "package_che": pkg_c,
        "package_iza_vial": pkg_iv,
        "package_che_vial": pkg_cv,
        "norm_cycle_iza": norm_i,
        "norm_cycle_che": norm_c,
        "norm_cycle_iza_vial": norm_iv,
        "norm_cycle_che_vial": norm_cv,
        "sub_cost_iza": pkg_i,
        "sub_cost_che": pkg_c,
        "sub_cost_iza_vial": pkg_iv,
        "sub_cost_che_vial": pkg_cv,
        "bsc_cost": c_bsc,
    }


def compute_unstratified_cox_hr(ipd_iza: pd.DataFrame, ipd_che: pd.DataFrame):
    """基于重建 IPD 执行无分层 Breslow Cox 比例风险回归，返回 (HR, 95%CI_low, 95%CI_high)。"""
    t = np.concatenate([ipd_iza["time_months"].to_numpy(dtype=float), ipd_che["time_months"].to_numpy(dtype=float)])
    e = np.concatenate([ipd_iza["event"].to_numpy(dtype=float), ipd_che["event"].to_numpy(dtype=float)])
    x = np.concatenate([np.ones(len(ipd_iza)), np.zeros(len(ipd_che))])

    def nll(b_arr):
        b = float(b_arr[0])
        eb = np.exp(b * x)
        ll = 0.0
        for ti in np.unique(t[e == 1]):
            ev_mask = (t == ti) & (e == 1)
            d = float(np.sum(ev_mask))
            risk_sum = float(np.sum(eb[t >= ti]))
            ll += float(np.sum(b * x[ev_mask])) - d * np.log(max(risk_sum, 1e-12))
        return -ll

    res = minimize(nll, [0.0], method="BFGS")
    b = float(res.x[0])
    eps = 1e-4
    hess = (nll([b + eps]) - 2.0 * nll([b]) + nll([b - eps])) / (eps ** 2)
    se = 1.0 / np.sqrt(max(hess, 1e-12))
    return float(np.exp(b)), float(np.exp(b - 1.96 * se)), float(np.exp(b + 1.96 * se))


_COHORT_VIAL_CACHE = {}


def get_cohort_vial_grid(n_patients: int = 100000, n_psa_sub: int = 4000, seed: int = 2026,
                         base_rdi: float = 0.843, rdi_q25: float = 0.735, rdi_q75: float = 0.960,
                         sd_mult: float = 1.0, dist_form: str = "normal", mean_shift_kg: float = 0.0,
                         dose_per_inf_mg_kg: float = 2.75):
    """
    v7.4 探索性药瓶计费与 RDI 情景分解模块（对齐官方上市说明书 国药准字 S20260049 实配剂量 2.75 mg/kg）：
      - 商业获批中文说明书明确规定起始配制剂量为 2.75 mg/kg（名义 2.5 mg/kg 补偿 10%），减量阶梯为 2.75 -> 2.2 -> 1.65 mg/kg；
      - 性别分层均重：采用 NHC 2020 成年男性 (69.6 kg) 与成年女性 (59.0 kg) 均值按 PANKU-Lung01 mITT 性别构成
        (186/422 男, 236/422 女) 加权计算的研究者衍生均值 63.67 kg（约 63.7 kg，非 NHC 直接公布的全国单一总均值）；
      - 分布假设声明：NHC 2020 公开摘要未公布个体体重标准差及分布形态；代码中的标准差（男 10.5 kg / 女 9.0 kg）、
        正态形式及截断规则（男 [40, 115] kg / 女 [35, 100] kg）均为研究者模型假设（绝不声称复现了真实全国个体分布），
        且通过 sd_mult / dist_form / mean_shift_kg 支持均重与分布形态敏感性分析；
      - 原始试验 Appendix Table S6/S10 未公开输注级实际给药剂量分布与周期延迟比例，RDI 拆分均为情景化假设。
    """
    cache_key = (
        n_patients, n_psa_sub, seed, round(base_rdi, 6), round(rdi_q25, 6), round(rdi_q75, 6),
        round(sd_mult, 4), dist_form, round(mean_shift_kg, 4), round(dose_per_inf_mg_kg, 4),
    )
    if cache_key in _COHORT_VIAL_CACHE:
        return _COHORT_VIAL_CACHE[cache_key]
    rng = np.random.default_rng(seed)
    prop_male = 186.0 / 422.0
    is_male = rng.random(n_patients) < prop_male
    m_mu, f_mu = 69.6 + mean_shift_kg, 59.0 + mean_shift_kg
    m_sd, f_sd = 10.5 * sd_mult, 9.0 * sd_mult
    if dist_form == "lognormal":
        def draw_ln(mu_val, sd_val):
            s2 = np.log(1.0 + (sd_val / max(mu_val, 1.0)) ** 2)
            return rng.lognormal(mean=np.log(max(mu_val, 1.0)) - 0.5 * s2, sigma=np.sqrt(s2), size=n_patients)
        raw_m, raw_f = draw_ln(m_mu, m_sd), draw_ln(f_mu, f_sd)
    else:
        raw_m = rng.normal(m_mu, m_sd, size=n_patients)
        raw_f = rng.normal(f_mu, f_sd, size=n_patients)
    weights = np.where(
        is_male,
        np.clip(raw_m, 40.0, 115.0),
        np.clip(raw_f, 35.0, 100.0),
    )
    # 1) 中点减量情景（Table S6 + S10 离散阶梯 + 给药延迟拆分；说明书实配阶梯 2.75 / 2.2 / 1.65 mg/kg）
    d_full = float(dose_per_inf_mg_kg)
    d_red1 = d_full * 0.8
    d_red2 = d_full * 0.6
    p_no_red = 79.0 / 216.0
    p_1_red = 83.0 / 216.0
    p_2_red = 54.0 / 216.0
    p_25 = p_no_red + p_1_red * 0.50 + p_2_red * 0.30
    p_20 = p_1_red * 0.50 + p_2_red * 0.35
    p_15 = p_2_red * 0.35
    f_dose = p_25 * 1.0 + p_20 * 0.8 + p_15 * 0.6  # 0.909074
    f_delay = min(base_rdi / f_dose, 1.0)           # 0.927317 at base_rdi=0.843

    dose_levels = rng.choice([d_full, d_red1, d_red2], size=n_patients, p=[p_25, p_20, p_15])
    dose_inf = dose_levels * weights
    mean_admin_slot = float(f_delay * np.mean(dose_inf))
    mean_b120_slot = float(f_delay * np.mean(np.ceil(dose_inf / 120.0) * 120.0))
    mean_b60_slot = float(f_delay * np.mean(np.ceil(dose_inf / 60.0) * 60.0))
    mean_b40_slot = float(f_delay * np.mean(np.ceil(dose_inf / 40.0) * 40.0))

    # 2) 敏感性上界：零延迟连续 Beta_IQR RDI
    a_rdi, b_rdi = fit_beta_from_iqr(rdi_q25, base_rdi, rdi_q75)
    rdis_beta = np.clip(rng.beta(a_rdi, b_rdi, size=n_patients), 0.40, 1.00)

    # 3) 敏感性下界：高延迟拆分（Table S6 10.3m / 13 cyc = 24.116d -> f_delay_hi = 21/24.116 = 0.8708）
    f_delay_hi = 21.0 / (10.3 * 30.4375 / 13.0)
    f_dose_hi = min(base_rdi / f_delay_hi, 1.0)
    p_red_hi = max(min((1.0 - f_dose_hi) / 0.20, 1.0), 0.0)
    dose_levels_hi = rng.choice([d_full, d_red1], size=n_patients, p=[1.0 - p_red_hi, p_red_hi])
    dose_inf_hi = dose_levels_hi * weights

    # 4) 早期减量时间权重敏感性（1次减量 20%@全量/80%@一次减量；2次减量 15%@全量/25%@一次减量/60%@二次减量）
    p_25_early = p_no_red + p_1_red * 0.20 + p_2_red * 0.15
    p_20_early = p_1_red * 0.80 + p_2_red * 0.25
    p_15_early = p_2_red * 0.60
    f_dose_early = p_25_early * 1.0 + p_20_early * 0.8 + p_15_early * 0.6
    f_delay_early = min(base_rdi / f_dose_early, 1.0)
    dose_levels_early = rng.choice([d_full, d_red1, d_red2], size=n_patients, p=[p_25_early, p_20_early, p_15_early])
    dose_inf_early = dose_levels_early * weights

    # 5) 后续芦康沙妥珠单抗（5 mg/kg Q2W；浙江挂网 200 mg ¥4,550 + 100 mg ¥2,676.47 成本最优组合）人群积分取整因子
    sac_dose = 5.0 * weights
    sac_exact_cost = sac_dose * (4550.0 / 200.0)
    sac_opt_cost = np.minimum(
        np.ceil(sac_dose / 200.0) * 4550.0,
        np.ceil(np.maximum(sac_dose - 100.0, 0.0) / 200.0) * 4550.0 + 2676.47,
    )
    sac_tmt_opt_vial_factor = float(np.mean(sac_opt_cost) / np.mean(sac_exact_cost))

    step = max(n_patients // n_psa_sub, 1)
    wt_sub = weights[::step][:n_psa_sub]
    dl_sub = dose_levels[::step][:n_psa_sub]
    res_grid = {
        "weights": weights,
        "is_male": is_male,
        "dose_levels": dose_levels,
        "dose_inf": dose_inf,
        "f_dose": f_dose,
        "f_delay": f_delay,
        "p_levels": (p_25, p_20, p_15),
        "mean_admin_mg": mean_admin_slot,
        "mean_billed_120_mg": mean_b120_slot,
        "mean_billed_60_mg": mean_b60_slot,
        "mean_billed_40_mg": mean_b40_slot,
        "waste_pct_120mg": (1.0 - mean_admin_slot / mean_b120_slot) * 100.0,
        "waste_pct_120_60mg": (1.0 - mean_admin_slot / mean_b60_slot) * 100.0,
        "waste_pct_120_40mg": (1.0 - mean_admin_slot / mean_b40_slot) * 100.0,
        "f_delay_hi": f_delay_hi,
        "dose_inf_hi": dose_inf_hi,
        "f_delay_early": f_delay_early,
        "f_dose_early": f_dose_early,
        "dose_inf_early": dose_inf_early,
        "sac_tmt_opt_vial_factor": sac_tmt_opt_vial_factor,
        "rdis_beta": rdis_beta,
        "a_rdi": a_rdi,
        "b_rdi": b_rdi,
        "wt_sub": wt_sub,
        "dl_sub": dl_sub,
    }
    _COHORT_VIAL_CACHE[cache_key] = res_grid
    return res_grid


def compute_dynamic_billed_mg_per_infusion(vial_size_mg: float, wt_cohort: float, rdi_cohort: float,
                                           base_wt: float = 65.0, base_rdi: float = 0.843,
                                           use_full_grid: bool = False, dose_per_inf_mg_kg: float = 2.75):
    """
    v7.4 核心更新：按官方上市说明书实配剂量（默认 2.75 mg/kg；阶梯 2.75 / 2.2 / 1.65 mg/kg）
    与中国性别分层体重（均值 63.7 kg）及 Table S6+S10 拆分积分期望计费毫克数：
      - 当 rdi_cohort <= f_dose：保持 Table S10 离散减量占比，由 f_delay_s = rdi_cohort / f_dose 调节延迟频次；
      - 当 rdi_cohort >  f_dose：固定 f_delay_s = 1.0，并按 alpha = (min(rdi, 1.0) - f_dose) / (1.0 - f_dose)
        将减量输注比例平滑回调至起始全量，严格满足恒等式 f_delay_s * f_dose_s == min(rdi_cohort, 1.0)。
    """
    grid = get_cohort_vial_grid(dose_per_inf_mg_kg=dose_per_inf_mg_kg)
    if abs(wt_cohort - base_wt) < 1e-9 and abs(rdi_cohort - base_rdi) < 1e-9:
        if abs(vial_size_mg - 120.0) < 1e-6:
            return grid["mean_billed_120_mg"]
        elif abs(vial_size_mg - 60.0) < 1e-6:
            return grid["mean_billed_60_mg"]
        elif abs(vial_size_mg - 40.0) < 1e-6:
            return grid["mean_billed_40_mg"]

    wt_arr = grid["weights"] if use_full_grid else grid["wt_sub"]
    d_wt = wt_cohort - base_wt
    wt_shifted = np.clip(wt_arr + d_wt, 35.0, 120.0)

    p_25, p_20, p_15 = grid["p_levels"]
    f_dose = grid["f_dose"]
    rdi_eff = float(np.clip(rdi_cohort, 0.40, 1.00))
    if rdi_eff <= f_dose:
        f_delay_s = rdi_eff / f_dose
        p25_s, p20_s, p15_s = p_25, p_20, p_15
    else:
        f_delay_s = 1.0
        alpha = (rdi_eff - f_dose) / max(1.0 - f_dose, 1e-9)
        p25_s = p_25 + alpha * (1.0 - p_25)
        p20_s = p_20 * (1.0 - alpha)
        p15_s = p_15 * (1.0 - alpha)

    d_full = float(dose_per_inf_mg_kg)
    b25 = float(np.mean(np.ceil((d_full * wt_shifted) / vial_size_mg) * vial_size_mg))
    b20 = float(np.mean(np.ceil(((d_full * 0.8) * wt_shifted) / vial_size_mg) * vial_size_mg))
    b15 = float(np.mean(np.ceil(((d_full * 0.6) * wt_shifted) / vial_size_mg) * vial_size_mg))
    return float(f_delay_s * (p25_s * b25 + p20_s * b20 + p15_s * b15))


# =============================================================================
# 3. 三状态分区生存模型（PSM）核心计算引擎
# =============================================================================
def run_psm(
    params: dict,
    curves: dict,
    ae_totals: dict,
    sub_costs: dict,
    horizon_years: float = 10.0,
    cycle_days: float = 21.0,
    include_primary_gcsf: bool = True,
    vial_wastage: bool = False,
    vial_policy: str = None,
    cap_to_median_cycles: bool = False,
    ttd_pfs_ratio_iza: float = 1.0,
    ttd_pfs_ratio_che: float = 1.0,
    no_hcc_on_drug: bool = True,
    subsequent_mode: str = "one_off_package",
    subsequent_active_cap_cycles: int = None,
    precomputed_surv: tuple = None,
    use_full_vial_grid: bool = False,
):
    """
    运行 3 状态分区生存模型（PFS / PD / Death），返回分项成本与健康产出（v7.0）：
      - 治疗持续时间默认采用 treat-to-progression（PFS 作为代理），支持基于观察暴露比值的 ttd_pfs_ratio 敏感性缩放
        及观察期中位周期下界参考（已删除未删失 Weibull TTD 拟合）；
      - 进展后（PD）成本默认采用严格兼容 Table S5 非互斥定义的「一次性序贯活性疗程包 + 全程 PD 期基础 BSC」。
    """
    r = float(params["discount_rate"])
    if r <= -1.0:
        raise ValueError(f"Invalid discount_rate={r}; must be > -1.0.")
    cycles_per_year = 365.25 / cycle_days
    n_cycles = int(round(horizon_years * cycles_per_year))
    cycle_years = cycle_days / 365.25
    cycle_months = cycle_days / 30.4375

    t_cycles = np.arange(n_cycles + 1, dtype=float)
    t_months = t_cycles * cycle_months

    if precomputed_surv is not None:
        pfs_iza, pd_iza, os_iza, pfs_che, pd_che, os_che = precomputed_surv
    else:
        def eval_arm(pfs_model, os_model):
            s_os = np.clip(os_model["func"](t_months, os_model["params"]), 0.0, 1.0)
            s_pfs = np.clip(pfs_model["func"](t_months, pfs_model["params"]), 0.0, 1.0)
            s_pfs = np.minimum(s_pfs, s_os)
            s_pd = np.maximum(s_os - s_pfs, 0.0)
            return s_pfs, s_pd, s_os

        pfs_iza, pd_iza, os_iza = eval_arm(curves["pfs_iza"], curves["os_iza"])
        pfs_che, pd_che, os_che = eval_arm(curves["pfs_che"], curves["os_che"])

    hc = np.ones(n_cycles + 1)
    hc[0] = 0.5
    hc[-1] = 0.5

    disc = 1.0 / ((1.0 + r) ** (t_cycles * cycle_years))

    wt = params["patient_weight_kg"]
    bsa = params["patient_bsa_m2"]
    crcl = params["patient_crcl"]

    # 确定药瓶计费规则：exact (Base Case) / 120mg_dist / 120_40mg_dist / 120mg / 120_40mg (Exploratory)
    if vial_policy is None:
        vial_policy = "120mg_dist" if vial_wastage else "exact"
    is_che_waste = (vial_policy != "exact")

    # 1) Iza-bren: Official NMPA label 2.75 mg/kg D1 & D8 = 5.5 mg/kg/cycle (nominal 2.5 mg/kg + 10% compensation; 120 mg/vial; RDI = 84.3%)
    dose_per_inf_mg_kg = 0.5 * params["izabren_dose_mg_per_kg_cycle"]
    iza_dose_per_inf = dose_per_inf_mg_kg * wt * params["izabren_rdi"]
    if vial_policy == "120mg_dist":
        iza_mg_billed = 2.0 * compute_dynamic_billed_mg_per_infusion(
            120.0, wt, params["izabren_rdi"], use_full_grid=use_full_vial_grid,
            dose_per_inf_mg_kg=dose_per_inf_mg_kg,
        )
    elif vial_policy == "120_40mg_dist":
        iza_mg_billed = 2.0 * compute_dynamic_billed_mg_per_infusion(
            40.0, wt, params["izabren_rdi"], use_full_grid=use_full_vial_grid,
            dose_per_inf_mg_kg=dose_per_inf_mg_kg,
        )
    elif vial_policy == "120mg":
        iza_mg_billed = 2.0 * np.ceil(iza_dose_per_inf / 120.0) * 120.0
    elif vial_policy == "120_40mg":
        iza_mg_billed = 2.0 * np.ceil(iza_dose_per_inf / 40.0) * 40.0
    else:
        iza_mg_billed = 2.0 * iza_dose_per_inf
    c_drug_iza_cycle = iza_mg_billed * params["izabren_price_per_mg"]

    # 2) Pemetrexed: 500 mg/m2 (RDI = 100.0% per Table S6)
    pem_dose_mg = 500.0 * bsa
    pem_billed_mg = np.ceil(pem_dose_mg / 100.0) * 100.0 if is_che_waste else pem_dose_mg
    c_pem_cycle = (pem_billed_mg / 500.0) * params["pemetrexed_price_per_500mg"]

    # 3) Carboplatin (AUC 5, RDI = 99.7% per Table S6) & Cisplatin (75 mg/m2, RDI = 100.0%)
    carbo_rdi = params.get("carboplatin_rdi", 0.997)
    carbo_dose_mg = 5.0 * (crcl + 25.0) * carbo_rdi
    carbo_billed = np.ceil(carbo_dose_mg / 100.0) * 100.0 if is_che_waste else carbo_dose_mg
    c_carbo_cycle = (carbo_billed / 100.0) * params["carboplatin_price_per_100mg"]

    cis_dose_mg = 75.0 * bsa
    cis_billed = np.ceil(cis_dose_mg / 30.0) * 30.0 if is_che_waste else cis_dose_mg
    c_cis_cycle = (cis_billed / 30.0) * params["cisplatin_price_per_30mg"]

    p_carbo = np.clip(params["prop_carboplatin"], 0.0, 1.0)
    c_plat_cycle = p_carbo * c_carbo_cycle + (1.0 - p_carbo) * c_cis_cycle

    c_drug_iza_vec = np.full(n_cycles + 1, c_drug_iza_cycle)
    plat_cycles = int(round(params["platinum_max_cycles"]))
    c_drug_che_vec = np.full(n_cycles + 1, c_pem_cycle)
    plat_ind_vec = np.zeros(n_cycles + 1)
    plat_ind_vec[:plat_cycles] = 1.0
    if (not no_hcc_on_drug) and plat_cycles < len(plat_ind_vec):
        plat_ind_vec[plat_cycles] = 0.5
    c_drug_che_vec += plat_ind_vec * c_plat_cycle

    # 构建逐周期「在治比例」向量（默认按方案 treat-to-progression = PFS；支持规范暴露比例缩放或观察期中位截断下界参考）
    on_tx_iza = pfs_iza * float(ttd_pfs_ratio_iza)
    on_tx_che = pfs_che * float(ttd_pfs_ratio_che)

    if cap_to_median_cycles:
        if no_hcc_on_drug:
            tx_mult_iza = np.where(t_cycles < 13, 1.0, 0.0)
            tx_mult_che = np.where(t_cycles < 8, 1.0, 0.0)
        else:
            tx_mult_iza = np.where(t_cycles < 13, 1.0, np.where(t_cycles == 13, 0.5, 0.0))
            tx_mult_che = np.where(t_cycles < 8, 1.0, np.where(t_cycles == 8, 0.5, 0.0))
        on_tx_iza = on_tx_iza * tx_mult_iza
        on_tx_che = on_tx_che * tx_mult_che

    if include_primary_gcsf:
        c_gcsf_iza = params["prop_gcsf_primary_iza"] * params["gcsf_primary_cost_per_cycle"]
        c_gcsf_che = params["prop_gcsf_primary_che"] * params["gcsf_primary_cost_per_cycle"]
    else:
        c_gcsf_iza = 0.0
        c_gcsf_che = 0.0

    # 拆分 IV 输注费（随停药终止）与 PFS 常规随访/CT 费（持续至进展）
    c_iv_iza = params["admin_cost_per_cycle_iza"]
    c_iv_che = params["admin_cost_per_cycle_che"]
    c_fu = params["followup_cost_per_cycle"]

    # v7.0 (P0-2 方案 A): 非互斥一次性序贯活性疗程包 + 全程 PD 期基础 BSC（按当前模型折现率 r 精确折算疗程现值）
    m_sub_price = params.get("subsequent_cost_multiplier", 1.0)
    m_sub_iza = m_sub_price * params.get("subsequent_cost_multiplier_iza", 1.0)
    m_sub_che = m_sub_price * params.get("subsequent_cost_multiplier_che", 1.0)
    c_bsc_iza = sub_costs.get("bsc_cost", 1927.0) * m_sub_price
    c_bsc_che = sub_costs.get("bsc_cost", 1927.0) * m_sub_price

    new_death_iza = np.zeros(n_cycles + 1)
    new_death_iza[1:] = np.maximum(os_iza[:-1] - os_iza[1:], 0.0)
    new_death_che = np.zeros(n_cycles + 1)
    new_death_che[1:] = np.maximum(os_che[:-1] - os_che[1:], 0.0)

    hc_disc = hc * disc
    if no_hcc_on_drug:
        hc_drug = np.ones(n_cycles + 1)
        hc_drug[-1] = 0.0
        hc_drug_disc = hc_drug * disc
    else:
        hc_drug_disc = hc_disc

    if subsequent_mode == "per_cycle_capped" or subsequent_active_cap_cycles is not None:
        # 备选敏感性架构（Scenario 3d）：归一化每周期活跃治疗（限 k_cap 周期）+ 全程 PD 基础 BSC
        k_cap = int(subsequent_active_cap_cycles) if subsequent_active_cap_cycles is not None else 6
        c_norm_iza = sub_costs["norm_cycle_iza_vial" if is_che_waste else "norm_cycle_iza"] * m_sub_iza
        c_norm_che = sub_costs["norm_cycle_che_vial" if is_che_waste else "norm_cycle_che"] * m_sub_che
        pfs_iza_lag = np.concatenate([np.ones(min(k_cap, n_cycles + 1)), pfs_iza[:-k_cap]]) if k_cap > 0 else pfs_iza
        pfs_che_lag = np.concatenate([np.ones(min(k_cap, n_cycles + 1)), pfs_che[:-k_cap]]) if k_cap > 0 else pfs_che
        pd_act_iza = np.minimum(pd_iza, np.maximum(pfs_iza_lag - pfs_iza, 0.0))
        pd_act_che = np.minimum(pd_che, np.maximum(pfs_che_lag - pfs_che, 0.0))
        sub_iza_tot = float(np.sum((pd_act_iza * c_norm_iza + pd_iza * c_bsc_iza) * hc_disc))
        sub_che_tot = float(np.sum((pd_act_che * c_norm_che + pd_che * c_bsc_che) * hc_disc))
    else:
        # 主基准架构（One-off non-mutually-exclusive active therapy package on PFS exit + continuous PD BSC）
        items = sub_costs.get("active_items_vial" if is_che_waste else "active_items_exact", [])
        r_c = ((1.0 + r) ** cycle_years) - 1.0
        if len(items) > 0:
            pkg_iza = 0.0
            pkg_che = 0.0
            for _, p_i, p_c, c_cyc, L_cyc in items:
                pv_l = float(L_cyc) if abs(r_c) < 1e-12 else float((1.0 - (1.0 + r_c) ** (-L_cyc)) / r_c)
                pkg_iza += p_i * c_cyc * pv_l
                pkg_che += p_c * c_cyc * pv_l
        else:
            pkg_iza = float(sub_costs.get("package_iza_vial" if is_che_waste else "package_iza", 0.0))
            pkg_che = float(sub_costs.get("package_che_vial" if is_che_waste else "package_che", 0.0))
        new_exit_iza = np.zeros(n_cycles + 1)
        new_exit_iza[1:] = np.maximum(pfs_iza[:-1] - pfs_iza[1:], 0.0)
        new_exit_che = np.zeros(n_cycles + 1)
        new_exit_che[1:] = np.maximum(pfs_che[:-1] - pfs_che[1:], 0.0)
        sub_iza_tot = float(np.sum(new_exit_iza * disc) * (pkg_iza * m_sub_iza) + np.sum(pd_iza * c_bsc_iza * hc_disc))
        sub_che_tot = float(np.sum(new_exit_che * disc) * (pkg_che * m_sub_che) + np.sum(pd_che * c_bsc_che * hc_disc))

    drug_iza_tot = float(np.sum(on_tx_iza * c_drug_iza_vec * hc_drug_disc))
    gcsf_iza_tot = float(np.sum(on_tx_iza * c_gcsf_iza * hc_drug_disc))
    adm_iza_tot = float(np.sum(on_tx_iza * c_iv_iza * hc_drug_disc) + np.sum(pfs_iza * c_fu * hc_disc))
    eol_iza_tot = float(np.sum(new_death_iza * params["terminal_care_cost"] * disc))
    ae_iza_tot = float(ae_totals["ae_cost_iza"] * params["ae_cost_multiplier"])
    cost_iza = drug_iza_tot + gcsf_iza_tot + adm_iza_tot + sub_iza_tot + eol_iza_tot + ae_iza_tot

    drug_che_tot = float(np.sum(on_tx_che * c_drug_che_vec * hc_drug_disc))
    # 化疗组一级预防 G-CSF 仅在前 4 周期铂类联合诱导期计费（培美曲塞单药维持期停止常规一级预防 G-CSF）
    gcsf_che_tot = float(np.sum(on_tx_che * plat_ind_vec * c_gcsf_che * hc_drug_disc))
    adm_che_tot = float(np.sum(on_tx_che * c_iv_che * hc_drug_disc) + np.sum(pfs_che * c_fu * hc_disc))
    eol_che_tot = float(np.sum(new_death_che * params["terminal_care_cost"] * disc))
    ae_che_tot = float(ae_totals["ae_cost_che"] * params["ae_cost_multiplier"])
    cost_che = drug_che_tot + gcsf_che_tot + adm_che_tot + sub_che_tot + eol_che_tot + ae_che_tot

    ly_iza = float(np.sum(os_iza * cycle_years * hc_disc))
    ly_che = float(np.sum(os_che * cycle_years * hc_disc))
    pfs_ly_iza = float(np.sum(pfs_iza * cycle_years * hc_disc))
    pfs_ly_che = float(np.sum(pfs_che * cycle_years * hc_disc))

    qaly_iza = float(
        np.sum((pfs_iza * params["u_pfs"] + pd_iza * params["u_pd"]) * cycle_years * hc_disc)
        - ae_totals["ae_disu_iza"] * params["ae_disutility_multiplier"]
    )
    qaly_che = float(
        np.sum((pfs_che * params["u_pfs"] + pd_che * params["u_pd"]) * cycle_years * hc_disc)
        - ae_totals["ae_disu_che"] * params["ae_disutility_multiplier"]
    )

    inc_cost = cost_iza - cost_che
    inc_ly = ly_iza - ly_che
    inc_qaly = qaly_iza - qaly_che
    icer = inc_cost / inc_qaly if abs(inc_qaly) > 1e-9 else np.nan
    inmb = inc_qaly * params["wtp_per_qaly"] - inc_cost
    if inc_qaly <= 0.0 and inc_cost >= 0.0:
        dominance_status = "Dominated"
    elif inc_qaly >= 0.0 and inc_cost <= 0.0:
        dominance_status = "Dominant"
    elif inc_qaly > 0.0 and inc_cost > 0.0:
        dominance_status = "NE_Tradeoff"
    else:
        dominance_status = "SW_Tradeoff"

    return {
        "cost_iza": cost_iza, "cost_che": cost_che,
        "drug_iza": drug_iza_tot, "gcsf_iza": gcsf_iza_tot, "adm_iza": adm_iza_tot,
        "sub_iza": sub_iza_tot, "eol_iza": eol_iza_tot, "ae_iza": ae_iza_tot,
        "drug_che": drug_che_tot, "gcsf_che": gcsf_che_tot, "adm_che": adm_che_tot,
        "sub_che": sub_che_tot, "eol_che": eol_che_tot, "ae_che": ae_che_tot,
        "ly_iza": ly_iza, "ly_che": ly_che,
        "pfs_ly_iza": pfs_ly_iza, "pfs_ly_che": pfs_ly_che,
        "qaly_iza": qaly_iza, "qaly_che": qaly_che,
        "inc_cost": inc_cost, "inc_ly": inc_ly, "inc_qaly": inc_qaly,
        "icer": icer, "inmb": inmb, "dominance_status": dominance_status,
        "t_months": t_months,
        "pfs_iza": pfs_iza, "os_iza": os_iza,
        "pfs_che": pfs_che, "os_che": os_che,
    }


# =============================================================================
# 4. OWSA、10,000 次 PSA、价格阈值、情景分析与临床亚组分析
# =============================================================================
def run_owsa(param_df, base_params, curves, ae_totals, sub_costs, vial_policy="exact"):
    rows = []
    for _, row in param_df.iterrows():
        p_name = row["param"]
        if row["dist"] == "Fixed" and p_name not in ("discount_rate", "platinum_max_cycles"):
            continue
        if float(row["low"]) == float(row["high"]):
            continue

        p_low = base_params.copy()
        p_low[p_name] = float(row["low"])
        res_low = run_psm(p_low, curves, ae_totals, sub_costs, vial_policy=vial_policy, use_full_vial_grid=True)

        p_high = base_params.copy()
        p_high[p_name] = float(row["high"])
        res_high = run_psm(p_high, curves, ae_totals, sub_costs, vial_policy=vial_policy, use_full_vial_grid=True)

        rows.append({
            "param": p_name,
            "label": row["label_en"],
            "low_val": float(row["low"]),
            "high_val": float(row["high"]),
            "icer_low": res_low["icer"],
            "icer_high": res_high["icer"],
            "spread": abs(res_high["icer"] - res_low["icer"]),
        })

    return pd.DataFrame(rows).sort_values("spread", ascending=False).reset_index(drop=True)


def fit_beta_from_iqr(q25_tgt: float, med_tgt: float, q75_tgt: float):
    """拟合自然定义于 (0, 1) 的 Beta 分布，精确匹配论文报告的中位数与 IQR（避免误将 IQR 当 95% CI 除以 3.92）。"""
    q75_c = min(q75_tgt, 0.999)
    med_c = min(med_tgt, 0.998)
    q25_c = min(q25_tgt, med_c - 1e-4)

    def loss(ab):
        a, b = np.exp(ab[0]), np.exp(ab[1])
        q25, q50, q75 = scipy_beta.ppf([0.25, 0.50, 0.75], a, b)
        return (q25 - q25_c) ** 2 + (q50 - med_c) ** 2 + (q75 - q75_c) ** 2

    res = minimize(loss, [np.log(4.0), np.log(0.9)], method="Nelder-Mead")
    return float(np.exp(res.x[0])), float(np.exp(res.x[1]))


def sample_parameter(row, rng, n_sim):
    """
    严格二阶队列参数不确定性抽样（Decoupled OWSA vs PSA）：
    - 优先读取 parameters.csv 的 psa_dist 与 psa_se，确保被评估新药定价（izabren_price_per_mg）作为确定性政策变量固定，
      且队列体重、RDI 等参数采用二阶队列均值标准误（SEM）而非一阶个体分布（SD/IQR）。
    """
    base = float(row["base"])
    low = float(row["low"])
    high = float(row["high"])
    dist = str(row["psa_dist"]) if "psa_dist" in row.index and pd.notna(row["psa_dist"]) else str(row["dist"])
    se_col = float(row["psa_se"]) if "psa_se" in row.index and pd.notna(row["psa_se"]) else None

    if dist == "Fixed" or low == high or (se_col is not None and se_col <= 0.0):
        return np.full(n_sim, base)

    if dist == "Beta_IQR":
        a, b = fit_beta_from_iqr(low, base, high)
        return np.clip(rng.beta(a, b, size=n_sim), 0.40, 1.00)

    se = max(se_col, 1e-6) if (se_col is not None and se_col > 0.0) else max((high - low) / (2.0 * 1.96), 1e-6)
    if dist == "Gamma":
        shape = (base / se) ** 2
        scale = (se ** 2) / max(base, 1e-9)
        return rng.gamma(shape, scale, size=n_sim)
    elif dist == "Beta":
        mean = np.clip(base, 1e-4, 1.0 - 1e-4)
        var = min(se ** 2, mean * (1.0 - mean) * 0.9)
        alpha = mean * (mean * (1.0 - mean) / var - 1.0)
        beta = (1.0 - mean) * (mean * (1.0 - mean) / var - 1.0)
        return rng.beta(max(alpha, 0.5), max(beta, 0.5), size=n_sim)
    else:
        return np.maximum(rng.normal(base, se, size=n_sim), 1e-6)


def summarize_psa_ispor(psa_c: np.ndarray, psa_q: np.ndarray, wtp_1x: float, wtp_2x: float, wtp_3x: float):
    """遵循 ISPOR 规范完整报告 PSA 不确定性：INMB 95% UI、四象限占比及正增量 QALY 区间 ICER 95% UI。"""
    inmb_2x = psa_q * wtp_2x - psa_c
    inmb_3x = psa_q * wtp_3x - psa_c
    inmb2_l, inmb2_u = np.percentile(inmb_2x, [2.5, 97.5])
    inmb3_l, inmb3_u = np.percentile(inmb_3x, [2.5, 97.5])

    quad_ne = float(np.mean((psa_q > 0) & (psa_c >= 0)) * 100.0)
    quad_nw = float(np.mean((psa_q <= 0) & (psa_c >= 0)) * 100.0)
    quad_se = float(np.mean((psa_q > 0) & (psa_c < 0)) * 100.0)
    quad_sw = float(np.mean((psa_q <= 0) & (psa_c < 0)) * 100.0)

    pos_q = psa_q > 1e-6
    icers_pos = psa_c[pos_q] / psa_q[pos_q]
    icer_l, icer_u = np.nanpercentile(icers_pos, [2.5, 97.5]) if len(icers_pos) > 0 else (np.nan, np.nan)

    return {
        "inmb2_l": float(inmb2_l), "inmb2_u": float(inmb2_u),
        "inmb3_l": float(inmb3_l), "inmb3_u": float(inmb3_u),
        "quad_ne": quad_ne, "quad_nw": quad_nw, "quad_se": quad_se, "quad_sw": quad_sw,
        "icer_l": float(icer_l), "icer_u": float(icer_u),
        "prob_1x": float(np.mean((psa_q * wtp_1x - psa_c) > 0) * 100.0),
        "prob_2x": float(np.mean(inmb_2x > 0) * 100.0),
        "prob_3x": float(np.mean(inmb_3x > 0) * 100.0),
    }


def run_psa(param_df, base_params, curves, ae_totals, sub_costs, n_sim=10000, seed=2026,
            vial_policy="exact"):
    """10,000 次蒙特卡洛概率敏感性分析（含全部 4 条曲线 MLE Cholesky 联合抽样）。"""
    rng = np.random.default_rng(seed)
    samples = {row["param"]: sample_parameter(row, rng, n_sim) for _, row in param_df.iterrows()}
    # 强制临床效用序约束：PD 效用不得高于 PFS 效用
    if "u_pfs" in samples and "u_pd" in samples:
        samples["u_pd"] = np.minimum(samples["u_pd"], samples["u_pfs"] - 1e-4)

    # 与 advanced_methods.py 对齐对称 10 年临床生存上限拒绝抽样（PFS<=15%, OS<=25%）
    surv_samples = {}
    for k, m in curves.items():
        if m.get("cov") is not None:
            max_s10 = 0.15 if k.startswith("pfs") else 0.25
            L = np.linalg.cholesky(m["cov"])
            s_func = m["func"]
            accepted = []
            while len(accepted) < n_sim:
                batch_n = max((n_sim - len(accepted)) * 2, 512)
                batch = m["params"][None, :] + rng.standard_normal((batch_n, len(m["params"]))) @ L.T
                for row_p in batch:
                    s10_val = float(s_func(120.0, row_p))
                    if np.isfinite(s10_val) and (0.0 <= s10_val <= max_s10):
                        accepted.append(row_p)
                        if len(accepted) == n_sim:
                            break
            surv_samples[k] = np.asarray(accepted, dtype=float)
        else:
            surv_samples[k] = np.tile(m["params"], (n_sim, 1))

    inc_costs = np.zeros(n_sim)
    inc_qalys = np.zeros(n_sim)
    cost_izas = np.zeros(n_sim)
    cost_ches = np.zeros(n_sim)
    qaly_izas = np.zeros(n_sim)
    qaly_ches = np.zeros(n_sim)

    param_keys = list(samples.keys())
    for i in range(n_sim):
        p_i = {k: float(samples[k][i]) for k in param_keys}
        c_i = {
            k: {"name": m["name"], "func": m["func"], "params": surv_samples[k][i]}
            for k, m in curves.items()
        }
        res = run_psm(
            p_i, c_i, ae_totals, sub_costs,
            vial_policy=vial_policy
        )
        cost_izas[i] = res["cost_iza"]
        cost_ches[i] = res["cost_che"]
        qaly_izas[i] = res["qaly_iza"]
        qaly_ches[i] = res["qaly_che"]
        inc_costs[i] = res["inc_cost"]
        inc_qalys[i] = res["inc_qaly"]

    return pd.DataFrame({
        "cost_iza": cost_izas,
        "cost_che": cost_ches,
        "qaly_iza": qaly_izas,
        "qaly_che": qaly_ches,
        "inc_cost": inc_costs,
        "inc_qaly": inc_qalys,
    })


def run_price_threshold(base_params, curves, ae_totals, sub_costs, price_grid=None):
    retail_mg = base_params["izabren_price_per_mg"]
    if price_grid is None:
        price_grid = np.linspace(3.0, max(80.0, retail_mg * 1.15), 201)
    records = []
    for price in price_grid:
        p = base_params.copy()
        p["izabren_price_per_mg"] = float(price)
        res = run_psm(p, curves, ae_totals, sub_costs)
        records.append({
            "price_per_mg_cny": round(float(price), 4),
            "price_per_120mg_vial_cny": round(float(price * 120.0), 2),
            "discount_pct_vs_retail": round((1.0 - float(price) / retail_mg) * 100.0, 2),
            "icer_cny": round(float(res["icer"]), 2),
            "inc_cost_cny": round(float(res["inc_cost"]), 2),
        })
    return pd.DataFrame(records)


def run_scenario_analyses(base_params, curves, all_models, ae_df, ae_totals, sub_df, sub_costs):
    """运行 34 项 SCI 审稿级情景分析（含非互斥后续疗程敏感性、归一化每周期对照、暴露比例缩放、NICE DSU TSD 21 衰减与探索性等 PD 死亡风险边界）。"""
    scenarios = []
    ex = base_params["exchange_rate"]

    def add_sc(name_en, res):
        scenarios.append({
            "Scenario": name_en,
            "Cost_Iza_CNY": round(res["cost_iza"], 0),
            "Cost_Che_CNY": round(res["cost_che"], 0),
            "Inc_Cost_CNY": round(res["inc_cost"], 0),
            "QALY_Iza": round(res["qaly_iza"], 4),
            "QALY_Che": round(res["qaly_che"], 4),
            "Inc_QALYs": round(res["inc_qaly"], 4),
            "ICER_CNY_per_QALY": round(res["icer"], 0),
            "ICER_USD_per_QALY": round(res["icer"] / ex, 0),
        })

    # 0. Base case (T/CPHARMA 005-2026: 4.5% discount, overall observed RDI 84.3%, non-mutually-exclusive one-off PD package + BSC)
    add_sc("Base case (10-yr, 4.5% discount [T/CPHARMA 005-2026], RDI 84.3%, exact-mg, one-off PD package + BSC)",
           run_psm(base_params, curves, ae_totals, sub_costs))

    # 1. Scenario 1: Royston-Parmar 1-knot flexible spline survival models
    c_rp = {k: all_models[k]["RP-Spline"] for k in ["pfs_iza", "pfs_che", "os_iza", "os_che"]}
    add_sc("Scenario 1: Royston-Parmar (1-knot) flexible spline survival models",
           run_psm(base_params, c_rp, ae_totals, sub_costs))

    # 2. Planned full dose (RDI = 100%)
    p_100 = base_params.copy(); p_100["izabren_rdi"] = 1.00; p_100["carboplatin_rdi"] = 1.00
    add_sc("Scenario 2a: Planned full dose intensity (RDI = 100%, label 2.75 mg/kg)",
           run_psm(p_100, curves, ae_totals, sub_costs))

    # 2b. Published nominal clinical dose without 10% NMPA label preparation compensation (2.5 mg/kg D1,D8 = 5.0 mg/kg/cycle)
    p_nom = base_params.copy(); p_nom["izabren_dose_mg_per_kg_cycle"] = 5.0
    add_sc("Scenario 2b: Nominal clinical dose without 10% label compensation (2.5 mg/kg D1,D8 = 5.0 mg/kg/cycle)",
           run_psm(p_nom, curves, ae_totals, sub_costs))

    # 3a. Exclude subsequent active anticancer therapy costs (BSC only in PD)
    sub_bsc = compute_subsequent_cycle_costs(sub_df, bsc_only_scenario=True)
    add_sc("Scenario 3a: Exclude subsequent active anticancer costs (BSC only in PD)",
           run_psm(base_params, curves, ae_totals, sub_bsc))

    # 3b-low & 3b-high. Uniform shorter (4-cycle, ~2.8m) vs longer (9-cycle, ~6.2m) subsequent active courses
    sub_4c = compute_subsequent_cycle_costs(sub_df, uniform_course_cycles=4.0, discount_rate=base_params["discount_rate"])
    add_sc("Scenario 3b-low: Shorter subsequent active therapy courses (uniform 4 cycles, ~2.8m) + BSC",
           run_psm(base_params, curves, ae_totals, sub_4c))
    sub_9c = compute_subsequent_cycle_costs(sub_df, uniform_course_cycles=9.0, discount_rate=base_params["discount_rate"])
    add_sc("Scenario 3b-high: Longer subsequent active therapy courses (uniform 9 cycles, ~6.2m) + BSC",
           run_psm(base_params, curves, ae_totals, sub_9c))

    # 3c. Exclude commercial drug pricing for investigational clinical-trial ADCs (Table S5 Other_ADC = IV admin only)
    sub_no_inv_adc = compute_subsequent_cycle_costs(sub_df, exclude_investigational_adc=True, discount_rate=base_params["discount_rate"])
    add_sc("Scenario 3c: Exclude commercial drug pricing for investigational trial ADCs (Other_ADC)",
           run_psm(base_params, curves, ae_totals, sub_no_inv_adc))

    # 3d. Alternative normalized per-cycle subsequent active therapy (capped 6 cycles) + continuous PD BSC
    add_sc("Scenario 3d: Alternative normalized per-cycle active PD therapy (capped 6 cycles) + BSC",
           run_psm(base_params, curves, ae_totals, sub_costs, subsequent_mode="per_cycle_capped", subsequent_active_cap_cycles=6))

    # 4a. Exploratory cohort-weighted 120 mg single-use vial wastage (scenario-based RDI split)
    vgrid = get_cohort_vial_grid()
    add_sc(f"Scenario 4a: Exploratory 120 mg single-use vial wastage (scenario RDI split, {vgrid['waste_pct_120mg']:.1f}% waste)",
           run_psm(base_params, curves, ae_totals, sub_costs, vial_policy="120mg_dist"))

    # 4b. Exploratory single-point 65 kg 120 mg vial rounding (240 mg/infusion upper bound)
    add_sc("Scenario 4b: Exploratory single-point 65 kg 120 mg vial rounding (240 mg/infusion upper bound)",
           run_psm(base_params, curves, ae_totals, sub_costs, vial_policy="120mg"))

    # 4c. Researcher-weighted NHC 2020 sex-specific adult means (69.6 kg M [44.1%] / 59.0 kg F [55.9%] = 63.67 kg, exact-mg)
    p_wt_nhc = base_params.copy()
    p_wt_nhc["patient_weight_kg"] = 69.6 * (186.0 / 422.0) + 59.0 * (236.0 / 422.0)
    add_sc("Scenario 4c: Researcher-weighted NHC 2020 sex-ratio cohort mean weight (63.67 kg, exact-mg)",
           run_psm(p_wt_nhc, curves, ae_totals, sub_costs))

    # 5a. Summary-ratio TTD/PFS exposure scaling (Table S6 median duration 10.3m / median PFS 11.1m = 0.928)
    add_sc("Scenario 5a: Summary-ratio TTD/PFS scaling (iza-bren 10.3m/11.1m = 0.928; pre-progression discontinuation)",
           run_psm(base_params, curves, ae_totals, sub_costs, ttd_pfs_ratio_iza=10.3 / 11.1, ttd_pfs_ratio_che=1.0))

    # 5b. Lower-bound TTD/PFS exposure scaling (iza-bren 0.85; 15% pre-progression discontinuation)
    add_sc("Scenario 5b: Lower-bound TTD/PFS scaling (iza-bren 0.85; 15% pre-progression discontinuation)",
           run_psm(base_params, curves, ae_totals, sub_costs, ttd_pfs_ratio_iza=0.85, ttd_pfs_ratio_che=1.0))

    # 5c. Observed median-cycle lower-bound benchmark (13 vs 8 cycles; observed follow-up benchmark, not cohort mean)
    add_sc("Scenario 5c: Observed median-cycle lower-bound benchmark (13 vs 8 cycles; not cohort mean)",
           run_psm(base_params, curves, ae_totals, sub_costs, cap_to_median_cycles=True))

    # 6. Time horizon 5 years
    add_sc("Scenario 6: Time horizon = 5 years",
           run_psm(base_params, curves, ae_totals, sub_costs, horizon_years=5.0))

    # 7. Time horizon 15 years
    add_sc("Scenario 7: Time horizon = 15 years",
           run_psm(base_params, curves, ae_totals, sub_costs, horizon_years=15.0))

    # 8. Discount rate 0%
    p0 = base_params.copy(); p0["discount_rate"] = 0.0
    add_sc("Scenario 8: Discount rate = 0% per annum",
           run_psm(p0, curves, ae_totals, sub_costs))

    # 9a. Discount rate 3%
    p3 = base_params.copy(); p3["discount_rate"] = 0.03
    add_sc("Scenario 9a: Discount rate = 3.0% per annum",
           run_psm(p3, curves, ae_totals, sub_costs))

    # 9b. Discount rate 5% (2020 China Guidelines benchmark)
    p5 = base_params.copy(); p5["discount_rate"] = 0.05
    add_sc("Scenario 9b: Discount rate = 5.0% per annum (2020 China Guidelines benchmark)",
           run_psm(p5, curves, ae_totals, sub_costs))

    # 10a. Exclude primary prophylaxis G-CSF
    add_sc("Scenario 10a: Exclude primary prophylaxis G-CSF costs",
           run_psm(base_params, curves, ae_totals, sub_costs, include_primary_gcsf=False))

    # 10b. Mixed 50:50 short/long-acting G-CSF (CNY 970/cycle) + Table S8 mutually exclusive secondary prophylaxis (18.1% vs 26.7%)
    p_gcsf_mix = base_params.copy()
    p_gcsf_mix["gcsf_primary_cost_per_cycle"] = 0.5 * 1590.0 + 0.5 * 350.0  # CNY 970/cycle
    p_gcsf_mix["prop_gcsf_primary_iza"] = (166.0 + 39.0) / 216.0  # 94.91%
    p_gcsf_mix["prop_gcsf_primary_che"] = (71.0 + 55.0) / 206.0   # 61.17%
    add_sc("Scenario 10b: Mixed 50:50 short/long-acting G-CSF + Table S8 secondary prophylaxis",
           run_psm(p_gcsf_mix, curves, ae_totals, sub_costs))

    # 11a, 11b & 11c. Alternative verified EQ-5D health utility sensitivities (base = Nafees 2017 China TTO 0.804 / 0.321;
    # prior misattribution of 0.740/0.580 to Shen 2018 removed after full-text/primary abstract audit)
    p_u11a = base_params.copy(); p_u11a["u_pfs"] = 0.740; p_u11a["u_pd"] = 0.590
    add_sc("Scenario 11a: International 2nd-line EQ-5D pair (Chouaid 2013: PFS 0.740 / PD 0.590)",
           run_psm(p_u11a, curves, ae_totals, sub_costs))
    p_u11b = base_params.copy(); p_u11b["u_pfs"] = 0.700; p_u11b["u_pd"] = 0.580
    add_sc("Scenario 11b: International overall advanced NSCLC EQ-5D pair (Chouaid 2013: PFS 0.700 / PD 0.580)",
           run_psm(p_u11b, curves, ae_totals, sub_costs))
    p_u11c = base_params.copy(); p_u11c["u_pfs"] = 0.814; p_u11c["u_pd"] = 0.674
    add_sc("Scenario 11c: Exploratory utility ceiling (Shen 2018 overall EQ-5D 0.814 / Liao & Kang 2024 [Goeree 2016] PD 0.674)",
           run_psm(p_u11c, curves, ae_totals, sub_costs))

    # 12a. All 13 itemized Grade >= 3 TRAEs (incl. overlapping WBC decrease, stomatitis & ILD)
    ae_all = compute_ae_totals(ae_df, include_all_aes=True)
    add_sc("Scenario 12a: Include all 13 Grade>=3 TRAEs (incl. WBC decrease, stomatitis & ILD)",
           run_psm(base_params, curves, ae_all, sub_costs))

    # 12b. Add Table S8 platelet (10% vs 4% @ CNY 1,713 [1600 x 1.0704]) & RBC (6% vs 3% @ CNY 642 [600 x 1.0704]) transfusions
    ae_trans = ae_totals.copy()
    ae_trans["ae_cost_iza"] += (21.0 / 216.0) * 1713.0 + (12.0 / 216.0) * 642.0
    ae_trans["ae_cost_che"] += (9.0 / 206.0) * 1713.0 + (6.0 / 206.0) * 642.0
    add_sc("Scenario 12b: Add Table S8 platelet & RBC transfusion costs (Oct 2026 CPI CNY)",
           run_psm(base_params, curves, ae_trans, sub_costs))

    # 13. Alternative standard parametric fit: Weibull for all 4 curves
    c_wb = {k: all_models[k]["Weibull"] for k in ["pfs_iza", "pfs_che", "os_iza", "os_che"]}
    add_sc("Scenario 13: Alternative standard distribution (Weibull for all curves)",
           run_psm(base_params, c_wb, ae_totals, sub_costs))

    # 14. Alternative standard parametric fit: Gamma (PFS) + Log-logistic (OS)
    c_alt2 = {
        "pfs_iza": all_models["pfs_iza"]["Gamma"],
        "pfs_che": all_models["pfs_che"]["Gamma"],
        "os_iza": all_models["os_iza"]["Log-logistic"],
        "os_che": all_models["os_che"]["Log-logistic"],
    }
    add_sc("Scenario 14: Alternative distribution (Gamma PFS + Log-logistic OS)",
           run_psm(base_params, c_alt2, ae_totals, sub_costs))

    # 15. Hypothetical price reduction scenarios (50% and 65% off commercial ceiling)
    p_d50 = base_params.copy(); p_d50["izabren_price_per_mg"] = base_params["izabren_price_per_mg"] * 0.50
    add_sc("Scenario 15a: Hypothetical 50% price reduction (CNY 3,460 / 120 mg vial)",
           run_psm(p_d50, curves, ae_totals, sub_costs))

    p_d65 = base_params.copy(); p_d65["izabren_price_per_mg"] = base_params["izabren_price_per_mg"] * 0.35
    add_sc("Scenario 15b: Hypothetical 65% price reduction (CNY 2,422 / 120 mg vial)",
           run_psm(p_d65, curves, ae_totals, sub_costs))

    # 16. Apply half-cycle correction to upfront Cycle-1 drug acquisition & IV admin costs
    add_sc("Scenario 16: Apply half-cycle correction to upfront Cycle-1 drug & IV admin costs",
           run_psm(base_params, curves, ae_totals, sub_costs, no_hcc_on_drug=False))

    # 17a & 17b. NICE DSU TSD 19 OS Treatment-Effect Waning after 24m / 36m (hazard reverts to chemotherapy)
    base_res_tmp = run_psm(base_params, curves, ae_totals, sub_costs)
    t_m_arr = base_res_tmp["t_months"]
    pfs_i_0, os_i_0 = base_res_tmp["pfs_iza"], base_res_tmp["os_iza"]
    pfs_c_0, os_c_0 = base_res_tmp["pfs_che"], base_res_tmp["os_che"]
    pd_c_0 = np.maximum(os_c_0 - pfs_c_0, 0.0)

    def build_waning_surv(wane_m: float):
        os_w = os_i_0.copy()
        idx_w = int(np.searchsorted(t_m_arr, wane_m))
        if idx_w < len(t_m_arr) and os_c_0[idx_w] > 1e-12:
            ratio_c = os_c_0[idx_w:] / os_c_0[idx_w]
            os_w[idx_w:] = os_i_0[idx_w] * ratio_c
        pfs_w = np.minimum(pfs_i_0, os_w)
        pd_w = np.maximum(os_w - pfs_w, 0.0)
        return (pfs_w, pd_w, os_w, pfs_c_0, pd_c_0, os_c_0)

    add_sc("Scenario 17a: OS treatment-effect waning after 24 months (NICE TSD 19)",
           run_psm(base_params, curves, ae_totals, sub_costs, precomputed_surv=build_waning_surv(24.0)))
    add_sc("Scenario 17b: OS treatment-effect waning after 36 months (NICE TSD 19)",
           run_psm(base_params, curves, ae_totals, sub_costs, precomputed_surv=build_waning_surv(36.0)))

    # 17c & 17d. Exploratory Equalized Post-Progression Mortality Boundary Checks (P0-4: explicitly assumption-driven,
    # NOT claiming patient-level calibration of true PD mortality because Table S4 reports on-treatment deaths to +28d only)
    n_c = len(t_m_arr)
    cycle_yrs = 21.0 / 365.25
    hc_v = np.ones(n_c); hc_v[0] = 0.5; hc_v[-1] = 0.5
    disc_v = 1.0 / ((1.0 + base_params["discount_rate"]) ** (np.arange(n_c) * cycle_yrs))
    target_pd_ly_che = float(np.sum(pd_c_0 * cycle_yrs * hc_v * disc_v))

    def build_equalized_pps_surv(frac_prog_iza: float, frac_prog_che: float):
        new_prog_che = np.zeros(n_c); new_prog_che[1:] = np.maximum(pfs_c_0[:-1] - pfs_c_0[1:], 0.0) * frac_prog_che
        new_prog_iza = np.zeros(n_c); new_prog_iza[1:] = np.maximum(pfs_i_0[:-1] - pfs_i_0[1:], 0.0) * frac_prog_iza

        def sim_pd_from_q(new_prog, q_pd):
            pd_arr = np.zeros(n_c)
            for t in range(1, n_c):
                pd_arr[t] = pd_arr[t - 1] * (1.0 - q_pd) + new_prog[t] * (1.0 - 0.5 * q_pd)
            return pd_arr

        q_opt = float(minimize(
            lambda x: (float(np.sum(sim_pd_from_q(new_prog_che, float(np.clip(x[0], 1e-4, 0.5))) * cycle_yrs * hc_v * disc_v)) - target_pd_ly_che) ** 2,
            [0.04], method="Nelder-Mead"
        ).x[0])
        q_opt = float(np.clip(q_opt, 1e-4, 0.5))
        pd_che_eq = sim_pd_from_q(new_prog_che, q_opt)
        pd_iza_eq = sim_pd_from_q(new_prog_iza, q_opt)
        os_che_eq = np.clip(pfs_c_0 + pd_che_eq, 0.0, 1.0)
        os_iza_eq = np.clip(pfs_i_0 + pd_iza_eq, 0.0, 1.0)
        return (pfs_i_0, pd_iza_eq, os_iza_eq, pfs_c_0, pd_che_eq, os_che_eq)

    add_sc("Scenario 17c: Exploratory equalized PD mortality (common chemo PD risk; 0% pre-prog death approx.)",
           run_psm(base_params, curves, ae_totals, sub_costs, precomputed_surv=build_equalized_pps_surv(1.0, 1.0)))
    add_sc("Scenario 17d: Exploratory equalized PD mortality (sensitivity deducting Table S4 on-tx AE deaths 6/128 vs 1/164)",
           run_psm(base_params, curves, ae_totals, sub_costs, precomputed_surv=build_equalized_pps_surv(1.0 - 6.0 / 128.0, 1.0 - 1.0 / 164.0)))

    return pd.DataFrame(scenarios)


def run_subgroup_analyses(base_params, curves, ae_totals, sub_costs):
    """
    基于 PANKU-Lung01 正文 Figure 2B 亚组 BICR-PFS 风险比（HR）执行 10 个探索性临床亚组分析。
    以基础情景 Iza-bren 拟合曲线为锚点，按 Figure 2B/Table S2 官方无分层总体 PFS HR (0.42) 进行相对风险比缩放：
      (A) 保守 PFS-only 缩放：S_PFS,iza,sub = S_PFS,iza,base^(HR_sub / 0.42)，OS 维持 mITT 基础曲线；
      (B) 替代终点联动缩放（PFS+OS coupled）：按试验总体对数风险比弹性比例
          ln(HR_OS,sub) = ln(0.66) * [ln(HR_PFS,sub) / ln(0.42)]，并锚定缩放
          S_OS,iza,sub = S_OS,iza,base^(HR_OS,sub / 0.66)。
    """
    subgroups = [
        ("EGFR mutation", "Exon 19 deletion", 0.31, 0.22, 0.43),
        ("EGFR mutation", "Exon 21 L858R", 0.59, 0.42, 0.83),
        ("Prior therapy lines", "1 prior line", 0.52, 0.40, 0.68),
        ("Prior therapy lines", "2 prior lines", 0.17, 0.10, 0.32),
        ("Baseline CNS metastases", "Yes", 0.75, 0.37, 1.50),
        ("Baseline CNS metastases", "No", 0.39, 0.30, 0.51),
        ("Age group", "< 65 years", 0.37, 0.28, 0.49),
        ("Age group", ">= 65 years", 0.57, 0.37, 0.89),
        ("Baseline ECOG PS", "ECOG 0", 0.40, 0.25, 0.66),
        ("Baseline ECOG PS", "ECOG 1", 0.41, 0.31, 0.54),
    ]

    cycle_days = 21.0
    n_cycles = int(round(10.0 * 365.25 / cycle_days))
    t_months = np.arange(n_cycles + 1, dtype=float) * (cycle_days / 30.4375)

    os_iza_base = np.clip(curves["os_iza"]["func"](t_months, curves["os_iza"]["params"]), 0.0, 1.0)
    pfs_iza_base = np.minimum(np.clip(curves["pfs_iza"]["func"](t_months, curves["pfs_iza"]["params"]), 0.0, 1.0), os_iza_base)
    os_che = np.clip(curves["os_che"]["func"](t_months, curves["os_che"]["params"]), 0.0, 1.0)
    pfs_che = np.minimum(np.clip(curves["pfs_che"]["func"](t_months, curves["pfs_che"]["params"]), 0.0, 1.0), os_che)
    pd_che = np.maximum(os_che - pfs_che, 0.0)

    wtp_3x = base_params["wtp_per_qaly"]
    ex = base_params["exchange_rate"]
    retail_vial = base_params["izabren_price_per_mg"] * 120.0
    # Figure 2B & Table S2 全部亚组及总体均采用无分层 Cox 模型（无分层总体 PFS HR = 0.42）
    hr_pfs_overall = 0.42
    hr_os_overall = 0.66
    elasticity = np.log(hr_os_overall) / np.log(hr_pfs_overall)  # ≈ 0.4791
    rows = []

    def solve_vial_3x(surv_tuple, res):
        p_zero = base_params.copy(); p_zero["izabren_price_per_mg"] = 0.0
        res0 = run_psm(p_zero, curves, ae_totals, sub_costs, precomputed_surv=surv_tuple)
        slope = (res["inc_cost"] - res0["inc_cost"]) / base_params["izabren_price_per_mg"]
        p_max_mg = (res["inc_qaly"] * wtp_3x - res0["inc_cost"]) / max(slope, 1e-9)
        return max(p_max_mg * 120.0, 0.0)

    for cat, sub_name, hr, hr_l, hr_u in subgroups:
        rel_pfs = hr / hr_pfs_overall

        # (A) 锚定基础情景的保守 PFS-only 缩放
        pfs_iza_a = np.minimum(np.power(np.maximum(pfs_iza_base, 1e-12), rel_pfs), os_iza_base)
        pd_iza_a = np.maximum(os_iza_base - pfs_iza_a, 0.0)
        surv_a = (pfs_iza_a, pd_iza_a, os_iza_base, pfs_che, pd_che, os_che)
        res_a = run_psm(base_params, curves, ae_totals, sub_costs, precomputed_surv=surv_a)
        vial_a = solve_vial_3x(surv_a, res_a)

        # (B) 锚定基础情景的 PFS+OS 替代终点联动缩放 + 多档弹性敏感性（e=0.30 / 0.48[试验总体比] / 0.70）
        def eval_coupled(elas_val):
            hr_os_e = float(np.clip(np.exp(np.log(hr) * elas_val), 0.35, 0.95))
            rel_os_e = hr_os_e / hr_os_overall
            os_i_e = np.clip(np.power(np.maximum(os_iza_base, 1e-12), rel_os_e), 0.0, 1.0)
            if hr_os_e < 1.0:
                os_i_e = np.where(t_months >= 12.0, np.maximum(os_i_e, os_che), os_i_e)
            pfs_i_e = np.minimum(np.power(np.maximum(pfs_iza_base, 1e-12), rel_pfs), os_i_e)
            pd_i_e = np.maximum(os_i_e - pfs_i_e, 0.0)
            surv_e = (pfs_i_e, pd_i_e, os_i_e, pfs_che, pd_che, os_che)
            res_e = run_psm(base_params, curves, ae_totals, sub_costs, precomputed_surv=surv_e)
            return hr_os_e, res_e, solve_vial_3x(surv_e, res_e)

        hr_os_sub, res_b, vial_b = eval_coupled(elasticity)
        _, res_e30, _ = eval_coupled(0.30)
        _, res_e70, _ = eval_coupled(0.70)

        rows.append({
            "Analysis_Type": "Hypothesis_Generating_Subgroup_Anchored",
            "Category": cat,
            "Subgroup": sub_name,
            "PFS_HR": hr,
            "HR_95CI": f"{hr_l:.2f}-{hr_u:.2f}",
            "PFS_HR_Source": "Trial_Reported_Fig2B",
            "PFSonly_Inc_QALYs": round(res_a["inc_qaly"], 4),
            "PFSonly_ICER_CNY": round(res_a["icer"], 0),
            "PFSonly_MaxVial3x_CNY": round(vial_a, 0),
            "Coupled_Implied_OS_HR": round(hr_os_sub, 2),
            "Coupled_OS_HR_Source": "Assumption_Driven_Elasticity_Anchored",
            "Coupled_Inc_QALYs": round(res_b["inc_qaly"], 4),
            "Coupled_ICER_CNY": round(res_b["icer"], 0),
            "Coupled_ICER_USD": round(res_b["icer"] / ex, 0),
            "Coupled_ICER_Elasticity0.30_CNY": round(res_e30["icer"], 0),
            "Coupled_ICER_Elasticity0.70_CNY": round(res_e70["icer"], 0),
            "Coupled_MaxVial3x_CNY": round(vial_b, 0),
            "Coupled_ReqDiscount_Pct": round((1.0 - vial_b / retail_vial) * 100.0, 1),
        })

    return pd.DataFrame(rows)


def run_structural_matrix(base_params, curves, ae_totals, sub_costs, wtp_dict):
    """
    v7.0 结构敏感性决策矩阵：3（治疗暴露代理假设）× 3（基础精确给药 vs 探索性药瓶计费情景）= 9 格：
      - 唯一主基准为 Cell 1A（Protocol treat-to-progression PFS 代理 + 84.3% 总体观察 RDI，精确 mg 计费）；
      - 行 2 采用规范的观察期暴露比值缩放（Table S6 10.3m / 11.1m = 0.928，替代原未删失 Weibull 拟合）；
      - 行 3 明确标注为观察期中位周期下界参考（13 vs 8 周期，非群体均值）；
      - 列 B/C 为探索性药瓶计费情景（因试验未公开输注级剂量分布）。
    """
    exposures = [
        ("1", "1. Treat-to-progression (PFS proxy) [Primary Base]", False, 1.0),
        ("2", "2. Summary-ratio TTD/PFS scaling (0.928; Table S6 10.3m/11.1m)", False, 10.3 / 11.1),
        ("3", "3. Observed median-cycle lower-bound benchmark (13 vs 8 cyc)", True, 1.0),
    ]
    vgrid = get_cohort_vial_grid()
    vial_policies = [
        ("A", "A. Exact-mg (Primary Base; overall 84.3% RDI)", "exact"),
        ("B", f"B. Exploratory 120 mg single-use vial (scenario split, {vgrid['waste_pct_120mg']:.1f}% waste)", "120mg_dist"),
        ("C", f"C. Exploratory 120 + 40 mg dual-vial (scenario split, {vgrid['waste_pct_120_40mg']:.1f}% waste)", "120_40mg_dist"),
    ]

    ex = base_params["exchange_rate"]
    retail_mg = base_params["izabren_price_per_mg"]
    retail_vial = retail_mg * 120.0
    p_zero = base_params.copy()
    p_zero["izabren_price_per_mg"] = 0.0

    rows = []
    for exp_id, exp_lbl, cap_med, ttd_ratio in exposures:
        for vp_id, vp_lbl, vp_code in vial_policies:
            res = run_psm(
                base_params, curves, ae_totals, sub_costs,
                vial_policy=vp_code, cap_to_median_cycles=cap_med, ttd_pfs_ratio_iza=ttd_ratio
            )
            res0 = run_psm(
                p_zero, curves, ae_totals, sub_costs,
                vial_policy=vp_code, cap_to_median_cycles=cap_med, ttd_pfs_ratio_iza=ttd_ratio
            )
            slope_per_mg = (res["inc_cost"] - res0["inc_cost"]) / retail_mg
            # 解析求解使 ICER == wtp 的支价（CNY/120mg）：p_vial = ((inc_qaly*wtp - res0["inc_cost"]) / slope) * 120
            def solve_vial(wtp_val):
                p_mg = (res["inc_qaly"] * wtp_val - res0["inc_cost"]) / max(slope_per_mg, 1e-9)
                vial_p = max(p_mg * 120.0, 0.0)
                disc = (1.0 - vial_p / retail_vial) * 100.0
                return round(vial_p, 0), round(disc, 1)

            v1, d1 = solve_vial(wtp_dict["1x_GDP"])
            v2, d2 = solve_vial(wtp_dict["2x_GDP"])
            v3, d3 = solve_vial(wtp_dict["3x_GDP"])

            rows.append({
                "Cell_ID": f"{exp_id}{vp_id}",
                "Exposure_Assumption": exp_lbl,
                "Vial_Billing_Policy": vp_lbl,
                "Drug_Cost_Iza_CNY": round(res["drug_iza"], 0),
                "Cost_Iza_CNY": round(res["cost_iza"], 0),
                "Cost_Che_CNY": round(res["cost_che"], 0),
                "Inc_Cost_CNY": round(res["inc_cost"], 0),
                "Inc_QALYs": round(res["inc_qaly"], 4),
                "ICER_CNY_per_QALY": round(res["icer"], 0),
                "ICER_USD_per_QALY": round(res["icer"] / ex, 0),
                "Max_Vial_1xGDP_CNY": v1,
                "Req_Disc_1xGDP_Pct": d1,
                "Max_Vial_2xGDP_CNY": v2,
                "Req_Disc_2xGDP_Pct": d2,
                "Max_Vial_3xGDP_CNY": v3,
                "Req_Disc_3xGDP_Pct": d3,
            })

    return pd.DataFrame(rows)


# =============================================================================
# 5. 全套 5 张出版级 SCI 图表绘制（600 DPI）
# =============================================================================
def plot_psm_structure(out_dir):
    """图 0：三状态分区生存模型（PSM）结构示意图（对标 SCI 顶刊方法学配图）。"""
    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    # 标题
    ax.text(5.0, 4.92, "Three-State Partitioned Survival Model (PSM) Structure",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color="#1a252f")

    # 左侧队列与治疗分组框
    cohort_box = FancyBboxPatch((0.25, 2.35), 2.35, 1.35, boxstyle="round,pad=0.08,rounding_size=0.12",
                                fc="#eef4fa", ec="#2c5f8a", lw=1.6)
    ax.add_patch(cohort_box)
    ax.text(1.425, 3.35, "PANKU-Lung01 Cohort", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#1b3b5a")
    ax.text(1.425, 2.82, "EGFR-mutated NSCLC\npost 3G EGFR-TKI (N=422)\n• Iza-bren (2.75 mg/kg D1,D8)\n• Pem + Platinum (96.2% Carbo)",
            ha="center", va="center", fontsize=7.8, color="#2b3e50", linespacing=1.28)

    # 三个健康状态圆角框
    states = [
        ("pfs", 3.55, 2.55, 1.75, 0.95, "#d8ecfa", "#1f77b4", "Progression-Free\nSurvival (PFS)\n[S_PFS(t)]"),
        ("pd",  6.15, 2.55, 1.75, 0.95, "#fde8d7", "#d95f02", "Progressed\nDisease (PD)\n[S_OS(t) − S_PFS(t)]"),
        ("dth", 7.80, 0.85, 1.75, 0.85, "#e6e8eb", "#4a4a4a", "Death\n(Absorbing)\n[1 − S_OS(t)]"),
    ]
    for _, x, y, w, h, fc, ec, txt in states:
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.15",
                             fc=fc, ec=ec, lw=1.8)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center",
                fontsize=9.0, fontweight="bold", color="#1c2833", linespacing=1.22)

    # 队列 -> PFS
    ax.add_patch(FancyArrowPatch((2.68, 3.02), (3.48, 3.02),
                                 arrowstyle="-|>,head_length=6,head_width=3.5", color="#2c5f8a", lw=1.6))

    # PFS -> PD
    ax.add_patch(FancyArrowPatch((5.36, 3.02), (6.08, 3.02),
                                 arrowstyle="-|>,head_length=6,head_width=3.5", color="#333333", lw=1.6))
    ax.text(5.72, 3.30, "Progression", ha="center", va="bottom", fontsize=7.5, color="#333333")

    # PFS -> Death (curved)
    ax.add_patch(FancyArrowPatch((4.42, 2.48), (7.72, 1.25),
                                 connectionstyle="arc3,rad=0.22",
                                 arrowstyle="-|>,head_length=6,head_width=3.5", color="#555555", lw=1.5))
    ax.text(5.30, 1.28, "Death without progression", ha="center", va="center", fontsize=7.8, color="#444444")

    # PD -> Death
    ax.add_patch(FancyArrowPatch((7.35, 2.48), (8.45, 1.76),
                                 connectionstyle="arc3,rad=-0.12",
                                 arrowstyle="-|>,head_length=6,head_width=3.5", color="#555555", lw=1.5))
    ax.text(8.42, 2.20, "Death", ha="center", va="center", fontsize=8.0, color="#444444")

    # Self-loops on PFS and PD
    ax.add_patch(FancyArrowPatch((4.15, 3.58), (4.70, 3.58),
                                 connectionstyle="arc3,rad=-1.55",
                                 arrowstyle="-|>,head_length=5,head_width=3", color="#1f77b4", lw=1.3))
    ax.text(4.42, 4.18, "Remain in PFS", ha="center", va="center", fontsize=7.6, color="#1f77b4")

    ax.add_patch(FancyArrowPatch((6.75, 3.58), (7.30, 3.58),
                                 connectionstyle="arc3,rad=-1.55",
                                 arrowstyle="-|>,head_length=5,head_width=3", color="#d95f02", lw=1.3))
    ax.text(7.02, 4.18, "Remain in PD", ha="center", va="center", fontsize=7.6, color="#d95f02")

    # 底部方法学参数摘要栏
    footer = FancyBboxPatch((0.12, 0.12), 9.76, 0.48, boxstyle="round,pad=0.04,rounding_size=0.08",
                            fc="#f8f9fa", ec="#bdc3c7", lw=1.0)
    ax.add_patch(footer)
    ax.text(5.00, 0.36,
            "Perspective: Chinese Healthcare System  |  Cycle: 21 Days (Half-Cycle Corrected)  |  Horizon: 10 Years  |  Discount: 4.5%/yr (T/CPHARMA 005-2026)  |  PSA: 10,000 Iterations",
            ha="center", va="center", fontsize=7.2, color="#34495e")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig0_psm_structure.png"), bbox_inches="tight")
    plt.close()


def plot_all_figures(base_res, km_raw, curves, all_models, owsa_df, psa_df, price_df, base_params, wtp_dict, out_dir):
    # --- 图 0：模型结构图 ---
    plot_psm_structure(out_dir)

    # --- 图 1：KM 原始曲线 vs 最佳标准参数分布 & RP 样条 10 年外推 ---
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7), sharey=True)
    t_m = base_res["t_months"]
    rp_pfs_iza = all_models["pfs_iza"]["RP-Spline"]["func"](t_m, all_models["pfs_iza"]["RP-Spline"]["params"])
    rp_pfs_che = all_models["pfs_che"]["RP-Spline"]["func"](t_m, all_models["pfs_che"]["RP-Spline"]["params"])
    rp_os_iza = all_models["os_iza"]["RP-Spline"]["func"](t_m, all_models["os_iza"]["RP-Spline"]["params"])
    rp_os_che = all_models["os_che"]["RP-Spline"]["func"](t_m, all_models["os_che"]["RP-Spline"]["params"])

    axes[0].step(km_raw["pfs_iza"]["time_months"], km_raw["pfs_iza"]["survival"],
                 where="post", color="#0b4f6c", lw=1.5, alpha=0.9, label="Iza-bren (KM, Fig 2A)")
    axes[0].plot(t_m, base_res["pfs_iza"], color="#1f77b4", lw=2.1, ls="-",
                 label=f"Iza-bren ({curves['pfs_iza']['name']}, Base)")
    axes[0].plot(t_m, rp_pfs_iza, color="#1f77b4", lw=1.3, ls=":", alpha=0.85, label="Iza-bren (RP-Spline)")
    axes[0].step(km_raw["pfs_che"]["time_months"], km_raw["pfs_che"]["survival"],
                 where="post", color="#8c1d18", lw=1.5, alpha=0.9, label="Chemotherapy (KM, Fig 2A)")
    axes[0].plot(t_m, base_res["pfs_che"], color="#d62728", lw=2.1, ls="--",
                 label=f"Chemo ({curves['pfs_che']['name']}, Base)")
    axes[0].plot(t_m, rp_pfs_che, color="#d62728", lw=1.3, ls=":", alpha=0.85, label="Chemo (RP-Spline)")
    axes[0].set_title("A. Progression-Free Survival (PFS) Extrapolation")
    axes[0].set_xlabel("Time (Months)")
    axes[0].set_ylabel("Survival Probability")
    axes[0].set_xlim(0, 120)
    axes[0].set_ylim(0, 1.03)
    axes[0].legend(frameon=False, loc="upper right", fontsize=8.0)

    axes[1].step(km_raw["os_iza"]["time_months"], km_raw["os_iza"]["survival"],
                 where="post", color="#0b4f6c", lw=1.5, alpha=0.9, label="Iza-bren (KM, Fig S5A)")
    axes[1].plot(t_m, base_res["os_iza"], color="#1f77b4", lw=2.1, ls="-",
                 label=f"Iza-bren ({curves['os_iza']['name']}, Base)")
    axes[1].plot(t_m, rp_os_iza, color="#1f77b4", lw=1.3, ls=":", alpha=0.85, label="Iza-bren (RP-Spline)")
    axes[1].step(km_raw["os_che"]["time_months"], km_raw["os_che"]["survival"],
                 where="post", color="#8c1d18", lw=1.5, alpha=0.9, label="Chemotherapy (KM, Fig S5A)")
    axes[1].plot(t_m, base_res["os_che"], color="#d62728", lw=2.1, ls="--",
                 label=f"Chemo ({curves['os_che']['name']}, Base)")
    axes[1].plot(t_m, rp_os_che, color="#d62728", lw=1.3, ls=":", alpha=0.85, label="Chemo (RP-Spline)")
    axes[1].set_title("B. Overall Survival (OS) Extrapolation")
    axes[1].set_xlabel("Time (Months)")
    axes[1].set_xlim(0, 120)
    axes[1].legend(frameon=False, loc="upper right", fontsize=8.0)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig1_survival_fit.png"), bbox_inches="tight")
    plt.close()

    # --- 图 2：单因素敏感性分析龙卷风图（Top 10） ---
    top10 = owsa_df.head(10).iloc[::-1]
    base_icer = base_res["icer"]
    fig, ax = plt.subplots(figsize=(9.8, 5.4))
    y_pos = np.arange(len(top10))

    low_vals = top10["icer_low"].to_numpy()
    high_vals = top10["icer_high"].to_numpy()

    ax.barh(y_pos, low_vals - base_icer, left=base_icer, height=0.6, color="#4c78a8", label="Lower bound")
    ax.barh(y_pos, high_vals - base_icer, left=base_icer, height=0.6, color="#e45756", label="Upper bound")
    ax.axvline(base_icer, color="black", lw=1.2, ls="-", label=f"Base-case ICER (CNY {base_icer:,.0f})")
    ax.axvline(wtp_dict["3x_GDP"], color="#2ca02c", lw=1.5, ls="--",
               label=f"WTP 3x GDP Upper (CNY {wtp_dict['3x_GDP']:,.0f})")
    ax.axvline(wtp_dict["2x_GDP"], color="#9467bd", lw=1.4, ls=":",
               label=f"WTP 2x GDP Primary (CNY {wtp_dict['2x_GDP']:,.0f})")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top10["label"])
    ax.set_xlabel("ICER (CNY per QALY gained)")
    ax.set_title("One-Way Sensitivity Analysis (Tornado Diagram, Top 10 Parameters)")
    ax.legend(frameon=True, facecolor="white", edgecolor="#dddddd", loc="lower center",
              bbox_to_anchor=(0.47, 0.03), fontsize=8.2)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig2_tornado_owsa.png"), bbox_inches="tight")
    plt.close()

    # --- 图 3：10,000 次 PSA 散点图 + 3 档 WTP CEAC 接受曲线 ---
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    wtp_1x = wtp_dict["1x_GDP"]
    wtp_2x = wtp_dict["2x_GDP"]
    wtp_3x = wtp_dict["3x_GDP"]

    axes[0].scatter(psa_df["inc_qaly"], psa_df["inc_cost"] / 1e4, s=4, alpha=0.18, color="#1f77b4", rasterized=True)
    x_min = min(0.0, float(psa_df["inc_qaly"].quantile(0.01)) * 1.1)
    x_max = max(float(psa_df["inc_qaly"].quantile(0.99)) * 1.15, 0.5)
    x_line = np.linspace(0, x_max, 100)
    axes[0].plot(x_line, (x_line * wtp_3x) / 1e4, color="#2ca02c", lw=1.8, ls="--", label=f"3x GDP Upper (CNY {wtp_3x:,.0f})")
    axes[0].plot(x_line, (x_line * wtp_2x) / 1e4, color="#9467bd", lw=1.6, ls="-.", label=f"2x GDP Primary (CNY {wtp_2x:,.0f})")
    axes[0].plot(x_line, (x_line * wtp_1x) / 1e4, color="#ff7f0e", lw=1.4, ls=":", label=f"1x GDP (CNY {wtp_1x:,.0f})")
    axes[0].axhline(0, color="gray", lw=0.8)
    axes[0].axvline(0, color="gray", lw=0.8)
    axes[0].set_xlim(x_min, x_max)
    axes[0].set_xlabel("Incremental QALYs")
    axes[0].set_ylabel("Incremental Cost (10,000 CNY)")
    axes[0].set_title(f"A. Cost-Effectiveness Plane (n={len(psa_df):,})")
    axes[0].legend(frameon=False, loc="upper left", fontsize=8.0)

    wtp_grid = np.linspace(0, max(800000, base_res["icer"] * 1.5), 161)
    q_arr = psa_df["inc_qaly"].to_numpy()
    c_arr = psa_df["inc_cost"].to_numpy()
    ce_prob_iza = [float(np.mean((q_arr * w - c_arr) > 0) * 100.0) for w in wtp_grid]
    ce_prob_che = [100.0 - p for p in ce_prob_iza]

    axes[1].plot(wtp_grid / 1e4, ce_prob_iza, color="#1f77b4", lw=2.2, label="Iza-bren")
    axes[1].plot(wtp_grid / 1e4, ce_prob_che, color="#d62728", lw=2.2, ls="--", label="Chemotherapy")
    axes[1].axvline(wtp_1x / 1e4, color="#ff7f0e", lw=1.2, ls=":", label="1x GDP")
    axes[1].axvline(wtp_2x / 1e4, color="#9467bd", lw=1.4, ls="-.", label="2x GDP (Primary)")
    axes[1].axvline(wtp_3x / 1e4, color="#2ca02c", lw=1.5, ls="--", label="3x GDP (Upper)")
    axes[1].set_xlabel("Willingness-to-Pay Threshold (10,000 CNY / QALY)")
    axes[1].set_ylabel("Probability of Cost-Effectiveness (%)")
    axes[1].set_ylim(0, 103)
    axes[1].set_title("B. Cost-Effectiveness Acceptability Curve (CEAC)")
    axes[1].legend(frameon=False, loc="center right", fontsize=8.0)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig3_psa_scatter_ceac.png"), bbox_inches="tight")
    plt.close()

    # --- 图 4：iza-bren 价值锚定定价阈值模拟曲线（按 120 mg/支 + T/CPHARMA 005-2026 3 档 WTP） ---
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    vial_prices = price_df["price_per_120mg_vial_cny"]
    ax.plot(vial_prices, price_df["icer_cny"] / 1e4, color="#1f77b4", lw=2.3,
            label="ICER vs Iza-bren vial price (120 mg/vial)")
    ax.axhline(wtp_3x / 1e4, color="#2ca02c", lw=1.6, ls="--", label=f"3x GDP Upper (CNY {wtp_3x:,.0f}/QALY)")
    ax.axhline(wtp_2x / 1e4, color="#9467bd", lw=1.5, ls="-.", label=f"2x GDP Primary (CNY {wtp_2x:,.0f}/QALY)")
    ax.axhline(wtp_1x / 1e4, color="#ff7f0e", lw=1.4, ls=":", label=f"1x GDP (CNY {wtp_1x:,.0f}/QALY)")

    retail_vial = base_params["izabren_price_per_mg"] * 120.0
    ax.axvline(retail_vial, color="#d62728", lw=1.3, ls="-.",
               label=f"Commercial ceiling (CNY {retail_vial:,.0f}/120 mg)")

    p_max_3x_vial = float(np.interp(wtp_3x, price_df["icer_cny"], vial_prices))
    disc_3x = (1.0 - p_max_3x_vial / retail_vial) * 100.0
    p_max_2x_vial = float(np.interp(wtp_2x, price_df["icer_cny"], vial_prices))
    disc_2x = (1.0 - p_max_2x_vial / retail_vial) * 100.0

    ax.scatter([p_max_3x_vial], [wtp_3x / 1e4], color="#2ca02c", s=48, zorder=5)
    ax.scatter([p_max_2x_vial], [wtp_2x / 1e4], color="#9467bd", s=46, zorder=5)

    ax.annotate(
        f"3x GDP Upper: <= CNY {p_max_3x_vial:,.0f}/vial (-{disc_3x:.1f}%)",
        xy=(p_max_3x_vial, wtp_3x / 1e4),
        xytext=(p_max_3x_vial + 950, wtp_3x / 1e4 + 5),
        arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.2),
        fontsize=8.3, color="#1b5e20",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#2ca02c", alpha=0.92),
    )
    ax.annotate(
        f"2x GDP Primary: <= CNY {p_max_2x_vial:,.0f}/vial (-{disc_2x:.1f}%)",
        xy=(p_max_2x_vial, wtp_2x / 1e4),
        xytext=(p_max_2x_vial + 1450, wtp_2x / 1e4 - 5.2),
        arrowprops=dict(arrowstyle="->", color="#9467bd", lw=1.2),
        fontsize=8.3, color="#4a235a",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#9467bd", alpha=0.95),
    )

    ax.set_xlabel("Iza-bren Price per 120 mg Vial (CNY)")
    ax.set_ylabel("ICER (10,000 CNY / QALY)")
    ax.set_title("Value-Based Price Threshold Analysis for Iza-bren (120 mg/vial) in China")
    ax.legend(frameon=False, loc="upper left", fontsize=8.2)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig4_price_threshold.png"), bbox_inches="tight")
    plt.close()


# =============================================================================
# 6. 主流程入口
# =============================================================================
def main(project_dir: str = None, n_psa: int = 10000):
    t0 = time.time()
    if project_dir is None:
        project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    data_dir = os.path.join(project_dir, "data")
    out_dir = os.path.join(project_dir, "outputs")
    os.makedirs(out_dir, exist_ok=True)

    specs = [
        ("pfs_iza", "km_pfs_izabren.csv", "ipd_pfs_izabren.csv"),
        ("pfs_che", "km_pfs_chemo.csv", "ipd_pfs_chemo.csv"),
        ("os_iza", "km_os_izabren.csv", "ipd_os_izabren.csv"),
        ("os_che", "km_os_chemo.csv", "ipd_os_chemo.csv"),
    ]
    km_raw, ipd_raw = {}, {}
    for key, km_f, ipd_f in specs:
        km_raw[key] = pd.read_csv(os.path.join(data_dir, km_f))
        ipd_raw[key] = pd.read_csv(os.path.join(data_dir, ipd_f))
        print(f"[IPD] {key:8s}: n={len(ipd_raw[key])}, events={int(ipd_raw[key]['event'].sum())}")

    curves, all_models, fit_tables, opt_rows = {}, {}, [], []
    for key in ["pfs_iza", "pfs_che", "os_iza", "os_che"]:
        _, models_k, tbl = fit_survival_models(km_raw[key], key, ipd_raw[key])
        all_models[key] = models_k
        fit_tables.append(tbl)

    # 遵循 NICE DSU TSD 14 联合分布族选优（同终点采用同一分布族避免跨族尾部交叉偏倚）
    pfs_family, pfs_joint_tbl = select_best_joint_family(all_models["pfs_iza"], all_models["pfs_che"], "PFS")
    os_family, os_joint_tbl = select_best_joint_family(all_models["os_iza"], all_models["os_che"], "OS")
    joint_fit_df = pd.concat([pfs_joint_tbl, os_joint_tbl], ignore_index=True)
    joint_fit_df.to_csv(os.path.join(out_dir, "survival_joint_selection.csv"), index=False)

    curves["pfs_iza"] = all_models["pfs_iza"][pfs_family]
    curves["pfs_che"] = all_models["pfs_che"][pfs_family]
    curves["os_iza"] = all_models["os_iza"][os_family]
    curves["os_che"] = all_models["os_che"][os_family]

    for key in ["pfs_iza", "pfs_che", "os_iza", "os_che"]:
        best_m = curves[key]
        opt_rows.append({
            "Curve": key,
            "Selected_Distribution": best_m["name"],
            "AIC": round(best_m["aic"], 2),
            "BIC": round(best_m["bic"], 2),
            "RMSE_vs_KM": round(best_m["rmse"], 5),
            "Surv_5y": round(best_m["s_5y"], 4),
            "Surv_10y": round(best_m["s_10y"], 4),
            "Parameters_Readable": format_readable_params(best_m),
        })

    fit_all_df = pd.concat(fit_tables, ignore_index=True)
    fit_all_df.to_csv(os.path.join(out_dir, "survival_fit_aic_bic.csv"), index=False)
    opt_params_df = pd.DataFrame(opt_rows)
    opt_params_df.to_csv(os.path.join(out_dir, "optimal_survival_params.csv"), index=False)

    param_df = pd.read_csv(os.path.join(data_dir, "parameters.csv"))
    base_params = {row["param"]: float(row["base"]) for _, row in param_df.iterrows()}
    ae_df = pd.read_csv(os.path.join(data_dir, "ae_parameters.csv"))
    sub_df = pd.read_csv(os.path.join(data_dir, "subsequent_therapy.csv"))

    ae_totals = compute_ae_totals(ae_df, include_all_aes=False)
    sub_costs = compute_subsequent_cycle_costs(sub_df, discount_rate=base_params["discount_rate"])

    # 3 档中国 WTP 支付意愿阈值（对齐 T/CPHARMA 005-2026 [2026第2版]：2x GDP 为主要基准，1x GDP 为严格下限，3x GDP 为创新肿瘤上限）
    gdp_2025 = base_params["wtp_per_qaly"] / 3.0
    wtp_dict = {
        "1x_GDP": round(gdp_2025 * 1.00, 0),
        "2x_GDP": round(gdp_2025 * 2.00, 0),
        "3x_GDP": round(gdp_2025 * 3.00, 0),
    }

    print(f"\n[CALC] >=3级TRAEs(>=5%口径, 共{ae_totals['n_ae_included']}项) 期望费用(2026 CNY): "
          f"Iza-bren=CNY {ae_totals['ae_cost_iza']:,.1f} vs Chemo=CNY {ae_totals['ae_cost_che']:,.1f}")
    print(f"[CALC] >=3级TRAEs 期望QALY损失: "
          f"Iza-bren={ae_totals['ae_disu_iza']:.4f} vs Chemo={ae_totals['ae_disu_che']:.4f}")
    print(f"[CALC] PD期一次性非互斥活性疗程包期望费用 (Table S5, 2026 CNY) + 持续BSC (CNY {sub_costs['bsc_cost']:,.0f}/cyc): "
          f"Iza-bren=CNY {sub_costs['package_iza']:,.1f} vs Chemo=CNY {sub_costs['package_che']:,.1f}")

    # 1) 基础情景分析
    base_res = run_psm(base_params, curves, ae_totals, sub_costs)
    ex = base_params["exchange_rate"]
    model_spec_tag = f"Single-Model Base Case ({pfs_family} PFS + {os_family} OS; Fixed 65.0 kg; RDI 84.3%)"
    summary_df = pd.DataFrame([
        {
            "Model_Spec": model_spec_tag,
            "Strategy": "Chemotherapy (Pemetrexed + Platinum)",
            "Drug_Cost_CNY": round(base_res["drug_che"], 2),
            "Primary_GCSF_CNY": round(base_res["gcsf_che"], 2),
            "Admin_Followup_CNY": round(base_res["adm_che"], 2),
            "Subsequent_PD_CNY": round(base_res["sub_che"], 2),
            "AE_Cost_CNY": round(base_res["ae_che"], 2),
            "EOL_Cost_CNY": round(base_res["eol_che"], 2),
            "Total_Cost_CNY": round(base_res["cost_che"], 2),
            "Total_Cost_USD": round(base_res["cost_che"] / ex, 2),
            "PFS_LYs": round(base_res["pfs_ly_che"], 4),
            "Total_LYs": round(base_res["ly_che"], 4),
            "QALYs": round(base_res["qaly_che"], 4),
            "Inc_Cost_CNY": 0.0,
            "Inc_QALYs": 0.0,
            "ICER_CNY_per_QALY": np.nan,
            "ICER_USD_per_QALY": np.nan,
        },
        {
            "Model_Spec": model_spec_tag,
            "Strategy": "Izalontamab brengitecan (Iza-bren)",
            "Drug_Cost_CNY": round(base_res["drug_iza"], 2),
            "Primary_GCSF_CNY": round(base_res["gcsf_iza"], 2),
            "Admin_Followup_CNY": round(base_res["adm_iza"], 2),
            "Subsequent_PD_CNY": round(base_res["sub_iza"], 2),
            "AE_Cost_CNY": round(base_res["ae_iza"], 2),
            "EOL_Cost_CNY": round(base_res["eol_iza"], 2),
            "Total_Cost_CNY": round(base_res["cost_iza"], 2),
            "Total_Cost_USD": round(base_res["cost_iza"] / ex, 2),
            "PFS_LYs": round(base_res["pfs_ly_iza"], 4),
            "Total_LYs": round(base_res["ly_iza"], 4),
            "QALYs": round(base_res["qaly_iza"], 4),
            "Inc_Cost_CNY": round(base_res["inc_cost"], 2),
            "Inc_QALYs": round(base_res["inc_qaly"], 4),
            "ICER_CNY_per_QALY": round(base_res["icer"], 2),
            "ICER_USD_per_QALY": round(base_res["icer"] / ex, 2),
        },
    ])
    summary_df.to_csv(os.path.join(out_dir, "base_case_results.csv"), index=False)

    # 2) 单因素敏感性分析
    owsa_df = run_owsa(param_df, base_params, curves, ae_totals, sub_costs)
    owsa_df.to_csv(os.path.join(out_dir, "owsa_results.csv"), index=False)

    # 3) 10,000 次蒙特卡洛概率敏感性分析
    print(f"\n[PSA ] 正在运行 {n_psa:,} 次蒙特卡洛概率敏感性模拟（含 4 条 IPD 曲线 Cholesky 抽样）...")
    psa_df = run_psa(param_df, base_params, curves, ae_totals, sub_costs, n_sim=n_psa)
    psa_df.to_csv(os.path.join(out_dir, "psa_simulations.csv"), index=False)

    # 4) 价格阈值模拟 + 3 档 WTP 汇总表
    price_df = run_price_threshold(base_params, curves, ae_totals, sub_costs)
    price_df.to_csv(os.path.join(out_dir, "price_threshold.csv"), index=False)

    retail_vial = base_params["izabren_price_per_mg"] * 120.0
    wtp_rows = []
    for label, w_val in wtp_dict.items():
        prob_ce = float(np.mean((psa_df["inc_qaly"] * w_val - psa_df["inc_cost"]) > 0) * 100.0)
        p_mg = float(np.interp(w_val, price_df["icer_cny"], price_df["price_per_mg_cny"]))
        p_vial = p_mg * 120.0
        disc_pct = (1.0 - p_vial / retail_vial) * 100.0
        inmb_val = base_res["inc_qaly"] * w_val - base_res["inc_cost"]
        wtp_rows.append({
            "Model_Spec": model_spec_tag,
            "WTP_Label": label,
            "WTP_CNY_per_QALY": w_val,
            "WTP_USD_per_QALY": round(w_val / ex, 0),
            "PSA_Prob_CE_Pct": round(prob_ce, 2),
            "Base_INMB_CNY": round(inmb_val, 0),
            "Max_Price_per_mg_CNY": round(p_mg, 2),
            "Max_Price_per_120mg_Vial_CNY": round(p_vial, 0),
            "Required_Discount_vs_Retail_Pct": round(disc_pct, 1),
        })
    wtp_summary_df = pd.DataFrame(wtp_rows)
    wtp_summary_df.to_csv(os.path.join(out_dir, "wtp_threshold_summary.csv"), index=False)

    # 5) 34 项情景分析
    scenario_df = run_scenario_analyses(base_params, curves, all_models, ae_df, ae_totals, sub_df, sub_costs)
    scenario_df.to_csv(os.path.join(out_dir, "scenario_analysis.csv"), index=False)

    # 6) 3x3 结构决策矩阵（给药暴露 3 档 x 人群分布加权药瓶计费 3 档）
    matrix_df = run_structural_matrix(base_params, curves, ae_totals, sub_costs, wtp_dict)
    matrix_df.to_csv(os.path.join(out_dir, "structural_matrix.csv"), index=False)

    # 6b) 探索性真实世界 120 mg 单次开瓶情景 (Cell 1B) 的 OWSA 与 10,000 次 PSA 汇总（使用 95% UI 术语）
    vgrid = get_cohort_vial_grid()
    owsa_1b_df = run_owsa(param_df, base_params, curves, ae_totals, sub_costs, vial_policy="120mg_dist")
    owsa_1b_df.to_csv(os.path.join(out_dir, "owsa_cell1b_results.csv"), index=False)
    print(f"[PSA ] 正在运行探索性 120 mg 单次开瓶情景 (Cell 1B, Scenario RDI Split {vgrid['waste_pct_120mg']:.1f}% Waste) {n_psa:,} 次 PSA...")
    res_1b = run_psm(base_params, curves, ae_totals, sub_costs, vial_policy="120mg_dist")
    psa_1b_df = run_psa(param_df, base_params, curves, ae_totals, sub_costs, n_sim=n_psa, vial_policy="120mg_dist")
    st_1b = summarize_psa_ispor(
        psa_1b_df["inc_cost"].to_numpy(), psa_1b_df["inc_qaly"].to_numpy(),
        wtp_dict["1x_GDP"], wtp_dict["2x_GDP"], wtp_dict["3x_GDP"]
    )
    row_1b_mat = matrix_df[matrix_df["Cell_ID"] == "1B"].iloc[0]
    coprimary_1b_df = pd.DataFrame([{
        "Model_Specification": f"1B. Exploratory Real-World Vial-Billed Scenario (PFS Proxy + Scenario RDI Split 120 mg Vial, {vgrid['waste_pct_120mg']:.1f}% Waste)",
        "Cohort_Weight": f"NHC-2020 sex-weighted mean (63.7 kg; assumed SD 10.5/9.0) + Midpoint Split f_delay={vgrid['f_delay']:.3f} [{vgrid['mean_billed_120_mg']:.1f} mg/slot]",
        "Cost_Iza_CNY": round(res_1b["cost_iza"], 0),
        "Cost_Che_CNY": round(res_1b["cost_che"], 0),
        "Inc_Cost_CNY": round(res_1b["inc_cost"], 0),
        "LYs_Iza": round(res_1b["ly_iza"], 4),
        "LYs_Che": round(res_1b["ly_che"], 4),
        "Inc_LYs": round(res_1b["inc_ly"], 4),
        "QALYs_Iza": round(res_1b["qaly_iza"], 4),
        "QALYs_Che": round(res_1b["qaly_che"], 4),
        "Inc_QALYs": round(res_1b["inc_qaly"], 4),
        "ICER_CNY_per_QALY": round(res_1b["icer"], 0),
        "ICER_USD_per_QALY": round(res_1b["icer"] / ex, 0),
        "Retail_INMB_2x_CNY": round(res_1b["inc_qaly"] * wtp_dict["2x_GDP"] - res_1b["inc_cost"], 0),
        "Retail_INMB_3x_CNY": round(res_1b["inc_qaly"] * wtp_dict["3x_GDP"] - res_1b["inc_cost"], 0),
        "INMB_2x_95UI_Low": round(st_1b["inmb2_l"], 0),
        "INMB_2x_95UI_High": round(st_1b["inmb2_u"], 0),
        "INMB_3x_95UI_Low": round(st_1b["inmb3_l"], 0),
        "INMB_3x_95UI_High": round(st_1b["inmb3_u"], 0),
        "Quad_NE_Pct": round(st_1b["quad_ne"], 2),
        "Quad_NW_Pct": round(st_1b["quad_nw"], 2),
        "Quad_SE_Pct": round(st_1b["quad_se"], 2),
        "Quad_SW_Pct": round(st_1b["quad_sw"], 2),
        "PSA_ICER_95UI_Low": round(st_1b["icer_l"], 0),
        "PSA_ICER_95UI_High": round(st_1b["icer_u"], 0),
        "Prob_CE_1xGDP_Pct": round(st_1b["prob_1x"], 2),
        "Prob_CE_2xGDP_Pct": round(st_1b["prob_2x"], 2),
        "Prob_CE_3xGDP_Pct": round(st_1b["prob_3x"], 2),
        "Max_Vial_2xGDP_CNY": float(row_1b_mat["Max_Vial_2xGDP_CNY"]),
        "Req_Disc_2xGDP_Pct": float(row_1b_mat["Req_Disc_2xGDP_Pct"]),
        "Max_Vial_3xGDP_CNY": float(row_1b_mat["Max_Vial_3xGDP_CNY"]),
        "Req_Disc_3xGDP_Pct": float(row_1b_mat["Req_Disc_3xGDP_Pct"]),
    }])
    coprimary_1b_df.to_csv(os.path.join(out_dir, "coprimary_1b_psa_summary.csv"), index=False)

    # 6c) 多指标 IPD 重建验证（事件数、NAR、中位生存期、12m/18m KM 生存率 + 无分层 Cox HR 一致性核验）
    def km_summary_from_ipd(ipd_df: pd.DataFrame):
        df_s = ipd_df.sort_values("time_months")
        times = np.unique(df_s["time_months"].to_numpy(dtype=float))
        n_risk = len(df_s)
        s_val = 1.0
        km_t, km_s = [0.0], [1.0]
        for tm in times:
            sub_t = df_s[df_s["time_months"] == tm]
            d_i = int((sub_t["event"] == 1).sum())
            if n_risk > 0 and d_i > 0:
                s_val *= (1.0 - d_i / n_risk)
            km_t.append(float(tm))
            km_s.append(float(s_val))
            n_risk -= len(sub_t)
        km_t = np.asarray(km_t); km_s = np.asarray(km_s)
        def s_at(t_q):
            idx = np.searchsorted(km_t, t_q, side="right") - 1
            return float(km_s[max(idx, 0)])
        med_idx = np.where(km_s <= 0.5)[0]
        med_t = float(km_t[med_idx[0]]) if len(med_idx) > 0 else np.nan
        return med_t, s_at(12.0), s_at(18.0)

    med_pfs_i, s12_pfs_i, s18_pfs_i = km_summary_from_ipd(ipd_raw["pfs_iza"])
    med_pfs_c, s12_pfs_c, s18_pfs_c = km_summary_from_ipd(ipd_raw["pfs_che"])
    med_os_i, s12_os_i, s18_os_i = km_summary_from_ipd(ipd_raw["os_iza"])
    med_os_c, s12_os_c, s18_os_c = km_summary_from_ipd(ipd_raw["os_che"])

    hr_pfs, lo_pfs, hi_pfs = compute_unstratified_cox_hr(ipd_raw["pfs_iza"], ipd_raw["pfs_che"])
    hr_os, lo_os, hi_os = compute_unstratified_cox_hr(ipd_raw["os_iza"], ipd_raw["os_che"])
    cox_ver_df = pd.DataFrame([
        {
            "Endpoint": "BICR-PFS (Fig 2A / Table 2 & S2)",
            "Published_Stratified_HR": "0.40 (0.31-0.51)",
            "Published_Unstratified_HR": "0.42 (0.33-0.54)",
            "Reconstructed_Unstratified_HR": round(hr_pfs, 3),
            "Reconstructed_95CI_Low": round(lo_pfs, 3),
            "Reconstructed_95CI_High": round(hi_pfs, 3),
            "HR_Validation_Role": "Direct unstratified Cox back-validation (vs Table S2 unstratified HR 0.42)",
            "Events_Iza_vs_Che": "128/216 vs 164/206",
            "Published_Median_Months": "11.1 vs 5.7",
            "Reconstructed_Median_Months": f"{med_pfs_i:.2f} vs {med_pfs_c:.2f}",
            "Published_12m_Surv_Pct": "46.5% vs 14.4%",
            "Reconstructed_12m_Surv_Pct": f"{s12_pfs_i*100:.1f}% vs {s12_pfs_c*100:.1f}%",
            "Published_18m_Surv_Pct": "25.4% vs 6.0%",
            "Reconstructed_18m_Surv_Pct": f"{s18_pfs_i*100:.1f}% vs {s18_pfs_c*100:.1f}%",
        },
        {
            "Endpoint": "mITT OS (Fig S5A / Table 2)",
            "Published_Stratified_HR": "0.66 (0.47-0.91)",
            "Published_Unstratified_HR": "Not reported separately",
            "Reconstructed_Unstratified_HR": round(hr_os, 3),
            "Reconstructed_95CI_Low": round(lo_os, 3),
            "Reconstructed_95CI_High": round(hi_os, 3),
            "HR_Validation_Role": "Consistency check only (unstratified IPD vs published stratified HR; primary validation via events, NAR & 12m/18m KM rates)",
            "Events_Iza_vs_Che": "64/216 vs 82/206",
            "Published_Median_Months": "NR vs 19.4",
            "Reconstructed_Median_Months": f"{'NR' if np.isnan(med_os_i) else f'{med_os_i:.2f}'} vs {'NR' if np.isnan(med_os_c) else f'{med_os_c:.2f}'}",
            "Published_12m_Surv_Pct": "83.0% vs 72.9%",
            "Reconstructed_12m_Surv_Pct": f"{s12_os_i*100:.1f}% vs {s12_os_c*100:.1f}%",
            "Published_18m_Surv_Pct": "68.8% vs 55.3%",
            "Reconstructed_18m_Surv_Pct": f"{s18_os_i*100:.1f}% vs {s18_os_c*100:.1f}%",
        },
    ])
    cox_ver_df.to_csv(os.path.join(out_dir, "ipd_cox_verification.csv"), index=False)
    nar_specs = [
        ("PFS", "Iza-bren", "data/ipd_pfs_izabren.csv", 128, 0, {0: 216, 3: 172, 6: 143, 9: 109, 12: 68, 15: 39, 18: 15}),
        ("PFS", "Chemotherapy", "data/ipd_pfs_chemo.csv", 164, -1, {0: 206, 3: 153, 6: 78, 9: 40, 12: 18, 15: 8, 18: 5}),
        ("OS", "Iza-bren", "data/ipd_os_izabren.csv", 64, 0, {0: 216, 3: 207, 6: 199, 9: 192, 12: 151, 15: 107, 18: 61, 24: 1, 30: 0}),
        ("OS", "Chemotherapy", "data/ipd_os_chemo.csv", 82, -1, {0: 206, 3: 205, 6: 193, 9: 171, 12: 117, 15: 76, 18: 44, 24: 0}),
    ]
    nar_rows = []
    for ep, arm_lbl, rel_p, pub_ev, rec_adj, checkpoints in nar_specs:
        ipd_chk = pd.read_csv(os.path.join(data_dir, os.path.basename(rel_p)))
        obs_ev = int(ipd_chk["event"].sum())
        obs_cens = int((ipd_chk["event"] == 0).sum())
        for tm, n_pub in checkpoints.items():
            n_rec = int((ipd_chk["time_months"] >= tm - 1e-4).sum())
            nar_rows.append({
                "Endpoint": ep,
                "Arm": arm_lbl,
                "Time_Months": tm,
                "Published_NAR": n_pub,
                "Reconstructed_NAR": n_rec,
                "NAR_Diff": n_rec - n_pub,
                "Published_Events": pub_ev,
                "Reconstructed_Events": obs_ev,
                "Reconstructed_Censored": obs_cens,
                "Reconciliation_Event_Adjustment": rec_adj,
            })
    pd.DataFrame(nar_rows).to_csv(os.path.join(out_dir, "ipd_nar_verification.csv"), index=False)

    # 7) 10 项探索性临床亚组分析
    subgroup_df = run_subgroup_analyses(base_params, curves, ae_totals, sub_costs)
    subgroup_df.to_csv(os.path.join(out_dir, "subgroup_analysis.csv"), index=False)

    # 8) 绘制全套 5 张 600 DPI SCI 图表
    plot_all_figures(base_res, km_raw, curves, all_models, owsa_df, psa_df, price_df, base_params, wtp_dict, out_dir)

    # 打印全面摘要
    print("\n================ 最佳生存分布选择（6标准分布 + RP样条对比） ================")
    print(opt_params_df[["Curve", "Selected_Distribution", "AIC", "BIC", "Surv_5y", "Surv_10y", "Parameters_Readable"]].to_string(index=False))

    print("\n================ 基础情景模拟结果 ================")
    cols_show = ["Strategy", "Total_Cost_CNY", "Total_LYs", "QALYs", "Inc_Cost_CNY", "Inc_QALYs", "ICER_CNY_per_QALY"]
    print(summary_df[cols_show].to_string(index=False))

    print("\n================ 3 档 WTP 阈值下的概率与医保谈判目标价 ================")
    print(wtp_summary_df[["WTP_Label", "WTP_CNY_per_QALY", "PSA_Prob_CE_Pct", "Max_Price_per_120mg_Vial_CNY", "Required_Discount_vs_Retail_Pct"]].to_string(index=False))

    print("\n================ 3x3 结构决策矩阵 (给药暴露 x 探索性药瓶计费) ================")
    print(matrix_df[["Exposure_Assumption", "Vial_Billing_Policy", "ICER_CNY_per_QALY", "Max_Vial_2xGDP_CNY", "Req_Disc_2xGDP_Pct", "Max_Vial_3xGDP_CNY", "Req_Disc_3xGDP_Pct"]].to_string(index=False))

    print("\n================ 情景分析摘要 ================")
    print(scenario_df[["Scenario", "Inc_Cost_CNY", "Inc_QALYs", "ICER_CNY_per_QALY"]].to_string(index=False))

    print("\n================ 探索性临床亚组分析摘要 (Figure 2B: PFS-only vs PFS+OS联动) ================")
    print(subgroup_df[["Category", "Subgroup", "PFS_HR", "PFSonly_ICER_CNY", "Coupled_Implied_OS_HR", "Coupled_Inc_QALYs", "Coupled_ICER_CNY", "Coupled_MaxVial3x_CNY"]].to_string(index=False))

    print(f"\n[DONE] Full pipeline ({n_psa:,} PSA iterations) completed in {time.time() - t0:.1f} s; all tables and 5 600-DPI figures saved to: {out_dir}")


if __name__ == "__main__":
    main(n_psa=10000)
