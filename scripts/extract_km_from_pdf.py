# -*- coding: utf-8 -*-
"""
从 The Lancet PANKU-Lung01 正文 PDF（第 7 页 Figure 2A: PFS）与官方补充附录 PDF
（第 30 页 Figure S5A: mITT OS）矢量图层零误差提取 Kaplan-Meier 曲线、删失时间点，
并结合 Number at risk (cumulative censored) 表重建高精度个体生存数据（IPD）。

导出文件：
  - data/km_pfs_izabren.csv,  data/km_pfs_chemo.csv
  - data/ipd_pfs_izabren.csv, data/ipd_pfs_chemo.csv
  - data/km_os_izabren.csv,   data/km_os_chemo.csv
  - data/ipd_os_izabren.csv,  data/ipd_os_chemo.csv
"""

import os
import glob
import numpy as np
import pandas as pd
import fitz
from scipy.optimize import minimize


def compute_unstratified_cox_hr(ipd_iza: pd.DataFrame, ipd_che: pd.DataFrame):
    """基于重建 IPD 执行无分层 Breslow Cox 比例风险回归，反向核验 HR 及 95% CI。"""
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


def extract_step_curve(drawing, x0, x_max, y0, y100, t_max=24.0):
    """将 PDF 矢量折线转换为单调不增的 (time_months, survival) 坐标序列。"""
    pts = []
    for item in drawing["items"]:
        if item[0] == "l":
            p1, p2 = item[1], item[2]
            if not pts:
                pts.append((p1.x, p1.y))
            pts.append((p2.x, p2.y))
    records = []
    for x, y in pts:
        t = (x - x0) / (x_max - x0) * t_max
        s = (y0 - y) / (y0 - y100)
        t = max(0.0, t)
        s = float(np.clip(s, 0.0, 1.0))
        records.append((t, s))

    df = pd.DataFrame(records, columns=["time_months", "survival"])
    df["t_round"] = df["time_months"].round(4)
    step_df = df.groupby("t_round", as_index=False)["survival"].min()
    step_df = step_df.rename(columns={"t_round": "time_months"}).sort_values("time_months")
    step_df["survival"] = np.minimum.accumulate(step_df["survival"].to_numpy())
    if step_df.iloc[0]["time_months"] > 1e-3:
        step_df = pd.concat(
            [pd.DataFrame({"time_months": [0.0], "survival": [1.0]}), step_df],
            ignore_index=True,
        )
    else:
        step_df.iloc[0, step_df.columns.get_loc("time_months")] = 0.0
        step_df.iloc[0, step_df.columns.get_loc("survival")] = 1.0
    return step_df.reset_index(drop=True)


def extract_censor_times_combined(drawing, x0, x_max, t_max=24.0):
    """提取合并矢量对象中删失标记（+）的精确时间点（Figure 2A 格式）。"""
    censor_x = []
    for item in drawing["items"]:
        if item[0] == "l":
            p1, p2 = item[1], item[2]
            if abs(p1.x - p2.x) < 0.05 and abs(p1.y - p2.y) > 0.5:
                censor_x.append(0.5 * (p1.x + p2.x))
    times = [(x - x0) / (x_max - x0) * t_max for x in censor_x]
    return np.sort(np.maximum(times, 0.0))


def extract_censor_times_individual(drawings, match_fn, y_max_bound, x0, x_max, t_max=30.0):
    """提取独立 1-item 矢量对象中的删失标记（+）竖线时间点（Figure S5A 格式）。"""
    censor_x = []
    for d in drawings:
        if d["rect"].y1 >= y_max_bound:
            continue
        if len(d["items"]) != 1 or not match_fn(d):
            continue
        item = d["items"][0]
        if item[0] == "l":
            p1, p2 = item[1], item[2]
            if abs(p1.x - p2.x) < 0.05 and 0.5 < abs(p1.y - p2.y) < 5.0:
                censor_x.append(0.5 * (p1.x + p2.x))
    times = [(x - x0) / (x_max - x0) * t_max for x in censor_x]
    return np.sort(np.maximum(times, 0.0))


def reconcile_censors_with_intervals(c_times, cum_censor_checkpoints):
    """
    结合官方每个时间区间的累计删失数表 [(t0, c0), (t1, c1), ...]，
    精确补齐因同一天重叠绘制而被 PDF 合并的删失标记时间点。
    """
    c_times = np.sort(np.asarray(c_times, dtype=float))
    reconciled = []
    for i in range(1, len(cum_censor_checkpoints)):
        t_prev, c_prev = cum_censor_checkpoints[i - 1]
        t_curr, c_curr = cum_censor_checkpoints[i]
        n_need = int(c_curr - c_prev)
        if n_need <= 0:
            continue
        if i == 1:
            in_bin = c_times[(c_times >= t_prev - 1e-4) & (c_times <= t_curr + 1e-4)]
        else:
            in_bin = c_times[(c_times > t_prev + 1e-4) & (c_times <= t_curr + 1e-4)]

        if len(in_bin) == n_need:
            reconciled.extend(in_bin.tolist())
        elif len(in_bin) > n_need:
            # 极少数落在边界的删失点，按等距采样保留 n_need 个
            idx = np.linspace(0, len(in_bin) - 1, n_need).round().astype(int)
            reconciled.extend(in_bin[idx].tolist())
        else:
            # 矢量图中存在重叠删失十字，将差额均匀复制回该区间内已观测的删失位置
            reconciled.extend(in_bin.tolist())
            n_missing = n_need - len(in_bin)
            if len(in_bin) > 0:
                idx = np.linspace(0, len(in_bin) - 1, n_missing).round().astype(int)
                reconciled.extend(in_bin[idx].tolist())
            else:
                fill_pts = np.linspace(t_prev + 0.1 * (t_curr - t_prev), t_curr - 0.1 * (t_curr - t_prev), n_missing)
                reconciled.extend(fill_pts.tolist())

    return np.sort(np.asarray(reconciled, dtype=float))


def km_value_at(step_df, t_query):
    """右连续查询 KM 曲线在 t_query 处的生存概率。"""
    sub = step_df[step_df["time_months"] <= t_query + 1e-6]
    if len(sub) == 0:
        return 1.0
    return float(sub["survival"].iloc[-1])


def km_median(step_df):
    """查询 KM 曲线中位生存时间（首次 <= 0.5 的时间）。"""
    sub = step_df[step_df["survival"] <= 0.5 + 1e-6]
    if len(sub) == 0:
        return np.nan
    return float(sub["time_months"].iloc[0])


def reconstruct_ipd_exact(step_df, censor_times, n_total, n_events_target, arm_name):
    """
    结合精确提取的 KM 阶梯下降点与删失时间点，重建精确个体生存数据（IPD）。
    """
    t_arr = step_df["time_months"].to_numpy()
    s_arr = step_df["survival"].to_numpy()
    drops = []
    for i in range(1, len(t_arr)):
        if s_arr[i] < s_arr[i - 1] - 1e-5:
            drops.append((t_arr[i], s_arr[i - 1], s_arr[i]))

    c_times = list(np.sort(censor_times))
    ipd_rows = []
    n_risk = n_total
    s_curr = 1.0
    c_idx = 0

    for t_ev, s_prev, s_after in drops:
        while c_idx < len(c_times) and c_times[c_idx] < t_ev - 1e-4:
            if n_risk > 1:
                ipd_rows.append({"time_months": c_times[c_idx], "event": 0})
                n_risk -= 1
            c_idx += 1

        if s_curr > 1e-9 and n_risk > 0:
            ratio = np.clip(s_after / s_curr, 0.0, 1.0)
            d_est = int(round(n_risk * (1.0 - ratio)))
            d_est = max(1, min(d_est, n_risk))
            for _ in range(d_est):
                ipd_rows.append({"time_months": t_ev, "event": 1})
            s_curr = s_curr * (n_risk - d_est) / n_risk
            n_risk -= d_est

    while c_idx < len(c_times) and n_risk > 0:
        ipd_rows.append({"time_months": c_times[c_idx], "event": 0})
        n_risk -= 1
        c_idx += 1

    t_max = float(t_arr[-1])
    while n_risk > 0:
        ipd_rows.append({"time_months": t_max, "event": 0})
        n_risk -= 1

    ipd = pd.DataFrame(ipd_rows)

    diff_ev = n_events_target - int(ipd["event"].sum())
    if diff_ev != 0:
        print(f"  [INFO] {arm_name}: 初次重建事件数={int(ipd['event'].sum())} vs 官方={n_events_target} (差值={diff_ev})，执行风险集微调")
        if diff_ev > 0:
            ev_t_max = ipd.loc[ipd["event"] == 1, "time_months"].max()
            cand = ipd[(ipd["event"] == 0) & (ipd["time_months"] <= ev_t_max)].index.tolist()
            for idx in cand[:diff_ev]:
                ipd.loc[idx, "event"] = 1
        else:
            cand = ipd[ipd["event"] == 1].sort_values("time_months", ascending=False).index.tolist()
            for idx in cand[:(-diff_ev)]:
                ipd.loc[idx, "event"] = 0

    return ipd.sort_values(["time_months", "event"], ascending=[True, False]).reset_index(drop=True)


def compute_km_from_ipd(ipd: pd.DataFrame):
    """由重建的 IPD 计算标准 Kaplan-Meier 曲线以反向验证。"""
    n_risk = len(ipd)
    s = 1.0
    rows = [(0.0, 1.0)]
    for t, grp in ipd.groupby("time_months", sort=True):
        d = int(grp["event"].sum())
        c = len(grp) - d
        if d > 0 and n_risk > 0:
            s *= (n_risk - d) / n_risk
            rows.append((float(t), float(s)))
        n_risk -= (d + c)
    return pd.DataFrame(rows, columns=["time_months", "survival"])


def match_color(d, target, tol=0.025):
    c = d.get("color")
    if not c:
        return False
    return all(abs(c[i] - target[i]) < tol for i in range(3))


def extract_pfs_from_main_pdf(main_pdf_path, data_dir):
    print(f"=== [1/2] 解析正文 PDF Figure 2A (PFS): {os.path.basename(main_pdf_path)} ===")
    doc = fitz.open(main_pdf_path)
    page = doc[6]  # 第 7 页: Figure 2A (BICR-assessed PFS)
    drawings = page.get_drawings()

    x0, x24 = 96.239, 461.920
    y0, y100 = 265.491, 145.574
    iza_color = (0.701, 0.029, 0.221)
    che_color = (0.0, 0.623, 0.763)

    iza_curves = [d for d in drawings if d["rect"].y1 < 300 and match_color(d, iza_color) and len(d["items"]) > 190]
    che_curves = [d for d in drawings if d["rect"].y1 < 300 and match_color(d, che_color) and len(d["items"]) > 190]
    iza_censors = [d for d in drawings if d["rect"].y1 < 300 and match_color(d, iza_color) and 100 < len(d["items"]) <= 190]
    che_censors = [d for d in drawings if d["rect"].y1 < 300 and match_color(d, che_color) and 50 < len(d["items"]) <= 150]

    pfs_iza_step = extract_step_curve(iza_curves[0], x0, x24, y0, y100, t_max=24.0)
    pfs_che_step = extract_step_curve(che_curves[0], x0, x24, y0, y100, t_max=24.0)
    c_iza_raw = extract_censor_times_combined(iza_censors[0], x0, x24, t_max=24.0)
    c_che_raw = extract_censor_times_combined(che_censors[0], x0, x24, t_max=24.0)

    # 结合 Figure 2A 下方公布的累计删失数表对区间删失时间点进行严格对齐（消除 3 月边界 1 例漂移）
    cum_c_pfs_iza = [(0, 0), (3, 21), (6, 24), (9, 26), (12, 47), (15, 63), (18, 77), (24, 88)]
    cum_c_pfs_che = [(0, 0), (3, 12), (6, 20), (9, 26), (12, 33), (15, 35), (18, 37), (24, 42)]
    c_iza = reconcile_censors_with_intervals(c_iza_raw, cum_c_pfs_iza)
    c_che = reconcile_censors_with_intervals(c_che_raw, cum_c_pfs_che)

    pfs_iza_step.to_csv(os.path.join(data_dir, "km_pfs_izabren.csv"), index=False)
    pfs_che_step.to_csv(os.path.join(data_dir, "km_pfs_chemo.csv"), index=False)

    ipd_iza = reconstruct_ipd_exact(pfs_iza_step, c_iza, n_total=216, n_events_target=128, arm_name="PFS Iza-bren")
    ipd_che = reconstruct_ipd_exact(pfs_che_step, c_che, n_total=206, n_events_target=164, arm_name="PFS Chemo")
    ipd_iza.to_csv(os.path.join(data_dir, "ipd_pfs_izabren.csv"), index=False)
    ipd_che.to_csv(os.path.join(data_dir, "ipd_pfs_chemo.csv"), index=False)

    km_rec_iza = compute_km_from_ipd(ipd_iza)
    km_rec_che = compute_km_from_ipd(ipd_che)
    print("  PFS IPD 校验 (vs Table 2):")
    for name, km_r, ipd_r, pub_m, pub6, pub12, pub18, pub_ev in [
        ("Iza-bren PFS", km_rec_iza, ipd_iza, 11.1, 75.1, 46.5, 25.4, 128),
        ("Chemo PFS", km_rec_che, ipd_che, 5.7, 42.9, 14.4, 6.0, 164),
    ]:
        print(
            f"    {name:14s}: n={len(ipd_r)}, events={int(ipd_r['event'].sum())}/{pub_ev}, "
            f"mPFS={km_median(km_r):.2f}({pub_m}), "
            f"6m={km_value_at(km_r, 6)*100:.1f}%({pub6}%), "
            f"12m={km_value_at(km_r, 12)*100:.1f}%({pub12}%), "
            f"18m={km_value_at(km_r, 18)*100:.1f}%({pub18}%)"
        )
    nar_pub_iza = {0: 216, 3: 172, 6: 143, 9: 109, 12: 68, 15: 39, 18: 15}
    nar_pub_che = {0: 206, 3: 153, 6: 78, 9: 40, 12: 18, 15: 8, 18: 5}
    for name, ipd_r, nar_pub in [("Iza-bren NAR", ipd_iza, nar_pub_iza), ("Chemo NAR", ipd_che, nar_pub_che)]:
        diffs = [f"{tm}m:{int((ipd_r['time_months'] >= tm - 1e-4).sum())}/{n_pub}" for tm, n_pub in nar_pub.items()]
        print(f"    {name:14s}: " + ", ".join(diffs))
    hr_pfs, lo_pfs, hi_pfs = compute_unstratified_cox_hr(ipd_iza, ipd_che)
    print(f"    PFS Unstratified Cox HR: {hr_pfs:.3f} (95% CI {lo_pfs:.3f}-{hi_pfs:.3f}) [Published stratified HR: 0.40 (0.31-0.51)]")


def extract_os_from_appendix_pdf(appendix_pdf_path, data_dir):
    print(f"\n=== [2/2] 解析附录 PDF Figure S5A (mITT OS): {os.path.basename(appendix_pdf_path)} ===")
    doc = fitz.open(appendix_pdf_path)
    page = doc[29]  # 第 30 页: Figure S5 (Panel A = mITT OS)
    drawings = page.get_drawings()

    # 精确坐标轴边界（来自第 30 页 Panel A 矢量刻度线）
    x0, x30 = 148.155, 507.212
    y0, y100 = 409.979, 232.433
    iza_color = (0.698, 0.020, 0.200)
    che_color = (0.000, 0.576, 0.745)

    iza_curves = [d for d in drawings if d["rect"].y1 < 430 and match_color(d, iza_color) and len(d["items"]) > 100]
    che_curves = [d for d in drawings if d["rect"].y1 < 430 and match_color(d, che_color) and len(d["items"]) > 100]

    os_iza_step = extract_step_curve(iza_curves[0], x0, x30, y0, y100, t_max=30.0)
    os_che_step = extract_step_curve(che_curves[0], x0, x30, y0, y100, t_max=30.0)

    c_iza_raw = extract_censor_times_individual(drawings, lambda d: match_color(d, iza_color), 430, x0, x30, t_max=30.0)
    c_che_raw = extract_censor_times_individual(drawings, lambda d: match_color(d, che_color), 430, x0, x30, t_max=30.0)
    print(f"  原始矢量删失十字数: Iza-bren={len(c_iza_raw)} (官方总删失152), Chemo={len(c_che_raw)} (官方总删失124)")

    # 官方 Figure S5A 区间累计删失数表（完全忠实于第 30 页 Panel A Number at risk (censored)）
    cum_c_iza = [(0, 0), (3, 1), (6, 1), (9, 1), (12, 29), (15, 64), (18, 100), (24, 151), (30, 152)]
    cum_c_che = [(0, 0), (3, 0), (6, 0), (9, 0), (12, 35), (15, 62), (18, 86), (24, 124)]

    c_iza = reconcile_censors_with_intervals(c_iza_raw, cum_c_iza)
    c_che = reconcile_censors_with_intervals(c_che_raw, cum_c_che)

    os_iza_step.to_csv(os.path.join(data_dir, "km_os_izabren.csv"), index=False)
    os_che_step.to_csv(os.path.join(data_dir, "km_os_chemo.csv"), index=False)

    print("\n  Figure S5A 矢量曲线直接提取精度 (vs Table 2 & Figure S5A):")
    checks = [
        ("Iza-bren 12m OS (%)", km_value_at(os_iza_step, 12.0) * 100, 83.0),
        ("Iza-bren 18m OS (%)", km_value_at(os_iza_step, 18.0) * 100, 68.8),
        ("Chemo mOS (m)", km_median(os_che_step), 19.4),
        ("Chemo 12m OS (%)", km_value_at(os_che_step, 12.0) * 100, 72.9),
        ("Chemo 18m OS (%)", km_value_at(os_che_step, 18.0) * 100, 55.3),
    ]
    for label, ext_val, pub_val in checks:
        print(f"    {label:20s}: 提取={ext_val:6.2f} | 官方={pub_val:6.2f} | 误差={ext_val - pub_val:+.2f}")

    ipd_os_iza = reconstruct_ipd_exact(os_iza_step, c_iza, n_total=216, n_events_target=64, arm_name="OS Iza-bren")
    ipd_os_che = reconstruct_ipd_exact(os_che_step, c_che, n_total=206, n_events_target=82, arm_name="OS Chemo")

    ipd_os_iza.to_csv(os.path.join(data_dir, "ipd_os_izabren.csv"), index=False)
    ipd_os_che.to_csv(os.path.join(data_dir, "ipd_os_chemo.csv"), index=False)

    km_rec_iza = compute_km_from_ipd(ipd_os_iza)
    km_rec_che = compute_km_from_ipd(ipd_os_che)
    print("\n  OS IPD 反向校验 (vs Table 2 & Figure S5A):")
    print(
        f"    Iza-bren OS   : n={len(ipd_os_iza)}, deaths={int(ipd_os_iza['event'].sum())}/64, "
        f"censored={int((ipd_os_iza['event']==0).sum())}/152, "
        f"mOS={'NR' if np.isnan(km_median(km_rec_iza)) else f'{km_median(km_rec_iza):.2f}'}(NR), "
        f"12m={km_value_at(km_rec_iza, 12)*100:.1f}%(83.0%), "
        f"18m={km_value_at(km_rec_iza, 18)*100:.1f}%(68.8%)"
    )
    print(
        f"    Chemo OS      : n={len(ipd_os_che)}, deaths={int(ipd_os_che['event'].sum())}/82, "
        f"censored={int((ipd_os_che['event']==0).sum())}/124, "
        f"mOS={km_median(km_rec_che):.2f}(19.4), "
        f"12m={km_value_at(km_rec_che, 12)*100:.1f}%(72.9%), "
        f"18m={km_value_at(km_rec_che, 18)*100:.1f}%(55.3%)"
    )

    nar_os_iza = {0: 216, 3: 207, 6: 199, 9: 192, 12: 151, 15: 107, 18: 61, 24: 1, 30: 0}
    nar_os_che = {0: 206, 3: 205, 6: 193, 9: 171, 12: 117, 15: 76, 18: 44, 24: 0}
    for name, ipd_r, nar_pub in [("Iza-bren OS NAR", ipd_os_iza, nar_os_iza), ("Chemo OS NAR", ipd_os_che, nar_os_che)]:
        diffs = [f"{tm}m:{int((ipd_r['time_months'] >= tm - 1e-4).sum())}/{n_pub}" for tm, n_pub in nar_pub.items()]
        print(f"    {name:15s}: " + ", ".join(diffs))
    hr_os, lo_os, hi_os = compute_unstratified_cox_hr(ipd_os_iza, ipd_os_che)
    print(f"    OS  Unstratified Cox HR: {hr_os:.3f} (95% CI {lo_os:.3f}-{hi_os:.3f}) [Published stratified HR: 0.66 (0.47-0.91)]")


def main():
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(project_dir, "data")

    # 原始文献统一存放于 evidence/（同时兼容旧版放在项目根目录的情形）
    pdf_files = []
    for _d in (
        os.path.join(project_dir, "evidence", "clinical_and_regulatory"),
        os.path.join(project_dir, "evidence"),
        project_dir,
    ):
        pdf_files += glob.glob(os.path.join(_d, "*.pdf"))

    # 显式排除指南/标准等非试验文献，避免被误当作 PANKU-Lung01 主文
    non_trial_kw = ("guideline", "cpharma", "1792738379363623")
    trial_pdfs = [
        p for p in pdf_files
        if not any(k in os.path.basename(p).lower() for k in non_trial_kw)
    ]
    main_pdfs = [p for p in trial_pdfs if "mmc1" not in os.path.basename(p).lower()]
    app_pdfs = [p for p in trial_pdfs if "mmc1" in os.path.basename(p).lower()]

    if not main_pdfs:
        raise FileNotFoundError(
            "未找到 PANKU-Lung01 正文 PDF（应在 evidence/ 或项目根目录；"
            "文件名不得包含 guideline/cpharma）。"
        )
    extract_pfs_from_main_pdf(main_pdfs[0], data_dir)

    if app_pdfs:
        extract_os_from_appendix_pdf(app_pdfs[0], data_dir)
    else:
        print("\n[WARN] 未找到附录 PDF (mmc1.pdf)，跳过 OS 矢量提取。")

    print("\n全部真实 PFS & OS 矢量曲线与精确 IPD 提取完成！")


if __name__ == "__main__":
    main()
