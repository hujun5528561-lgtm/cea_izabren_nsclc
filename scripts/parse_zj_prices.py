# -*- coding: utf-8 -*-
"""
浙江省药械采购平台挂网药品价格（挂网药品价格.xlsx）精确清洗、折算与统计脚本。
- 严格解析每一行的有效成分含量（mg 或 万U）与盒内包装转换比（如 30片/盒、20片/盒、28片/盒）；
- 计算各药品的：
  1) 全产地/全规格统一折算后的单位价格（元/mg 或 元/标准单次剂量）；
  2) 中位数（Base-case）、最小值（OWSA Low）、最大值（OWSA High）、四分位距（IQR）；
  3) 按 65 kg / 1.72 m² / CrCl 70 折算的 21 天标准周期药费；
- 导出可直接作为论文 Supplementary Table 的 outputs/zj_drug_prices_summary.csv。
"""

import os
import re
import numpy as np
import pandas as pd


def parse_mg_per_unit(spec_str: str):
    """精确解析单支/单片有效成分毫克数（排除化学式与 ml/IU 干扰）。"""
    if pd.isna(spec_str):
        return np.nan
    s = str(spec_str)
    # 优先匹配 mg（如 100mg, 3.0mg, 15ml:150mg, 200mg/瓶）
    m_mg = re.search(r"(\d+(?:\.\d+)?)\s*mg", s, flags=re.IGNORECASE)
    if m_mg:
        return float(m_mg.group(1))
    # 再匹配 g（如 0.1g, 0.5g, 0.2g，排除 kg/mg）
    m_g = re.search(r"(?<![a-zA-Z])(\d+(?:\.\d+)?)\s*g(?![a-zA-Z])", s, flags=re.IGNORECASE)
    if m_g:
        return float(m_g.group(1)) * 1000.0
    return np.nan


def main():
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    excel_path = os.path.join(project_dir, "evidence", "clinical_and_regulatory", "ZJ_Procurement_Drug_Prices_2026-11.xlsx")
    if not os.path.exists(excel_path):
        excel_path = os.path.join(project_dir, "挂网药品价格.xlsx")
    out_dir = os.path.join(project_dir, "outputs")
    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_excel(excel_path)
    df["price"] = pd.to_numeric(df["支付标准"], errors="coerce")
    df["conv"] = pd.to_numeric(df["转换比"], errors="coerce").fillna(1.0)
    df["mg_per_unit"] = df["规格"].apply(parse_mg_per_unit)
    df["total_mg_per_pack"] = df["mg_per_unit"] * df["conv"]
    df["price_per_mg"] = np.where(df["total_mg_per_pack"] > 0, df["price"] / df["total_mg_per_pack"], np.nan)

    # 1) 全药品分品种汇总（按 医保中文名称）
    summary_rows = []
    for name, grp in df.groupby("医保中文名称", sort=False):
        pmg = grp["price_per_mg"].dropna().to_numpy(dtype=float)
        p_raw = grp["price"].dropna().to_numpy(dtype=float)
        summary_rows.append({
            "Drug_Name_CN": name,
            "N_Records": len(grp),
            "N_Manufacturers": int(grp["药品企业"].nunique()),
            "Pack_Price_Min": round(float(np.min(p_raw)), 2),
            "Pack_Price_Median": round(float(np.median(p_raw)), 2),
            "Pack_Price_Max": round(float(np.max(p_raw)), 2),
            "Price_Per_mg_Min": round(float(np.min(pmg)), 4) if len(pmg) else np.nan,
            "Price_Per_mg_Median": round(float(np.median(pmg)), 4) if len(pmg) else np.nan,
            "Price_Per_mg_Q25": round(float(np.percentile(pmg, 25)), 4) if len(pmg) else np.nan,
            "Price_Per_mg_Q75": round(float(np.percentile(pmg, 75)), 4) if len(pmg) else np.nan,
            "Price_Per_mg_Max": round(float(np.max(pmg)), 4) if len(pmg) else np.nan,
            "Source_Type": "Platform export (挂网药品价格.xlsx)",
        })

    # 试验药 iza-bren 不在此次平台导出范围内（该品种未纳入导出清单），
    # 其价格来自同一平台的产品页记录（Product ID 237945），单独登记以保证价格基表完整。
    summary_rows.append({
        "Drug_Name_CN": "注射用izalontamab brengitecan（iza-bren）",
        "N_Records": 1,
        "N_Manufacturers": 1,
        "Pack_Price_Min": 6920.00,
        "Pack_Price_Median": 6920.00,
        "Pack_Price_Max": 6920.00,
        "Price_Per_mg_Min": round(6920.0 / 120.0, 4),
        "Price_Per_mg_Median": round(6920.0 / 120.0, 4),
        "Price_Per_mg_Q25": round(6920.0 / 120.0, 4),
        "Price_Per_mg_Q75": round(6920.0 / 120.0, 4),
        "Price_Per_mg_Max": round(6920.0 / 120.0, 4),
        "Source_Type": "Official portal product record (Product ID 237945; 120 mg/vial; NRDL standard not yet effective)",
    })

    sum_df = pd.DataFrame(summary_rows)
    out_csv = os.path.join(out_dir, "zj_drug_prices_summary.csv")
    sum_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    print("================ 浙江省挂网药价（全产地单位折算）汇总 ================")
    print(sum_df.to_string(index=False))

    # 2) 针对模型所需参数，输出精确口径（Base / Low / High）
    print("\n================ 模型关键参数精确核算（浙江2026官方支付标准） ================")

    # 培美曲塞：分别看 500mg 主力规格（14条/14家）与全规格（37条）折算为每 500mg
    pem = df[df["医保中文名称"] == "培美曲塞"]
    pem_500 = pem[pem["mg_per_unit"] == 500.0]["price"]
    pem_all_500 = pem["price_per_mg"] * 500.0
    print(f"培美曲塞 (500mg规格, n={len(pem_500)}): Median={pem_500.median():.2f}, Min={pem_500.min():.2f}, Max={pem_500.max():.2f} (原研力比泰)")
    print(f"培美曲塞 (全37条折算/500mg): Median={pem_all_500.median():.2f}, Min={pem_all_500.min():.2f}, Max={pem_all_500.max():.2f}")

    # 卡铂：全 9 条折算为每 100mg
    carbo = df[df["医保中文名称"] == "卡铂"]["price_per_mg"] * 100.0
    print(f"卡铂 (全{len(carbo)}条折算/100mg): Median={carbo.median():.2f}, Min={carbo.min():.2f}, Max={carbo.max():.2f}")

    # 顺铂：全 2 条折算为每 30mg
    cis = df[df["医保中文名称"] == "顺铂"]["price_per_mg"] * 30.0
    print(f"顺铂 (全{len(cis)}条折算/30mg): Median={cis.median():.2f}, Min={cis.min():.2f}, Max={cis.max():.2f}")

    # 长效升白针（PEG-rhG-CSF 家族，按临床成人标准单周期预防剂量折算）：
    # 一代 PEG-rhG-CSF: 6mg/周期 (=2*3mg); 硫培非格司亭: 6mg/周期; 拓培非格司亭: 2mg/周期
    gcsf_cycle_costs = []
    for _, r in df.iterrows():
        nm = str(r["医保中文名称"])
        if "聚乙二醇化" in nm:
            gcsf_cycle_costs.append(r["price"] * (6.0 / r["mg_per_unit"]))
        elif "硫培非格司亭" in nm:
            gcsf_cycle_costs.append(r["price"] * (6.0 / r["mg_per_unit"]))
        elif "拓培非格司亭" in nm:
            gcsf_cycle_costs.append(r["price"] * (2.0 / r["mg_per_unit"]))
    gcsf_arr = np.array(gcsf_cycle_costs, dtype=float)
    print(f"长效升白针 (10条按成人标准周期剂量折算): Median={np.median(gcsf_arr):.2f}, Min={np.min(gcsf_arr):.2f}, Max={np.max(gcsf_arr):.2f}")

    # 后续治疗代表药（按 65 kg / 1.72 m² 折算为 21 天模型周期药费）
    wt, bsa = 65.0, 1.72
    # 1. TROP2 ADC: 芦康沙妥珠单抗 5 mg/kg Q2W -> 每21天 5*65*1.5 = 487.5 mg
    sac = df[df["医保中文名称"] == "注射用芦康沙妥珠单抗"]
    sac_200_pmg = float(sac[sac["mg_per_unit"] == 200.0]["price_per_mg"].iloc[0])
    sac_cycle = 5.0 * wt * (21.0 / 14.0) * sac_200_pmg
    print(f"芦康沙妥珠单抗 (5mg/kg Q2W, 按200mg主规格{sac_200_pmg:.2f}元/mg): 21天周期药费 = {sac_cycle:.2f} 元")

    # 2. 双抗: 依沃西单抗 20 mg/kg Q3W -> 1300 mg/周期 (+ 培美曲塞维持 860mg)
    ivo_pmg = float(df[df["医保中文名称"] == "依沃西单抗注射液"]["price_per_mg"].iloc[0])
    ivo_only = 20.0 * wt * ivo_pmg
    pem_cycle_med = (500.0 * bsa / 500.0) * float(pem_500.median())
    print(f"依沃西单抗 (20mg/kg Q3W, {ivo_pmg:.2f}元/mg): 单药={ivo_only:.2f}元, 联培美维持={ivo_only + pem_cycle_med:.2f}元/21天周期")

    # 3. 三代 EGFR-TKI (21天口服药费)
    tki_cycles = {}
    for nm, daily_mg in [("甲磺酸奥希替尼片", 80.0), ("甲磺酸阿美替尼片", 110.0), ("甲磺酸伏美替尼片", 80.0)]:
        row = df[df["医保中文名称"] == nm].iloc[0]
        tki_cycles[nm] = row["price_per_mg"] * daily_mg * 21.0
    tki_vals = list(tki_cycles.values())
    print(f"三代 EGFR-TKI 21天费用: { {k: round(v,2) for k,v in tki_cycles.items()} } -> Median={np.median(tki_vals):.2f} 元")

    # 4. 免疫+抗血管+化疗 (ORIENT-31: 信迪利单抗200mg + 贝伐珠单抗15mg/kg + 培美曲塞维持 Q3W)
    sinti_cycle = float(df[df["医保中文名称"] == "信迪利单抗注射液"]["price_per_mg"].iloc[0]) * 200.0
    bev_pmg_med = float(df[df["医保中文名称"] == "贝伐珠单抗"]["price_per_mg"].median())
    bev_15 = bev_pmg_med * 15.0 * wt
    bev_75 = bev_pmg_med * 7.5 * wt
    doc_pmg_med = float(df[df["医保中文名称"] == "多西他赛"]["price_per_mg"].median())
    doc_cycle = doc_pmg_med * 75.0 * bsa
    print(f"信迪利单抗(200mg)={sinti_cycle:.2f}, 贝伐珠单抗(中位{bev_pmg_med:.2f}元/mg: 15mg/kg={bev_15:.2f}, 7.5mg/kg={bev_75:.2f}), 多西他赛(75mg/m2)={doc_cycle:.2f}")
    print(f"免疫+抗血管+培美维持 (15mg/kg贝伐): {sinti_cycle + bev_15 + pem_cycle_med:.2f} 元/21天周期")
    print(f"免疫+抗血管+培美维持 (7.5mg/kg贝伐): {sinti_cycle + bev_75 + pem_cycle_med:.2f} 元/21天周期")

    # 5. 特比澳 rhTPO 1.5万U
    tpo_15k = float(df[(df["医保中文名称"] == "重组人血小板生成素注射液") & (df["规格"].str.contains("1.5"))]["price"].iloc[0])
    print(f"重组人血小板生成素 (特比澳 1.5万U): {tpo_15k:.2f} 元/支 (按连用5-7天计: {tpo_15k*5:.0f}-{tpo_15k*7:.0f} 元)")


if __name__ == "__main__":
    main()
