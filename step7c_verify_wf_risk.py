"""第6章（ウォークフォワード）のリスク予測の段落の検証。

逐次MS と PF-SV の予測対数尤度の差（PF - MS）について、
  - 期間別・月別の内訳と、差が集中する月
  - 両手法の残差の予測標準偏差（逐次MS: step5 の sd_ms、PF: step7b の sd_pf）と、
    それぞれの予測 β でヘッジした残差の標準偏差（実現値）。期間内の予測は分散で平均する
  - 逐次MSの高分散状態の予測確率
を集計する。AMZN については、逐次MSの予測標準偏差・高分散確率・実現値を年別に集計する。

入力: output_py/step5_oos_series_{code}.csv, step7_oos_kf_pf_{code}.csv, step7b_pf_pred_sd_{code}.csv
出力: output_py/step7c_wf_risk_periods.csv, step7c_wf_risk_top_months.csv, step7c_wf_amzn_yearly.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ms_capm_core import OUT_DIR

PERIODS = {"GE": [(1972, 1999), (2000, 2003), (2004, 2019), (2020, 2021)],
           "GS": [(2004, 2007), (2008, 2011), (2012, 2021)],
           "AMZN": [(2003, 2011), (2012, 2021)]}


def load(code: str) -> pd.DataFrame:
    a = pd.read_csv(OUT_DIR / f"step5_oos_series_{code}.csv", parse_dates=["date"])
    k = pd.read_csv(OUT_DIR / f"step7_oos_kf_pf_{code}.csv")
    s = pd.read_csv(OUT_DIR / f"step7b_pf_pred_sd_{code}.csv")
    a["ll_pf"] = k["ll_pf"].to_numpy()
    a["sd_pf"] = s["sd_pf"].to_numpy()
    a["d"] = a["ll_pf"] - a["ll_ms"]
    a["resid_ms"] = a["y"] - a["b_ms"] * a["x"]
    a["resid_pf"] = a["y"] - k["b_pf"].to_numpy() * a["x"]
    a["z_ms"] = a["resid_ms"] / a["sd_ms"]
    a["yr"] = a["date"].dt.year
    return a


def ann(sd: pd.Series) -> float:
    """月次の予測標準偏差を分散で平均し、年率の標準偏差にする。"""
    return float(np.sqrt(12 * (sd ** 2).mean()))


def main() -> None:
    per, top, yearly = [], [], None
    for code, prds in PERIODS.items():
        a = load(code)
        for lo, hi in prds:
            m = (a.yr >= lo) & (a.yr <= hi)
            s = a[m]
            per.append(dict(code=code, period=f"{lo}-{hi}", n=int(m.sum()), diff_pf_minus_ms=s.d.sum(),
                            total=a.d.sum(), max_single_month=s.d.max(), sd_ms_ann=ann(s.sd_ms),
                            sd_pf_ann=ann(s.sd_pf), realized_ms_ann=s.resid_ms.std() * np.sqrt(12),
                            realized_pf_ann=s.resid_pf.std() * np.sqrt(12),
                            p_high_ms=s.oos_prob_high_pred.mean()))
        t = a.sort_values("d", ascending=False).head(8)
        for _, r in t.iterrows():
            top.append(dict(code=code, date=r.date.strftime("%Y-%m"), diff=r.d, z_ms=r.z_ms, p_high_ms=r.oos_prob_high_pred,
                            sd_ms=r.sd_ms, sd_pf=r.sd_pf, resid=r.resid_ms))
        if code == "AMZN":
            g = a.groupby("yr")
            yearly = pd.DataFrame({"sd_ms_ann": g.sd_ms.apply(ann), "sd_pf_ann": g.sd_pf.apply(ann),
                                   "sd_r36_ann": g.sd_r36.apply(ann), "realized_ms_ann": g.resid_ms.std() * np.sqrt(12),
                                   "realized_pf_ann": g.resid_pf.std() * np.sqrt(12),
                                   "p_high_ms": g.oos_prob_high_pred.mean(), "diff_pf_minus_ms": g.d.sum()})
    per, top = pd.DataFrame(per), pd.DataFrame(top)
    per.to_csv(OUT_DIR / "step7c_wf_risk_periods.csv", index=False)
    top.to_csv(OUT_DIR / "step7c_wf_risk_top_months.csv", index=False)
    yearly.to_csv(OUT_DIR / "step7c_wf_amzn_yearly.csv")
    pd.set_option("display.width", 200)
    print(per.round(3).to_string(index=False))
    print(top.round(4).to_string(index=False))
    print(yearly.round(3).to_string())


if __name__ == "__main__":
    main()
