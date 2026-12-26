"""ウォークフォワードによるβヘッジ検証（第6章）。

step5_oos_rolling_vs_ms.py と step7_oos_kf_pf.py が保存した各月の 1期先予測 β（前月までのデータのみで推定）を用い、
株式1単位を保有して市場指数を β̂_{t|t-1} 単位売ったときのヘッジ後リターン
    h_t = y_t - β̂_{t|t-1} x_t
の振れ幅を手法間で比べる。再推定は行わない。

出力:
    output_py/step6_hedge_summary.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ms_capm_core import OUT_DIR

CODES = ["GE", "GS", "AMZN"]
METHODS = [  # (key, 表示名, β列, 予測対数密度の列)
    ("none", "ヘッジなし", None, None),
    ("const", "β一定（全過去OLS）", "b_exp", "ll_exp"),
    ("r36", "36ヶ月ローリング窓", "b_r36", "ll_r36"),
    ("kf", "カルマンフィルタ", "b_kf", "ll_kf"),
    ("pf", "粒子フィルタ（SV）", "b_pf", "ll_pf"),
    ("ms", "逐次MS", "b_ms", "ll_ms"),
]


def load(code: str) -> pd.DataFrame:
    df = pd.read_csv(OUT_DIR / f"step5_oos_series_{code}.csv", parse_dates=["date"])
    kp = pd.read_csv(OUT_DIR / f"step7_oos_kf_pf_{code}.csv", parse_dates=["date"])
    assert len(kp) == len(df) and np.allclose(kp["y"], df["y"]) and np.allclose(kp["x"], df["x"])
    for c in ["b_kf", "ll_kf", "b_pf", "ll_pf"]:
        df[c] = kp[c].to_numpy()
    return df


def hedged(df: pd.DataFrame, bcol: str | None) -> np.ndarray:
    y, x = df["y"].to_numpy(), df["x"].to_numpy()
    return y if bcol is None else y - df[bcol].to_numpy() * x


def summary() -> pd.DataFrame:
    rows = []
    for code in CODES:
        df = load(code)
        y = df["y"].to_numpy()
        h = {k: hedged(df, b) for k, _, b, _ in METHODS}
        for key, label, _, llc in METHODS:
            sd = np.std(h[key], ddof=1)
            row = {
                "code": code, "method": key, "label": label, "n_months": len(df),
                "start": df["date"].iloc[0].strftime("%Y-%m"), "end": df["date"].iloc[-1].strftime("%Y-%m"),
                "hedged_sd_ann_pct": sd * np.sqrt(12) * 100,
                "var_reduction_pct": (1 - sd ** 2 / np.var(y, ddof=1)) * 100,
                "pred_loglik": float(df[llc].sum()) if llc else np.nan,
                # β一定とのヘッジ後リターンの差（= β予測の差 × 市場超過リターン）の年率標準偏差
                "diff_vs_const_sd_ann_pct": np.std(h[key] - h["const"], ddof=1) * np.sqrt(12) * 100 if llc else np.nan,
            }
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "step6_hedge_summary.csv", index=False)
    return out


def main() -> None:
    summ = summary()
    with pd.option_context("display.width", 200):
        print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
