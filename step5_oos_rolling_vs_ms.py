#!/usr/bin/env python3
"""
数量ファイナンス特論Ⅰ「証券投資：理論と実践」第6回課題 — 追加検証実験
Step 5 (Exploratory): 「バックミラー運転（ローリング窓）」vs「マルコフ・スイッチング」の
完全アウトオブサンプル（ウォークフォワード）予測・リスク管理・ボラティリティターゲティング検証

※ 既存の report_qf6.tex / fig1〜fig6 は変更せず、結果を見て議論の濃淡を判断するための検証スクリプト。
※ 2状態専用の高速スカラHamiltonフィルタ＋Kimスムーザーにより、全1,025ヶ月分の逐次再推定を数秒で厳密計算する。
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_qf6")

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats

from ms_capm_core import (
    OUT_DIR,
    STOCK_SPECS,
    VAR_FLOOR,
    StockSpec,
    configure_japanese_font,
    fit_ms_capm,
    load_all_stocks,
)


OOS_START_IDX: Dict[str, int] = {
    "GE": 120,   # 1962-02〜1972-01 (10年学習) -> 1972-02〜2021-10 (N_oos = 596ヶ月)
    "GS": 60,    # 1999-06〜2004-05 (5年学習)  -> 2004-06〜2021-10 (N_oos = 209ヶ月)
    "AMZN": 72,  # 1997-07〜2003-06 (6年学習)  -> 2003-07〜2021-10 (N_oos = 220ヶ月)
}

LOG_2PI = math.log(2.0 * math.pi)


def fast_filter_smooth_2state(
    y: np.ndarray,
    x: np.ndarray,
    b0: float,
    b1: float,
    v0: float,
    v1: float,
    p00: float,
    p11: float,
    need_smoother: bool = True,
) -> Tuple[float, float, float, np.ndarray, float, float, float, float]:
    """
    2状態マルコフ・スイッチング専用の高速スカラHamiltonフィルタ＋Kimスムーザー。
    NumPyの1ステップごとの配列確保を排し、Python標準float演算で ~50倍高速化。

    Returns
    -------
    ll : 対数尤度
    filt1_last : Pr(I_{T} = 2 | F_{T})
    pred1_next : Pr(I_{T+1} = 2 | F_{T})
    g1_arr : (T,) 平滑化確率 Pr(I_t = 2 | F_T) (need_smoother=False時は空配列)
    s00, s01, s10, s11 : ペア平滑化確率の合計 sum_{t=2}^T Pr(I_{t-1}=i, I_t=j | F_T)
    """
    T = len(y)
    lf0 = (-0.5 * math.log(2.0 * math.pi * v0) - (0.5 / v0) * (y - b0 * x) ** 2).tolist()
    lf1 = (-0.5 * math.log(2.0 * math.pi * v1) - (0.5 / v1) * (y - b1 * x) ** 2).tolist()

    p01 = 1.0 - p00
    p10 = 1.0 - p11
    denom = p01 + p10
    q0 = p10 / denom if denom > 1e-14 else 0.5
    q1 = 1.0 - q0

    q0_list = [0.0] * T
    q1_list = [0.0] * T
    a0_list = [0.0] * T
    a1_list = [0.0] * T

    ll = 0.0
    _log = math.log
    _exp = math.exp

    for t in range(T):
        q0_list[t] = q0
        q1_list[t] = q1
        lj0 = (_log(q0) if q0 > 1e-300 else -690.7755) + lf0[t]
        lj1 = (_log(q1) if q1 > 1e-300 else -690.7755) + lf1[t]
        m = lj0 if lj0 >= lj1 else lj1
        e0 = _exp(lj0 - m)
        e1 = _exp(lj1 - m)
        s = e0 + e1
        ll += m + _log(s)
        a0 = e0 / s
        a1 = e1 / s
        a0_list[t] = a0
        a1_list[t] = a1
        q0 = a0 * p00 + a1 * p10
        q1 = 1.0 - q0

    if not need_smoother:
        return ll, a1_list[-1], q1, np.empty(0), 0.0, 0.0, 0.0, 0.0

    g1_list = [0.0] * T
    g0 = a0_list[T - 1]
    g1 = a1_list[T - 1]
    g1_list[T - 1] = g1

    s00 = s01 = s10 = s11 = 0.0
    for t in range(T - 2, -1, -1):
        qn0 = q0_list[t + 1]
        qn1 = q1_list[t + 1]
        r0 = g0 / (qn0 if qn0 > 1e-300 else 1e-300)
        r1 = g1 / (qn1 if qn1 > 1e-300 else 1e-300)
        at0 = a0_list[t]
        at1 = a1_list[t]
        x00 = at0 * p00 * r0
        x01 = at0 * p01 * r1
        x10 = at1 * p10 * r0
        x11 = at1 * p11 * r1
        tot = x00 + x01 + x10 + x11
        if tot > 0.0:
            inv_t = 1.0 / tot
            x00 *= inv_t
            x01 *= inv_t
            x10 *= inv_t
            x11 *= inv_t
        s00 += x00
        s01 += x01
        s10 += x10
        s11 += x11
        g0 = x00 + x01
        g1 = x10 + x11
        g1_list[t] = g1

    return ll, a1_list[-1], q1, np.array(g1_list, dtype=float), s00, s01, s10, s11


def fast_em_2state(
    y: np.ndarray,
    x: np.ndarray,
    init: Tuple[float, float, float, float, float, float],
    switch_beta: bool = True,
    max_iter: int = 120,
    tol: float = 1e-7,
) -> Tuple[float, Tuple[float, float, float, float, float, float], float, float]:
    b0, b1, v0, v1, p00, p11 = init
    x2 = x * x
    xy = x * y
    prev_ll = -1e30

    for _ in range(max_iter):
        ll, filt1, pred1, g1, s00, s01, s10, s11 = fast_filter_smooth_2state(
            y, x, b0, b1, v0, v1, p00, p11, need_smoother=True
        )
        if abs(ll - prev_ll) < tol:
            prev_ll = ll
            break
        prev_ll = ll

        g0 = 1.0 - g1
        w0 = np.maximum(g0, 1e-12)
        w1 = np.maximum(g1, 1e-12)

        if switch_beta:
            b0 = float(np.dot(w0, xy) / max(float(np.dot(w0, x2)), 1e-12))
            b1 = float(np.dot(w1, xy) / max(float(np.dot(w1, x2)), 1e-12))
        else:
            b0 = b1 = 0.0

        v0 = max(float(np.dot(w0, (y - b0 * x) ** 2) / np.sum(w0)), VAR_FLOOR * 1.1)
        v1 = max(float(np.dot(w1, (y - b1 * x) ** 2) / np.sum(w1)), VAR_FLOOR * 1.1)

        p00 = min(max(s00 / max(s00 + s01, 1e-12), 1e-4), 0.9995)
        p11 = min(max(s11 / max(s10 + s11, 1e-12), 1e-4), 0.9995)

    # 状態1=低分散、状態2=高分散に整列
    if v0 > v1:
        b0, b1 = b1, b0
        v0, v1 = v1, v0
        p00, p11 = p11, p00

    ll, filt1, pred1, *_ = fast_filter_smooth_2state(y, x, b0, b1, v0, v1, p00, p11, need_smoother=False)
    return ll, (b0, b1, v0, v1, p00, p11), filt1, pred1


def fit_oos_step_2state(
    y: np.ndarray,
    x: np.ndarray,
    prev_par: Optional[Tuple[float, float, float, float, float, float]],
    switch_beta: bool = True,
    do_polish: bool = False,
) -> Tuple[Tuple[float, float, float, float, float, float], float, float]:
    if switch_beta:
        b_ols = float(np.dot(x, y) / np.dot(x, x))
    else:
        b_ols = 0.0
    v_ols = max(float(np.mean((y - b_ols * x) ** 2)), VAR_FLOOR * 2.0)

    candidates: List[Tuple[float, float, float, float, float, float]] = []
    if prev_par is not None:
        candidates.append(prev_par)
    if prev_par is None or do_polish:
        candidates.extend([
            (b_ols - 0.15 if switch_beta else 0.0, b_ols + 0.15 if switch_beta else 0.0, v_ols * 0.4, v_ols * 2.8, 0.97, 0.90),
            (b_ols + 0.20 if switch_beta else 0.0, b_ols - 0.20 if switch_beta else 0.0, v_ols * 0.35, v_ols * 3.5, 0.94, 0.80),
            (b_ols if switch_beta else 0.0, b_ols + 0.40 if switch_beta else 0.0, v_ols * 0.25, v_ols * 5.0, 0.985, 0.95),
        ])

    best_ll = -1e30
    best_par = candidates[0]
    best_filt1 = 0.2
    best_pred1 = 0.2

    for idx_c, c_init in enumerate(candidates):
        iters = 60 if (idx_c == 0 and prev_par is not None and not do_polish) else 160
        ll_c, par_c, f1_c, p1_c = fast_em_2state(y, x, c_init, switch_beta=switch_beta, max_iter=iters)
        if ll_c > best_ll:
            best_ll = ll_c
            best_par = par_c
            best_filt1 = f1_c
            best_pred1 = p1_c

    if do_polish:
        # 定常初期分布下の厳密対数尤度に対して L-BFGS-B で微調整
        b0, b1, v0, v1, p00, p11 = best_par
        logit0 = math.log(p00 / (1.0 - p00))
        logit1 = math.log(p11 / (1.0 - p11))
        lv0 = math.log(max(v0 - VAR_FLOOR, 1e-8))
        ldv = math.log(max(v1 - v0, 1e-8))
        th0 = np.array([b0, b1, lv0, ldv, logit0, logit1] if switch_beta else [lv0, ldv, logit0, logit1])

        def neg_ll_fn(th: np.ndarray) -> float:
            if switch_beta:
                bb0, bb1 = float(th[0]), float(th[1])
                vv0 = VAR_FLOOR + math.exp(min(max(float(th[2]), -25.0), 8.0))
                vv1 = vv0 + math.exp(min(max(float(th[3]), -25.0), 8.0))
                pp00 = 1.0 / (1.0 + math.exp(-min(max(float(th[4]), -12.0), 12.0)))
                pp11 = 1.0 / (1.0 + math.exp(-min(max(float(th[5]), -12.0), 12.0)))
            else:
                bb0 = bb1 = 0.0
                vv0 = VAR_FLOOR + math.exp(min(max(float(th[0]), -25.0), 8.0))
                vv1 = vv0 + math.exp(min(max(float(th[1]), -25.0), 8.0))
                pp00 = 1.0 / (1.0 + math.exp(-min(max(float(th[2]), -12.0), 12.0)))
                pp11 = 1.0 / (1.0 + math.exp(-min(max(float(th[3]), -12.0), 12.0)))
            ll_v, *_ = fast_filter_smooth_2state(y, x, bb0, bb1, vv0, vv1, pp00, pp11, need_smoother=False)
            return -ll_v

        opt = optimize.minimize(neg_ll_fn, th0, method="L-BFGS-B", options={"maxiter": 150, "ftol": 1e-10})
        if math.isfinite(opt.fun) and -opt.fun > best_ll:
            th = opt.x
            if switch_beta:
                bb0, bb1 = float(th[0]), float(th[1])
                vv0 = VAR_FLOOR + math.exp(min(max(float(th[2]), -25.0), 8.0))
                vv1 = vv0 + math.exp(min(max(float(th[3]), -25.0), 8.0))
                pp00 = 1.0 / (1.0 + math.exp(-min(max(float(th[4]), -12.0), 12.0)))
                pp11 = 1.0 / (1.0 + math.exp(-min(max(float(th[5]), -12.0), 12.0)))
            else:
                bb0 = bb1 = 0.0
                vv0 = VAR_FLOOR + math.exp(min(max(float(th[0]), -25.0), 8.0))
                vv1 = vv0 + math.exp(min(max(float(th[1]), -25.0), 8.0))
                pp00 = 1.0 / (1.0 + math.exp(-min(max(float(th[2]), -12.0), 12.0)))
                pp11 = 1.0 / (1.0 + math.exp(-min(max(float(th[3]), -12.0), 12.0)))
            _, best_filt1, best_pred1, *_ = fast_filter_smooth_2state(
                y, x, bb0, bb1, vv0, vv1, pp00, pp11, need_smoother=False
            )
            best_par = (bb0, bb1, vv0, vv1, pp00, pp11)

    return best_par, best_filt1, best_pred1


def compute_strategy_metrics(monthly_ret: np.ndarray, target_ann_vol: float = 0.20) -> Dict[str, float]:
    n = len(monthly_ret)
    ann_ret_arith = float(np.mean(monthly_ret) * 12.0)
    ann_vol = float(np.std(monthly_ret, ddof=1) * math.sqrt(12.0))
    sharpe = ann_ret_arith / ann_vol if ann_vol > 1e-12 else np.nan

    wealth = np.cumprod(1.0 + np.maximum(monthly_ret, -0.95))
    cagr = float(wealth[-1] ** (12.0 / n) - 1.0)
    peak = np.maximum.accumulate(np.insert(wealth, 0, 1.0))[1:]
    dd = wealth / peak - 1.0
    max_dd = float(np.min(dd))

    q05 = float(np.quantile(monthly_ret, 0.05))
    tail = monthly_ret[monthly_ret <= q05]
    cvar05_m = float(np.mean(tail)) if len(tail) > 0 else q05

    s_series = pd.Series(monthly_ret)
    roll12_vol = s_series.rolling(12).std(ddof=1).dropna().to_numpy() * math.sqrt(12.0)
    vol_target_rmse = float(np.sqrt(np.mean((roll12_vol - target_ann_vol) ** 2)))

    return {
        "n_months": int(n),
        "ann_ret_pct": ann_ret_arith * 100.0,
        "cagr_pct": cagr * 100.0,
        "ann_vol_pct": ann_vol * 100.0,
        "sharpe": sharpe,
        "max_dd_pct": max_dd * 100.0,
        "cvar05_monthly_pct": cvar05_m * 100.0,
        "vol_target_rmse_pct": vol_target_rmse * 100.0,
    }


def run_walk_forward_for_stock(
    spec: StockSpec, df: pd.DataFrame
) -> Tuple[pd.DataFrame, List[Dict[str, object]], List[Dict[str, object]]]:
    code = spec.code
    y = df["z_i"].to_numpy()
    x = df["z_m"].to_numpy()
    dates = df["date"].to_numpy()
    N = len(y)
    t0 = OOS_START_IDX[code]

    full_ms2 = fit_ms_capm(y, x, n_states=2, switch_beta=True, switch_var=True, include_alpha=False, n_em_starts=24)

    prev_capm_par = None
    prev_univ_par = None
    records: List[Dict[str, object]] = []

    for t in range(t0, N):
        y_hist = y[:t]
        x_hist = x[:t]
        do_pol = (t == t0) or ((t - t0) % 12 == 0)

        # 1. Expanding OLS
        b_exp = float(np.dot(x_hist, y_hist) / np.dot(x_hist, x_hist))
        sd_exp = float(np.std(y_hist - b_exp * x_hist, ddof=1))
        tot_sd_exp = float(np.std(y_hist, ddof=1))

        # 2. Rolling 36m OLS
        y_36, x_36 = y[t - 36: t], x[t - 36: t]
        b_r36 = float(np.dot(x_36, y_36) / np.dot(x_36, x_36))
        sd_r36 = float(np.std(y_36 - b_r36 * x_36, ddof=1))
        tot_sd_r36 = float(np.std(y_36, ddof=1))

        # 3. Rolling 12m OLS
        y_12, x_12 = y[t - 12: t], x[t - 12: t]
        b_r12 = float(np.dot(x_12, y_12) / np.dot(x_12, x_12))
        sd_r12 = float(np.std(y_12 - b_r12 * x_12, ddof=1))
        tot_sd_r12 = float(np.std(y_12, ddof=1))

        # 4. Walk-Forward OOS MS-CAPM (J=2)
        prev_capm_par, filt1_prev, pred1_t = fit_oos_step_2state(
            y_hist, x_hist, prev_capm_par, switch_beta=True, do_polish=do_pol
        )
        b0_m, b1_m, v0_m, v1_m, _, _ = prev_capm_par
        pred0_t = 1.0 - pred1_t
        b_oos_ms = pred0_t * b0_m + pred1_t * b1_m
        var_oos_ms = pred0_t * v0_m + pred1_t * v1_m
        sd_oos_ms = math.sqrt(var_oos_ms)

        # 5. Walk-Forward OOS Univariate MS-Vol (総超過リターン y_i のボラティリティ予測)
        r_centered = y_hist - float(np.mean(y_hist))
        prev_univ_par, _, pred1_u = fit_oos_step_2state(
            r_centered, np.zeros_like(r_centered), prev_univ_par, switch_beta=False, do_polish=do_pol
        )
        _, _, vu0, vu1, _, _ = prev_univ_par
        tot_sd_oos_ms = math.sqrt((1.0 - pred1_u) * vu0 + pred1_u * vu1)

        yt, xt = float(y[t]), float(x[t])

        ll_exp = float(stats.norm.logpdf(yt, loc=b_exp * xt, scale=sd_exp))
        ll_r36 = float(stats.norm.logpdf(yt, loc=b_r36 * xt, scale=sd_r36))
        ll_r12 = float(stats.norm.logpdf(yt, loc=b_r12 * xt, scale=sd_r12))
        dens_ms = pred0_t * stats.norm.pdf(yt, loc=b0_m * xt, scale=math.sqrt(v0_m)) + \
                  pred1_t * stats.norm.pdf(yt, loc=b1_m * xt, scale=math.sqrt(v1_m))
        ll_ms = math.log(max(float(dens_ms), 1e-300))

        var99_exp = int((yt - b_exp * xt) < -2.3263 * sd_exp)
        var99_r36 = int((yt - b_r36 * xt) < -2.3263 * sd_r36)
        var99_r12 = int((yt - b_r12 * xt) < -2.3263 * sd_r12)

        lo_q, hi_q = -1.5, 0.5
        s0_m, s1_m = math.sqrt(v0_m), math.sqrt(v1_m)
        for _ in range(32):
            mid_q = 0.5 * (lo_q + hi_q)
            cdf_m = pred0_t * stats.norm.cdf(mid_q, loc=b0_m * xt, scale=s0_m) + \
                    pred1_t * stats.norm.cdf(mid_q, loc=b1_m * xt, scale=s1_m)
            if cdf_m < 0.01:
                lo_q = mid_q
            else:
                hi_q = mid_q
        var99_ms = int(yt < 0.5 * (lo_q + hi_q))

        records.append({
            "date": pd.Timestamp(dates[t]),
            "y": yt,
            "x": xt,
            "b_exp": b_exp, "sd_exp": sd_exp, "tot_sd_exp": tot_sd_exp,
            "b_r36": b_r36, "sd_r36": sd_r36, "tot_sd_r36": tot_sd_r36,
            "b_r12": b_r12, "sd_r12": sd_r12, "tot_sd_r12": tot_sd_r12,
            "b_ms": b_oos_ms, "sd_ms": sd_oos_ms, "tot_sd_ms": tot_sd_oos_ms,
            "oos_prob_high_pred": float(pred1_t),
            "oos_prob_high_prev_filt": float(filt1_prev),
            "full_prob_high_pred": float(full_ms2.prior_prob[t, 1]),
            "full_sd_pred": math.sqrt(float(full_ms2.prior_prob[t] @ full_ms2.var)),
            "ll_exp": ll_exp, "ll_r36": ll_r36, "ll_r12": ll_r12, "ll_ms": ll_ms,
            "var99_exp": var99_exp, "var99_r36": var99_r36, "var99_r12": var99_r12, "var99_ms": var99_ms,
        })

    oos_df = pd.DataFrame(records)

    risk_rows: List[Dict[str, object]] = []
    for key, label, b_col, s_col, ll_col, v99_col in [
        ("Exp_OLS", "拡大窓OLS（全過去平均）", "b_exp", "sd_exp", "ll_exp", "var99_exp"),
        ("Roll_36m", "36ヶ月ローリング窓", "b_r36", "sd_r36", "ll_r36", "var99_r36"),
        ("Roll_12m", "12ヶ月ローリング窓", "b_r12", "sd_r12", "ll_r12", "var99_r12"),
        ("OOS_MS2", "逐次再推定 2状態MS-CAPM", "b_ms", "sd_ms", "ll_ms", "var99_ms"),
    ]:
        e_arr = oos_df["y"].to_numpy() - oos_df[b_col].to_numpy() * oos_df["x"].to_numpy()
        s_arr = oos_df[s_col].to_numpy()
        qlike = float(np.mean(np.log(s_arr ** 2) + (e_arr ** 2) / (s_arr ** 2)))
        sum_ll = float(oos_df[ll_col].sum())
        v99_rate = float(oos_df[v99_col].mean() * 100.0)
        std_e = e_arr / s_arr
        ex_kurt = float(stats.kurtosis(std_e, fisher=True, bias=False))

        # リーマン後の平穏期 (2009-07〜2011-09) における予測標準偏差の平均 vs 実現残差標準偏差（ゴースト効果指標）
        g_mask = (oos_df["date"] >= pd.Timestamp("2009-07-01")) & (oos_df["date"] <= pd.Timestamp("2011-09-30"))
        pred_sd_post_gfc = float(np.mean(s_arr[g_mask]) * 100.0)
        real_sd_post_gfc = float(np.std(e_arr[g_mask], ddof=1) * 100.0)

        risk_rows.append({
            "stock": code,
            "n_oos": len(oos_df),
            "method_key": key,
            "method_label": label,
            "oos_sum_loglik": sum_ll,
            "qlike_loss": qlike,
            "var99_breach_pct": v99_rate,
            "std_resid_sd": float(np.std(std_e, ddof=1)),
            "std_resid_ex_kurt": ex_kurt,
            "post_gfc_pred_sd_pct": pred_sd_post_gfc,
            "post_gfc_real_sd_pct": real_sd_post_gfc,
        })

    target_ann = 0.20
    target_m = target_ann / math.sqrt(12.0)
    w_cap = 2.0

    oos_df["w_bh"] = 1.0
    oos_df["w_r36"] = np.clip(target_m / oos_df["tot_sd_r36"], 0.0, w_cap)
    oos_df["w_r12"] = np.clip(target_m / oos_df["tot_sd_r12"], 0.0, w_cap)
    oos_df["w_ms"] = np.clip(target_m / oos_df["tot_sd_ms"], 0.0, w_cap)

    strat_rows: List[Dict[str, object]] = []
    for skey, slabel, w_col in [
        ("BuyHold", "単純保有（Buy & Hold, w=1）", "w_bh"),
        ("VolTgt_R36", "ボラティリティ目標（36ヶ月窓）", "w_r36"),
        ("VolTgt_R12", "ボラティリティ目標（12ヶ月窓）", "w_r12"),
        ("VolTgt_MS2", "ボラティリティ目標（逐次MS 2状態）", "w_ms"),
    ]:
        ret_s = (oos_df[w_col] * oos_df["y"]).to_numpy()
        oos_df[f"ret_{skey}"] = ret_s
        m_dict = compute_strategy_metrics(ret_s, target_ann_vol=target_ann)
        rec_mask = (oos_df["date"] >= pd.Timestamp("2009-04-01")) & (oos_df["date"] <= pd.Timestamp("2011-09-30"))
        avg_w_rec = float(oos_df.loc[rec_mask, w_col].mean()) if rec_mask.any() else np.nan
        cum_ret_rec = float((np.prod(1.0 + ret_s[rec_mask]) - 1.0) * 100.0) if rec_mask.any() else np.nan

        strat_rows.append({
            "stock": code,
            "strategy_key": skey,
            "strategy_label": slabel,
            **m_dict,
            "avg_weight_2009_2011": avg_w_rec,
            "cum_ret_2009_2011_pct": cum_ret_rec,
        })

    return oos_df, risk_rows, strat_rows


def plot_oos_figures(oos_map: Dict[str, pd.DataFrame]) -> Tuple[Path, Path]:
    fig1, axes1 = plt.subplots(3, 1, figsize=(11.4, 9.5), constrained_layout=True)
    for idx, spec in enumerate(STOCK_SPECS):
        ax = axes1[idx]
        df_o = oos_map[spec.code]
        sub = df_o[df_o["date"] >= pd.Timestamp("2004-06-01")].copy()
        dates = sub["date"]

        abs_e = np.abs(sub["y"] - sub["b_ms"] * sub["x"]) * 100.0
        max_curve = float(max(
            np.max(sub["sd_r36"] * 100.0),
            np.max(sub["sd_r12"] * 100.0),
            np.max(sub["sd_ms"] * 100.0),
            np.max(sub["full_sd_pred"] * 100.0),
        ))
        y_lim_top = max_curve * 1.38

        ax.bar(
            dates,
            np.minimum(abs_e, y_lim_top * 0.96),
            width=22,
            color="#cbd5e1",
            alpha=0.35,
            label="実現残差 $|e_{i,t}|$ (%, 背景)",
            zorder=1,
        )

        ax.plot(dates, sub["sd_r36"] * 100.0, color="#dc2626", linestyle="--", linewidth=1.65,
                label="36ヶ月ローリング窓（バックミラー効果：3年引きずり）", zorder=3)
        ax.plot(dates, sub["sd_r12"] * 100.0, color="#d97706", linestyle=":", linewidth=1.35,
                label="12ヶ月ローリング窓（1年引きずり・ノイズ過敏）", zorder=2)
        ax.plot(dates, sub["sd_ms"] * 100.0, color=spec.color, linewidth=2.0,
                label="逐次再推定 2状態MS-CAPM $\\hat{\\sigma}_{t|t-1}$（完全OOS）", zorder=5)
        ax.plot(dates, sub["full_sd_pred"] * 100.0, color="#111827", linestyle="-.", linewidth=1.05, alpha=0.70,
                label="（参考）全期間推定MS-CAPM $\\hat{\\sigma}_{t|t-1}$", zorder=4)

        ax.axvspan(pd.Timestamp("2009-07-01"), pd.Timestamp("2011-09-30"), color="#fef3c7", alpha=0.52, zorder=0)
        if idx == 0:
            ax.text(
                pd.Timestamp("2010-08-15"),
                y_lim_top * 0.80,
                "リーマン後の平穏回復期\n（36ヶ月窓が高止まりし2011年秋に急落＝ゴースト効果）",
                fontsize=7.6,
                color="#92400e",
                ha="center",
                va="top",
                bbox=dict(boxstyle="round,pad=0.20", facecolor="#fffbeb", edgecolor="#f59e0b", alpha=0.93),
                zorder=6,
            )
        elif idx == 1:
            ax.text(
                pd.Timestamp("2014-01-01"),
                y_lim_top * 0.78,
                "2009–11年：36ヶ月窓が8.5%に高止まり\n（実現残差SD 5.9%に対し過大誤認）",
                fontsize=7.5,
                color="#92400e",
                ha="center",
                va="top",
                bbox=dict(boxstyle="round,pad=0.20", facecolor="#fffbeb", edgecolor="#f59e0b", alpha=0.93),
                zorder=6,
            )
        elif idx == 2:
            ax.text(
                pd.Timestamp("2015-06-01"),
                y_lim_top * 0.76,
                "1998–2001年ドットコム期の記憶により\n逐次MSは2011年半ばまで高リスク予測を維持",
                fontsize=7.5,
                color="#9a3412",
                ha="center",
                va="top",
                bbox=dict(boxstyle="round,pad=0.20", facecolor="#fff7ed", edgecolor="#ea580c", alpha=0.93),
                zorder=6,
            )

        ax.set_ylim(0.0, y_lim_top)
        ax.set_ylabel("予測残差標準偏差 (%)")
        ax.set_title(f"{spec.label_jp}：ウォークフォワード1期先リスク予測（2004〜2021年）", fontweight="bold", fontsize=9.8)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.legend(loc="upper left", ncol=3, fontsize=7.5, framealpha=0.93, edgecolor="#cbd2d9")

    axes1[-1].set_xlabel("年（月次ウォークフォワード予測）")
    p1 = OUT_DIR / "fig_oos1_rearview_vs_ms.png"
    fig1.savefig(p1)
    fig1.savefig(OUT_DIR / "fig_oos1_rearview_vs_ms.pdf")
    plt.close(fig1)

    fig2, axes2 = plt.subplots(3, 2, figsize=(12.2, 9.4), constrained_layout=True)
    for idx, spec in enumerate(STOCK_SPECS):
        df_o = oos_map[spec.code]
        sub = df_o[df_o["date"] >= pd.Timestamp("2004-06-01")].copy()
        dates = sub["date"]

        ax_w = axes2[idx, 0]
        ax_w.axvspan(pd.Timestamp("2009-04-01"), pd.Timestamp("2011-09-30"), color="#fef3c7", alpha=0.50, zorder=0)
        ax_w.axhline(1.0, color="#64748b", linestyle=":", linewidth=0.9)
        ax_w.plot(dates, sub["w_r36"], color="#dc2626", linestyle="--", linewidth=1.45, label="36ヶ月窓 ウェイト $w_t$")
        ax_w.plot(dates, sub["w_r12"], color="#d97706", linestyle=":", linewidth=1.25, label="12ヶ月窓 ウェイト $w_t$")
        ax_w.plot(dates, sub["w_ms"], color=spec.color, linewidth=1.85, label="逐次MS（2状態）ウェイト $w_t$")
        if idx == 0:
            ax_w.text(
                pd.Timestamp("2009-12-01"),
                2.22,
                "2005–07年：平穏期の過信による\n危機直前の過剰レバレッジ",
                fontsize=7.4,
                color="#991b1b",
                ha="left",
                va="top",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#fef2f2", edgecolor="#f87171", alpha=0.92),
                zorder=6,
            )
        ax_w.set_ylim(0.0, 2.42)
        ax_w.set_ylabel("株式配分比率 $w_t$")
        ax_w.set_title(f"{spec.short_jp}：ボラティリティ目標(20%)の投資比率 $w_t$", fontweight="bold", fontsize=9.6)
        ax_w.xaxis.set_major_locator(mdates.YearLocator(3))
        ax_w.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax_w.legend(loc="upper right", fontsize=7.5, framealpha=0.92, edgecolor="#cbd2d9")
        if idx == 2:
            ax_w.set_xlabel("年")

        ax_c = axes2[idx, 1]
        for col, lbl, clr, ls, lw in [
            ("ret_BuyHold", "単純保有 (w=1)", "#64748b", "-.", 1.15),
            ("ret_VolTgt_R36", "36ヶ月窓 ボラ目標", "#dc2626", "--", 1.45),
            ("ret_VolTgt_R12", "12ヶ月窓 ボラ目標", "#d97706", ":", 1.3),
            ("ret_VolTgt_MS2", "逐次MS(2状態) ボラ目標", spec.color, "-", 1.9),
        ]:
            w_curve = np.cumprod(1.0 + sub[col].to_numpy())
            ax_c.plot(dates, w_curve, color=clr, linestyle=ls, linewidth=lw, label=f"{lbl} (終値 {w_curve[-1]:.2f}倍)")
        ax_c.set_yscale("log")
        ax_c.set_ylabel("累積超過リターン指数（対数軸）")
        ax_c.set_title(f"{spec.short_jp}：OOS累積パフォーマンス比較（2004/06=1.0）", fontweight="bold", fontsize=9.6)
        ax_c.xaxis.set_major_locator(mdates.YearLocator(3))
        ax_c.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax_c.legend(loc="upper left" if spec.code == "AMZN" else "lower left", fontsize=7.4, framealpha=0.92, edgecolor="#cbd2d9")
        if idx == 2:
            ax_c.set_xlabel("年")

    p2 = OUT_DIR / "fig_oos2_voltarget_performance.png"
    fig2.savefig(p2)
    fig2.savefig(OUT_DIR / "fig_oos2_voltarget_performance.pdf")
    plt.close(fig2)
    return p1, p2


def main() -> None:
    t_start = time.perf_counter()
    configure_japanese_font()
    datasets = load_all_stocks()

    all_risk: List[Dict[str, object]] = []
    all_strat: List[Dict[str, object]] = []
    oos_map: Dict[str, pd.DataFrame] = {}

    for spec in STOCK_SPECS:
        t_s = time.perf_counter()
        oos_df, r_rows, s_rows = run_walk_forward_for_stock(spec, datasets[spec.code])
        elapsed = time.perf_counter() - t_s
        print(f"[Step 5 OOS] {spec.code}/{spec.market_code} finished in {elapsed:.2f}s (N_oos={len(oos_df)})")
        oos_df.to_csv(OUT_DIR / f"step5_oos_series_{spec.code}.csv", index=False)
        oos_map[spec.code] = oos_df
        all_risk.extend(r_rows)
        all_strat.extend(s_rows)

        for r in r_rows:
            print(
                f"  Risk  [{r['method_key']:8s}] OOS_logL={r['oos_sum_loglik']:7.2f}, "
                f"QLIKE={r['qlike_loss']:7.3f}, VaR99={r['var99_breach_pct']:4.2f}%, "
                f"PostGFC_PredSD={r['post_gfc_pred_sd_pct']:4.2f}% (Real={r['post_gfc_real_sd_pct']:4.2f}%)"
            )
        for s in s_rows:
            print(
                f"  Strat [{s['strategy_key']:10s}] AnnRet={s['ann_ret_pct']:+5.2f}%, Vol={s['ann_vol_pct']:5.2f}%, "
                f"Sharpe={s['sharpe']:+5.3f}, MaxDD={s['max_dd_pct']:6.2f}%, "
                f"VolRMSE={s['vol_target_rmse_pct']:4.2f}%, 09-11Ret={s['cum_ret_2009_2011_pct']:+6.1f}% (w={s['avg_weight_2009_2011']:.2f})"
            )

    pd.DataFrame(all_risk).to_csv(OUT_DIR / "step5_oos_risk_summary.csv", index=False)
    pd.DataFrame(all_strat).to_csv(OUT_DIR / "step5_oos_strategy_summary.csv", index=False)

    p1, p2 = plot_oos_figures(oos_map)
    print(f"[Step 5 OOS] Total elapsed: {time.perf_counter() - t_start:.2f}s | Figures: {p1.name}, {p2.name}")


def replot_from_saved() -> None:
    configure_japanese_font()
    oos_map: Dict[str, pd.DataFrame] = {}
    for spec in STOCK_SPECS:
        df_o = pd.read_csv(OUT_DIR / f"step5_oos_series_{spec.code}.csv")
        df_o["date"] = pd.to_datetime(df_o["date"])
        oos_map[spec.code] = df_o
    p1, p2 = plot_oos_figures(oos_map)
    print(f"[Step 5 OOS] Re-plotted: {p1.name}, {p2.name}")


if __name__ == "__main__":
    import sys
    if "--replot" in sys.argv:
        replot_from_saved()
    else:
        main()
