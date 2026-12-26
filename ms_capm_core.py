#!/usr/bin/env python3
"""
数量ファイナンス特論Ⅰ「証券投資：理論と実践」第6回課題
マルコフ・スイッチングCAPM（MS-CAPM）共通コアモジュール

講義第6回・第7回の定式化に厳密に準拠し、以下を実装する：
1. 月次超過リターン系列の作成（第5回課題と完全同一の前処理）
2. 一般 J 状態マルコフ・スイッチング回帰（βのみ変化 / 分散のみ変化 / 両方変化 / 切片有無）
3. 定常分布 π* の厳密計算、Hamiltonフィルター（前向き再帰）、1期先予測、Kim (1994) 平滑化（後ろ向き再帰）
4. EMアルゴリズム（多初期値探索）＋準ニュートン法（L-BFGS-B）による大域的最尤推定（Global MLE）
5. 混合正規予測分布に基づく一般化標準化予測誤差（Rosenblatt PIT残差）および診断検定統計量
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_qf6")

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, special, stats


# ==============================================================================
# 0. パス・フォント・共通銘柄設定
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "output_py"
OUT_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class StockSpec:
    code: str
    label_jp: str
    short_jp: str
    stock_csv: str
    market_code: str
    market_name: str
    market_csv: str
    color: str


STOCK_SPECS: List[StockSpec] = [
    StockSpec(
        "GE",
        "GE（ゼネラル・エレクトリック）／S&P 500",
        "GE／SPX",
        "GE_mret.csv",
        "SPX",
        "S&P 500",
        "SPX_mret.csv",
        "#1f5a96",
    ),
    StockSpec(
        "GS",
        "GS（ゴールドマン・サックス）／S&P 500",
        "GS／SPX",
        "GS_mret.csv",
        "SPX",
        "S&P 500",
        "SPX_mret.csv",
        "#1b7837",
    ),
    StockSpec(
        "AMZN",
        "AMZN（アマゾン）／NASDAQ総合",
        "AMZN／IXIC",
        "AMZN_mret.csv",
        "IXIC",
        "NASDAQ総合",
        "IXIC_mret.csv",
        "#c44e1a",
    ),
]

MAJOR_EVENTS: List[Tuple[str, str]] = [
    ("1987-10-01", "ブラックマンデー"),
    ("2000-03-01", "ITバブル頂点"),
    ("2008-09-01", "リーマンショック"),
    ("2020-03-01", "コロナショック"),
]


def configure_japanese_font() -> str:
    """macOS環境で利用可能な日本語フォントを自動選択してMatplotlibに設定する。"""
    candidates = [
        "Hiragino Sans",
        "Hiragino Maru Gothic Pro",
        "Hiragino Mincho ProN",
        "YuGothic",
        "Yu Gothic",
        "AppleGothic",
        "Arial Unicode MS",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    chosen = next((c for c in candidates if c in available), "sans-serif")
    plt.rcParams.update({
        "font.family": chosen,
        "axes.unicode_minus": False,
        "figure.dpi": 150,
        "savefig.dpi": 220,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.5,
    })
    return chosen


def prepare_excess_returns(
    stock_csv: Path,
    market_csv: Path,
    rf_csv: Path,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """年率FF金利を (1 + r_f)^(1/12) - 1 で月次化し、月次超過リターン z_i, z_m を作成する。

    配布CSVでは、GSの2021年10月が2行あり、2021年5月は個別株（5/28）と SPX（5/31）で
    日付が異なる。このため重複を除き、日付ではなく年月で結合する（第5回と同じ処理）。
    """
    rf = pd.read_csv(rf_csv)
    ri = pd.read_csv(stock_csv)
    rm = pd.read_csv(market_csv)

    rf_df = pd.DataFrame({"date": pd.to_datetime(rf.iloc[:, 0]), "rf_ann": rf.iloc[:, 1].astype(float)})
    ri_df = pd.DataFrame({"date": pd.to_datetime(ri.iloc[:, 0]), "ret_i": ri.iloc[:, 1].astype(float)})
    rm_df = pd.DataFrame({"date": pd.to_datetime(rm.iloc[:, 0]), "ret_m": rm.iloc[:, 1].astype(float)})

    ri_df["month"] = ri_df["date"].dt.to_period("M")
    rm_df["month"] = rm_df["date"].dt.to_period("M")
    ri_df = ri_df.drop_duplicates("month")
    rm_df = rm_df.drop_duplicates("month").drop(columns="date")
    df = ri_df.merge(rm_df, on="month").merge(rf_df, on="date").drop(columns="month")
    df = df.sort_values("date").reset_index(drop=True)
    if end_date is not None:
        df = df[df["date"] <= pd.to_datetime(end_date)].reset_index(drop=True)

    df["rf_monthly"] = (1.0 + df["rf_ann"]) ** (1.0 / 12.0) - 1.0
    df["z_i"] = df["ret_i"] - df["rf_monthly"]
    df["z_m"] = df["ret_m"] - df["rf_monthly"]
    return df


def load_all_stocks() -> Dict[str, pd.DataFrame]:
    rf_csv = DATA_DIR / "US_FF_rate.csv"
    out: Dict[str, pd.DataFrame] = {}
    for spec in STOCK_SPECS:
        out[spec.code] = prepare_excess_returns(
            DATA_DIR / spec.stock_csv,
            DATA_DIR / spec.market_csv,
            rf_csv,
        )
    return out


# ==============================================================================
# 1. 定常分布・Hamiltonフィルター・Kim平滑化
# ==============================================================================
VAR_FLOOR = 1e-6  # 1点集中による混合正規の退化（発散）を防ぐ最小分散下限（月次SD 0.1%相当）


def compute_stationary_dist(P: np.ndarray) -> np.ndarray:
    """
    行確率行列 P (行和=1) に対し π* P = π*, sum(π*) = 1 を満たす定常分布 π* を求める。
    講義第6回第13部（スライドp.28-29）の連立方程式 (P^T - I) v = 0, 1^T v = 1 に準拠。
    """
    J = P.shape[0]
    if J == 1:
        return np.array([1.0])
    if J == 2:
        denom = 2.0 - P[0, 0] - P[1, 1]
        if denom <= 1e-14:
            return np.array([0.5, 0.5])
        pi0 = (1.0 - P[1, 1]) / denom
        pi = np.array([pi0, 1.0 - pi0])
        pi = np.clip(pi, 1e-15, 1.0)
        return pi / pi.sum()

    A = np.vstack([(P.T - np.eye(J))[:-1, :], np.ones((1, J))])
    b = np.zeros(J)
    b[-1] = 1.0
    try:
        v = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        v, *_ = np.linalg.lstsq(A, b, rcond=None)
    v = np.clip(v, 1e-15, None)
    return v / v.sum()


@dataclass
class MSCAPMResult:
    n_states: int
    switch_beta: bool
    switch_var: bool
    include_alpha: bool
    alpha: np.ndarray          # shape (J,)
    beta: np.ndarray           # shape (J,)
    var: np.ndarray            # shape (J,)
    sd: np.ndarray             # shape (J,)
    P: np.ndarray              # shape (J, J), row-stochastic
    stationary: np.ndarray     # shape (J,)
    expected_duration: np.ndarray  # shape (J,), 1 / (1 - p_jj)
    loglik: float
    n_params: int
    n_obs: int
    aic: float
    bic: float
    prior_prob: np.ndarray     # shape (T, J): Pr(I_t = j | F_{t-1})
    filtered_prob: np.ndarray  # shape (T, J): Pr(I_t = j | F_t)
    next_pred_prob: np.ndarray # shape (T, J): Pr(I_{t+1} = j | F_t)
    smoothed_prob: np.ndarray  # shape (T, J): Pr(I_t = j | F_T)
    log_c: np.ndarray          # shape (T,): log f(y_t | F_{t-1})
    beta_filtered: np.ndarray  # shape (T,): sum_j Pr(I_t=j|F_t) * beta_j
    beta_predicted: np.ndarray # shape (T,): sum_j Pr(I_t=j|F_{t-1}) * beta_j
    beta_smoothed: np.ndarray  # shape (T,): sum_j Pr(I_t=j|F_T) * beta_j
    pit_u: np.ndarray          # shape (T,): F(y_t | F_{t-1})
    pit_z: np.ndarray          # shape (T,): Phi^{-1}(u_t) 一般化標準化予測誤差
    std_innov: np.ndarray      # shape (T,): (y_t - E[y_t|F_{t-1}]) / sqrt(Var(y_t|F_{t-1}))
    converged: bool


def hamilton_filter_and_kim_smoother(
    y: np.ndarray,
    x: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    var: np.ndarray,
    P: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Hamiltonフィルター（前向き再帰）とKim (1994) スムーザー（後ろ向き再帰）を実行する。

    Returns
    -------
    loglik : float
    prior_prob : (T, J) Pr(I_t = j | F_{t-1})
    filtered_prob : (T, J) Pr(I_t = j | F_t)
    next_pred_prob : (T, J) Pr(I_{t+1} = j | F_t)
    smoothed_prob : (T, J) Pr(I_t = j | F_T)
    xi_joint : (T-1, J, J) Pr(I_{t-1} = i, I_t = j | F_T) for t=2..T
    log_c : (T,) 各時点の周辺対数密度
    """
    T = len(y)
    J = len(beta)
    sd = np.sqrt(np.maximum(var, 1e-15))

    # 全時点×全状態の条件付き対数正規密度 (T, J)
    mean_mat = alpha[None, :] + np.outer(x, beta)  # (T, J)
    resid_mat = y[:, None] - mean_mat
    log_f = -0.5 * np.log(2.0 * math.pi * (sd[None, :] ** 2)) - 0.5 * (resid_mat / sd[None, :]) ** 2

    pi_init = compute_stationary_dist(P)
    prior_prob = np.empty((T, J), dtype=float)
    filtered_prob = np.empty((T, J), dtype=float)
    next_pred_prob = np.empty((T, J), dtype=float)
    log_c = np.empty(T, dtype=float)

    prob_pred = pi_init.copy()
    loglik = 0.0

    for t in range(T):
        prior_prob[t] = prob_pred
        log_joint = np.log(np.maximum(prob_pred, 1e-300)) + log_f[t]
        m = float(np.max(log_joint))
        if not math.isfinite(m):
            return -np.inf, prior_prob, filtered_prob, next_pred_prob, filtered_prob, np.zeros((max(T - 1, 1), J, J)), log_c
        lc = m + math.log(float(np.sum(np.exp(log_joint - m))))
        log_c[t] = lc
        loglik += lc
        filt = np.exp(log_joint - lc)
        filt_sum = float(np.sum(filt))
        if filt_sum <= 0.0 or not math.isfinite(filt_sum):
            return -np.inf, prior_prob, filtered_prob, next_pred_prob, filtered_prob, np.zeros((max(T - 1, 1), J, J)), log_c
        filt /= filt_sum
        filtered_prob[t] = filt
        prob_pred = filt @ P
        prob_pred = np.clip(prob_pred, 1e-300, 1.0)
        prob_pred /= prob_pred.sum()
        next_pred_prob[t] = prob_pred

    # Kim (1994) Smoother: 終端 T から t = T-1, ..., 1 へ後ろ向き再帰
    smoothed_prob = np.empty((T, J), dtype=float)
    xi_joint = np.empty((max(T - 1, 1), J, J), dtype=float)
    smoothed_prob[T - 1] = filtered_prob[T - 1]

    for t in range(T - 2, -1, -1):
        denom = np.maximum(prior_prob[t + 1], 1e-300)  # q_{t+1|t}(j)
        ratio = smoothed_prob[t + 1] / denom          # gamma_{t+1}(j) / q_{t+1|t}(j)
        # xi_{t+1, i, j} = alpha_{t|t}(i) * P_{i,j} * gamma_{t+1}(j) / q_{t+1|t}(j)
        xi_t = filtered_prob[t][:, None] * P * ratio[None, :]
        xi_sum = float(np.sum(xi_t))
        if xi_sum > 0.0 and math.isfinite(xi_sum):
            xi_t /= xi_sum
        xi_joint[t] = xi_t
        gamma_t = np.sum(xi_t, axis=1)
        gamma_t = np.clip(gamma_t, 1e-300, 1.0)
        gamma_t /= gamma_t.sum()
        smoothed_prob[t] = gamma_t

    return loglik, prior_prob, filtered_prob, next_pred_prob, smoothed_prob, xi_joint, log_c


# ==============================================================================
# 2. パラメータ変換・EMアルゴリズム・大域的最尤推定
# ==============================================================================
def count_ms_params(J: int, switch_beta: bool, switch_var: bool, include_alpha: bool) -> int:
    if J == 1:
        return (1 if include_alpha else 0) + 1 + 1
    n_alpha = (J if (include_alpha and switch_beta) else (1 if include_alpha else 0))
    n_beta = J if switch_beta else 1
    n_var = J if switch_var else 1
    n_trans = J * (J - 1)
    return n_alpha + n_beta + n_var + n_trans


def canonical_order_params(
    alpha: np.ndarray,
    beta: np.ndarray,
    var: np.ndarray,
    P: np.ndarray,
    switch_var: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    ラベルスイッチングを防ぐため状態番号を一意に整列する：
    - switch_var=True のとき：残差分散が小さい順（状態1=低ボラティリティ, ..., 状態J=高ボラティリティ）
    - switch_var=False のとき：βが小さい順（状態1=低β, ..., 状態J=高β）
    """
    J = len(beta)
    if J == 1:
        return alpha.copy(), beta.copy(), var.copy(), P.copy()
    if switch_var:
        order = np.argsort(var)
    else:
        order = np.argsort(beta)
    return alpha[order], beta[order], var[order], P[np.ix_(order, order)]


def pack_theta(
    alpha: np.ndarray,
    beta: np.ndarray,
    var: np.ndarray,
    P: np.ndarray,
    switch_beta: bool,
    switch_var: bool,
    include_alpha: bool,
) -> np.ndarray:
    """制約付きパラメータを無制約ベクトル theta に変換する。"""
    J = len(beta)
    alpha, beta, var, P = canonical_order_params(alpha, beta, var, P, switch_var)
    parts: List[np.ndarray] = []

    if include_alpha:
        if switch_beta:
            parts.append(alpha.copy())
        else:
            parts.append(np.array([alpha[0]]))

    if switch_beta:
        if not switch_var and J > 1:
            # 分散共通のときは beta_1 <= beta_2 <= ... で識別
            b_par = np.empty(J)
            b_par[0] = beta[0]
            for j in range(1, J):
                b_par[j] = math.log(max(beta[j] - beta[j - 1], 1e-5))
            parts.append(b_par)
        else:
            parts.append(beta.copy())
    else:
        parts.append(np.array([beta[0]]))

    v_clean = np.maximum(var, VAR_FLOOR + 1e-8)
    if switch_var and J > 1:
        v_par = np.empty(J)
        v_par[0] = math.log(max(v_clean[0] - VAR_FLOOR, 1e-8))
        for j in range(1, J):
            v_par[j] = math.log(max(v_clean[j] - v_clean[j - 1], 1e-8))
        parts.append(v_par)
    else:
        parts.append(np.array([math.log(max(v_clean[0] - VAR_FLOOR, 1e-8))]))

    if J > 1:
        # 各行 i について対角成分 P[i, i] を基準とする多項ロジット: log(P[i, j] / P[i, i]) (j != i)
        logits: List[float] = []
        P_safe = np.clip(P, 1e-6, 1.0 - 1e-6)
        P_safe /= P_safe.sum(axis=1, keepdims=True)
        for i in range(J):
            for j in range(J):
                if j != i:
                    logits.append(math.log(P_safe[i, j] / P_safe[i, i]))
        parts.append(np.array(logits))

    return np.concatenate(parts)


def unpack_theta(
    theta: np.ndarray,
    J: int,
    switch_beta: bool,
    switch_var: bool,
    include_alpha: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """無制約ベクトル theta を (alpha, beta, var, P) に復元する。"""
    idx = 0
    if include_alpha:
        if switch_beta:
            alpha = theta[idx: idx + J].copy()
            idx += J
        else:
            alpha = np.repeat(theta[idx], J)
            idx += 1
    else:
        alpha = np.zeros(J)

    if switch_beta:
        if not switch_var and J > 1:
            b_raw = theta[idx: idx + J]
            idx += J
            beta = np.empty(J)
            beta[0] = b_raw[0]
            for j in range(1, J):
                beta[j] = beta[j - 1] + math.exp(float(np.clip(b_raw[j], -30.0, 10.0)))
        else:
            beta = theta[idx: idx + J].copy()
            idx += J
    else:
        beta = np.repeat(theta[idx], J)
        idx += 1

    if switch_var and J > 1:
        v_raw = theta[idx: idx + J]
        idx += J
        var = np.empty(J)
        var[0] = VAR_FLOOR + math.exp(float(np.clip(v_raw[0], -30.0, 10.0)))
        for j in range(1, J):
            var[j] = var[j - 1] + math.exp(float(np.clip(v_raw[j], -30.0, 10.0)))
    else:
        v0 = VAR_FLOOR + math.exp(float(np.clip(theta[idx], -30.0, 10.0)))
        idx += 1
        var = np.repeat(v0, J)

    if J == 1:
        P = np.array([[1.0]])
    else:
        P = np.empty((J, J), dtype=float)
        for i in range(J):
            row_logits = np.zeros(J)
            for j in range(J):
                if j != i:
                    row_logits[j] = float(np.clip(theta[idx], -20.0, 20.0))
                    idx += 1
            m = float(np.max(row_logits))
            ex = np.exp(row_logits - m)
            P[i] = ex / np.sum(ex)

    return alpha, beta, var, P


def _em_run(
    y: np.ndarray,
    x: np.ndarray,
    alpha_init: np.ndarray,
    beta_init: np.ndarray,
    var_init: np.ndarray,
    P_init: np.ndarray,
    switch_beta: bool,
    switch_var: bool,
    include_alpha: bool,
    max_iter: int = 250,
    tol: float = 1e-8,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Hamilton (1990) / Kim (1994) のEMアルゴリズムによる高速局所探索。"""
    J = len(beta_init)
    alpha = alpha_init.copy()
    beta = beta_init.copy()
    var = np.maximum(var_init.copy(), VAR_FLOOR * 1.5)
    P = P_init.copy()

    prev_ll = -np.inf
    X_design = np.column_stack([np.ones_like(x), x]) if include_alpha else x[:, None]

    for _ in range(max_iter):
        ll, _, _, _, gamma, xi_joint, _ = hamilton_filter_and_kim_smoother(y, x, alpha, beta, var, P)
        if not math.isfinite(ll):
            break
        if abs(ll - prev_ll) < tol:
            prev_ll = ll
            break
        prev_ll = ll

        # M-step: 回帰係数 (alpha, beta)
        if switch_beta:
            for j in range(J):
                w = np.maximum(gamma[:, j], 1e-12)
                Xw = X_design * w[:, None]
                lhs = X_design.T @ Xw + 1e-12 * np.eye(X_design.shape[1])
                rhs = X_design.T @ (w * y)
                coef = np.linalg.solve(lhs, rhs)
                if include_alpha:
                    alpha[j], beta[j] = coef[0], coef[1]
                else:
                    beta[j] = coef[0]
        else:
            # 全状態で共通の beta（分散のみ変化する場合は逆分散重み付き最小二乗）
            inv_v = 1.0 / np.maximum(var, VAR_FLOOR)
            eff_w = gamma @ inv_v  # (T,)
            Xw = X_design * eff_w[:, None]
            lhs = X_design.T @ Xw + 1e-12 * np.eye(X_design.shape[1])
            rhs = X_design.T @ (eff_w * y)
            coef = np.linalg.solve(lhs, rhs)
            if include_alpha:
                alpha[:] = coef[0]
                beta[:] = coef[1]
            else:
                beta[:] = coef[0]

        # M-step: 残差分散 var
        resid_mat = y[:, None] - (alpha[None, :] + np.outer(x, beta))
        if switch_var:
            for j in range(J):
                w = np.maximum(gamma[:, j], 1e-12)
                vj = float(np.sum(w * (resid_mat[:, j] ** 2)) / np.sum(w))
                var[j] = max(vj, VAR_FLOOR * 1.05)
        else:
            v_common = float(np.sum(gamma * (resid_mat ** 2)) / len(y))
            var[:] = max(v_common, VAR_FLOOR * 1.05)

        # M-step: 遷移確率行列 P
        if J > 1:
            num = np.sum(xi_joint, axis=0)  # (J, J)
            P_new = np.clip(num, 1e-6, None)
            P_new /= P_new.sum(axis=1, keepdims=True)
            P = np.clip(P_new, 1e-5, 1.0 - 1e-5)
            P /= P.sum(axis=1, keepdims=True)

    alpha, beta, var, P = canonical_order_params(alpha, beta, var, P, switch_var)
    ll_final, *_ = hamilton_filter_and_kim_smoother(y, x, alpha, beta, var, P)
    return ll_final, alpha, beta, var, P


def build_result_from_params(
    y: np.ndarray,
    x: np.ndarray,
    alpha: np.ndarray,
    beta: np.ndarray,
    var: np.ndarray,
    P: np.ndarray,
    switch_beta: bool,
    switch_var: bool,
    include_alpha: bool,
    converged: bool = True,
) -> MSCAPMResult:
    alpha, beta, var, P = canonical_order_params(alpha, beta, var, P, switch_var)
    J = len(beta)
    T = len(y)
    ll, prior_prob, filtered_prob, next_pred_prob, smoothed_prob, _, log_c = hamilton_filter_and_kim_smoother(
        y, x, alpha, beta, var, P
    )
    stationary = compute_stationary_dist(P)
    diag_p = np.diag(P)
    expected_duration = np.where(diag_p < 1.0 - 1e-12, 1.0 / np.maximum(1.0 - diag_p, 1e-12), np.inf)

    beta_filtered = filtered_prob @ beta
    beta_predicted = prior_prob @ beta
    beta_smoothed = smoothed_prob @ beta

    # 1期先予測混合正規分布 F(y_t | F_{t-1}) と PIT残差 Phi^{-1}(u_t)
    sd = np.sqrt(var)
    mean_mat = alpha[None, :] + np.outer(x, beta)  # (T, J)
    cdf_mat = stats.norm.cdf((y[:, None] - mean_mat) / sd[None, :])
    pit_u = np.sum(prior_prob * cdf_mat, axis=1)
    # u_t が1に近いと 1-u_t の桁が落ちるので、上側は生存関数から計算する（打ち切りをしない）
    pit_sf = np.sum(prior_prob * stats.norm.sf((y[:, None] - mean_mat) / sd[None, :]), axis=1)
    pit_z = np.where(pit_u <= 0.5, stats.norm.ppf(np.minimum(pit_u, 0.5)), stats.norm.isf(np.minimum(pit_sf, 0.5)))

    # 線形1期先予測誤差の標準化系列 (y_t - E[y_t|F_{t-1}]) / sqrt(Var(y_t|F_{t-1}))
    pred_mean = np.sum(prior_prob * mean_mat, axis=1)
    pred_var = np.sum(prior_prob * (var[None, :] + (mean_mat - pred_mean[:, None]) ** 2), axis=1)
    std_innov = (y - pred_mean) / np.sqrt(np.maximum(pred_var, 1e-15))

    k = count_ms_params(J, switch_beta, switch_var, include_alpha)
    aic = -2.0 * ll + 2.0 * k
    bic = -2.0 * ll + k * math.log(T)

    return MSCAPMResult(
        n_states=J,
        switch_beta=switch_beta,
        switch_var=switch_var,
        include_alpha=include_alpha,
        alpha=alpha,
        beta=beta,
        var=var,
        sd=sd,
        P=P,
        stationary=stationary,
        expected_duration=expected_duration,
        loglik=ll,
        n_params=k,
        n_obs=T,
        aic=aic,
        bic=bic,
        prior_prob=prior_prob,
        filtered_prob=filtered_prob,
        next_pred_prob=next_pred_prob,
        smoothed_prob=smoothed_prob,
        log_c=log_c,
        beta_filtered=beta_filtered,
        beta_predicted=beta_predicted,
        beta_smoothed=beta_smoothed,
        pit_u=pit_u,
        pit_z=pit_z,
        std_innov=std_innov,
        converged=converged,
    )


def fit_ms_capm(
    y: np.ndarray,
    x: np.ndarray,
    n_states: int = 2,
    switch_beta: bool = True,
    switch_var: bool = True,
    include_alpha: bool = False,
    n_em_starts: int = 48,
    n_polish_top: int = 6,
    seed: int = 202606,
) -> MSCAPMResult:
    """
    多初期値EM探索＋上位候補に対する準ニュートン法（L-BFGS-B）精密化により
    定常初期分布下の厳密な大域的最尤推定量（Global MLE）を求める。
    """
    T = len(y)
    J = n_states

    # J = 1（通常の一定係数OLS-CAPM）の厳密閉形式最尤解
    if J == 1:
        X_design = np.column_stack([np.ones_like(x), x]) if include_alpha else x[:, None]
        coef, *_ = np.linalg.lstsq(X_design, y, rcond=None)
        if include_alpha:
            a0, b0 = float(coef[0]), float(coef[1])
        else:
            a0, b0 = 0.0, float(coef[0])
        resid = y - (a0 + b0 * x)
        v0 = max(float(np.mean(resid ** 2)), VAR_FLOOR)
        return build_result_from_params(
            y, x,
            alpha=np.array([a0]),
            beta=np.array([b0]),
            var=np.array([v0]),
            P=np.array([[1.0]]),
            switch_beta=False,
            switch_var=False,
            include_alpha=include_alpha,
            converged=True,
        )

    # 基準となる1状態OLS推定値から初期値候補群を構成
    ols_res = fit_ms_capm(y, x, n_states=1, include_alpha=include_alpha)
    b_ols = float(ols_res.beta[0])
    v_ols = float(ols_res.var[0])
    a_ols = float(ols_res.alpha[0])

    rng = np.random.default_rng(seed)
    em_candidates: List[Tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    # 決定論的グリッド初期値 + 乱数摂動初期値（beta_high < beta_low も beta_high > beta_low も網羅）
    for s_idx in range(n_em_starts):
        if s_idx == 0:
            b_init = np.linspace(b_ols - 0.3, b_ols + 0.3, J)
            v_init = v_ols * np.geomspace(0.35, 3.0, J)
            diag_p = 0.95
        elif s_idx == 1:
            # 高ボラ状態でβが低い逆転ケースも明示的に探索
            b_init = np.linspace(b_ols + 0.4, b_ols - 0.4, J)
            v_init = v_ols * np.geomspace(0.35, 3.5, J)
            diag_p = 0.95
        elif s_idx == 2:
            b_init = np.repeat(b_ols, J) + np.linspace(-0.8, 0.8, J)
            v_init = v_ols * np.geomspace(0.2, 5.0, J)
            diag_p = 0.98
        elif s_idx == 3:
            b_init = np.linspace(b_ols - 0.2, b_ols + 0.5, J)
            v_init = v_ols * np.geomspace(0.4, 6.0, J)
            diag_p = 0.85
        else:
            b_init = b_ols + rng.normal(0.0, 0.65, size=J)
            v_scales = np.sort(np.exp(rng.uniform(math.log(0.15), math.log(8.0), size=J)))
            v_init = v_ols * v_scales
            diag_p = float(rng.uniform(0.75, 0.99))

        if not switch_beta:
            b_init = np.repeat(b_ols + rng.normal(0.0, 0.15), J)
        if not switch_var:
            v_init = np.repeat(v_ols * float(rng.uniform(0.7, 1.4)), J)

        a_init = np.repeat(a_ols, J)
        P_init = np.full((J, J), (1.0 - diag_p) / (J - 1))
        np.fill_diagonal(P_init, diag_p)
        if s_idx >= 4 and J >= 3:
            # 第3状態が短期ストレス状態（自己遷移 0.6〜0.85）となる初期値も混ぜる
            for i in range(J):
                d_i = float(rng.uniform(0.60, 0.99))
                off = rng.dirichlet(np.ones(J - 1)) * (1.0 - d_i)
                row = np.empty(J)
                row[i] = d_i
                row[[k for k in range(J) if k != i]] = off
                P_init[i] = row

        ll_em, a_em, b_em, v_em, P_em = _em_run(
            y, x, a_init, b_init, v_init, P_init,
            switch_beta=switch_beta,
            switch_var=switch_var,
            include_alpha=include_alpha,
            max_iter=220,
        )
        if math.isfinite(ll_em):
            em_candidates.append((ll_em, a_em, b_em, v_em, P_em))

    if not em_candidates:
        raise RuntimeError("EM初期化で有効な候補が見つかりませんでした。")

    # 対数尤度順にソートし、異なる局所解の上位候補を L-BFGS-B で厳密最大化
    em_candidates.sort(key=lambda item: item[0], reverse=True)
    selected_thetas: List[np.ndarray] = []
    for _, a_c, b_c, v_c, P_c in em_candidates:
        th = pack_theta(a_c, b_c, v_c, P_c, switch_beta, switch_var, include_alpha)
        if all(np.linalg.norm(th - prev) > 0.08 for prev in selected_thetas):
            selected_thetas.append(th)
        if len(selected_thetas) >= n_polish_top:
            break
    if not selected_thetas:
        _, a_c, b_c, v_c, P_c = em_candidates[0]
        selected_thetas.append(pack_theta(a_c, b_c, v_c, P_c, switch_beta, switch_var, include_alpha))

    def neg_loglik(th: np.ndarray) -> float:
        a_u, b_u, v_u, P_u = unpack_theta(th, J, switch_beta, switch_var, include_alpha)
        ll_val, *_ = hamilton_filter_and_kim_smoother(y, x, a_u, b_u, v_u, P_u)
        return -ll_val if math.isfinite(ll_val) else 1e30

    best_ll = -np.inf
    best_theta = selected_thetas[0]
    best_conv = False

    for th0 in selected_thetas:
        ll0 = -neg_loglik(th0)
        if ll0 > best_ll:
            best_ll = ll0
            best_theta = th0

        opt = optimize.minimize(
            neg_loglik,
            th0,
            method="L-BFGS-B",
            options={"maxiter": 3000, "ftol": 1e-12, "gtol": 1e-7},
        )
        if math.isfinite(opt.fun) and (-opt.fun > best_ll):
            best_ll = -float(opt.fun)
            best_theta = opt.x.copy()
            best_conv = bool(opt.success)

        # Nelder-Mead で最終確認研磨
        opt_nm = optimize.minimize(
            neg_loglik,
            opt.x if math.isfinite(opt.fun) else th0,
            method="Nelder-Mead",
            options={"maxiter": 4000, "xatol": 1e-9, "fatol": 1e-10},
        )
        if math.isfinite(opt_nm.fun) and (-opt_nm.fun > best_ll):
            best_ll = -float(opt_nm.fun)
            best_theta = opt_nm.x.copy()
            best_conv = bool(opt_nm.success) or best_conv

    a_best, b_best, v_best, P_best = unpack_theta(best_theta, J, switch_beta, switch_var, include_alpha)
    return build_result_from_params(
        y, x, a_best, b_best, v_best, P_best,
        switch_beta=switch_beta,
        switch_var=switch_var,
        include_alpha=include_alpha,
        converged=best_conv,
    )


# ==============================================================================
# 3. 診断検定ユーティリティ（Jarque-Bera検定・Ljung-Box検定）
# ==============================================================================
def ljung_box_test(series: np.ndarray, lags: int = 12) -> Tuple[float, float]:
    """Ljung-Box Q統計量とp値を計算する。"""
    s = np.asarray(series, dtype=float)
    s = s - np.mean(s)
    n = len(s)
    if n <= lags + 2:
        return np.nan, np.nan
    denom = float(np.sum(s ** 2))
    if denom <= 0.0:
        return 0.0, 1.0
    q_stat = 0.0
    for k in range(1, lags + 1):
        rk = float(np.sum(s[k:] * s[:-k]) / denom)
        q_stat += (rk ** 2) / (n - k)
    q_stat *= n * (n + 2)
    p_val = float(1.0 - stats.chi2.cdf(q_stat, df=lags))
    return q_stat, p_val


def normality_and_acf_diagnostics(z: np.ndarray, lags: int = 12) -> Dict[str, float]:
    """標準化誤差系列に対する歪度・超過尖度・Jarque-Bera検定・Ljung-Box検定を返す。"""
    z = np.asarray(z, dtype=float)
    n = len(z)
    if n < 8:
        return {
            "n": n,
            "mean": float(np.mean(z)) if n > 0 else np.nan,
            "sd": float(np.std(z, ddof=1)) if n > 1 else np.nan,
            "skew": np.nan,
            "excess_kurt": np.nan,
            "jb_stat": np.nan,
            "jb_p": np.nan,
            "lb_q": np.nan,
            "lb_p": np.nan,
            "lb2_q": np.nan,
            "lb2_p": np.nan,
            "outlier_gt3_pct": np.nan,
        }
    skew = float(stats.skew(z, bias=False))
    ex_kurt = float(stats.kurtosis(z, fisher=True, bias=False))
    jb_res = stats.jarque_bera(z)
    jb_stat = float(jb_res.statistic)
    jb_p = float(jb_res.pvalue)
    lb_q, lb_p = ljung_box_test(z, lags=min(lags, max(1, n // 5)))
    lb2_q, lb2_p = ljung_box_test(z ** 2, lags=min(lags, max(1, n // 5)))
    outlier_pct = float(np.mean(np.abs(z) > 3.0) * 100.0)
    return {
        "n": int(n),
        "mean": float(np.mean(z)),
        "sd": float(np.std(z, ddof=1)),
        "skew": skew,
        "excess_kurt": ex_kurt,
        "jb_stat": jb_stat,
        "jb_p": jb_p,
        "lb_q": lb_q,
        "lb_p": lb_p,
        "lb2_q": lb2_q,
        "lb2_p": lb2_p,
        "outlier_gt3_pct": outlier_pct,
    }
