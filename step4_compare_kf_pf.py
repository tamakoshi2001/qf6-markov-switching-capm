#!/usr/bin/env python3
"""
数量ファイナンス特論Ⅰ「証券投資：理論と実践」第6回課題
Step 4: 第5回課題（線形ガウス型カルマンフィルタ・確率的ボラティリティ付き粒子フィルタ）との横断比較

講義第6回第1部・第7回第3部（「連続的状態変化 vs 離散的レジーム転換」「粒子フィルタとの未検証比較」）に対応：
1. 同一月次超過リターンに対する5モデルの対数尤度・AIC・BIC・正規性(JB)・等分散性(LB e^2)を一括比較：
   - 1状態OLS-CAPM (k=2)
   - 線形ガウス型カルマンフィルタ (KF: 連続RW β_t, 一定分散, k=2)
   - 確率的ボラティリティ付き粒子フィルタ (PF-SV: 連続RW β_t + 連続AR(1)対数分散, k=4, M=15,000)
   - 2状態マルコフ・スイッチングCAPM (MS-CAPM J=2: 離散2状態 (β_j, σ_j^2), k=6)
   - 3状態マルコフ・スイッチングCAPM (MS-CAPM J=3: 離散3状態 (β_j, σ_j^2), k=12)
2. フィルター化時変 β(t|t) および残差ボラティリティ σ_ε(t|t) の軌跡を3手法（KF・PF・MS-CAPM）で重ね描き比較
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_qf6")

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import special

from ms_capm_core import (
    OUT_DIR,
    STOCK_SPECS,
    MSCAPMResult,
    build_result_from_params,
    configure_japanese_font,
    fit_ms_capm,
    load_all_stocks,
    normality_and_acf_diagnostics,
)


QF5_DIR = Path(__file__).resolve().parent / "qf5"  # 第5回課題の推定結果とモジュール（同梱）


def load_kf_pf_params() -> Dict[str, Dict[str, float]]:
    """第5回で推定したカルマンフィルタ（KF）と粒子フィルタ（PF-SV）のパラメータを読み込む。"""
    pf = {r["stock"]: r for r in json.loads((QF5_DIR / "pf_vs_kf_summary.json").read_text(encoding="utf-8"))}
    kf = pd.read_csv(QF5_DIR / "summary_main_mle.csv").set_index("stock")
    return {c: {"b0": kf.b0[c], "B0": kf.B0[c], "kf_q": kf.q_mle[c], "kf_h": kf.h_mle[c],
                "pf_sigma_nu2": pf[c]["pf_sigma_nu2"], "pf_mu_h": pf[c]["pf_mu_h"],
                "pf_phi_h": pf[c]["pf_phi_h"], "pf_sigma_eta2": pf[c]["pf_sigma_eta2"]}
            for c in ("GE", "GS", "AMZN")}


KF_PF_REF_PARAMS = load_kf_pf_params()


def run_kf_forward(
    y: np.ndarray, x: np.ndarray, b0: float, B0: float, q: float, h: float
) -> Tuple[float, np.ndarray, np.ndarray]:
    """第5回と同一の線形ガウス型カルマンフィルタ前向き計算。"""
    n = len(y)
    b_filt = np.empty(n)
    std_innov = np.empty(n)
    loglik = 0.0
    for t in range(n):
        if t == 0:  # 配布Rコード・第5回と同じく初月にも q を加える
            b_p = b0
            B_p = B0 + q
        else:
            b_p = b_filt[t - 1]
            B_p = B_f + q
        v_t = y[t] - b_p * x[t]
        V_t = (x[t] ** 2) * B_p + h
        K_t = (B_p * x[t]) / V_t
        b_f = b_p + K_t * v_t
        B_f = (1.0 - K_t * x[t]) * B_p
        b_filt[t] = b_f
        std_innov[t] = v_t / math.sqrt(V_t)
        loglik += -0.5 * (math.log(2.0 * math.pi) + math.log(V_t) + (v_t ** 2) / V_t)
    return loglik, b_filt, std_innov


def run_pf_sv_forward(
    y: np.ndarray,
    x: np.ndarray,
    b0: float,
    B0: float,
    sigma_nu2: float,
    mu_h: float,
    phi_h: float,
    sigma_eta2: float,
    n_particles: int = 15000,
    seed: int = 20260599,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """第5回 step_particle_filter_sv.py と同じブートストラップ粒子フィルタ。

    残差標準偏差は、MS-CAPMと同じ定義（分散のフィルター平均の平方根）で返す。
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    m = n_particles
    sigma_nu = math.sqrt(max(sigma_nu2, 0.0))
    sigma_eta = math.sqrt(max(sigma_eta2, 1e-12))
    stationary_var_h = sigma_eta2 / max(1.0 - phi_h * phi_h, 1e-3)

    beta_p = rng.normal(loc=b0, scale=math.sqrt(B0), size=m)
    h_p = rng.normal(loc=mu_h, scale=math.sqrt(stationary_var_h), size=m)

    beta_mean = np.empty(n)
    sig_mean = np.empty(n)
    pit_u = np.empty(n)

    eps_nu = rng.standard_normal((n, m))
    eps_eta = rng.standard_normal((n, m))
    u_resamp = rng.random(n)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    log_2pi = math.log(2.0 * math.pi)
    loglik = 0.0

    for t in range(n):
        beta_pred = beta_p + sigma_nu * eps_nu[t]
        h_pred = np.clip(mu_h + phi_h * (h_p - mu_h) + sigma_eta * eps_eta[t], -18.0, 4.0)
        sig_pred = np.exp(0.5 * h_pred)
        z_scores = (y[t] - beta_pred * x[t]) / sig_pred

        cdf_vals = 0.5 * (1.0 + special.erf(z_scores * inv_sqrt2))
        pit_u[t] = min(max(float(np.mean(cdf_vals)), 1e-12), 1.0 - 1e-12)

        log_w = -0.5 * (log_2pi + h_pred + z_scores * z_scores)
        max_lw = float(np.max(log_w))
        w_unnorm = np.exp(log_w - max_lw)
        loglik += max_lw + math.log(float(np.mean(w_unnorm)))
        weights = w_unnorm / np.sum(w_unnorm)

        beta_mean[t] = float(np.sum(weights * beta_pred))
        sig_mean[t] = math.sqrt(float(np.sum(weights * sig_pred ** 2)))

        positions = (float(u_resamp[t]) + np.arange(m, dtype=float)) / m
        cumsum = np.cumsum(weights)
        cumsum[-1] = 1.0
        idx = np.searchsorted(cumsum, positions)
        beta_p = beta_pred[idx]
        h_p = h_pred[idx]

    pit_z = special.ndtri(pit_u)
    return loglik, beta_mean, sig_mean, pit_z


def plot_fig6_cross_model_trajectories(
    datasets: Dict[str, pd.DataFrame],
    traj_store: Dict[str, Dict[str, object]],
) -> Path:
    """
    図6: 3銘柄×2列による状態空間モデル3手法（カルマンフィルタ・粒子フィルタ・2状態MS-CAPM）の横断比較
    左列：フィルター化時変 β(t|t) の比較
    右列：フィルター化残差標準偏差 σ_ε(t|t) [月率%] の比較
    """
    fig, axes = plt.subplots(3, 2, figsize=(12.2, 9.8), constrained_layout=True)

    for row_idx, spec in enumerate(STOCK_SPECS):
        code = spec.code
        df = datasets[code]
        dates = df["date"]
        st = traj_store[code]
        ms2: MSCAPMResult = st["ms2"]

        # 左列：時変 β(t|t)
        ax_b = axes[row_idx, 0]
        b_kf = st["kf_beta"]
        b_pf = st["pf_beta"]
        b_ms = ms2.beta_filtered

        ax_b.plot(
            dates,
            b_kf,
            color="#94a3b8",
            linestyle="--",
            linewidth=1.15,
            label=f"カルマンフィルタ $b_i(t|t)$（範囲 {np.min(b_kf):.2f}–{np.max(b_kf):.2f}）",
            zorder=2,
        )
        ax_b.plot(
            dates,
            b_pf,
            color="#1e293b",
            linestyle="-.",
            linewidth=1.35,
            label=f"粒子フィルタ $\\hat{{\\beta}}_i^{{\\mathrm{{PF}}}}(t|t)$（範囲 {np.min(b_pf):.2f}–{np.max(b_pf):.2f}）",
            zorder=3,
        )
        ax_b.plot(
            dates,
            b_ms,
            color=spec.color,
            linewidth=1.75,
            label=f"2状態MS-CAPM $\\hat{{\\beta}}_i^{{\\mathrm{{MS}}}}(t|t)$（$\\hat{{\\beta}}_1={ms2.beta[0]:.2f},\\ \\hat{{\\beta}}_2={ms2.beta[1]:.2f}$）",
            zorder=4,
        )

        all_b = np.concatenate([b_kf, b_pf, b_ms])
        b_min, b_max = float(np.min(all_b)), float(np.max(all_b))
        b_span = max(b_max - b_min, 0.25)
        ax_b.set_ylim(b_min - 0.08 * b_span, b_max + 0.36 * b_span)
        ax_b.set_title(f"{spec.short_jp}：時変市場感応度 $\\hat{{\\beta}}_i(t\\mid t)$ の比較", fontweight="bold", fontsize=9.8)
        ax_b.set_ylabel("$\\hat{\\beta}_i(t\\mid t)$")
        ax_b.xaxis.set_major_locator(mdates.YearLocator(10 if len(df) > 400 else 4))
        ax_b.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax_b.legend(loc="upper left", fontsize=7.4, framealpha=0.92, edgecolor="#cbd2d9")
        if row_idx == 2:
            ax_b.set_xlabel("年（月次データ）")

        # 右列：残差ボラティリティ σ_ε(t|t) [月率%]
        ax_s = axes[row_idx, 1]
        s_kf_pct = float(st["kf_sd"] * 100.0)
        s_pf_pct = st["pf_sd"] * 100.0
        # MS-CAPM フィルター条件付き残差標準偏差 sqrt( sum_j pi_{t|t,j} * sigma_j^2 )
        s_ms_pct = np.sqrt(ms2.filtered_prob @ ms2.var) * 100.0

        ax_s.axhline(
            s_kf_pct,
            color="#64748b",
            linestyle="--",
            linewidth=1.15,
            label=f"カルマンフィルタ一定 $\\hat{{\\sigma}}_{{\\epsilon}}={s_kf_pct:.2f}\\%$",
            zorder=2,
        )
        ax_s.plot(
            dates,
            s_pf_pct,
            color="#1e293b",
            linestyle="-.",
            linewidth=1.25,
            alpha=0.88,
            label="粒子フィルタ連続SV $\\hat{\\sigma}_{\\epsilon}^{\\mathrm{PF}}(t|t)$",
            zorder=3,
        )
        ax_s.fill_between(dates, float(ms2.sd[0] * 100.0), s_ms_pct, color=spec.color, alpha=0.16, zorder=1)
        ax_s.plot(
            dates,
            s_ms_pct,
            color=spec.color,
            linewidth=1.65,
            label=f"2状態MS-CAPM $\\hat{{\\sigma}}_{{\\epsilon}}^{{\\mathrm{{MS}}}}(t|t)$（{ms2.sd[0]*100:.2f}% / {ms2.sd[1]*100:.2f}%）",
            zorder=4,
        )

        s_max = max(float(np.max(s_pf_pct)), float(np.max(s_ms_pct)), s_kf_pct)
        ax_s.set_ylim(0.0, s_max * 1.38)
        ax_s.set_title(f"{spec.short_jp}：残差ボラティリティ $\\hat{{\\sigma}}_{{\\epsilon_i}}(t\\mid t)$（月率%）の比較", fontweight="bold", fontsize=9.8)
        ax_s.set_ylabel("残差標準偏差 (%)")
        ax_s.xaxis.set_major_locator(mdates.YearLocator(10 if len(df) > 400 else 4))
        ax_s.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax_s.legend(loc="upper left" if code != "AMZN" else "upper right", fontsize=7.4, framealpha=0.92, edgecolor="#cbd2d9")
        if row_idx == 2:
            ax_s.set_xlabel("年（月次データ）")

    pdf_path = OUT_DIR / "fig6_compare_kf_pf_ms.pdf"
    png_path = OUT_DIR / "fig6_compare_kf_pf_ms.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path)
    plt.close(fig)
    return png_path


def main() -> None:
    configure_japanese_font()
    datasets = load_all_stocks()

    s1 = {r["stock"]: r for r in json.loads((OUT_DIR / "step1_summary_ms2.json").read_text(encoding="utf-8"))}
    j3_list = {r["stock"]: r for r in json.loads((OUT_DIR / "step2_j3_details.json").read_text(encoding="utf-8"))}

    comp_rows: List[Dict[str, object]] = []
    traj_store: Dict[str, Dict[str, object]] = {}

    for spec in STOCK_SPECS:
        code = spec.code
        df = datasets[code]
        y = df["z_i"].to_numpy()
        x = df["z_m"].to_numpy()
        n = len(y)

        ols = fit_ms_capm(y, x, n_states=1)

        ref = KF_PF_REF_PARAMS[code]
        # 第5回課題で保存したカルマンフィルターの系列（qf5/ に同梱）を使う
        kf_csv = QF5_DIR / f"series_{code}_{spec.market_code}.csv"
        kf_ll, kf_beta, kf_innov = run_kf_forward(y, x, ref["b0"], ref["B0"], ref["kf_q"], ref["kf_h"])
        if kf_csv.exists():
            kf_df = pd.read_csv(kf_csv)
            kf_beta = kf_df["beta_filt"].to_numpy()
            kf_innov = kf_df["std_innov"].to_numpy()
            # 厳密な第5回対数尤度（t=1のB_1=B_0仕様）
            V_arr = kf_df["V"].to_numpy()
            v_arr = kf_df["v"].to_numpy()
            kf_ll = float(np.sum(-0.5 * ( np.log(2.0 * math.pi) + np.log(V_arr) + (v_arr ** 2) / V_arr )))

        pf_ll, pf_beta, pf_sd, pf_pit_z = run_pf_sv_forward(
            y, x, ref["b0"], ref["B0"],
            ref["pf_sigma_nu2"], ref["pf_mu_h"], ref["pf_phi_h"], ref["pf_sigma_eta2"],
            n_particles=15000, seed=20260599,
        )

        r2 = s1[code]
        P2 = np.array([[r2["p11"], 1.0 - r2["p11"]], [1.0 - r2["p22"], r2["p22"]]])
        ms2 = build_result_from_params(
            y, x, np.zeros(2), np.array([r2["beta_low"], r2["beta_high"]]),
            np.array([r2["var_low"], r2["var_high"]]), P2, True, True, False
        )

        r3 = j3_list[code]
        ms3 = build_result_from_params(
            y, x, np.zeros(3), np.array(r3["betas"]),
            (np.array(r3["sds_pct"]) / 100.0) ** 2, np.array(r3["P"]), True, True, False
        )

        traj_store[code] = {
            "kf_beta": kf_beta,
            "kf_sd": math.sqrt(ref["kf_h"]),
            "pf_beta": pf_beta,
            "pf_sd": pf_sd,
            "ms2": ms2,
            "ms3": ms3,
        }

        model_entries = [
            ("OLS", "1状態OLS-CAPM", 2, ols.loglik, ols.pit_z, f"{ols.beta[0]:.3f}（一定）"),
            ("KF", "カルマンフィルタ（連続RW・一定分散）", 2, kf_ll, kf_innov, f"{np.min(kf_beta):.3f}–{np.max(kf_beta):.3f}"),
            ("PF_SV", "粒子フィルタ（連続RW・連続SV）", 4, pf_ll, pf_pit_z, f"{np.min(pf_beta):.3f}–{np.max(pf_beta):.3f}"),
            ("MS_J2", "2状態MS-CAPM（離散2状態）", 6, ms2.loglik, ms2.pit_z, f"{ms2.beta[0]:.3f} / {ms2.beta[1]:.3f}"),
            ("MS_J3", "3状態MS-CAPM（離散3状態）", 12, ms3.loglik, ms3.pit_z, " / ".join(f"{v:.3f}" for v in ms3.beta)),
        ]

        for m_key, m_label, k_par, ll_val, z_err, b_desc in model_entries:
            diag = normality_and_acf_diagnostics(z_err, lags=12)
            aic_v = -2.0 * ll_val + 2.0 * k_par
            bic_v = -2.0 * ll_val + k_par * math.log(n)
            comp_rows.append({
                "stock": code,
                "market": spec.market_code,
                "model_key": m_key,
                "model_label": m_label,
                "n_params": k_par,
                "beta_summary": b_desc,
                "loglik": float(ll_val),
                "aic": float(aic_v),
                "bic": float(bic_v),
                "skew": diag["skew"],
                "excess_kurt": diag["excess_kurt"],
                "jb_stat": diag["jb_stat"],
                "jb_p": diag["jb_p"],
                "lb_p": diag["lb_p"],
                "lb2_p": diag["lb2_p"],
                "outlier_gt3_pct": diag["outlier_gt3_pct"],
            })
            print(
                f"  [{code} {m_key:5s}] k={k_par:2d}, logL={ll_val:7.2f}, AIC={aic_v:8.2f}, BIC={bic_v:8.2f}, "
                f"JB={diag['jb_stat']:7.2f} (p={diag['jb_p']:.3g}), LB(e^2) p={diag['lb2_p']:.3g}"
            )

    pd.DataFrame(comp_rows).to_csv(OUT_DIR / "step4_cross_model_comparison.csv", index=False)
    p6 = plot_fig6_cross_model_trajectories(datasets, traj_store)
    print(f"[Step 4] Saved figure: {p6.name}")


if __name__ == "__main__":
    main()
