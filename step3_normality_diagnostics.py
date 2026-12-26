#!/usr/bin/env python3
"""
数量ファイナンス特論Ⅰ「証券投資：理論と実践」第6回課題
Step 3: レジーム条件付き残差および一般化標準化予測誤差（PIT残差）の正規性・等分散性診断

講義第7回第1部・第5部の論点（「全期間のヒストグラムを厚い裾と呼ぶ前に」「太った白鳥も痩せた白鳥も白鳥」）に対応：
1. 全期間残差ヒストグラムに対する単一正規分布 vs 2状態混合正規密度の当てはめと理論超過尖度の算出
2. 平滑化事後確率に基づくレジーム別条件付き標準化残差の Jarque-Bera 正規性検定（J=2 および J=3）
3. 1期先予測分布に基づく一般化標準化予測誤差 e_t^{PIT} = Phi^{-1}(F(y_t | F_{t-1})) の診断検定
   （Jarque-Bera 正規性検定・Ljung-Box 系列相関 Q(e_t)・二乗系列相関 Q(e_t^2) によるARCH効果消失の確認）
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_qf6")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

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


def compute_acf(x: np.ndarray, max_lag: int = 12) -> np.ndarray:
    s = np.asarray(x, dtype=float) - np.mean(x)
    denom = float(np.sum(s ** 2))
    if denom <= 0.0:
        return np.zeros(max_lag)
    return np.array([float(np.sum(s[k:] * s[:-k]) / denom) for k in range(1, max_lag + 1)])


def theoretical_mixture_excess_kurtosis(weights: np.ndarray, variances: np.ndarray) -> float:
    """平均0の正規分布の混合 sum_j pi_j N(0, sigma_j^2) が生み出す理論上の無条件超過尖度。"""
    m2 = float(np.sum(weights * variances))
    m4 = float(3.0 * np.sum(weights * (variances ** 2)))
    return m4 / (m2 ** 2) - 3.0


def load_saved_models(datasets: Dict[str, pd.DataFrame]) -> Dict[str, Dict[str, MSCAPMResult]]:
    s1 = {r["stock"]: r for r in json.loads((OUT_DIR / "step1_summary_ms2.json").read_text(encoding="utf-8"))}
    j3_list = {r["stock"]: r for r in json.loads((OUT_DIR / "step2_j3_details.json").read_text(encoding="utf-8"))}
    models: Dict[str, Dict[str, MSCAPMResult]] = {}

    for spec in STOCK_SPECS:
        code = spec.code
        df = datasets[code]
        y = df["z_i"].to_numpy()
        x = df["z_m"].to_numpy()

        ols = fit_ms_capm(y, x, n_states=1)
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
        models[code] = {"OLS": ols, "MS2": ms2, "MS3": ms3}
    return models


def plot_fig5_diagnostics(
    datasets: Dict[str, pd.DataFrame],
    models: Dict[str, Dict[str, MSCAPMResult]],
) -> Path:
    """
    図5: 3銘柄×3列の診断図
    左列：全期間残差ヒストグラム vs 単一正規密度 vs 2状態混合正規密度（各レジーム成分も表示）
    中列：正規Q-Qプロット（1状態OLS標準化残差 vs 2状態MS-CAPM PIT予測誤差）
    右列：二乗誤差系列 e_t^2 の自己相関関数 ACF(1..12)（ボラティリティ・クラスタリングの消失確認）
    """
    fig, axes = plt.subplots(3, 3, figsize=(12.6, 10.2), constrained_layout=True)

    for row_idx, spec in enumerate(STOCK_SPECS):
        code = spec.code
        df = datasets[code]
        y = df["z_i"].to_numpy()
        x = df["z_m"].to_numpy()
        ols = models[code]["OLS"]
        ms2 = models[code]["MS2"]

        # ----------------------------------------------------------------------
        # 左列：残差ヒストグラム（月率%）と単一正規 vs 2状態混合正規密度
        # ----------------------------------------------------------------------
        ax_hist = axes[row_idx, 0]
        # 状態重み付き平均βに対する残差（月率%）
        b_bar = float(np.sum(ms2.stationary * ms2.beta))
        resid_pct = (y - b_bar * x) * 100.0
        ols_sd_pct = float(ols.sd[0] * 100.0)
        sd1_pct = float(ms2.sd[0] * 100.0)
        sd2_pct = float(ms2.sd[1] * 100.0)
        pi1, pi2 = float(ms2.stationary[0]), float(ms2.stationary[1])

        q_lim = max(float(np.percentile(np.abs(resid_pct), 99.5)) * 1.25, ols_sd_pct * 3.8)
        bins = np.linspace(-q_lim, q_lim, 34)
        grid = np.linspace(-q_lim, q_lim, 400)

        ax_hist.hist(
            resid_pct,
            bins=bins,
            density=True,
            color="#cbd5e1",
            edgecolor="white",
            alpha=0.80,
            label="全期間残差ヒストグラム",
        )
        pdf_single = stats.norm.pdf(grid, 0.0, ols_sd_pct)
        pdf_c1 = pi1 * stats.norm.pdf(grid, 0.0, sd1_pct)
        pdf_c2 = pi2 * stats.norm.pdf(grid, 0.0, sd2_pct)
        pdf_mix = pdf_c1 + pdf_c2

        ax_hist.plot(grid, pdf_single, color="#475569", linestyle="--", linewidth=1.35, label="単一正規分布（OLS）")
        ax_hist.plot(grid, pdf_c1, color="#0d9488", linestyle=":", linewidth=1.15, label=f"状態1成分 $\\pi_1^*\\phi_1$ ($\\hat{{\\sigma}}_1={sd1_pct:.1f}\\%$)")
        ax_hist.plot(grid, pdf_c2, color="#dc2626", linestyle=":", linewidth=1.15, label=f"状態2成分 $\\pi_2^*\\phi_2$ ($\\hat{{\\sigma}}_2={sd2_pct:.1f}\\%$)")
        ax_hist.plot(grid, pdf_mix, color=spec.color, linewidth=2.0, label="2状態混合正規密度")

        ax_hist.set_xlim(-q_lim, q_lim)
        max_y = max(float(np.max(pdf_mix)), float(np.max(pdf_single)))
        ax_hist.set_ylim(0.0, max_y * 1.38)
        ax_hist.set_title(f"{spec.short_jp}：残差分布と2状態混合正規密度", fontweight="bold", fontsize=9.6)
        ax_hist.set_ylabel("確率密度")
        if row_idx == 2:
            ax_hist.set_xlabel("CAPM残差（月率, %）")
        ax_hist.legend(loc="upper right", fontsize=7.1, framealpha=0.90, edgecolor="#cbd2d9")

        # ----------------------------------------------------------------------
        # 中列：正規Q-Qプロット（1状態OLS残差 vs 2状態MS-CAPM PIT残差）
        # ----------------------------------------------------------------------
        ax_qq = axes[row_idx, 1]
        z_ols = np.sort(ols.pit_z)
        z_ms2 = np.sort(ms2.pit_z)
        n = len(z_ols)
        theo_q = stats.norm.ppf((np.arange(1, n + 1) - 0.5) / n)

        d_ols = normality_and_acf_diagnostics(ols.pit_z)
        d_ms2 = normality_and_acf_diagnostics(ms2.pit_z)

        lim_q = max(float(np.max(np.abs(z_ols))) * 1.08, 4.2)
        ax_qq.plot([-4.0, 4.0], [-4.0, 4.0], color="#334155", linestyle="--", linewidth=1.1, zorder=1)
        ax_qq.scatter(
            theo_q,
            z_ols,
            s=13,
            color="#94a3b8",
            alpha=0.70,
            label=f"1状態OLS (JB={d_ols['jb_stat']:.1f}, $p={d_ols['jb_p']:.1e}$)",
            zorder=2,
        )
        ax_qq.scatter(
            theo_q,
            z_ms2,
            s=14,
            color=spec.color,
            alpha=0.85,
            label=f"2状態MS-CAPM (JB={d_ms2['jb_stat']:.1f}, $p={d_ms2['jb_p']:.3f}$)",
            zorder=3,
        )
        ax_qq.set_xlim(-3.7, 3.7)
        ax_qq.set_ylim(-lim_q, lim_q * 1.24)
        ax_qq.set_title(f"{spec.short_jp}：標準化予測誤差の正規Q-Q比較", fontweight="bold", fontsize=9.6)
        ax_qq.set_ylabel("標本分位点")
        if row_idx == 2:
            ax_qq.set_xlabel("標準正規分布 $\\mathcal{N}(0,1)$ 理論分位点")
        ax_qq.legend(loc="upper left", fontsize=7.3, framealpha=0.92, edgecolor="#cbd2d9")

        # ----------------------------------------------------------------------
        # 右列：二乗誤差 e_t^2 の自己相関 ACF(1..12)
        # ----------------------------------------------------------------------
        ax_acf = axes[row_idx, 2]
        lags = np.arange(1, 13)
        acf_ols2 = compute_acf(ols.pit_z ** 2, max_lag=12)
        acf_ms22 = compute_acf(ms2.pit_z ** 2, max_lag=12)
        ci = 1.96 / math.sqrt(n)

        ax_acf.axhspan(-ci, ci, color="#e2e8f0", alpha=0.65, zorder=1, label="95%有意限界 ($\\pm 1.96/\\sqrt{N}$)")
        ax_acf.axhline(0.0, color="#475569", linewidth=0.8, zorder=2)
        w = 0.36
        ax_acf.bar(
            lags - w / 2.0,
            acf_ols2,
            width=w,
            color="#94a3b8",
            alpha=0.88,
            label=f"1状態OLS $e_t^2$ ($p={d_ols['lb2_p']:.1e}$)",
            zorder=3,
        )
        ax_acf.bar(
            lags + w / 2.0,
            acf_ms22,
            width=w,
            color=spec.color,
            alpha=0.90,
            label=f"2状態MS-CAPM $e_t^2$ ($p={d_ms2['lb2_p']:.3f}$)",
            zorder=4,
        )
        y_top = max(float(np.max(acf_ols2)), float(np.max(acf_ms22)), ci * 1.5)
        y_bot = min(float(np.min(acf_ols2)), float(np.min(acf_ms22)), -ci * 1.3)
        ax_acf.set_ylim(y_bot * 1.15, y_top * 1.48)
        ax_acf.set_xticks(lags)
        ax_acf.set_title(f"{spec.short_jp}：二乗誤差 $e_t^2$ の自己相関（ARCH効果）", fontweight="bold", fontsize=9.6)
        ax_acf.set_ylabel("自己相関係数")
        if row_idx == 2:
            ax_acf.set_xlabel("ラグ（ヶ月）")
        ax_acf.legend(loc="upper right", fontsize=7.2, framealpha=0.92, edgecolor="#cbd2d9")

    pdf_path = OUT_DIR / "fig5_mixture_and_qq_diagnostics.pdf"
    png_path = OUT_DIR / "fig5_mixture_and_qq_diagnostics.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path)
    plt.close(fig)
    return png_path


def main() -> None:
    configure_japanese_font()
    datasets = load_all_stocks()
    models = load_saved_models(datasets)

    pit_rows: List[Dict[str, object]] = []
    regime_cond_rows: List[Dict[str, object]] = []

    for spec in STOCK_SPECS:
        code = spec.code
        df = datasets[code]
        y = df["z_i"].to_numpy()
        x = df["z_m"].to_numpy()

        ols = models[code]["OLS"]
        ms2 = models[code]["MS2"]
        ms3 = models[code]["MS3"]

        # 理論混合超過尖度 vs 標本超過尖度
        theo_kurt_ms2 = theoretical_mixture_excess_kurtosis(ms2.stationary, ms2.var)
        theo_kurt_ms3 = theoretical_mixture_excess_kurtosis(ms3.stationary, ms3.var)

        for m_key, m_label, res, th_k in [
            ("OLS_J1", "1状態OLS-CAPM", ols, 0.0),
            ("MS_J2", "2状態MS-CAPM（PIT残差）", ms2, theo_kurt_ms2),
            ("MS_J3", "3状態MS-CAPM（PIT残差）", ms3, theo_kurt_ms3),
        ]:
            d = normality_and_acf_diagnostics(res.pit_z, lags=12)
            pit_rows.append({
                "stock": code,
                "market": spec.market_code,
                "model_key": m_key,
                "model_label": m_label,
                "theoretical_mix_excess_kurt": th_k,
                **d,
            })
            print(
                f"  [{code} {m_key}] skew={d['skew']:+.2f}, ex_kurt={d['excess_kurt']:+.2f} "
                f"(theo_mix={th_k:.2f}), JB={d['jb_stat']:.2f} (p={d['jb_p']:.4g}), "
                f"LB(e^2) p={d['lb2_p']:.4g}, |e|>3={d['outlier_gt3_pct']:.2f}%"
            )

        # 講義第7回第5部準拠：平滑化最大事後確率によるレジーム別条件付き残差の正規性検定（J=2, J=3）
        for j_label, res in [("J=2", ms2), ("J=3", ms3)]:
            assigned = np.argmax(res.smoothed_prob, axis=1)
            for j in range(res.n_states):
                mask_j = assigned == j
                resid_j = (y[mask_j] - res.beta[j] * x[mask_j]) / res.sd[j]
                dj = normality_and_acf_diagnostics(resid_j, lags=12)
                regime_cond_rows.append({
                    "stock": code,
                    "market": spec.market_code,
                    "model": j_label,
                    "regime": j + 1,
                    "beta_j": float(res.beta[j]),
                    "sd_j_pct": float(res.sd[j] * 100.0),
                    **dj,
                })
                print(
                    f"    -> [{code} {j_label} Regime {j+1}] n={dj['n']}, "
                    f"skew={dj['skew']:+.2f}, ex_kurt={dj['excess_kurt']:+.2f}, "
                    f"JB={dj['jb_stat']:.2f} (p={dj['jb_p']:.4g})"
                )

    pd.DataFrame(pit_rows).to_csv(OUT_DIR / "step3_pit_diagnostics.csv", index=False)
    pd.DataFrame(regime_cond_rows).to_csv(OUT_DIR / "step3_regime_conditional_normality.csv", index=False)

    p5 = plot_fig5_diagnostics(datasets, models)
    print(f"[Step 3] Saved figure: {p5.name}")


if __name__ == "__main__":
    main()
