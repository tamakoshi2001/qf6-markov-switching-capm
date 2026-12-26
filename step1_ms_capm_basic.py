#!/usr/bin/env python3
"""
数量ファイナンス特論Ⅰ「証券投資：理論と実践」第6回課題
Step 1: 基本2状態マルコフ・スイッチングCAPM（MS-CAPM）の推定と3種の状態確率・滞在期間分析

実行内容：
1. GE/SPX, GS/SPX, AMZN/IXIC の月次超過リターンに対し、1状態OLS-CAPMと2状態MS-CAPMを大域的最尤推定
2. 状態別β・残差標準偏差・遷移確率・定常確率・期待滞在期間 E[D_j] = 1/(1-p_jj) を算出
3. 講義第6回第12部・第15部の3種類の状態確率（フィルター確率・1期先予測確率・Kim平滑化確率）を比較可視化
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_qf6")

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ms_capm_core import (
    MAJOR_EVENTS,
    OUT_DIR,
    STOCK_SPECS,
    MSCAPMResult,
    StockSpec,
    configure_japanese_font,
    fit_ms_capm,
    load_all_stocks,
)


def plot_fig1_full_regime_probs(
    datasets: Dict[str, pd.DataFrame],
    ols_results: Dict[str, MSCAPMResult],
    ms2_results: Dict[str, MSCAPMResult],
) -> Path:
    """図1: 3銘柄の全期間における高ボラティリティ状態のフィルター確率・平滑化確率と残差ショックの大きさ。"""
    fig, axes = plt.subplots(3, 1, figsize=(11.2, 9.8), constrained_layout=True)

    for idx, spec in enumerate(STOCK_SPECS):
        ax = axes[idx]
        df = datasets[spec.code]
        ols = ols_results[spec.code]
        res = ms2_results[spec.code]
        dates = df["date"]

        # 背面右軸：1状態OLS残差の絶対値（月率%）を控えめな棒で表示
        ax_r = ax.twinx()
        ax_r.spines["top"].set_visible(False)
        ax_r.grid(False)
        abs_ols_resid_pct = np.abs(df["z_i"].to_numpy() - ols.beta[0] * df["z_m"].to_numpy()) * 100.0
        bar_width = 22 if len(df) > 400 else 25
        ax_r.bar(
            dates,
            abs_ols_resid_pct,
            width=bar_width,
            color="#9aa5b1",
            alpha=0.25,
            label="一定OLS残差 $|\\hat{\\epsilon}_{i,t}^{\\mathrm{OLS}}|$（右軸, %）",
            zorder=1,
        )
        max_r = float(np.max(abs_ols_resid_pct))
        ax_r.set_ylim(0.0, max_r * 1.85)
        ax_r.set_ylabel("|OLS残差| (%)", color="#616e7c", fontsize=8.5)
        ax_r.tick_params(axis="y", labelcolor="#616e7c", labelsize=8.0)

        # 前面左軸：平滑化確率（塗りつぶし＋破線）とフィルター確率（実線）
        ax.set_zorder(ax_r.get_zorder() + 1)
        ax.patch.set_visible(False)

        ax.axhline(1.0, color="#e4e7eb", linestyle="-", linewidth=0.7, zorder=1)
        ax.axhline(0.5, color="#7b8794", linestyle=":", linewidth=0.9, zorder=2)

        ax.fill_between(
            dates,
            0.0,
            res.smoothed_prob[:, 1],
            color=spec.color,
            alpha=0.17,
            label="平滑化確率 $\\Pr(I_t=2\\mid\\mathcal{F}_T)$（事後全体情報）",
            zorder=3,
        )
        ax.plot(
            dates,
            res.smoothed_prob[:, 1],
            color="#222222",
            linestyle="--",
            linewidth=0.95,
            alpha=0.75,
            zorder=4,
        )
        ax.plot(
            dates,
            res.filtered_prob[:, 1],
            color=spec.color,
            linewidth=1.45,
            label="フィルター確率 $\\Pr(I_t=2\\mid\\mathcal{F}_t)$（リアルタイム情報）",
            zorder=5,
        )

        # 歴史的イベントの縦線（[0, 1] 内の重ならない高さに配置、右端イベントは左寄せ）
        d_min, d_max = dates.min(), dates.max()
        span_days = (d_max - d_min).days
        for ev_date_str, ev_label in MAJOR_EVENTS:
            ev_dt = pd.to_datetime(ev_date_str)
            if d_min <= ev_dt <= d_max:
                ax.axvline(ev_dt, color="#52606d", linestyle="-.", linewidth=0.85, alpha=0.65, zorder=2)
                near_right = (d_max - ev_dt).days < 0.12 * span_days
                offset_days = -(45 if len(df) > 400 else 25) if near_right else (45 if len(df) > 400 else 25)
                ha_align = "right" if near_right else "left"
                y_pos = 0.80 if (spec.code == "AMZN" and ev_label == "ITバブル頂点") else 0.90
                ax.text(
                    ev_dt + pd.Timedelta(days=offset_days),
                    y_pos,
                    ev_label,
                    fontsize=7.8,
                    color="#3e4c59",
                    va="top",
                    ha=ha_align,
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.82),
                    zorder=6,
                )

        dur1 = res.expected_duration[0]
        dur2 = res.expected_duration[1]
        ax.set_title(
            f"{spec.label_jp}（$N={res.n_obs}$, "
            f"$\\hat{{\\beta}}_1={res.beta[0]:.2f},\\ \\hat{{\\beta}}_2={res.beta[1]:.2f}$, "
            f"$\\hat{{\\sigma}}_1={res.sd[0]*100:.2f}\\%,\\ \\hat{{\\sigma}}_2={res.sd[1]*100:.2f}\\%$, "
            f"$E[D_1]={dur1:.1f}$ヶ月, $E[D_2]={dur2:.1f}$ヶ月, $\\ln\\mathcal{{L}}={res.loglik:.2f}$）",
            fontweight="bold",
            fontsize=9.7,
        )
        ax.set_ylabel("状態2（高分散）確率")
        # 上部に凡例専用の余白バンド [1.02, 1.20] を確保して曲線との重なりを完全排除
        ax.set_ylim(-0.02, 1.21)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.xaxis.set_major_locator(mdates.YearLocator(10 if len(df) > 400 else 4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax_r.get_legend_handles_labels()
        ax.legend(
            h1 + h2,
            l1 + l2,
            loc="upper left",
            ncol=3,
            framealpha=0.92,
            edgecolor="#cbd2d9",
            fontsize=8.0,
        )

    axes[-1].set_xlabel("年（月次データ）")
    pdf_path = OUT_DIR / "fig1_ms2_regime_probs.pdf"
    png_path = OUT_DIR / "fig1_ms2_regime_probs.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path)
    plt.close(fig)
    return png_path


def plot_fig2_three_probs_zoom(
    datasets: Dict[str, pd.DataFrame],
    ms2_results: Dict[str, MSCAPMResult],
) -> Path:
    """
    図2: 3種類のレジーム確率（1期先予測 π_{t|t-1}・フィルター π_{t|t}・Kim平滑化 γ_t）の拡大比較。
    転換局面における「事後平滑化の先行上昇」「リアルタイム更新」「1期先予測の1期遅れと上下限 [1-p11, p22]」を示す。
    """
    zoom_specs = [
        ("GE", "2006-01-01", "2012-12-31", "GE／S&P 500（2006〜2012年：リーマンショックとGEキャピタル危機）"),
        ("GS", "2007-01-01", "2013-06-30", "GS／S&P 500（2007〜2013年：世界金融危機・欧州債務危機時の短期遷移）"),
        ("AMZN", "1997-07-01", "2005-12-31", "AMZN／NASDAQ総合（1997〜2005年：ドットコムバブル期から成熟期への転換）"),
    ]
    spec_map: Dict[str, StockSpec] = {s.code: s for s in STOCK_SPECS}

    fig, axes = plt.subplots(3, 1, figsize=(11.0, 9.2), constrained_layout=True)

    for idx, (code, start_s, end_s, panel_title) in enumerate(zoom_specs):
        ax = axes[idx]
        spec = spec_map[code]
        df = datasets[code]
        res = ms2_results[code]

        mask = (df["date"] >= pd.to_datetime(start_s)) & (df["date"] <= pd.to_datetime(end_s))
        sub_dates = df.loc[mask, "date"]
        p_prior = res.prior_prob[mask, 1]
        p_filt = res.filtered_prob[mask, 1]
        p_smooth = res.smoothed_prob[mask, 1]

        p11 = res.P[0, 0]
        p22 = res.P[1, 1]
        lower_pred = 1.0 - p11
        upper_pred = p22

        ax.axhline(1.0, color="#e4e7eb", linestyle="-", linewidth=0.7, zorder=1)

        # 平滑化確率
        ax.fill_between(
            sub_dates,
            0.0,
            p_smooth,
            color="#cbd5e1",
            alpha=0.52,
            label="平滑化確率 $\\gamma_{t,2} = \\Pr(I_t=2\\mid\\mathcal{F}_T)$",
            zorder=1,
        )
        ax.plot(
            sub_dates,
            p_smooth,
            color="#334155",
            linestyle="--",
            linewidth=1.35,
            zorder=2,
        )
        # フィルター確率
        ax.plot(
            sub_dates,
            p_filt,
            color=spec.color,
            linewidth=1.85,
            marker="o",
            markersize=2.9,
            label="フィルター確率 $\\pi_{t|t,2} = \\Pr(I_t=2\\mid\\mathcal{F}_t)$",
            zorder=4,
        )
        # 1期先予測確率
        ax.plot(
            sub_dates,
            p_prior,
            color="#d97706",
            linewidth=1.5,
            linestyle="-.",
            marker="s",
            markersize=2.5,
            label="1期先予測確率 $\\pi_{t|t-1,2} = \\Pr(I_t=2\\mid\\mathcal{F}_{t-1})$",
            zorder=3,
        )

        # 1期先予測確率の理論上限 p22・理論下限 1-p11（右余白を少し広げて端に明瞭表示）
        ax.axhline(upper_pred, color="#b45309", linestyle=":", linewidth=0.95, alpha=0.80)
        ax.axhline(lower_pred, color="#b45309", linestyle=":", linewidth=0.95, alpha=0.80)

        d_last = sub_dates.iloc[-1]
        d_pad = d_last + pd.Timedelta(days=200)
        ax.set_xlim(sub_dates.iloc[0] - pd.Timedelta(days=30), d_pad)

        ax.text(
            d_pad - pd.Timedelta(days=12),
            upper_pred,
            f"予測上限\n$p_{{22}}={upper_pred:.3f}$",
            fontsize=7.6,
            color="#92400e",
            ha="right",
            va="center",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#fffbeb", edgecolor="#fcd34d", alpha=0.92),
            zorder=6,
        )
        ax.text(
            d_pad - pd.Timedelta(days=12),
            max(lower_pred, 0.06),
            f"予測下限\n$1-p_{{11}}={lower_pred:.3f}$",
            fontsize=7.6,
            color="#92400e",
            ha="right",
            va="center",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#fffbeb", edgecolor="#fcd34d", alpha=0.92),
            zorder=6,
        )

        ax.set_title(panel_title, fontweight="bold", fontsize=10.0)
        ax.set_ylabel("状態2（高分散）確率")
        # 上部 [1.02, 1.21] を凡例帯に確保し、[0, 1] の曲線と一切重ならないようにする
        ax.set_ylim(-0.04, 1.21)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.xaxis.set_major_locator(mdates.YearLocator(1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.legend(loc="upper left", ncol=3, framealpha=0.93, edgecolor="#cbd2d9", fontsize=8.0)

    axes[-1].set_xlabel("年月")
    pdf_path = OUT_DIR / "fig2_three_probs_comparison.pdf"
    png_path = OUT_DIR / "fig2_three_probs_comparison.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path)
    plt.close(fig)
    return png_path


def main() -> None:
    font_used = configure_japanese_font()
    print(f"[Step 1] Font configured: {font_used}")

    datasets = load_all_stocks()
    ols_results: Dict[str, MSCAPMResult] = {}
    ms2_results: Dict[str, MSCAPMResult] = {}
    summary_rows: List[Dict[str, object]] = []

    for spec in STOCK_SPECS:
        df = datasets[spec.code]
        y = df["z_i"].to_numpy()
        x = df["z_m"].to_numpy()

        ols = fit_ms_capm(y, x, n_states=1)
        ms2 = fit_ms_capm(y, x, n_states=2, switch_beta=True, switch_var=True, include_alpha=False, n_em_starts=64)

        ols_results[spec.code] = ols
        ms2_results[spec.code] = ms2

        out_df = pd.DataFrame({
            "date": df["date"].dt.strftime("%Y-%m-%d"),
            "z_i": y,
            "z_m": x,
            "ols_resid": y - ols.beta[0] * x,
            "prob_low_prior": ms2.prior_prob[:, 0],
            "prob_high_prior": ms2.prior_prob[:, 1],
            "prob_low_filtered": ms2.filtered_prob[:, 0],
            "prob_high_filtered": ms2.filtered_prob[:, 1],
            "prob_low_next_pred": ms2.next_pred_prob[:, 0],
            "prob_high_next_pred": ms2.next_pred_prob[:, 1],
            "prob_low_smoothed": ms2.smoothed_prob[:, 0],
            "prob_high_smoothed": ms2.smoothed_prob[:, 1],
            "beta_predicted": ms2.beta_predicted,
            "beta_filtered": ms2.beta_filtered,
            "beta_smoothed": ms2.beta_smoothed,
            "pit_u": ms2.pit_u,
            "pit_z": ms2.pit_z,
            "std_innov": ms2.std_innov,
        })
        out_df.to_csv(OUT_DIR / f"step1_series_{spec.code}_{spec.market_code}.csv", index=False)

        lr_stat = 2.0 * (ms2.loglik - ols.loglik)
        row = {
            "stock": spec.code,
            "market": spec.market_code,
            "n_obs": ms2.n_obs,
            "start_date": df["date"].iloc[0].strftime("%Y-%m"),
            "end_date": df["date"].iloc[-1].strftime("%Y-%m"),
            "ols_beta": float(ols.beta[0]),
            "ols_var": float(ols.var[0]),
            "ols_sd": float(ols.sd[0]),
            "ols_loglik": float(ols.loglik),
            "ols_aic": float(ols.aic),
            "ols_bic": float(ols.bic),
            "beta_low": float(ms2.beta[0]),
            "beta_high": float(ms2.beta[1]),
            "var_low": float(ms2.var[0]),
            "var_high": float(ms2.var[1]),
            "sd_low": float(ms2.sd[0]),
            "sd_high": float(ms2.sd[1]),
            "sd_ratio": float(ms2.sd[1] / ms2.sd[0]),
            "p11": float(ms2.P[0, 0]),
            "p22": float(ms2.P[1, 1]),
            "expected_dur_low_m": float(ms2.expected_duration[0]),
            "expected_dur_high_m": float(ms2.expected_duration[1]),
            "stationary_low": float(ms2.stationary[0]),
            "stationary_high": float(ms2.stationary[1]),
            "avg_filtered_high": float(np.mean(ms2.filtered_prob[:, 1])),
            "avg_smoothed_high": float(np.mean(ms2.smoothed_prob[:, 1])),
            "corr_filt_smooth": float(np.corrcoef(ms2.filtered_prob[:, 1], ms2.smoothed_prob[:, 1])[0, 1]),
            "mean_abs_diff_filt_smooth": float(np.mean(np.abs(ms2.filtered_prob[:, 1] - ms2.smoothed_prob[:, 1]))),
            "ms2_loglik": float(ms2.loglik),
            "ms2_aic": float(ms2.aic),
            "ms2_bic": float(ms2.bic),
            "delta_loglik_vs_ols": float(ms2.loglik - ols.loglik),
            "lr_stat_vs_ols": float(lr_stat),
            "converged": bool(ms2.converged),
        }
        summary_rows.append(row)
        print(
            f"  {spec.code}/{spec.market_code} (N={ms2.n_obs}): "
            f"beta=({ms2.beta[0]:.4f}, {ms2.beta[1]:.4f}), "
            f"sd=({ms2.sd[0]*100:.2f}%, {ms2.sd[1]*100:.2f}%), "
            f"P_diag=({ms2.P[0,0]:.4f}, {ms2.P[1,1]:.4f}), "
            f"E[D]=({ms2.expected_duration[0]:.1f}m, {ms2.expected_duration[1]:.1f}m), "
            f"logL={ms2.loglik:.2f} (OLS={ols.loglik:.2f}, dAIC={ms2.aic - ols.aic:.2f})"
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUT_DIR / "step1_summary_ms2.csv", index=False)
    with open(OUT_DIR / "step1_summary_ms2.json", "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, ensure_ascii=False, indent=2)

    p1 = plot_fig1_full_regime_probs(datasets, ols_results, ms2_results)
    p2 = plot_fig2_three_probs_zoom(datasets, ms2_results)
    print(f"[Step 1] Saved figures: {p1.name}, {p2.name}")


if __name__ == "__main__":
    main()
