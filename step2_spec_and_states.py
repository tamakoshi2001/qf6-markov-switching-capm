#!/usr/bin/env python3
"""
数量ファイナンス特論Ⅰ「証券投資：理論と実践」第6回課題
Step 2: 「何がレジームを分けるか」の仕様分解（βのみ・分散のみ・両方）と状態数 J=1, 2, 3 の比較検証

講義第6回第6部・第7回第3部〜第4部の論点に対応：
1. J=2 における4仕様の比較：
   - M0: 一定OLS (J=1, k=2)
   - M1: βのみスイッチ・残差分散共通 (J=2, k=5)
   - M2: 残差分散のみスイッチ・β共通 (J=2, k=5)
   - M3: β・残差分散ともスイッチ (J=2, k=6)
   - （参考）M3+α: 切片 α_j もスイッチする一般回帰 (J=2, k=8)
2. 状態数 J=1, 2, 3 の比較（対数尤度・AIC・BIC・遷移確率行列・期待滞在期間・経済的解釈可能性）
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
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ms_capm_core import (
    MAJOR_EVENTS,
    OUT_DIR,
    STOCK_SPECS,
    MSCAPMResult,
    StockSpec,
    build_result_from_params,
    configure_japanese_font,
    fit_ms_capm,
    load_all_stocks,
)


def plot_fig3_spec_decomposition(
    datasets: Dict[str, pd.DataFrame],
    spec_fits: Dict[str, Dict[str, MSCAPMResult]],
) -> Path:
    """
    図3: 「何がレジームを識別しているのか」— 3銘柄における仕様別フィルター確率推移（左列）と
    一定OLSに対する対数尤度改善幅 Δln L の寄与比較（右列）。
    """
    fig = plt.figure(figsize=(12.2, 9.4), constrained_layout=True)
    gs = gridspec.GridSpec(3, 2, figure=fig, width_ratios=[2.85, 1.15])

    for idx, spec in enumerate(STOCK_SPECS):
        code = spec.code
        df = datasets[code]
        dates = df["date"]
        m0 = spec_fits[code]["M0_OLS"]
        m1 = spec_fits[code]["M1_BetaOnly"]
        m2 = spec_fits[code]["M2_VarOnly"]
        m3 = spec_fits[code]["M3_Both"]

        # M1 (βのみ変化) のどちらの状態が M3 の高分散状態に対応するかを相関符号で整列表示（参考値も併記）
        corr_m1_raw = float(np.corrcoef(m1.filtered_prob[:, 1], m3.filtered_prob[:, 1])[0, 1])
        if np.isnan(corr_m1_raw):
            corr_m1_raw = 0.0
        corr_m2 = float(np.corrcoef(m2.filtered_prob[:, 1], m3.filtered_prob[:, 1])[0, 1])

        ax_ts = fig.add_subplot(gs[idx, 0])
        ax_ts.axhline(1.0, color="#e4e7eb", linewidth=0.7, zorder=1)
        ax_ts.axhline(0.5, color="#9aa5b1", linestyle=":", linewidth=0.85, zorder=1)

        # M3 (両方スイッチ) を面塗り
        ax_ts.fill_between(
            dates,
            0.0,
            m3.filtered_prob[:, 1],
            color=spec.color,
            alpha=0.22,
            label=f"M3: 両方変化 ($\\beta_{{I_t}}, \\sigma^2_{{I_t}}$)",
            zorder=2,
        )
        # M2 (分散のみスイッチ) を黒実線/破線で重ねる
        ax_ts.plot(
            dates,
            m2.filtered_prob[:, 1],
            color="#111827",
            linestyle="--",
            linewidth=1.35,
            label=f"M2: 分散のみ変化（M3との相関 $r={corr_m2:.3f}$）",
            zorder=4,
        )
        # M1 (βのみスイッチ: 高β状態確率)
        ax_ts.plot(
            dates,
            m1.filtered_prob[:, 1],
            color="#dc2626" if code != "AMZN" else "#7c3aed",
            linestyle="-.",
            linewidth=1.25,
            alpha=0.90,
            label=f"M1: $\\beta$のみ変化・状態2（高$\\beta$, $r={corr_m1_raw:.3f}$）",
            zorder=3,
        )

        ax_ts.set_title(
            f"{spec.label_jp}：仕様別のフィルター状態確率推移",
            fontweight="bold",
            fontsize=9.8,
        )
        ax_ts.set_ylabel("状態2フィルター確率")
        ax_ts.set_ylim(-0.03, 1.22)
        ax_ts.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax_ts.xaxis.set_major_locator(mdates.YearLocator(10 if len(df) > 400 else 4))
        ax_ts.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax_ts.legend(loc="upper left", ncol=3, fontsize=7.6, framealpha=0.92, edgecolor="#cbd2d9")
        if idx == 2:
            ax_ts.set_xlabel("年（月次データ）")

        # 右列：対数尤度改善幅 Δln L = ln L(M) - ln L(OLS) の比較棒グラフ
        ax_bar = fig.add_subplot(gs[idx, 1])
        dll_m1 = m1.loglik - m0.loglik
        dll_m2 = m2.loglik - m0.loglik
        dll_m3 = m3.loglik - m0.loglik
        share_var = (dll_m2 / dll_m3 * 100.0) if dll_m3 > 0 else 0.0

        labels_b = ["M1: $\\beta$のみ\n($k=5$)", "M2: 分散のみ\n($k=5$)", "M3: 両方変化\n($k=6$)"]
        vals_b = [dll_m1, dll_m2, dll_m3]
        colors_b = ["#f59e0b", "#334155", spec.color]

        bars = ax_bar.barh(labels_b, vals_b, color=colors_b, alpha=0.88, height=0.56)
        max_v = max(vals_b) if max(vals_b) > 0 else 1.0
        ax_bar.set_xlim(0.0, max_v * 1.34)
        for bar, v in zip(bars, vals_b):
            ax_bar.text(
                v + max_v * 0.03,
                bar.get_y() + bar.get_height() / 2.0,
                f"+{v:.2f}",
                va="center",
                ha="left",
                fontsize=8.3,
                fontweight="bold",
                color="#1f2933",
            )
        ax_bar.set_title(
            f"$\\Delta\\ln\\mathcal{{L}}$（分散単独で {share_var:.1f}% 説明）",
            fontweight="bold",
            fontsize=9.5,
        )
        if idx == 2:
            ax_bar.set_xlabel("一定OLSからの対数尤度改善 $\\Delta\\ln\\mathcal{L}$")

    pdf_path = OUT_DIR / "fig3_spec_decomposition.pdf"
    png_path = OUT_DIR / "fig3_spec_decomposition.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path)
    plt.close(fig)
    return png_path


def plot_fig4_j2_vs_j3(
    datasets: Dict[str, pd.DataFrame],
    j_fits: Dict[str, Dict[int, MSCAPMResult]],
) -> Path:
    """
    図4: 状態数 J=1, 2, 3 のモデル選択基準（上段）と、
    講義第7回第4部で取り上げられた GE／S&P 500 における3状態MS-CAPMの状態別フィルター確率推移（下3段）。
    """
    fig = plt.figure(figsize=(11.4, 10.2), constrained_layout=True)
    gs = gridspec.GridSpec(4, 1, figure=fig, height_ratios=[1.15, 1.0, 1.0, 1.0])

    # 上段：3銘柄×状態数 J=1,2,3 の ΔAIC・ΔBIC（J=1 OLS基準からの改善幅 = OLS - Model、大きいほど良）
    ax_top = fig.add_subplot(gs[0, 0])
    x_pos = np.arange(len(STOCK_SPECS))
    width = 0.18

    aic_j2 = [j_fits[s.code][1].aic - j_fits[s.code][2].aic for s in STOCK_SPECS]
    aic_j3 = [j_fits[s.code][1].aic - j_fits[s.code][3].aic for s in STOCK_SPECS]
    bic_j2 = [j_fits[s.code][1].bic - j_fits[s.code][2].bic for s in STOCK_SPECS]
    bic_j3 = [j_fits[s.code][1].bic - j_fits[s.code][3].bic for s in STOCK_SPECS]

    b1 = ax_top.bar(x_pos - 1.5 * width, aic_j2, width, label="$J=2$: AIC改善幅 ($\\mathrm{AIC}_1 - \\mathrm{AIC}_2$)", color="#2563eb", alpha=0.88)
    b2 = ax_top.bar(x_pos - 0.5 * width, aic_j3, width, label="$J=3$: AIC改善幅 ($\\mathrm{AIC}_1 - \\mathrm{AIC}_3$)", color="#0ea5e9", alpha=0.88)
    b3 = ax_top.bar(x_pos + 0.5 * width, bic_j2, width, label="$J=2$: BIC改善幅 ($\\mathrm{BIC}_1 - \\mathrm{BIC}_2$)", color="#16a34a", alpha=0.88)
    b4 = ax_top.bar(x_pos + 1.5 * width, bic_j3, width, label="$J=3$: BIC改善幅 ($\\mathrm{BIC}_1 - \\mathrm{BIC}_3$)", color="#84cc16", alpha=0.88)

    ax_top.axhline(0.0, color="#52606d", linewidth=0.8, zorder=1)
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            y_txt = h + 3.5 if h >= 0 else h - 3.5
            va_txt = "bottom" if h >= 0 else "top"
            ax_top.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_txt,
                f"{h:.1f}",
                ha="center",
                va=va_txt,
                fontsize=7.7,
                color="#1f2933",
            )

    max_h = max(aic_j3 + aic_j2)
    ax_top.set_ylim(-24.0, max_h * 1.38)
    ax_top.set_xticks(x_pos)
    ax_top.set_xticklabels([f"{s.label_jp} ($N={j_fits[s.code][1].n_obs}$)" for s in STOCK_SPECS], fontweight="bold")
    ax_top.set_ylabel("情報量規準の改善量（正ほど優位）")
    ax_top.set_title(
        "3銘柄における状態数 $J=2$（$k=6$）と $J=3$（$k=12$）の情報量規準改善幅（対 $J=1$ 一定OLS基準）",
        fontweight="bold",
        fontsize=10.0,
    )
    ax_top.legend(loc="upper center", ncol=2, fontsize=8.0, framealpha=0.93, edgecolor="#cbd2d9")

    # 下3段：GE/SPX における J=3 MS-CAPM の3つのレジーム確率（講義第7回第4部の検証）
    ge_df = datasets["GE"]
    ge_dates = ge_df["date"]
    ge_j3 = j_fits["GE"][3]
    state_colors = ["#0f766e", "#2563eb", "#dc2626"]
    state_names = [
        "状態1（低ボラティリティ安定局面）",
        "状態2（中ボラティリティ構造変化局面）",
        "状態3（高ボラティリティ危機ストレス局面）",
    ]

    d_min, d_max = ge_dates.min(), ge_dates.max()
    span_days = (d_max - d_min).days

    for s_idx in range(3):
        ax = fig.add_subplot(gs[s_idx + 1, 0])
        ax.axhline(1.0, color="#e4e7eb", linewidth=0.7, zorder=1)
        ax.axhline(0.5, color="#9aa5b1", linestyle=":", linewidth=0.85, zorder=1)

        ax.fill_between(
            ge_dates,
            0.0,
            ge_j3.smoothed_prob[:, s_idx],
            color=state_colors[s_idx],
            alpha=0.16,
            label=f"平滑化確率 $\\Pr(I_t={s_idx+1}\\mid\\mathcal{{F}}_T)$",
            zorder=2,
        )
        ax.plot(
            ge_dates,
            ge_j3.filtered_prob[:, s_idx],
            color=state_colors[s_idx],
            linewidth=1.35,
            label=f"フィルター確率 $\\Pr(I_t={s_idx+1}\\mid\\mathcal{{F}}_t)$",
            zorder=4,
        )

        for ev_date_str, ev_label in MAJOR_EVENTS:
            ev_dt = pd.to_datetime(ev_date_str)
            if d_min <= ev_dt <= d_max:
                ax.axvline(ev_dt, color="#52606d", linestyle="-.", linewidth=0.8, alpha=0.6, zorder=2)
                if s_idx == 2:
                    near_right = (d_max - ev_dt).days < 0.12 * span_days
                    offset_days = -45 if near_right else 45
                    ha_align = "right" if near_right else "left"
                    ax.text(
                        ev_dt + pd.Timedelta(days=offset_days),
                        0.88,
                        ev_label,
                        fontsize=7.6,
                        color="#3e4c59",
                        va="top",
                        ha=ha_align,
                        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.82),
                        zorder=5,
                    )

        p_ii = ge_j3.P[s_idx, s_idx]
        dur_i = ge_j3.expected_duration[s_idx]
        pi_i = ge_j3.stationary[s_idx]
        ax.set_title(
            f"GE／S&P 500（$J=3$）{state_names[s_idx]}："
            f"$\\hat{{\\beta}}_{s_idx+1}={ge_j3.beta[s_idx]:.3f}$, "
            f"$\\hat{{\\sigma}}_{s_idx+1}={ge_j3.sd[s_idx]*100:.2f}\\%$, "
            f"$p_{{{s_idx+1}{s_idx+1}}}={p_ii:.3f}$"
            f"（期待滞在 $E[D_{s_idx+1}]={dur_i:.1f}$ヶ月, 定常確率 $\\pi^*_{s_idx+1}={pi_i*100:.1f}\\%$）",
            fontweight="bold",
            fontsize=9.4,
        )
        ax.set_ylabel(f"状態{s_idx+1}確率")
        ax.set_ylim(-0.03, 1.22)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.xaxis.set_major_locator(mdates.YearLocator(10))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.legend(loc="upper left", ncol=2, fontsize=7.8, framealpha=0.92, edgecolor="#cbd2d9")

    ax.set_xlabel("年（月次データ：1962年2月〜2021年10月）")

    pdf_path = OUT_DIR / "fig4_j2_vs_j3_regimes.pdf"
    png_path = OUT_DIR / "fig4_j2_vs_j3_regimes.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path)
    plt.close(fig)
    return png_path


def main() -> None:
    configure_japanese_font()
    datasets = load_all_stocks()

    spec_fits: Dict[str, Dict[str, MSCAPMResult]] = {}
    j_fits: Dict[str, Dict[int, MSCAPMResult]] = {}
    spec_rows: List[Dict[str, object]] = []
    j3_rows: List[Dict[str, object]] = []

    for spec in STOCK_SPECS:
        code = spec.code
        df = datasets[code]
        y = df["z_i"].to_numpy()
        x = df["z_m"].to_numpy()

        print(f"[Step 2] Estimating specifications for {code}/{spec.market_code}...")
        m0 = fit_ms_capm(y, x, n_states=1)
        m1 = fit_ms_capm(y, x, n_states=2, switch_beta=True, switch_var=False, include_alpha=False, n_em_starts=64, seed=202611)
        m2 = fit_ms_capm(y, x, n_states=2, switch_beta=False, switch_var=True, include_alpha=False, n_em_starts=64, seed=202612)
        m3 = fit_ms_capm(y, x, n_states=2, switch_beta=True, switch_var=True, include_alpha=False, n_em_starts=64, seed=202606)
        m3_alpha = fit_ms_capm(y, x, n_states=2, switch_beta=True, switch_var=True, include_alpha=True, n_em_starts=64, seed=202613)
        j3 = fit_ms_capm(y, x, n_states=3, switch_beta=True, switch_var=True, include_alpha=False, n_em_starts=96, n_polish_top=8, seed=202633)

        spec_fits[code] = {
            "M0_OLS": m0,
            "M1_BetaOnly": m1,
            "M2_VarOnly": m2,
            "M3_Both": m3,
            "M3_WithAlpha": m3_alpha,
        }
        j_fits[code] = {1: m0, 2: m3, 3: j3}

        # J=3 の状態確率系列も保存
        j3_df = pd.DataFrame({
            "date": df["date"].dt.strftime("%Y-%m-%d"),
            "filt_s1": j3.filtered_prob[:, 0],
            "filt_s2": j3.filtered_prob[:, 1],
            "filt_s3": j3.filtered_prob[:, 2],
            "smooth_s1": j3.smoothed_prob[:, 0],
            "smooth_s2": j3.smoothed_prob[:, 1],
            "smooth_s3": j3.smoothed_prob[:, 2],
            "beta_filtered": j3.beta_filtered,
            "pit_z": j3.pit_z,
        })
        j3_df.to_csv(OUT_DIR / f"step2_j3_series_{code}_{spec.market_code}.csv", index=False)

        for model_key, model_label, res in [
            ("M0_OLS", "J=1 一定OLS", m0),
            ("M1_BetaOnly", "J=2 βのみ変化（分散共通）", m1),
            ("M2_VarOnly", "J=2 分散のみ変化（β共通）", m2),
            ("M3_Both", "J=2 両方変化（基本MS-CAPM）", m3),
            ("M3_WithAlpha", "J=2 両方＋切片α変化", m3_alpha),
            ("M4_J3_Both", "J=3 両方変化（3状態MS-CAPM）", j3),
        ]:
            corr_with_m3 = np.nan
            if res.n_states == 2:
                corr_with_m3 = float(np.corrcoef(res.filtered_prob[:, 1], m3.filtered_prob[:, 1])[0, 1])
            spec_rows.append({
                "stock": code,
                "market": spec.market_code,
                "model_key": model_key,
                "model_label": model_label,
                "n_states": res.n_states,
                "n_params": res.n_params,
                "alpha": "|".join(f"{v:.5f}" for v in res.alpha),
                "beta": "|".join(f"{v:.4f}" for v in res.beta),
                "sd_pct": "|".join(f"{v*100:.2f}" for v in res.sd),
                "diag_P": "|".join(f"{v:.4f}" for v in np.diag(res.P)),
                "expected_dur_m": "|".join(f"{v:.1f}" for v in res.expected_duration),
                "stationary": "|".join(f"{v:.3f}" for v in res.stationary),
                "loglik": float(res.loglik),
                "delta_loglik_vs_ols": float(res.loglik - m0.loglik),
                "aic": float(res.aic),
                "delta_aic_vs_ols": float(res.aic - m0.aic),
                "bic": float(res.bic),
                "delta_bic_vs_ols": float(res.bic - m0.bic),
                "corr_filt_prob_with_m3": corr_with_m3,
            })

        j3_rows.append({
            "stock": code,
            "market": spec.market_code,
            "n_obs": j3.n_obs,
            "betas": [float(v) for v in j3.beta],
            "sds_pct": [float(v * 100.0) for v in j3.sd],
            "P": [[float( val) for val in row] for row in j3.P],
            "expected_durations_m": [float(v) for v in j3.expected_duration],
            "stationary": [float(v) for v in j3.stationary],
            "loglik_j1": float(m0.loglik),
            "loglik_j2": float(m3.loglik),
            "loglik_j3": float(j3.loglik),
            "aic_j1": float(m0.aic),
            "aic_j2": float(m3.aic),
            "aic_j3": float(j3.aic),
            "bic_j1": float(m0.bic),
            "bic_j2": float(m3.bic),
            "bic_j3": float(j3.bic),
        })

        dll_m1 = m1.loglik - m0.loglik
        dll_m2 = m2.loglik - m0.loglik
        dll_m3 = m3.loglik - m0.loglik
        print(
            f"  [{code}] dLogL vs OLS: BetaOnly={dll_m1:+.2f}, VarOnly={dll_m2:+.2f} ({dll_m2/dll_m3*100:.1f}%), Both(J=2)={dll_m3:+.2f} | "
            f"Corr(VarOnly, Both)={np.corrcoef(m2.filtered_prob[:,1], m3.filtered_prob[:,1])[0,1]:.4f}"
        )
        print(
            f"  [{code}] J=3: beta={[round(v,3) for v in j3.beta]}, sd%={[round(v*100,2) for v in j3.sd]}, "
            f"diagP={[round(v,3) for v in np.diag(j3.P)]}, logL={j3.loglik:.2f} (AIC: J2={m3.aic:.2f} vs J3={j3.aic:.2f}; BIC: J2={m3.bic:.2f} vs J3={j3.bic:.2f})"
        )

    pd.DataFrame(spec_rows).to_csv(OUT_DIR / "step2_spec_comparison.csv", index=False)
    with open(OUT_DIR / "step2_j3_details.json", "w", encoding="utf-8") as f:
        json.dump(j3_rows, f, ensure_ascii=False, indent=2)

    p3 = plot_fig3_spec_decomposition(datasets, spec_fits)
    p4 = plot_fig4_j2_vs_j3(datasets, j_fits)
    print(f"[Step 2] Saved figures: {p3.name}, {p4.name}")


def replot_fig4_from_saved() -> None:
    configure_japanese_font()
    datasets = load_all_stocks()
    s1 = {r["stock"]: r for r in json.loads((OUT_DIR / "step1_summary_ms2.json").read_text(encoding="utf-8"))}
    j3_list = {r["stock"]: r for r in json.loads((OUT_DIR / "step2_j3_details.json").read_text(encoding="utf-8"))}
    j_fits: Dict[str, Dict[int, MSCAPMResult]] = {}
    for spec in STOCK_SPECS:
        code = spec.code
        df = datasets[code]
        y = df["z_i"].to_numpy()
        x = df["z_m"].to_numpy()
        m0 = fit_ms_capm(y, x, n_states=1)
        r2 = s1[code]
        P2 = np.array([[r2["p11"], 1.0 - r2["p11"]], [1.0 - r2["p22"], r2["p22"]]])
        m2 = build_result_from_params(
            y, x, np.zeros(2), np.array([r2["beta_low"], r2["beta_high"]]),
            np.array([r2["var_low"], r2["var_high"]]), P2, True, True, False
        )
        r3 = j3_list[code]
        m3 = build_result_from_params(
            y, x, np.zeros(3), np.array(r3["betas"]),
            (np.array(r3["sds_pct"]) / 100.0) ** 2, np.array(r3["P"]), True, True, False
        )
        j_fits[code] = {1: m0, 2: m2, 3: m3}
    p4 = plot_fig4_j2_vs_j3(datasets, j_fits)
    print(f"[Step 2] Re-plotted {p4.name}")


if __name__ == "__main__":
    import sys
    if "--replot-fig4" in sys.argv:
        replot_fig4_from_saved()
    else:
        main()
