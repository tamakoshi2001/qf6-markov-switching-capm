#!/usr/bin/env python3
"""
第6回レポート（第二案）の図を「1図1主張」に絞って描き直す。

既存の step1〜step5 が出力した CSV / JSON を読み込むだけで、推定はやり直さない。
例外は図F（KF・PF・MS の残差ボラティリティ比較）で、粒子フィルタの軌跡は保存されていないため、
step4 と同一のパラメータ・乱数シードで粒子フィルタを再実行する。

出力: output_py/figv2_*.pdf / .png（既存の図は上書きしない）

配色の規則（全図共通）:
  MS-CAPM（主役）        = 濃い青
  比較相手（PF, 36ヶ月窓） = 橙
  参考・背景             = 灰
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_qf6")

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from ms_capm_core import OUT_DIR, build_result_from_params, configure_japanese_font, load_all_stocks
from step4_compare_kf_pf import KF_PF_REF_PARAMS, run_pf_sv_forward

MS = "#1f4e8c"
MS_FILL = "#c7d6ea"
COMP = "#d9480f"
GRAY = "#8a96a3"
GRAY_LIGHT = "#d5dbe1"
TEXT = "#334155"

NAMES = {"GE": "GE／S&P 500", "GS": "GS／S&P 500", "AMZN": "AMZN／NASDAQ総合"}
MARKET = {"GE": "SPX", "GS": "SPX", "AMZN": "IXIC"}


def save(fig: plt.Figure, stem: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}")
    plt.close(fig)
    print(f"saved {stem}")


def series1(code: str) -> pd.DataFrame:
    return pd.read_csv(OUT_DIR / f"step1_series_{code}_{MARKET[code]}.csv", parse_dates=["date"])


def year_axis(ax, step: int) -> None:
    ax.xaxis.set_major_locator(mdates.YearLocator(step))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def note(ax, x, y, s, ha="left", va="top", color=TEXT, size=8.0, **kw):
    ax.text(x, y, s, ha=ha, va=va, fontsize=size, color=color,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.85), **kw)


# ----------------------------------------------------------------------------
# 図A: 高分散状態の平滑化確率と出来事の対応（旧図1）
# ----------------------------------------------------------------------------
def fig_a() -> None:
    labels = {
        "GE": [("2002-07", "CP比率の\n引き下げ"), ("2009-03", "金融危機・\nGEキャピタル"), ("2018-10", "業績悪化・\n減損・コロナ"),
               ("1987-10", "ブラックマンデー\n（市場連動のため反応せず）")],
        "GS": [("2000-04", "ITバブル期"), ("2008-07", "世界金融危機"), ("2010-04", "SEC\n提訴"),
               ("2012-01", "欧州債務\n危機"), ("2016-11", "大統領選後の\n金融株急騰"), ("2018-10", "1MDB\n問題"),
               ("2020-03", "コロナ禍\n（βで説明され\n反応せず）")],
        "AMZN": [("2000-03", "ドットコム期（1997〜2002）"), ("2012-01", "2003年以降は低分散状態に定着")],
    }
    fig, axes = plt.subplots(3, 1, figsize=(10.0, 6.6), constrained_layout=True,
                             gridspec_kw={"height_ratios": [1, 1, 1]})
    for ax, code in zip(axes, ["GE", "GS", "AMZN"]):
        df = series1(code)
        p = df["prob_high_smoothed"].to_numpy()
        ax.fill_between(df["date"], 0, p, color=MS_FILL, step="mid", linewidth=0)
        ax.plot(df["date"], p, color=MS, linewidth=1.0, drawstyle="steps-mid")
        ax.set_ylim(0, 1.32)
        ax.set_yticks([0, 0.5, 1.0])
        ax.set_xlim(df["date"].iloc[0], df["date"].iloc[-1])
        ax.set_title(NAMES[code], loc="left", fontweight="bold", fontsize=10)
        ax.grid(axis="x", visible=False)
        for d, s in labels[code]:
            t = pd.Timestamp(d)
            if (code == "GE" and d.startswith("1987")) or (code == "GS" and d.startswith("2020")):
                ax.axvline(t, color=GRAY, linestyle=":", linewidth=1.0)
                note(ax, t, 0.62 if code == "GE" else 0.88, s, ha="center", va="center", color=GRAY, size=7.6)
            elif code == "AMZN" and d.startswith("2012"):
                note(ax, t, 0.55, s, ha="center", va="center", color=GRAY, size=8.0)
            else:
                note(ax, t, 1.28, s, ha="center", va="top", size=7.8)
        year_axis(ax, 10 if code == "GE" else 4)
    axes[1].set_ylabel("高分散状態（状態2）の平滑化確率 $\\Pr(I_t=2\\mid\\mathcal{F}_T)$")
    save(fig, "figv2_a_regime_probs")


# ----------------------------------------------------------------------------
# 図B: 3種類の状態確率の違い（旧図2）
#   左: GS で予測確率の上限と1ヶ月遅れ / 右: GE で平滑化が危機途中の谷を埋める
# ----------------------------------------------------------------------------
def fig_b() -> None:
    summ = {r["stock"]: r for r in json.loads((OUT_DIR / "step1_summary_ms2.json").read_text(encoding="utf-8"))}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 3.6), constrained_layout=True)

    # (a) GS
    df = series1("GS")
    sub = df[(df["date"] >= "2009-10-01") & (df["date"] <= "2012-09-30")]
    p22, p11 = summ["GS"]["p22"], summ["GS"]["p11"]
    ax1.axhspan(p22, 1.05, color="#f1f3f5", zorder=0)
    ax1.axhline(p22, color=COMP, linestyle=":", linewidth=1.0)
    ax1.plot(sub["date"], sub["prob_high_filtered"], color=MS, linewidth=1.8, label="フィルター確率 $\\pi_{t|t}$")
    ax1.plot(sub["date"], sub["prob_high_prior"], color=COMP, linewidth=1.6, linestyle="--",
             label="1期先予測確率 $\\pi_{t|t-1}$")
    note(ax1, pd.Timestamp("2010-11-15"), 0.93,
         f"予測確率はこの線を超えない\n（上限 $p_{{22}}={p22:.3f}$）", ha="left", va="top", color=COMP, size=7.8)
    # 1ヶ月遅れの矢印（2012年2月のピーク）
    pk = sub.loc[sub["prob_high_filtered"].idxmax()]
    nxt = sub[sub["date"] > pk["date"]].iloc[0]
    ax1.annotate("", xy=(nxt["date"], nxt["prob_high_prior"]), xytext=(pk["date"], pk["prob_high_filtered"]),
                 arrowprops=dict(arrowstyle="->", color=TEXT, linewidth=1.0))
    note(ax1, pk["date"] + pd.Timedelta(days=75), 0.66, "← 予測確率は\n1ヶ月遅れて追随", ha="left", va="center", size=7.8)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("状態2の確率")
    ax1.set_title("(a) GS：予測確率は上限で頭打ちになり、1ヶ月遅れる", loc="left", fontweight="bold", fontsize=9.6)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=7.8, frameon=False)
    year_axis(ax1, 1)

    # (b) GE
    df = series1("GE")
    sub = df[(df["date"] >= "2007-07-01") & (df["date"] <= "2011-06-30")]
    ax2.fill_between(sub["date"], 0, sub["prob_high_smoothed"], color=MS_FILL, linewidth=0,
                     label="平滑化確率 $\\gamma_{t}$（全期間の情報）")
    ax2.plot(sub["date"], sub["prob_high_filtered"], color=MS, linewidth=1.8, label="フィルター確率 $\\pi_{t|t}$（その時点まで）")
    dip = sub[(sub["date"] >= "2008-09-01") & (sub["date"] <= "2009-03-31")]
    dmin = dip.loc[dip["prob_high_filtered"].idxmin()]
    ax2.annotate("危機の途中で穏やかな月が続き\nフィルター確率は一時低下",
                 xy=(dmin["date"], dmin["prob_high_filtered"]), xytext=(pd.Timestamp("2009-10-01"), 0.38),
                 fontsize=7.8, color=TEXT, ha="left",
                 arrowprops=dict(arrowstyle="->", color=TEXT, linewidth=1.0))
    note(ax2, pd.Timestamp("2008-04-01"), 1.02, "平滑化確率は2008〜2010年を\n一続きの危機として再構成",
         ha="left", va="bottom", color=MS, size=7.8)
    ax2.set_ylim(0, 1.25)
    ax2.set_yticks([0, 0.5, 1.0])
    ax2.set_title("(b) GE：平滑化確率は危機途中の谷を埋める", loc="left", fontweight="bold", fontsize=9.6)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=7.8, frameon=False)
    year_axis(ax2, 1)
    save(fig, "figv2_b_three_probs")


# ----------------------------------------------------------------------------
# 図C: 対数尤度改善のほぼ全量は分散の切り替えで得られる（旧図3）
# ----------------------------------------------------------------------------
def fig_c() -> None:
    d = pd.read_csv(OUT_DIR / "step2_spec_comparison.csv")
    codes = ["GE", "GS", "AMZN"]
    models = [("M1_BetaOnly", "M1：$\\beta$のみ変化", GRAY_LIGHT),
              ("M2_VarOnly", "M2：分散のみ変化", MS),
              ("M3_Both", "M3：両方変化（基準）", "#8fa9cc")]
    fig, ax = plt.subplots(figsize=(8.6, 3.3), constrained_layout=True)
    h = 0.24
    for i, code in enumerate(codes):
        base = float(d[(d.stock == code) & (d.model_key == "M3_Both")]["delta_loglik_vs_ols"].iloc[0])
        for j, (key, lab, col) in enumerate(models):
            v = float(d[(d.stock == code) & (d.model_key == key)]["delta_loglik_vs_ols"].iloc[0])
            share = 100.0 * v / base
            y = i + (j - 1) * h
            ax.barh(y, share, height=h * 0.92, color=col, label=lab if i == 0 else None)
            bold = key == "M2_VarOnly"
            ax.text(share + 1.2, y, f"{share:.1f}%（$\\Delta\\ln\\mathcal{{L}}$={v:+.1f}）", va="center",
                    fontsize=7.8, color=MS if bold else TEXT, fontweight="bold" if bold else "normal")
    ax.set_yticks(range(3))
    ax.set_yticklabels([NAMES[c] for c in codes])
    ax.invert_yaxis()
    ax.set_xlim(0, 135)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.axvline(100, color=GRAY, linestyle=":", linewidth=1.0)
    ax.set_xlabel("一定OLSからの対数尤度改善幅（M3を100%とした割合）")
    ax.grid(axis="y", visible=False)
    handles, labels_ = ax.get_legend_handles_labels()
    ax.legend(handles, labels_, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, fontsize=8.0, frameon=False)
    save(fig, "figv2_c_spec_decomposition")


# ----------------------------------------------------------------------------
# 図D: 状態数は J=2 で十分（左）、GE の J=3 は持続的な3層に分かれる（右）（旧図4）
# ----------------------------------------------------------------------------
def fig_d() -> None:
    j3 = {r["stock"]: r for r in json.loads((OUT_DIR / "step2_j3_details.json").read_text(encoding="utf-8"))}
    s1 = {r["stock"]: r for r in json.loads((OUT_DIR / "step1_summary_ms2.json").read_text(encoding="utf-8"))}
    codes = ["GE", "GS", "AMZN"]
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(11.0, 3.4), constrained_layout=True,
                                   gridspec_kw={"width_ratios": [1, 2.6]})
    vals = [j3[c]["bic_j3"] - s1[c]["ms2_bic"] for c in codes]
    axl.bar(range(3), vals, color=MS, width=0.6)
    for i, v in enumerate(vals):
        axl.text(i, v + 0.8, f"+{v:.1f}", ha="center", va="bottom", fontsize=8.2, color=MS, fontweight="bold")
    axl.axhline(0, color=TEXT, linewidth=0.8)
    axl.set_xticks(range(3))
    axl.set_xticklabels(codes)
    axl.set_ylim(0, max(vals) * 1.3)
    axl.set_ylabel("$\\mathrm{BIC}_{J=3}-\\mathrm{BIC}_{J=2}$\n（正なら $J=2$ を選択）")
    axl.set_title("(a) 全銘柄で $J=2$ が選ばれる", loc="left", fontweight="bold", fontsize=9.6)
    axl.grid(axis="x", visible=False)

    df = pd.read_csv(OUT_DIR / "step2_j3_series_GE_SPX.csv", parse_dates=["date"])
    r = j3["GE"]
    cols = ["#dbe4f0", "#8fa9cc", MS]
    labs = [f"状態{k+1}：$\\hat\\sigma$={r['sds_pct'][k]:.1f}%，期待滞在 {r['expected_durations_m'][k]:.0f}ヶ月"
            for k in range(3)]
    axr.stackplot(df["date"], df["smooth_s1"], df["smooth_s2"], df["smooth_s3"], colors=cols, labels=labs,
                  linewidth=0)
    axr.set_ylim(0, 1)
    axr.set_xlim(df["date"].iloc[0], df["date"].iloc[-1])
    axr.set_yticks([0, 0.5, 1.0])
    axr.set_ylabel("平滑化確率（積み上げ）")
    axr.set_title("(b) GE の $J=3$：低・中・高ボラティリティの持続的な3層", loc="left", fontweight="bold", fontsize=9.6)
    axr.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=7.6, frameon=False)
    axr.grid(visible=False)
    year_axis(axr, 10)
    save(fig, "figv2_d_j2_vs_j3")


# ----------------------------------------------------------------------------
# 図E: 正規Q-Qプロット（旧図5）
# ----------------------------------------------------------------------------
def qq(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = np.sort(z[np.isfinite(z)])
    n = len(z)
    return stats.norm.ppf((np.arange(1, n + 1) - 0.5) / n), z


def fig_e() -> None:
    pit = pd.read_csv(OUT_DIR / "step3_pit_diagnostics.csv")
    s1 = {r["stock"]: r for r in json.loads((OUT_DIR / "step1_summary_ms2.json").read_text(encoding="utf-8"))}

    def jbp(code, key):
        p = float(pit[(pit.stock == code) & (pit.model_key == key)]["jb_p"].iloc[0])
        return "$p<0.001$" if p < 0.001 else f"$p={p:.3f}$"

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.7), constrained_layout=True, sharey=True)
    for ax, code in zip(axes, ["GE", "GS", "AMZN"]):
        df = series1(code)
        z_ols = (df["ols_resid"] / s1[code]["ols_sd"]).to_numpy()
        q, s = qq(z_ols)
        ax.scatter(q, s, s=9, color=GRAY_LIGHT, edgecolor=GRAY, linewidth=0.3, label=f"一定OLS（JB {jbp(code, 'OLS_J1')}）",
                   zorder=2)
        if code == "AMZN":
            zz = pd.read_csv(OUT_DIR / "step2_j3_series_AMZN_IXIC.csv")["pit_z"].to_numpy()
            lab = f"3状態MS（JB {jbp(code, 'MS_J3')}）"
        else:
            zz = df["pit_z"].to_numpy()
            lab = f"2状態MS（JB {jbp(code, 'MS_J2')}）"
        q, s = qq(zz)
        ax.scatter(q, s, s=9, color=MS, linewidth=0, label=lab, zorder=3)
        ax.plot([-4, 4], [-4, 4], color=TEXT, linewidth=0.9, linestyle="--", zorder=1)
        ax.set_xlim(-3.6, 3.6)
        ax.set_ylim(-6, 7.5)
        ax.set_title(NAMES[code], loc="left", fontweight="bold", fontsize=9.8)
        ax.set_xlabel("標準正規分布の理論分位点")
        ax.legend(loc="upper left", fontsize=7.6, framealpha=0.92, markerscale=1.6)
    axes[0].set_ylabel("標準化予測誤差の標本分位点")
    save(fig, "figv2_e_qq")


# ----------------------------------------------------------------------------
# 図F: 残差ボラティリティの推移（GE：階段状 / AMZN：連続的減衰）（旧図6）
# ----------------------------------------------------------------------------
def fig_f() -> None:
    datasets = load_all_stocks()
    s1 = {r["stock"]: r for r in json.loads((OUT_DIR / "step1_summary_ms2.json").read_text(encoding="utf-8"))}
    comp = pd.read_csv(OUT_DIR / "step4_cross_model_comparison.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.6), constrained_layout=True)
    titles = {"GE": "(a) GE：当てはまりに大きな差はない",
              "AMZN": "(b) AMZN：粒子フィルタのほうが当てはまる"}
    for ax, code in zip(axes, ["GE", "AMZN"]):
        df = datasets[code]
        y, x = df["z_i"].to_numpy(), df["z_m"].to_numpy()
        ref = KF_PF_REF_PARAMS[code]
        pf_ll, _, pf_sd, _ = run_pf_sv_forward(y, x, ref["b0"], ref["B0"], ref["pf_sigma_nu2"], ref["pf_mu_h"],
                                               ref["pf_phi_h"], ref["pf_sigma_eta2"], n_particles=15000, seed=20260599)
        r = s1[code]
        P2 = np.array([[r["p11"], 1 - r["p11"]], [1 - r["p22"], r["p22"]]])
        ms2 = build_result_from_params(y, x, np.zeros(2), np.array([r["beta_low"], r["beta_high"]]),
                                       np.array([r["var_low"], r["var_high"]]), P2, True, True, False)
        ms_sd = np.sqrt(ms2.filtered_prob @ ms2.var) * 100
        ll_ref = float(comp[(comp.stock == code) & (comp.model_key == "PF_SV")]["loglik"].iloc[0])
        print(f"  PF {code}: loglik={pf_ll:.2f} (step4: {ll_ref:.2f})")
        ll_ms = float(comp[(comp.stock == code) & (comp.model_key == "MS_J2")]["loglik"].iloc[0])
        kf_sd = math.sqrt(ref["kf_h"]) * 100
        ax.axhline(kf_sd, color=GRAY, linestyle=":", linewidth=1.1, label=f"カルマンフィルタ（一定 {kf_sd:.1f}%）")
        ax.plot(df["date"], pf_sd * 100, color=COMP, linewidth=1.2, alpha=0.9,
                label=f"粒子フィルタ・連続SV（$\\ln\\mathcal{{L}}$={pf_ll:.1f}）")
        ax.plot(df["date"], ms_sd, color=MS, linewidth=1.5, label=f"2状態MS-CAPM（$\\ln\\mathcal{{L}}$={ll_ms:.1f}）")
        ax.set_ylim(0, max(np.max(pf_sd * 100), np.max(ms_sd)) * 1.12)
        ax.set_xlim(df["date"].iloc[0], df["date"].iloc[-1])
        ax.set_title(titles[code], loc="left", fontweight="bold", fontsize=9.6)
        ax.set_ylabel("残差標準偏差 $\\hat\\sigma_{\\epsilon}(t\\mid t)$（月率%）")
        ax.legend(loc="upper left" if code == "GE" else "upper right", fontsize=7.6, framealpha=0.92)
        if code == "AMZN":
            # 対数尤度の差が主についた2つの時期（step4b_monthly_diff_AMZN.csv）
            for a, b, s in (("2005-01-01", "2009-12-31", "2005〜09年\n急変の3ヶ月（▼）\nで差がついた"),
                            ("2017-01-01", "2021-12-31", "2017〜21年\n平時より穏やかで\n差が広がった")):
                a, b = pd.Timestamp(a), pd.Timestamp(b)
                ax.axvspan(a, b, color="#fbeee6", zorder=0)
                ax.text(a + (b - a) / 2, 34.5, s, fontsize=7.4, color=TEXT, ha="center", va="center")
            for m in ("2005-07", "2006-07", "2009-10"):
                k = int(np.flatnonzero(df["date"].dt.strftime("%Y-%m") == m)[0])
                ax.plot(df["date"].iloc[k], ms_sd[k] + 2.2, marker="v", color=TEXT, markersize=6, linestyle="none")
        year_axis(ax, 10 if code == "GE" else 4)
    save(fig, "figv2_f_kf_pf_ms_sigma")


def main() -> None:
    configure_japanese_font()
    plt.rcParams.update({"axes.titlesize": 10, "savefig.dpi": 200})
    fig_a()
    fig_b()
    fig_c()
    fig_d()
    fig_e()
    fig_f()


if __name__ == "__main__":
    main()
