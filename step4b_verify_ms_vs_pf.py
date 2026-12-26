"""第5章（横断比較）の検証: 全期間の対数尤度で MS-CAPM が PF-SV を上回る理由の確認。

1. PF-SV の対数尤度のモンテカルロ誤差（M=15,000, 30 シード）
2. PF-SV パラメータを再最適化したときの対数尤度（GE・GS）
3. 対数尤度の差（MS - PF）の月次分解
   - 局面はHamiltonフィルター確率 Pr(高分散 | F_t) > 0.5 で判定
   - 「突入」= 高分散局面の最初の3か月、「離脱」= 局面終了後の最初の3か月

出力: output_py/step4b_verify_summary.csv, output_py/step4b_monthly_diff_{code}.csv
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
from scipy import optimize

from ms_capm_core import hamilton_filter_and_kim_smoother, load_all_stocks
from step4_compare_kf_pf import KF_PF_REF_PARAMS, run_pf_sv_forward

OUT_DIR = Path(__file__).resolve().parent / "output_py"
M = 15000


def pf_per_month(y, x, b0, B0, s_nu2, mu, phi, s_eta2, m, seed):
    """step4 と同一のブートストラップ粒子フィルタ。月次の対数尤度と残差標準偏差（分散のフィルター平均の平方根）を返す。"""
    rng = np.random.default_rng(seed)
    n = len(y)
    s_nu = math.sqrt(max(s_nu2, 0.0))
    s_eta = math.sqrt(max(s_eta2, 1e-12))
    sv = s_eta2 / max(1.0 - phi * phi, 1e-3)
    bp = rng.normal(b0, math.sqrt(B0), m)
    hp = rng.normal(mu, math.sqrt(sv), m)
    en = rng.standard_normal((n, m))
    ee = rng.standard_normal((n, m))
    ur = rng.random(n)
    llt = np.empty(n)
    sig = np.empty(n)
    for t in range(n):
        b = bp + s_nu * en[t]
        h = np.clip(mu + phi * (hp - mu) + s_eta * ee[t], -18.0, 4.0)
        z = (y[t] - b * x[t]) * np.exp(-0.5 * h)
        lw = -0.5 * (math.log(2.0 * math.pi) + h + z * z)
        mx = lw.max()
        w = np.exp(lw - mx)
        llt[t] = mx + math.log(w.mean())
        w /= w.sum()
        sig[t] = math.sqrt(np.sum(w * np.exp(h)))
        c = np.cumsum(w)
        c[-1] = 1.0
        idx = np.searchsorted(c, (ur[t] + np.arange(m)) / m)
        bp, hp = b[idx], h[idx]
    return llt, sig


def main() -> None:
    data = load_all_stocks()
    s1 = {r["stock"]: r for r in json.loads((OUT_DIR / "step1_summary_ms2.json").read_text(encoding="utf-8"))}
    rows = []
    for code in ["GE", "GS", "AMZN"]:
        df = data[code]
        y, x = df["z_i"].to_numpy(), df["z_m"].to_numpy()
        r = KF_PF_REF_PARAMS[code]
        ref = (r["pf_sigma_nu2"], r["pf_mu_h"], r["pf_phi_h"], r["pf_sigma_eta2"])
        row = {"code": code}

        # 1. モンテカルロ誤差
        lls = np.array([run_pf_sv_forward(y, x, r["b0"], r["B0"], *ref, n_particles=M, seed=1000 + s)[0] for s in range(30)])
        row.update(pf_ll_mean=lls.mean(), pf_ll_sd=lls.std(ddof=1))

        # 2. 再最適化（GE・GSのみ。共通乱数 M=3,000 で Nelder-Mead、3初期値）
        if code in ("GE", "GS"):
            def unpack(th):
                return math.exp(th[0]), th[1], math.tanh(th[2]), math.exp(th[3])

            th0 = np.array([math.log(max(ref[0], 1e-9)), ref[1], math.atanh(ref[2]), math.log(ref[3])])
            f = lambda th: -run_pf_sv_forward(y, x, r["b0"], r["B0"], *unpack(th), n_particles=3000, seed=7)[0]
            best = None
            for d in (np.zeros(4), np.array([2, 0.3, 0.3, 0.5]), np.array([-2, -0.3, -0.3, -0.5])):
                o = optimize.minimize(f, th0 + d, method="Nelder-Mead", options=dict(maxiter=250, xatol=1e-3, fatol=1e-3))
                if best is None or o.fun < best.fun:
                    best = o
            ev = [run_pf_sv_forward(y, x, r["b0"], r["B0"], *unpack(best.x), n_particles=M, seed=900 + s)[0] for s in range(6)]
            row.update(pf_reopt_ll=float(np.mean(ev)))

        # 3. 月次分解
        q = s1[code]
        P = np.array([[q["p11"], 1 - q["p11"]], [1 - q["p22"], q["p22"]]])
        var = np.array([q["var_low"], q["var_high"]])
        ll_ms, _, filt, *_, logc = hamilton_filter_and_kim_smoother(
            y, x, np.zeros(2), np.array([q["beta_low"], q["beta_high"]]), var, P
        )
        runs = [pf_per_month(y, x, r["b0"], r["B0"], *ref, M, 100 + s) for s in range(5)]
        llpf = np.mean([a for a, _ in runs], axis=0)
        sigpf = np.mean([b for _, b in runs], axis=0)
        d = logc - llpf
        hi = filt[:, 1] > 0.5
        ent = np.zeros(len(y), bool)
        ex = np.zeros(len(y), bool)
        for t in range(1, len(y)):
            if hi[t] and not hi[t - 1]:
                ent[t:t + 3] = True
            if (not hi[t]) and hi[t - 1]:
                ex[t:t + 3] = True
        ent &= hi
        ex &= ~hi
        calm = ~hi & ~ex
        resid_calm = (y - q["beta_low"] * x)[calm]
        row.update(
            ms_ll=ll_ms, diff_total=d.sum(), diff_entry=d[ent].sum(), diff_high_other=d[hi & ~ent].sum(),
            diff_exit=d[ex].sum(), diff_calm=d[calm].sum(), n_calm=int(calm.sum()), n_entry=int(ent.sum()),
            calm_sd_ms=math.sqrt(q["var_low"]), calm_sd_pf_mean=sigpf[calm].mean(), calm_sd_pf_sd=sigpf[calm].std(),
            calm_sd_realized=resid_calm.std(),
        )
        years = pd.to_datetime(df["date"]).dt.year.to_numpy() if "date" in df else None
        if years is not None:
            for lo, hi_y in [(1997, 2001), (2002, 2011), (2012, 2021)]:
                m = (years >= lo) & (years <= hi_y)
                row[f"diff_{lo}_{hi_y}"] = d[m].sum() if m.any() else np.nan
        pd.DataFrame({"date": df["date"] if "date" in df else np.arange(len(y)), "diff_ms_minus_pf": d,
                      "prob_high_filt": filt[:, 1], "pf_sigma": sigpf}).to_csv(OUT_DIR / f"step4b_monthly_diff_{code}.csv", index=False)
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT_DIR / "step4b_verify_summary.csv", index=False)


if __name__ == "__main__":
    main()
