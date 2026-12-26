"""step7 の粒子フィルタ（PF-SV）ウォークフォワードを同じ設定・同じ乱数で再実行し、
step7 が保存していない「翌月の残差の予測標準偏差」と再推定したパラメータを記録する。

予測標準偏差: sqrt( mean_j exp(h_pred^(j)) )（1期先予測粒子による残差分散の予測値の平方根）
再現性の確認として、予測対数密度が step7 の ll_pf と一致するかを出力する。

出力: output_py/step7b_pf_pred_sd_{GE,GS,AMZN}.csv
"""
from __future__ import annotations

import math
import sys
import time

import numpy as np
import pandas as pd

from ms_capm_core import OUT_DIR, load_all_stocks
from step5_oos_rolling_vs_ms import OOS_START_IDX
from step7_oos_kf_pf import (
    B0_DIFFUSE, LOG_2PI, PF_M_RUN, PF_REFIT_EVERY, PF_SEED_RUN, estimate_sv_pf_parameters, kf_fit, kf_pass, pf_refit,
)


def pf_pass_sd(y, x, b0, B0, s_nu2, mu_h, phi_h, s_eta2, t_from, m=PF_M_RUN, seed=PF_SEED_RUN):
    """step7.pf_pass_predictive と同一の計算に、予測標準偏差の記録を加えたもの。"""
    rng = np.random.default_rng(seed)
    n = len(y)
    s_nu, s_eta = math.sqrt(max(s_nu2, 0.0)), math.sqrt(max(s_eta2, 1e-12))
    var_h = s_eta2 / max(1.0 - phi_h * phi_h, 1e-3)
    beta_p = rng.normal(b0, math.sqrt(B0), m)
    h_p = rng.normal(mu_h, math.sqrt(var_h), m)
    eps_nu = rng.standard_normal((n, m))
    eps_eta = rng.standard_normal((n, m))
    u = rng.random(n)
    out_ll, out_sd = [], []
    for t in range(n):
        beta_pred = beta_p + s_nu * eps_nu[t]
        h_pred = np.clip(mu_h + phi_h * (h_p - mu_h) + s_eta * eps_eta[t], -18.0, 4.0)
        z = (y[t] - beta_pred * x[t]) * np.exp(-0.5 * h_pred)
        lw = -0.5 * (LOG_2PI + h_pred + z * z)
        mx = float(lw.max())
        w = np.exp(lw - mx)
        if t >= t_from:
            out_ll.append(mx + math.log(float(w.mean())))
            out_sd.append(math.sqrt(float(np.mean(np.exp(h_pred)))))
        w /= w.sum()
        cs = np.cumsum(w)
        cs[-1] = 1.0
        idx = np.searchsorted(cs, (u[t] + np.arange(m)) / m)
        beta_p, h_p = beta_pred[idx], h_pred[idx]
    return np.array(out_ll), np.array(out_sd)


def run(code: str, df: pd.DataFrame) -> pd.DataFrame:
    y, x = df["z_i"].to_numpy(), df["z_m"].to_numpy()
    dates = df["date"].to_numpy()
    n, t0 = len(y), OOS_START_IDX[code]
    b0, B0 = B0_DIFFUSE
    fixed = [np.array([math.log(1e-6), math.log(np.var(y[:t0]) * 0.6)]),
             np.array([math.log(1e-2), math.log(np.var(y[:t0]) * 0.4)])]
    th_kf0 = kf_fit(y[:t0], x[:t0], b0, B0, fixed)
    resid = np.empty(t0)
    bq, bh = math.exp(th_kf0[0]), math.exp(th_kf0[1])
    bb, BB = b0, B0
    for s in range(t0):
        b_p, B_p = (b0, B0 + bq) if s == 0 else (bb, BB + bq)
        resid[s] = y[s] - b_p * x[s]
        V = x[s] ** 2 * B_p + bh
        K = B_p * x[s] / V
        bb, BB = b_p + K * resid[s], (1 - K * x[s]) * B_p
    p0 = estimate_sv_pf_parameters(y[:t0], x[:t0], b0, B0, bq, bh, resid)
    params = (p0["sigma_nu2"], p0["mu_h"], p0["phi_h"], p0["sigma_eta2"])
    rows = []
    tic = time.time()
    for start in range(t0, n, PF_REFIT_EVERY):
        if start > t0:
            params = pf_refit(y[:start], x[:start], b0, B0, params)
        end = min(start + PF_REFIT_EVERY, n)
        ll_, sd_ = pf_pass_sd(y[:end], x[:end], b0, B0, *params, t_from=start)
        for k in range(end - start):
            rows.append(dict(date=dates[start + k], ll_pf=ll_[k], sd_pf=sd_[k], mu_h=params[1], phi_h=params[2],
                             s_eta2=params[3]))
        print(f"[{code}] {pd.Timestamp(dates[start]).strftime('%Y-%m')} ({time.time() - tic:.0f}s)", flush=True)
    out = pd.DataFrame(rows)
    ref = pd.read_csv(OUT_DIR / f"step7_oos_kf_pf_{code}.csv")
    print(f"[{code}] max |ll_pf - step7| = {np.max(np.abs(out['ll_pf'].to_numpy() - ref['ll_pf'].to_numpy())):.2e}", flush=True)
    out.to_csv(OUT_DIR / f"step7b_pf_pred_sd_{code}.csv", index=False)
    return out


def main() -> None:
    data = load_all_stocks()
    for code in sys.argv[1:] or ["GS", "AMZN", "GE"]:
        run(code, data[code])


if __name__ == "__main__":
    main()
