"""第5回のカルマンフィルタ（KF）と確率的ボラティリティ付き粒子フィルタ（PF-SV）のウォークフォワード。

step5 と同じ評価期間・同じデータで、毎月その時点までのデータだけを使って
    β̂_{t|t-1}（翌月のヘッジ比率）と、翌月の超過リターンの予測対数密度
を記録する。モデルは第5回と同一（β はランダムウォーク、KF は残差分散一定、PF は対数分散 AR(1)）。

パラメータの再推定:
    KF : 毎月、前月までのデータで (σν², σε²) を最尤推定し直す（前月の解と2つの固定初期値から L-BFGS-B）。
    PF : 12ヶ月ごとに、その時点までのデータで4パラメータを推定し直す（前回の解から Nelder-Mead、
         M=3000・共通乱数）。推定に時間がかかるため毎月ではない。
初期値は b0=1, B0=1（散漫初期化）とする。第5回の b0, B0 は全期間のデータを見て銘柄ごとに決めた値で、
B0 が小さく β がその値から動きにくいため、未来の情報が初期値経由で入るのを避ける。

出力: output_py/step7_oos_kf_pf_{GE,GS,AMZN}.csv
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize

from ms_capm_core import OUT_DIR, load_all_stocks
from step5_oos_rolling_vs_ms import OOS_START_IDX

sys.path.insert(0, str(Path(__file__).resolve().parent / "qf5"))  # 第5回課題のモジュール（同梱）
from step_particle_filter_sv import estimate_sv_pf_parameters, run_particle_filter  # noqa: E402

LOG_2PI = math.log(2.0 * math.pi)
PF_REFIT_EVERY = 12
B0_DIFFUSE = (1.0, 1.0)  # (b0, B0)
PF_M_EST, PF_SEED_EST = 3000, 202605
PF_M_RUN, PF_SEED_RUN = 15000, 20260599


# ---------------------------------------------------------------------------
# KF
# ---------------------------------------------------------------------------
def kf_pass(y, x, b0, B0, q, h):
    """前向き計算。返り値: loglik, 最後のフィルタ値 (b, B)。"""
    b_f, B_f, ll = b0, B0, 0.0
    for t in range(len(y)):
        b_p, B_p = (b0, B0 + q) if t == 0 else (b_f, B_f + q)
        v = y[t] - b_p * x[t]
        V = x[t] * x[t] * B_p + h
        K = B_p * x[t] / V
        b_f = b_p + K * v
        B_f = (1.0 - K * x[t]) * B_p
        ll += -0.5 * (LOG_2PI + math.log(V) + v * v / V)
    return ll, b_f, B_f


def kf_fit(y, x, b0, B0, starts):
    def nll(th):
        return -kf_pass(y, x, b0, B0, math.exp(th[0]), math.exp(th[1]))[0]

    best = None
    for st in starts:
        r = optimize.minimize(nll, st, method="L-BFGS-B", bounds=[(-40.0, 0.0), (-15.0, 0.0)])
        if best is None or r.fun < best.fun:
            best = r
    return best.x


# ---------------------------------------------------------------------------
# PF（第5回 step_particle_filter_sv.run_particle_filter と同じ遷移・重み・リサンプリング）
# ---------------------------------------------------------------------------
def pf_pass_predictive(y, x, b0, B0, s_nu2, mu_h, phi_h, s_eta2, t_from, m=PF_M_RUN, seed=PF_SEED_RUN):
    """t=0..len(y)-1 を通しで計算し、t>=t_from の各月の β̂_{t|t-1} と予測対数密度を返す。"""
    rng = np.random.default_rng(seed)
    n = len(y)
    s_nu, s_eta = math.sqrt(max(s_nu2, 0.0)), math.sqrt(max(s_eta2, 1e-12))
    var_h = s_eta2 / max(1.0 - phi_h * phi_h, 1e-3)
    beta_p = rng.normal(b0, math.sqrt(B0), m)
    h_p = rng.normal(mu_h, math.sqrt(var_h), m)
    eps_nu = rng.standard_normal((n, m))
    eps_eta = rng.standard_normal((n, m))
    u = rng.random(n)
    out_b, out_ll = [], []
    for t in range(n):
        beta_pred = beta_p + s_nu * eps_nu[t]
        h_pred = np.clip(mu_h + phi_h * (h_p - mu_h) + s_eta * eps_eta[t], -18.0, 4.0)
        z = (y[t] - beta_pred * x[t]) * np.exp(-0.5 * h_pred)
        lw = -0.5 * (LOG_2PI + h_pred + z * z)
        mx = float(lw.max())
        w = np.exp(lw - mx)
        if t >= t_from:
            out_b.append(float(beta_pred.mean()))
            out_ll.append(mx + math.log(float(w.mean())))
        w /= w.sum()
        cs = np.cumsum(w)
        cs[-1] = 1.0
        idx = np.searchsorted(cs, (u[t] + np.arange(m)) / m)
        beta_p, h_p = beta_pred[idx], h_pred[idx]
    return np.array(out_b), np.array(out_ll)


def pf_refit(y, x, b0, B0, prev):
    """前回の解から Nelder-Mead（第5回と同じ変換・境界・尤度設定）。"""
    def unpack(th):
        lq = float(np.clip(th[0], -25.0, -1.5))
        phi = 0.995 / (1.0 + math.exp(-float(np.clip(th[2], -6.0, 6.0))))
        return math.exp(lq), float(np.clip(th[1], -10.0, -1.5)), phi, math.exp(float(np.clip(th[3], -8.0, 0.5)))

    def nll(th):
        if th[0] < -25 or th[0] > -1.5 or th[1] < -10 or th[1] > -1.5 or th[2] < -5 or th[2] > 5.5 or th[3] < -8 or th[3] > 0.5:
            return 1e12
        return -run_particle_filter(y, x, b0, B0, *unpack(th), n_particles=PF_M_EST, seed=PF_SEED_EST,
                                    compute_quantiles=False).loglik

    sn, mu, phi, se = prev
    th0 = np.array([math.log(max(sn, 1e-11)), mu, math.log(phi / (0.995 - phi)), math.log(se)])
    r = optimize.minimize(nll, th0, method="Nelder-Mead", options={"maxiter": 80, "xatol": 1e-3, "fatol": 1e-2})
    return unpack(r.x)


# ---------------------------------------------------------------------------
def run(code: str, df: pd.DataFrame) -> pd.DataFrame:
    y, x = df["z_i"].to_numpy(), df["z_m"].to_numpy()
    dates = df["date"].to_numpy()
    n, t0 = len(y), OOS_START_IDX[code]
    b0, B0 = B0_DIFFUSE
    rows = {"date": dates[t0:], "y": y[t0:], "x": x[t0:]}

    # KF（毎月再推定）
    tic = time.time()
    fixed = [np.array([math.log(1e-6), math.log(np.var(y[:t0]) * 0.6)]),
             np.array([math.log(1e-2), math.log(np.var(y[:t0]) * 0.4)])]
    th = None
    b_kf, ll_kf, q_kf = [], [], []
    for t in range(t0, n):
        starts = fixed + ([th] if th is not None else [])
        th = kf_fit(y[:t], x[:t], b0, B0, starts)
        q, h = math.exp(th[0]), math.exp(th[1])
        _, bf, Bf = kf_pass(y[:t], x[:t], b0, B0, q, h)
        V = x[t] ** 2 * (Bf + q) + h
        v = y[t] - bf * x[t]
        b_kf.append(bf)
        ll_kf.append(-0.5 * (LOG_2PI + math.log(V) + v * v / V))
        q_kf.append(q)
    rows.update(b_kf=b_kf, ll_kf=ll_kf, q_kf=q_kf)
    print(f"[{code}] KF done {time.time() - tic:.0f}s", flush=True)

    # PF（12ヶ月ごとに再推定）
    tic = time.time()
    th_kf0 = kf_fit(y[:t0], x[:t0], b0, B0, fixed)
    _, _, _ = kf_pass(y[:t0], x[:t0], b0, B0, math.exp(th_kf0[0]), math.exp(th_kf0[1]))
    # 初回は第5回と同じ手順（KF残差から初期値を作る多点スタート）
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
    b_pf, ll_pf, nu_pf = [], [], []
    for start in range(t0, n, PF_REFIT_EVERY):
        if start > t0:
            params = pf_refit(y[:start], x[:start], b0, B0, params)
        end = min(start + PF_REFIT_EVERY, n)
        bb_, ll_ = pf_pass_predictive(y[:end], x[:end], b0, B0, *params, t_from=start)
        b_pf.extend(bb_.tolist())
        ll_pf.extend(ll_.tolist())
        nu_pf.extend([params[0]] * (end - start))
        print(f"[{code}] PF {pd.Timestamp(dates[start]).strftime('%Y-%m')} σν²={params[0]:.2e} "
              f"φ={params[2]:.3f} ({time.time() - tic:.0f}s)", flush=True)
    rows.update(b_pf=b_pf, ll_pf=ll_pf, s_nu2_pf=nu_pf)
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / f"step7_oos_kf_pf_{code}.csv", index=False)
    return out


def main() -> None:
    data = load_all_stocks()
    codes = sys.argv[1:] or ["GS", "AMZN", "GE"]
    for code in codes:
        out = run(code, data[code])
        print(code, "sum ll KF=%.1f PF=%.1f" % (out["ll_kf"].sum(), out["ll_pf"].sum()), flush=True)


if __name__ == "__main__":
    main()
