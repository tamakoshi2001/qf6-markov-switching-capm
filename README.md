# マルコフ・スイッチングCAPM

東京大学「数量ファイナンス特論Ⅰ（証券投資：理論と実践）」第6回課題の実装コードです。
米国株式3銘柄（GE／S&P 500、GS／S&P 500、AMZN／NASDAQ総合）の月次超過リターンに、β と残差分散が状態に応じて切り替わる CAPM（MS-CAPM）を当てはめます。[第5回課題](https://github.com/tamakoshi2001/qf5-kalman-capm-beta)のカルマンフィルターと粒子フィルタとも比較します。

## 実行方法

Python 3.10以上が必要です。

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

次の順に実行します。`step2`、`step5`、`step7`、`step7b` は時間がかかります。

```bash
python step1_ms_capm_basic.py
python step2_spec_and_states.py
python step3_normality_diagnostics.py
python step4_compare_kf_pf.py
python step4b_verify_ms_vs_pf.py
python step5_oos_rolling_vs_ms.py
python step7_oos_kf_pf.py
python step6_oos_hedge.py
python step7b_pf_predictive_sd.py
python step7c_verify_wf_risk.py
python make_figs_v2.py
```

`step6` は `step7` の結果を読むため、`step7` のあとに実行します。
計算済みの結果を `output_py/` に入れてあるので、図だけを作る場合は `make_figs_v2.py` だけで動きます。

## 配布データの扱い

配布CSVには次の2点があるため、重複を除き、日付ではなく年月で結合しています。

- `GS_mret.csv` は2021年10月の行が2つある。
- 2021年5月は、個別株が28日、`SPX_mret.csv` が31日で、日付で結合するとこの月が落ちる。

## ファイル

| ファイル | 内容 | レポートの表・図 |
|---|---|---|
| `ms_capm_core.py` | Hamiltonフィルター、Kim平滑化、EMと準ニュートン法による最尤推定。ほかのスクリプトの共通部分 | |
| `step1_ms_capm_basic.py` | 2状態MS-CAPMの推定 | 表1 |
| `step2_spec_and_states.py` | β だけ、分散だけ、両方が切り替わるモデルの比較と、状態数の比較 | 表2 |
| `step3_normality_diagnostics.py` | 残差の正規性と自己相関の診断 | 表3 |
| `step4_compare_kf_pf.py` | カルマンフィルター、粒子フィルタとの比較 | 表4 |
| `step4b_verify_ms_vs_pf.py` | MS-CAPMと粒子フィルタの対数尤度の差を月ごとに計算 | |
| `step5_oos_rolling_vs_ms.py` | 過去のデータだけを使う予測（β一定、36ヶ月窓、逐次MS） | 表5 |
| `step7_oos_kf_pf.py` | 同じ予測をカルマンフィルターと粒子フィルタで計算 | 表5 |
| `step6_oos_hedge.py` | 予測した β によるヘッジの効果 | 表5 |
| `step7b_pf_predictive_sd.py` | 粒子フィルタが予測した標準偏差 | 表6 |
| `step7c_verify_wf_risk.py` | 予測した標準偏差と実際の値を期間ごとに比較 | 表6 |
| `make_figs_v2.py` | レポートの図 | 図1〜図6 |
| `qf5/` | 第5回課題から複製したモジュールと推定結果 | |
| `data/` | 月次リターンとFF金利（講義の配布データ） | |
| `output_py/` | 数値結果（CSV・JSON）とレポートの図 | |
