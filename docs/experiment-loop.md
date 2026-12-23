# 可視化と実験ループ

単発バックテストの代わりに、仮説→実験→記録→判定を繰り返す仕組み。
すべてローカルで完結する（Track B）。実データの生CSVと生成物は
`data/` `results/`（gitignore）に置き、コードとスペックだけコミットする。

## 可視化レポート

```bash
python3 backtest/fetch_data.py   # data/nikkei225_daily.csv を取得（初回のみ）
python3 backtest/visualize.py --csv data/nikkei225_daily.csv --start 2000-01-01 \
  --strategy golden_cross \
  --strategy rsi_mean_reversion \
  --strategy 'golden_cross:{"fast":20,"slow":200,"allow_short":false}' \
  --out results/report.html
```

自己完結HTML（外部依存なし）で、戦略ごとに次を表示する:

- 資産曲線（買い持ち比較）とドローダウン
- 取引単位の損益バー（勝ち=緑、負け=赤、いつ勝って負けたか）
- 年次損益バー、月次損益ヒートマップ
- 保有日数分布、勝率・平均利益／損失・ロング／ショート別損益
- 直近30トレード一覧

取引の切り出しは `backtest/trades.py`（建玉セグメント単位、
コスト込み。決済コストは手仕舞い側トレードに配分）。

## 実験ループ

```
仮説を書く → スペック(JSON)を書く → 一括実行 → レジストリに記録
    → ゲート判定 → 次の仮説
```

```bash
python3 backtest/experiment.py run experiments/long-only-trend.json
python3 backtest/experiment.py run experiments/rsi-robustness.json
python3 backtest/experiment.py summary --top 20
```

- スペックは宣言的JSON: 戦略、パラメータグリッド、IS/OOS分割または
  ウォークフォワード（fold数）、コスト前提（スリッページ含む）。
  新しい検証は新しいスペックファイルを足すだけ
- 全試行が `results/experiment_registry.jsonl` に追記される:
  実行時刻、gitコミット、データ範囲・出所、戦略＋パラメータ、
  IS/OOS指標、スリッページ2倍時のOOS損益、買い持ちOOS、取引統計
- `summary` は **OOS Sharpe順** に並べ、**総試行数**を明示する。
  試行数が多いほど最良結果は偶然で良く見える（多重検定）ので、
  順位はその割引前提で読む

### ゲート（実弾候補の最低条件）

1. OOS損益 > 0
2. OOS Sharpe > 同期間の買い持ち Sharpe
3. スリッページ2倍でも OOS損益 > 0

通過が無ければ「実弾候補はまだ無い」が結論。ゲート通過は必要条件で
あって十分条件ではない（年代依存、他指数での再現、ペーパートレードを
別途確認する）。

### 運用ルール

- 仮説は実行前にスペックの `hypothesis` に書く（後付け理由の防止）
- パラメータ選択はIS／学習期間内だけで行い、OOSで評価する
- レジストリは消さない。失敗した試行も多重検定の分母として残す
- LLMシグナルは過去データで検証しない（学習漏洩）。フォワード記録のみ

## 既知の限界

- 指数終値ベースで、先物の夜間セッション・ベーシス・限月ロール未反映
- close-to-close 約定前提（終値シグナル→翌日終値までの損益）。
  翌営業日寄り付き約定への現実化はロードマップ フェーズ2
- ウォークフォワード分割はパラメータ固定の期間分割であり、
  foldごとの再選択はしていない（ML戦略内部の学習は別）

## 実験ループ初回実行の記録（2026-12-23）

- `long-only-trend` 24試行、`rsi-robustness` 27試行、計51試行
- ゲート通過は1試行のみ: RSI逆張り period=14, low=35, high=70
  （ウォークフォワードOOS Sharpe 0.50 vs 買い持ち0.47）。
  ただしIS損益はマイナスで、51試行中の最良という多重検定の
  割引を考えると、候補として確定できる水準ではない
- ロングのみトレンド系はOOSで買い持ちSharpe（0.52）に届かず
- 実行中に Donchian ロングのみの不具合を発見・修正:
  旧実装は一度ロングになると手仕舞いせず買い持ちに退化していた。
  前回レポートの Donchian ロングのみ数値はこの影響を受ける
