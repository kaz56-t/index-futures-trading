# strategies

戦略実装置き場。バックテストと実発注で同じコードを使う。

## 戦略の型（`base.py`）

新しい戦略は抽象基底クラス `Strategy` を継承し、
`target_positions()` を実装する。

```python
class Strategy(ABC):
    name: ClassVar[str]          # 識別子（実験記録・設定で使う）
    description: ClassVar[str]   # 何を狙うか、1〜2行

    def params(self) -> dict: ...          # パラメータを dict で返す
    def target_positions(self, bars: pd.DataFrame) -> pd.Series: ...
    def checked_target_positions(self, bars) -> pd.Series: ...  # 出力を検証
    def latest_target(self, bars) -> float: ...                 # 実発注側用
```

約束ごと:

- 入力 `bars`: 価格データの DataFrame。少なくとも `"close"` 列を持ち、
  index は日付・時刻順（既存エンジン `backtest/backtest.py` と同じ形式）
- 出力: `bars` と同じ index の Series。各バーの終値時点で決めた
  目標ポジションで、値は -1（売り）/ 0（なし）/ +1（買い）のみ。
  実際に持つのは次のバーから（先読み防止はエンジン・発注側の責任）
- パラメータはコンストラクタ引数で受け取り、`params()` で取り出せる
- 戦略は発注しない。枚数・損失上限・緊急停止はリスク管理側の仕事
- 実発注側は直近までのバー列を渡して `latest_target()` で
  最後の判断だけを使う。戦略側に状態を持たせる必要はない

## 簡易モデル（`golden_cross.py`）

`GoldenCrossStrategy(fast=5, slow=25, allow_short=True)`:
短期移動平均が長期移動平均より上なら +1、下なら -1
（`allow_short=False` なら 0）。移動平均が計算できない序盤は 0。

型に沿った実装例として置いてあるもので、実弾候補という意味ではない
（検証では買い持ちに勝てていない。`docs/research-log.md`）。

## 予定

- ルールベースの他手法、機械学習、LLMシグナルは、戦略研究の方針
  （`docs/roadmap.md`）に沿って優先度を付け、同じ型で追加していく。
  LLMは構造化シグナルのみで直接発注はしない。過去データでの検証は
  学習データ漏洩のため原則不可、フォワードで検証する
- 現在 `backtest/backtest.py` 内にあるプロトタイプ実装は、
  必要になった時点でこの型へ移す
