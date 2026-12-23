"""戦略の型（インターフェース）。

バックテストと実発注（live/）で同じ戦略コードを使うための共通の形。
新しい戦略は Strategy を継承し、target_positions() を実装する。

約束ごと:
- 入力 bars: 価格データの DataFrame。少なくとも "close" 列を持ち、
  index は日付・時刻順に並んでいること（既存エンジン
  backtest/backtest.py の形式と同じ）。
- 出力: bars と同じ index の Series。各バーの終値時点で決めた
  目標ポジションで、値は -1（売り）/ 0（なし）/ +1（買い）のみ。
  実際にそのポジションを持つのは次のバーから（先読み防止は
  エンジン側と発注側の責任で、戦略は「終値で決めた判断」だけを返す）。
- パラメータはコンストラクタ引数で受け取る。params() で
  dict として取り出せるようにしておくと、実験記録に残せる。
- 戦略は発注しない。枚数・損失上限・緊急停止はリスク管理側の仕事。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import pandas as pd


class Strategy(ABC):
    """すべての戦略の基底クラス。"""

    #: 戦略の名前（実験記録や設定ファイルで使う識別子）
    name: ClassVar[str] = "strategy"
    #: 戦略の説明（何を狙うか、1〜2行）
    description: ClassVar[str] = ""

    def params(self) -> dict:
        """コンストラクタで受け取ったパラメータを dict で返す。"""
        return {}

    @abstractmethod
    def target_positions(self, bars: pd.DataFrame) -> pd.Series:
        """各バーの終値時点で決めた目標ポジション（-1/0/+1）の系列を返す。"""
        raise NotImplementedError

    def checked_target_positions(self, bars: pd.DataFrame) -> pd.Series:
        """target_positions() の出力を検証して返す。

        エンジンや発注側はこちらを呼ぶと、型の約束違反
        （index のずれ、-1/0/+1 以外の値、NaN）を早期に検出できる。
        """
        if "close" not in bars.columns:
            raise ValueError('bars には "close" 列が必要')
        target = self.target_positions(bars)
        if not isinstance(target, pd.Series):
            raise TypeError("target_positions() は pd.Series を返すこと")
        if not target.index.equals(bars.index):
            raise ValueError("target_positions() の index は bars と同じであること")
        if target.isna().any():
            raise ValueError("target_positions() に NaN を含めないこと")
        if not set(target.unique()) <= {-1, 0, 1, -1.0, 0.0, 1.0}:
            raise ValueError("目標ポジションは -1 / 0 / +1 のみ")
        return target.astype(float)

    def latest_target(self, bars: pd.DataFrame) -> float:
        """最新のバー時点の目標ポジションを1つ返す（実発注側用）。

        実発注では、直近までのバー列を渡して最後の判断だけを使う。
        履歴を毎回渡し直す形なので、戦略側に状態を持たせる必要はない。
        """
        if len(bars) == 0:
            raise ValueError("bars が空")
        return float(self.checked_target_positions(bars).iloc[-1])
