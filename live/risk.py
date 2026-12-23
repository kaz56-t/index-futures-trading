"""リスク管理層。

戦略（や将来のLLMシグナル）は「買う・売る・なし」だけを決める。
何枚持つか、いつ止めるかは、すべてここが決定論的に決める。

方針:
- 不足証拠金の自動振替は使わない。損失はここで止める。
- 1日の損失上限を超えたら、建玉を解消してその日は新規建てしない。
- キルスイッチ（手動停止）が入ったら、建玉を解消して止まる。
- 最大枚数を超える目標は切り下げる（戦略の暴走対策）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass
class RiskConfig:
    """リスク管理の設定。金額・枚数は仮置きで、実弾前に決め直す。"""

    symbol: str = "nikkei225_micro"
    contracts_per_signal: int = 1  # シグナル ±1 に対する枚数
    max_contracts: int = 1  # 建玉の絶対値の上限
    daily_loss_limit_yen: float = 10_000.0  # 1日の損失上限（円）
    kill_switch: bool = False  # 手動停止フラグ

    def __post_init__(self) -> None:
        if self.contracts_per_signal <= 0:
            raise ValueError("contracts_per_signal は正の整数")
        if self.max_contracts <= 0:
            raise ValueError("max_contracts は正の整数")
        if self.daily_loss_limit_yen <= 0:
            raise ValueError("daily_loss_limit_yen は正の数")

    @classmethod
    def from_json_file(cls, path: str | Path) -> RiskConfig:
        """JSONファイルで上書きする。未知のキーはエラーにする。"""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"未知の設定キー: {sorted(unknown)}")
        return cls(**data)


@dataclass(frozen=True)
class RiskDecision:
    """リスク管理層の判定結果。"""

    target_contracts: int  # 許可された目標建玉（符号付き枚数）
    halted: bool  # True なら以後この実行では新規建てしない
    reason: str


class RiskManager:
    def __init__(self, config: RiskConfig | None = None) -> None:
        self.config = config or RiskConfig()
        self._kill_switch = self.config.kill_switch

    def set_kill_switch(self, on: bool) -> None:
        """手動停止スイッチ。入れたら建玉解消＋停止になる。"""
        self._kill_switch = on

    @property
    def kill_switch(self) -> bool:
        return self._kill_switch

    def decide(
        self, signal: float, current_contracts: int, daily_pnl_yen: float
    ) -> RiskDecision:
        """シグナル（-1/0/+1）から許可される目標建玉を決める。"""
        if signal not in (-1, 0, 1, -1.0, 0.0, 1.0):
            raise ValueError("signal は -1 / 0 / +1 のみ")
        if self._kill_switch:
            return RiskDecision(0, True, "キルスイッチ: 建玉解消して停止")
        if daily_pnl_yen <= -self.config.daily_loss_limit_yen:
            return RiskDecision(
                0,
                True,
                f"日次損失上限に到達（{daily_pnl_yen:,.0f}円）: 建玉解消して本日停止",
            )
        target = int(signal) * self.config.contracts_per_signal
        limit = self.config.max_contracts
        clamped = max(-limit, min(limit, target))
        if clamped != target:
            return RiskDecision(
                clamped,
                False,
                f"最大枚数 {self.config.max_contracts} 枚に切り下げ",
            )
        return RiskDecision(clamped, False, "通常")

    def reconcile(self, expected_contracts: int, actual_contracts: int) -> str | None:
        """想定建玉とブローカー建玉の照合。

        一致すれば None、不一致なら理由文字列を返す（呼び出し側は止まる）。
        再起動時や発注前に使う。想定と違う建玉がある状態で
        差分発注すると、意図しない建玉を増減させてしまうため。
        """
        if expected_contracts == actual_contracts:
            return None
        return (
            f"建玉不一致: 想定 {expected_contracts} 枚、"
            f"実際 {actual_contracts} 枚。停止して手動確認すること"
        )
