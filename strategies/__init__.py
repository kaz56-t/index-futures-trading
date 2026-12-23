"""戦略の型と実装。新しい戦略は Strategy を継承してここに追加する。"""

from .base import Strategy
from .golden_cross import GoldenCrossStrategy

__all__ = ["Strategy", "GoldenCrossStrategy"]
