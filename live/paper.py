"""ペーパートレード（実際のお金を使わない想定取引）の仕組み。

フェーズ4「ペーパートレードでの確認」用。実発注はしない。
価格データ（当面は Yahoo Finance 日足）を取得し、戦略の判断を
リスク管理層（live/risk.py）と実行部（live/executor.py、モック）
に通して、想定建玉・想定約定価格・想定損益を JSONL に追記する。

戦略は仮にゴールデンクロス（型の実装例）を使う。
候補戦略ではない。配管の確認が目的で、損益の数字に意味はない。

想定約定価格は「終値 ± スリッページ（既定1ティック）」。
実勢価格との照合（kabuステーションAPI接続後）は、
record_actual_fill() で実際の約定価格を後から記録し、
想定とのずれ（乖離）を集計できる形にしてある。

使い方（リポジトリのルートから）:
    python3 -m live.paper run          # 今日の分を1回回して記録
    python3 -m live.paper summary      # 記録の集計を表示
    python3 -m live.paper actual --date 2026-12-24 --price 60125
                                       # 実際の約定価格を後から記録

記録ファイルの既定は results/paper_trading.jsonl（gitignore対象）。
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, fields
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from strategies import GoldenCrossStrategy
from strategies.base import Strategy

from .broker import MockBroker
from .executor import Executor
from .risk import RiskConfig

DEFAULT_RECORD_PATH = "results/paper_trading.jsonl"


@dataclass
class PaperConfig:
    """ペーパートレードの設定。金額・枚数は仮置きで、実弾前に決め直す。"""

    symbol: str = "nikkei225_micro"
    ticker: str = "^N225"  # Yahoo Finance のティッカー（指数そのもの）
    # 戦略（仮のゴールデンクロス）のパラメータ
    fast: int = 5
    slow: int = 25
    allow_short: bool = True
    # 想定約定のコスト前提（日経225マイクロ: 1ポイント=10円、呼値5円）
    multiplier_yen_per_point: float = 10.0
    tick_points: float = 5.0
    slippage_ticks: float = 1.0
    commission_yen_per_contract: float = 11.0
    # リスク管理（live/risk.py に渡す）
    contracts_per_signal: int = 1
    max_contracts: int = 1
    daily_loss_limit_yen: float = 10_000.0
    kill_switch: bool = False
    # 古い価格データで記録しないデータ鮮度チェックの許容幅（平日換算の遅れ日数）
    stale_max_business_day_lag: int = 2

    def risk_config(self) -> RiskConfig:
        return RiskConfig(
            symbol=self.symbol,
            contracts_per_signal=self.contracts_per_signal,
            max_contracts=self.max_contracts,
            daily_loss_limit_yen=self.daily_loss_limit_yen,
            kill_switch=self.kill_switch,
        )

    def strategy(self) -> Strategy:
        # 仮の戦略。候補戦略ではなく、配管確認用の実装例。
        return GoldenCrossStrategy(
            fast=self.fast, slow=self.slow, allow_short=self.allow_short
        )

    @classmethod
    def from_json_file(cls, path: str | Path) -> PaperConfig:
        """JSONファイルで上書きする。未知のキーはエラーにする。"""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"未知の設定キー: {sorted(unknown)}")
        return cls(**data)


class StaleDataError(ValueError):
    """最新バーが古すぎる（取得元の更新停止など）ときに投げる。"""


def _business_day_lag(latest: date, today: date) -> int:
    """latest の翌日から today までに含まれる平日の数。

    週末は数えない。例: 金曜バー→月曜実行は1、月曜バー→木曜実行は3。
    """
    lag = 0
    day = latest
    while day < today:
        day += timedelta(days=1)
        if day.weekday() < 5:
            lag += 1
    return lag


def check_bar_freshness(
    latest: date, today: date, max_business_day_lag: int = 2
) -> int:
    """最新バーが古すぎたら StaleDataError。戻り値は平日換算の遅れ日数。

    許容幅を平日換算2日とする理由（更新遅れ1日＋祝日1日の余裕）:
    - 取得元の更新が当日に間に合わない場合（前日バー）は通す
    - 祝日明け初日に最新バーが祝日前の営業日でも通す
      （例: 月曜祝日明けの火曜実行で最新バーが金曜 → 遅れ2日）
    - 週末をまたいでも遅れは増えない
    - 一方、数日止まったデータ（例: 月曜バーで木曜実行、遅れ3日）は止める
    連休が続く場合（年末年始・ゴールデンウィーク明け等）は誤って
    止まることがある。その場合は --allow-stale で明示的に通す。
    """
    if latest > today:
        raise StaleDataError(
            f"最新バー {latest.isoformat()} が実行日 {today.isoformat()} より未来。"
            "日付のずれを疑うこと。記録しない"
        )
    lag = _business_day_lag(latest, today)
    if lag > max_business_day_lag:
        # 許容できる最古のバー日付
        earliest = today
        while _business_day_lag(earliest - timedelta(days=1), today) <= (
            max_business_day_lag
        ):
            earliest -= timedelta(days=1)
        raise StaleDataError(
            f"価格データが古い: 最新バー {latest.isoformat()}、"
            f"実行日 {today.isoformat()}、平日換算の遅れ {lag} 日"
            f"（許容 {max_business_day_lag} 日、"
            f"期待する最新バーは {earliest.isoformat()} 以降）。"
            "古い判断をその日の記録として貯めないため、記録せず終了する"
        )
    return lag


def load_records(record_path: str | Path) -> list[dict]:
    """JSONL記録を読む。無ければ空リスト。"""
    path = Path(record_path)
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _append_record(record_path: str | Path, record: dict) -> None:
    path = Path(record_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def normalize_bars(df: pd.DataFrame) -> pd.DataFrame:
    """価格データを date index + close 列の形にそろえる。"""
    bars = df.copy()
    if "date" in bars.columns:
        bars["date"] = pd.to_datetime(bars["date"]).dt.normalize()
        bars = bars.set_index("date")
    bars.index = pd.to_datetime(bars.index).normalize()
    bars = bars.sort_index()
    bars = bars[~bars.index.duplicated(keep="last")]
    bars["close"] = pd.to_numeric(bars["close"], errors="coerce")
    bars = bars.dropna(subset=["close"])
    if bars.empty:
        raise ValueError("価格データが空")
    return bars


def fetch_bars(ticker: str) -> pd.DataFrame:
    """Yahoo Finance 日足を取得する（実勢接続までの暫定）。

    実勢価格との照合は kabuステーションAPI 接続後（フェーズ1・2依存）。
    ここを差し替えれば、記録・集計の仕組みはそのまま使える。
    """
    from backtest.fetch_data import clean, fetch_yahoo

    return normalize_bars(clean(fetch_yahoo(ticker)))


def run_paper_day(
    bars: pd.DataFrame,
    record_path: str | Path = DEFAULT_RECORD_PATH,
    config: PaperConfig | None = None,
    strategy: Strategy | None = None,
    today: date | None = None,
    allow_stale: bool = False,
) -> dict:
    """最新バーの判断を1回分回して記録する。同じ日の再実行は冪等。

    最新バーが古すぎる場合は StaleDataError で記録せずに止まる
    （allow_stale=True で明示的に無効化できる。today はテスト用）。
    戻り値は記録した1件（既に記録済みの日なら既存の記録に
    skipped_duplicate=True を付けたもの）。
    """
    config = config or PaperConfig()
    strategy = strategy or config.strategy()
    bars = normalize_bars(bars)
    if not allow_stale:
        check_bar_freshness(
            bars.index[-1].date(),
            today or datetime.now(ZoneInfo("Asia/Tokyo")).date(),
            config.stale_max_business_day_lag,
        )
    bar_date = bars.index[-1].date().isoformat()
    close = float(bars["close"].iloc[-1])

    records = load_records(record_path)
    if records and records[-1]["bar_date"] == bar_date:
        return {**records[-1], "skipped_duplicate": True}
    if records and records[-1]["bar_date"] > bar_date:
        raise ValueError(
            f"記録済みの最終日 {records[-1]['bar_date']} より古いバー {bar_date}"
        )

    prev = records[-1] if records else None
    position_before = int(prev["position_after"]) if prev else 0
    # 前日終値からの値動きによる含み損益（コスト控除前）
    mark_pnl = (
        position_before
        * (close - float(prev["close"]))
        * config.multiplier_yen_per_point
        if prev
        else 0.0
    )

    broker = MockBroker(price=close)
    broker.set_position(config.symbol, position_before)
    broker.daily_pnl_yen = mark_pnl  # 損失上限判定に使う
    executor = Executor(broker, config.risk_config(), expected_position=position_before)
    result = executor.run_strategy(strategy, bars)

    order = None
    cost_yen = 0.0
    if result.order is not None and result.order.filled_quantity > 0:
        qty = result.order.filled_quantity
        slippage_points = config.slippage_ticks * config.tick_points
        # 買いは高く、売りは安く約定する想定
        direction = 1 if result.order.request.side.value == "buy" else -1
        assumed_fill_price = close + direction * slippage_points
        cost_yen = qty * (
            config.commission_yen_per_contract
            + slippage_points * config.multiplier_yen_per_point
        )
        order = {
            "side": result.order.request.side.value,
            "quantity": qty,
            "assumed_fill_price": assumed_fill_price,
            "cost_yen": cost_yen,
        }

    daily_pnl = mark_pnl - cost_yen
    cumulative = (float(prev["cumulative_pnl_yen"]) if prev else 0.0) + daily_pnl
    record = {
        "schema_version": 1,
        "run_time": datetime.now(UTC).isoformat(),
        "bar_date": bar_date,
        "symbol": config.symbol,
        "ticker": config.ticker,
        "strategy": strategy.name,
        "strategy_params": strategy.params(),
        "close": close,
        "signal": result.signal,
        "position_before": result.position_before,
        "target_contracts": result.target_contracts,
        "position_after": result.position_after,
        "halted": result.halted,
        "reason": result.reason,
        "order": order,
        "mark_pnl_yen": mark_pnl,
        "cost_yen": cost_yen,
        "daily_pnl_yen": daily_pnl,
        "cumulative_pnl_yen": cumulative,
        # 実勢との照合用。実接続後に record_actual_fill() で埋める。
        "multiplier_yen_per_point": config.multiplier_yen_per_point,
        "actual_fill_price": None,
        "deviation_points": None,  # 実際の約定価格 - 想定約定価格
        "deviation_yen_per_contract": None,
    }
    _append_record(record_path, record)
    return record


def record_actual_fill(
    record_path: str | Path, bar_date: str, actual_fill_price: float
) -> dict:
    """実際の約定価格を後から記録し、想定とのずれを計算する。

    実勢接続後、想定約定価格と実際の価格のずれが許容範囲か
    確認するための受け皿。注文がなかった日には記録できない。
    """
    records = load_records(record_path)
    for record in records:
        if record["bar_date"] != bar_date:
            continue
        if not record.get("order"):
            raise ValueError(f"{bar_date} は注文がなかった日")
        assumed = float(record["order"]["assumed_fill_price"])
        deviation_points = actual_fill_price - assumed
        record["actual_fill_price"] = actual_fill_price
        record["deviation_points"] = deviation_points
        multiplier = float(record.get("multiplier_yen_per_point", 10.0))
        record["deviation_yen_per_contract"] = deviation_points * multiplier
        path = Path(record_path)
        path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
            encoding="utf-8",
        )
        return record
    raise ValueError(f"{bar_date} の記録がない")


def summarize(records: list[dict]) -> dict:
    """記録から想定損益・建玉推移・取引回数・乖離を集計する。"""
    if not records:
        return {"days": 0}
    orders = [r for r in records if r.get("order")]
    cumulative = [float(r["cumulative_pnl_yen"]) for r in records]
    peak = cumulative[0]
    max_drawdown = 0.0
    for value in cumulative:
        peak = max(peak, value)
        max_drawdown = min(max_drawdown, value - peak)
    deviations = [
        float(r["deviation_points"])
        for r in records
        if r.get("deviation_points") is not None
    ]
    return {
        "days": len(records),
        "first_date": records[0]["bar_date"],
        "last_date": records[-1]["bar_date"],
        "strategy": records[-1]["strategy"],
        "position": int(records[-1]["position_after"]),
        "position_history": [
            (r["bar_date"], int(r["position_after"])) for r in records
        ],
        "trade_count": len(orders),
        "total_contracts_traded": sum(int(r["order"]["quantity"]) for r in orders),
        "total_cost_yen": sum(float(r["cost_yen"]) for r in records),
        "cumulative_pnl_yen": cumulative[-1],
        "max_drawdown_yen": max_drawdown,
        "halted_days": sum(1 for r in records if r.get("halted")),
        "deviation_count": len(deviations),
        "deviation_mean_points": (
            sum(deviations) / len(deviations) if deviations else None
        ),
        "deviation_mean_abs_points": (
            sum(abs(d) for d in deviations) / len(deviations) if deviations else None
        ),
    }


def format_summary(summary: dict) -> str:
    if summary["days"] == 0:
        return "記録がまだない。先に `python3 -m live.paper run` を回すこと。"
    lines = [
        f"期間: {summary['first_date']} 〜 {summary['last_date']}"
        f"（{summary['days']}日分）",
        f"戦略: {summary['strategy']}（仮の配管確認用。候補戦略ではない）",
        f"現在の想定建玉: {summary['position']} 枚",
        f"取引回数: {summary['trade_count']} 回"
        f"（合計 {summary['total_contracts_traded']} 枚）",
        f"想定損益（累計）: {summary['cumulative_pnl_yen']:+,.0f} 円",
        f"最大の落ち込み: {summary['max_drawdown_yen']:,.0f} 円",
        f"コスト合計: {summary['total_cost_yen']:,.0f} 円",
        f"停止した日: {summary['halted_days']} 日",
    ]
    if summary["deviation_count"]:
        lines.append(
            f"想定と実際の約定価格のずれ: {summary['deviation_count']} 件、"
            f"平均 {summary['deviation_mean_points']:+.1f} ポイント、"
            f"絶対値平均 {summary['deviation_mean_abs_points']:.1f} ポイント"
        )
    else:
        lines.append("想定と実際の約定価格のずれ: 未記録（実勢接続後に記録する）")
    recent = summary["position_history"][-10:]
    lines.append("建玉推移（直近10日）: " + ", ".join(f"{d} {p:+d}" for d, p in recent))
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="最新バーの判断を1回回して記録する")
    run.add_argument("--record", default=DEFAULT_RECORD_PATH)
    run.add_argument("--config", help="設定JSON（PaperConfigのキーで上書き）")
    run.add_argument(
        "--csv",
        help="価格CSV（date,close列）を使う。省略時はYahoo Financeから取得",
    )
    run.add_argument(
        "--allow-stale",
        action="store_true",
        help="古い価格データでも記録する（連休明け等、意図した場合のみ）",
    )

    summ = sub.add_parser("summary", help="記録の集計を表示する")
    summ.add_argument("--record", default=DEFAULT_RECORD_PATH)

    actual = sub.add_parser("actual", help="実際の約定価格を後から記録する")
    actual.add_argument("--record", default=DEFAULT_RECORD_PATH)
    actual.add_argument("--date", required=True, help="対象日 YYYY-MM-DD")
    actual.add_argument("--price", required=True, type=float)

    args = ap.parse_args()
    if args.command == "run":
        config = (
            PaperConfig.from_json_file(args.config) if args.config else PaperConfig()
        )
        bars = (
            normalize_bars(pd.read_csv(args.csv))
            if args.csv
            else fetch_bars(config.ticker)
        )
        try:
            record = run_paper_day(
                bars, args.record, config, allow_stale=args.allow_stale
            )
        except StaleDataError as e:
            print(f"エラー: {e}", file=sys.stderr)
            raise SystemExit(1) from e
        if record.get("skipped_duplicate"):
            print(f"{record['bar_date']} は記録済みのため何もしない")
        else:
            print(
                f"{record['bar_date']} close={record['close']:,.0f} "
                f"signal={record['signal']:+.0f} "
                f"建玉 {record['position_before']:+d}→"
                f"{record['position_after']:+d} "
                f"想定損益累計 {record['cumulative_pnl_yen']:+,.0f}円"
                f"（{record['reason']}）"
            )
    elif args.command == "summary":
        print(format_summary(summarize(load_records(args.record))))
    elif args.command == "actual":
        record = record_actual_fill(args.record, args.date, args.price)
        print(
            f"{record['bar_date']} 実際の約定価格 {args.price:,.0f} を記録。"
            f"想定とのずれ {record['deviation_points']:+.1f} ポイント"
        )


if __name__ == "__main__":
    main()
