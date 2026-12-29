"""225Labo の年別 Excel（日経225先物つなぎ足）を CSV に取り込む。

形式は2世代ある（境界は2012年、Tsuji確認 2026-12-25）。

新形式（2012年以降、2025/2026年分で実測）:
- zip 内に xlsx 1ファイル。シートは 1min/3min/.../60min（分足）と
  日中日足 / ナイト場足 / 終日日足 / 取引日日足（日足系、1990年〜）
- 日付は取引日帰属。夜間セッション（2024年11月4日まで16:30開始、
  以降は17:00〜翌6:00）は翌営業日の
  日付で記録される。1取引日は 17:00 開始で 1分足 1,202 本
  （夜間 781 本＋日中 421 本、6:00 と 15:45 の終端バー含む）

旧形式（2011年以前、2009年分で実測）:
- xls（旧Excel形式）直配布。日足シートはなく分足のみ。
  1分足は行数上限のため 1min① / 1min② に分割されている
- 当時の取引時間は日中 9:00〜11:00・12:30〜15:10、夕場 16:30〜20:00。
  夕場も翌取引日の日付で記録されている（2026-12-29に価格の連続性で
  確認。暦日そのままという以前の理解は誤り）

共通の列: 分足は 日付, 時間, 始値, 高値, 安値, 終値, 出来高、
日足は 日付, 始値, 高値, 安値, 終値, 出来高（初期は出来高なし）。

出力（既存 data 形式に合わせる）:
- 日足: ``date,open,high,low,close,volume``（取引日日足シート。
  日足シートのあるファイルが入力に無い場合は出力しない）
- 分足: ``timestamp,open,high,low,close,volume``
  timestamp は実際の暦日時（Asia/Tokyo）。夜間セッションは
  前取引日の夕方に始まるので、16:00 以降のバーは前取引日の暦日、
  0:00〜6:00 のバーはその翌暦日に直す（月曜取引日の深夜バーは
  土曜の未明になる）。先頭の取引日だけは前取引日が分からないため
  前営業日（平日）で近似する。

データは本人利用のみ・第三者提供禁止のため、出力先は gitignore 対象の
``data/`` 配下とし、リポジトリにはコミットしない。
"""

from __future__ import annotations

import argparse
import io
import zipfile
from datetime import date, datetime, time, timedelta
from functools import lru_cache
from pathlib import Path

import pandas as pd
import xlrd
from openpyxl import load_workbook

DAILY_SHEET = "取引日日足"
INTRADAY_SHEETS = {"1min": "1m", "5min": "5m", "15min": "15m", "60min": "60m"}
# 日中の終了（最も遅い時代で15:45）と夜間の開始（最も早い時代で16:30）の間
EVENING_START = time(16, 0)
OHLC = ["open", "high", "low", "close"]


@lru_cache(maxsize=4)
def _sheet_rows(path: Path, wanted: tuple[str, ...] = ()) -> dict[str, list[tuple]]:
    """新旧どちらの形式でも {シート名: ヘッダ除く行リスト} を返す。

    wanted を渡すと、その名前で始まるシートだけ読む（全シート読むと
    全期間分で十数分かかるため）。

    zip の中身は xlsx（2016年以降）とは限らず、2012〜2015年分は
    xls が入っている（2026-12-25 全期間分で実測）。
    """
    suffix = path.suffix.lower()
    contents: bytes | None = None
    if suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            names = [n for n in zf.namelist() if n.lower().endswith((".xlsx", ".xls"))]
            if len(names) != 1:
                raise ValueError(f"{path}: Excelファイルが {len(names)} 個ある")
            contents = zf.read(names[0])
            suffix = Path(names[0]).suffix.lower()
    if suffix == ".xls":
        wb = (
            xlrd.open_workbook(file_contents=contents, on_demand=True)
            if contents is not None
            else xlrd.open_workbook(path, on_demand=True)
        )
        result = {}
        for name in wb.sheet_names():
            if wanted and not name.startswith(wanted):
                continue
            ws = wb.sheet_by_name(name)
            rows = []
            for i in range(1, ws.nrows):
                vals = [
                    xlrd.xldate_as_datetime(v, wb.datemode)
                    if ws.cell_type(i, c) == xlrd.XL_CELL_DATE
                    else (v if v != "" else None)
                    for c, v in enumerate(ws.row_values(i))
                ]
                if vals and vals[0] is not None:
                    rows.append(tuple(vals))
            result[name] = rows
            wb.unload_sheet(name)
        return result
    source = io.BytesIO(contents) if contents is not None else path
    wb = load_workbook(source, read_only=True, data_only=True)
    try:
        return {
            name: [r for r in list(wb[name].iter_rows(values_only=True))[1:] if r[0]]
            for name in wb.sheetnames
            if not wanted or name.startswith(wanted)
        }
    finally:
        wb.close()


def _as_date(v) -> date:
    return v.date() if isinstance(v, datetime) else v


def read_daily(path: Path) -> pd.DataFrame | None:
    sheets = _sheet_rows(path, (DAILY_SHEET,))
    if DAILY_SHEET not in sheets:
        return None
    return pd.DataFrame(
        [
            {
                "date": _as_date(r[0]),
                "open": r[1],
                "high": r[2],
                "low": r[3],
                "close": r[4],
                "volume": r[5] if r[5] is not None else 0,
            }
            for r in sheets[DAILY_SHEET]
        ]
    )


def _prev_weekday(d: date) -> date:
    d -= timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def read_intraday(path: Path, sheet: str) -> pd.DataFrame:
    """分足を読み、timestamp を実際の暦日時に直す。

    旧形式の分割シート（1min① 等）も拾う。日付は新旧とも取引日帰属
    なので、夕方以降（日中の終了後）を前取引日に、深夜バー（0〜6時）を
    前取引日の翌暦日に戻す。
    """
    sheets = _sheet_rows(path, (sheet,))
    names = [n for n in sheets if n == sheet or n.startswith(sheet)]
    raw = []
    for name in sorted(names):
        raw += [(_as_date(r[0]), r[1], *r[2:7]) for r in sheets[name]]
    raw = [
        (d, t.time() if isinstance(t, datetime) else t, o, h, lo, c, v)
        for d, t, o, h, lo, c, v in raw
    ]
    trading_days = sorted({r[0] for r in raw})
    prev_day = {
        d: (trading_days[i - 1] if i else _prev_weekday(d))
        for i, d in enumerate(trading_days)
    }
    records = []
    for d, t, o, h, lo, c, v in raw:
        if not o or not h or not lo or not c:
            # 価格ゼロ埋め・欠けのある行（2001-09-12 朝のゼロ埋め、
            # 2013-12-13 15分足の終値0など）は落とす
            continue
        # 集計足の高値・安値が始値・終値を含まない行がある
        # （2007/2008年の5分・15分足で計236行）。高安を広げて直す
        h = max(h, o, c)
        lo = min(lo, o, c)
        cal = d
        if t >= EVENING_START:
            cal = prev_day[d]
        elif t < time(7, 0):
            cal = prev_day[d] + timedelta(days=1)
        records.append(
            {
                "timestamp": datetime.combine(cal, t),
                "trading_date": d,
                "open": o,
                "high": h,
                "low": lo,
                "close": c,
                "volume": v if v is not None else 0,
            }
        )
    return pd.DataFrame(records)


def validate(df: pd.DataFrame, key: str, *, daily: bool) -> None:
    if df.empty:
        raise ValueError("データが空")
    if (df[OHLC] <= 0).any().any():
        raise ValueError("価格に0以下がある")
    if (df["high"] < df[["open", "close"]].max(axis=1)).any() or (
        df["low"] > df[["open", "close"]].min(axis=1)
    ).any():
        raise ValueError("高値・安値が始値・終値と矛盾している")
    if daily:
        # 分割調整の破損等を検出する既存の考え方（fetch_data.py と同じ）。
        jump = df["close"].pct_change().abs().max()
        if jump > 0.5:
            raise ValueError(f"日足終値に {jump:.1%} の異常な跳びがある")


def check_evening_order(df: pd.DataFrame) -> None:
    """夕方の始値は、同じ暦日の日中終値の続きになっているはず。

    前取引日の終値の方に近ければ、夜間の足が別の日に置かれている。
    """
    stamp = df["timestamp"]
    day, clock = stamp.dt.normalize(), stamp.dt.time
    is_evening = clock >= EVENING_START
    is_day = (clock > time(7, 0)) & ~is_evening
    close = df[is_day].groupby(day[is_day])["close"].last()
    opens = df[is_evening].groupby(day[is_evening])["open"].first()
    same = (opens / close.reindex(opens.index) - 1).abs()
    previous = (opens / close.shift(1).reindex(opens.index) - 1).abs()
    for year, rows in same.groupby(same.index.year):
        # 取引日が少ない年は偶然で逆転しうるので判定しない
        if len(rows) >= 20 and rows.median() >= previous[rows.index].median():
            raise ValueError(f"{year}年の夜間の足の日付がずれている")


def merge(frames: list[pd.DataFrame], key: str) -> pd.DataFrame:
    """複数年ファイルを結合し、重複は後勝ち（新しいファイル優先）で除く。"""
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=key, keep="last").sort_values(key)
    return df.reset_index(drop=True)


def merge_intraday(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """分足の結合。同じ取引日・同じ時刻の足は1本にする（後勝ち）。

    年末年始をまたぐ取引日は前年と翌年の両方のファイルに入っている。
    翌年側では先頭の取引日なので夜間の暦日が近似になり、timestamp では
    重複と判定できない。近似は実際より後の日付にしかならないため、
    早い方の timestamp を採用する。
    """
    df = pd.concat(frames, ignore_index=True)
    key = [df["trading_date"], df["timestamp"].dt.time]
    df["timestamp"] = df.groupby(key)["timestamp"].transform("min")
    return merge([df], "timestamp")


def import_files(paths: list[Path], out_dir: Path) -> dict[str, pd.DataFrame]:
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, pd.DataFrame] = {}

    daily_frames = [d for p in paths if (d := read_daily(p)) is not None]
    if daily_frames:
        daily = merge(daily_frames, "date")
        validate(daily, "date", daily=True)
        daily.to_csv(out_dir / "n225_daily.csv", index=False)
        result["daily"] = daily

    for sheet, suffix in INTRADAY_SHEETS.items():
        df = merge_intraday([read_intraday(p, sheet) for p in paths])
        validate(df, "timestamp", daily=False)
        check_evening_order(df)
        out = df.drop(columns="trading_date").copy()
        out["timestamp"] = out["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S+09:00")
        out.to_csv(out_dir / f"n225_{suffix}.csv", index=False)
        result[suffix] = df
    return result


def collect_inputs(args: list[str]) -> list[Path]:
    paths: list[Path] = []
    for a in args:
        p = Path(a)
        if p.is_dir():
            for pat in ("*.xls", "*.xlsx", "*.zip"):
                paths += sorted(p.glob(pat))
        else:
            paths.append(p)
    if not paths:
        raise SystemExit("入力ファイルが見つからない")
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="+", help="年別 xls/xlsx/zip、またはそのフォルダ")
    ap.add_argument("--out-dir", default="data/225labo")
    args = ap.parse_args()
    result = import_files(collect_inputs(args.inputs), Path(args.out_dir))
    for name, df in result.items():
        key = "date" if name == "daily" else "timestamp"
        print(f"{name}: {len(df)} rows, {df[key].iloc[0]} .. {df[key].iloc[-1]}")


if __name__ == "__main__":
    main()
