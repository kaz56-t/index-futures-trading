import sys
import zipfile
from datetime import date, datetime, time
from pathlib import Path

import pandas as pd
import pytest
from openpyxl import Workbook

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backtest"))

from import_225labo import (  # noqa: E402
    import_files,
    read_daily,
    read_intraday,
    validate,
)


def make_xlsx(path: Path, daily_close: float = 60790) -> Path:
    wb = Workbook()
    ws = wb.active
    ws.title = "1min"
    ws.append(["日付", "時間", "始値", "高値", "安値", "終値", "出来高"])
    # 取引日 2026-12-24: 夜間は前取引日 2026-12-23 夕方から
    ws.append([datetime(2026, 12, 23), time(17, 0), 60000, 60100, 59900, 60050, 10])
    ws.append([datetime(2026, 12, 24), time(17, 0), 60660, 60700, 60600, 60680, 20])
    ws.append([datetime(2026, 12, 24), time(0, 0), 60700, 60750, 60650, 60720, 5])
    ws.append([datetime(2026, 12, 24), time(8, 45), 61060, 61170, 60510, 60790, 100])
    for sheet in ["5min", "15min", "60min"]:
        s = wb.create_sheet(sheet)
        s.append(["日付", "時間", "始値", "高値", "安値", "終値", "出来高"])
        s.append([datetime(2026, 12, 24), time(8, 45), 61060, 61170, 60510, 60790, 100])
    d = wb.create_sheet("取引日日足")
    d.append(["日付", "始値", "高値", "安値", "終値", "出来高"])
    d.append([datetime(1990, 1, 4), 50000, 50000, 49900, 49950, None])
    d.append([datetime(2026, 12, 24), 60660, 61310, 60270, daily_close, 19733])
    wb.save(path)
    return path


def test_read_daily(tmp_path):
    df = read_daily(make_xlsx(tmp_path / "a.xlsx"))
    assert list(df["date"]) == [date(1990, 1, 4), date(2026, 12, 24)]
    assert df["volume"].iloc[0] == 0  # 出来高なしは0


def test_intraday_night_session_calendar_date(tmp_path):
    df = read_intraday(make_xlsx(tmp_path / "a.xlsx"), "1min")
    ts = list(df["timestamp"])
    # 取引日12/24の17:00バーは暦日12/23、0:00以降は12/24
    assert datetime(2026, 12, 23, 17, 0) in ts
    assert datetime(2026, 12, 24, 0, 0) in ts
    assert datetime(2026, 12, 24, 8, 45) in ts


def test_import_zip_and_merge_dedupe(tmp_path):
    xlsx = make_xlsx(tmp_path / "N225f_2026.xlsx")
    zpath = tmp_path / "N225f_2026.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.write(xlsx, xlsx.name)
    out = tmp_path / "out"
    result = import_files([zpath, xlsx], out)  # 同じ内容を2回渡しても重複しない
    assert len(result["daily"]) == 2
    assert len(result["1m"]) == 4
    assert (out / "n225_daily.csv").exists()
    assert (out / "n225_1m.csv").exists()
    head = (out / "n225_1m.csv").read_text().splitlines()[0]
    assert head == "timestamp,open,high,low,close,volume"


def test_validate_rejects_implausible_jump():
    df = pd.DataFrame(
        {
            "date": [date(2026, 1, 5), date(2026, 1, 6)],
            "open": [100, 1000],
            "high": [100, 1000],
            "low": [100, 1000],
            "close": [100, 1000],
            "volume": [0, 0],
        }
    )
    with pytest.raises(ValueError):
        validate(df, "date", daily=True)


def test_old_format_split_sheets_and_evening_same_day(tmp_path):
    # 旧形式（2011年以前）: 日足シートなし、1min①/②分割、夕場は同日
    wb = Workbook()
    ws = wb.active
    ws.title = "1min①"
    ws.append(["日付", "時間", "始値", "高値", "安値", "終値", "出来高"])
    ws.append([datetime(2009, 1, 5), time(9, 0), 9220, 9220, 9220, 9220, 0])
    ws.append([datetime(2009, 1, 5), time(20, 0), 9300, 9300, 9300, 9300, 10])
    ws2 = wb.create_sheet("1min②")
    ws2.append(["日付", "時間", "始値", "高値", "安値", "終値", "出来高"])
    ws2.append([datetime(2009, 1, 6), time(9, 0), 9350, 9360, 9340, 9350, 5])
    path = tmp_path / "old.xlsx"
    wb.save(path)
    assert read_daily(path) is None
    df = read_intraday(path, "1min")
    assert list(df["timestamp"]) == [
        datetime(2009, 1, 5, 9, 0),
        datetime(2009, 1, 5, 20, 0),  # 夕場は前日に戻さない
        datetime(2009, 1, 6, 9, 0),
    ]
