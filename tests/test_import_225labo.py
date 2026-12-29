import sys
import zipfile
from datetime import date, datetime, time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from openpyxl import Workbook

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backtest"))

from import_225labo import (  # noqa: E402
    check_evening_order,
    import_files,
    merge_intraday,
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


def test_monday_night_bars_fall_on_saturday(tmp_path):
    # 月曜取引日の夜間は金曜17:00〜土曜6:00。深夜バーは土曜の日付になる
    wb = Workbook()
    ws = wb.active
    ws.title = "5min"
    ws.append(["日付", "時間", "始値", "高値", "安値", "終値", "出来高"])
    fri, mon = datetime(2025, 6, 6), datetime(2025, 6, 9)
    for day, t in [
        (fri, time(8, 45)),
        (mon, time(17, 0)),
        (mon, time(1, 0)),
        (mon, time(8, 45)),
    ]:
        ws.append([day, t, 100, 100, 100, 100, 1])
    path = tmp_path / "w.xlsx"
    wb.save(path)
    assert list(read_intraday(path, "5min")["timestamp"]) == [
        datetime(2025, 6, 6, 8, 45),
        datetime(2025, 6, 6, 17, 0),
        datetime(2025, 6, 7, 1, 0),
        datetime(2025, 6, 9, 8, 45),
    ]


def test_trading_day_in_two_year_files_is_not_doubled(tmp_path):
    # 2015-01-05 の夜間は実際には 2014-12-30 夕方。翌年ファイルでは
    # 前取引日が分からず 2015-01-02 と近似される
    def book(name, rows):
        wb = Workbook()
        ws = wb.active
        ws.title = "15min"
        ws.append(["日付", "時間", "始値", "高値", "安値", "終値", "出来高"])
        for day, t in rows:
            ws.append([day, t, 100, 100, 100, 100, 1])
        wb.save(tmp_path / name)
        return read_intraday(tmp_path / name, "15min")

    last, first = datetime(2014, 12, 30), datetime(2015, 1, 5)
    night = [(first, time(17, 0)), (first, time(1, 0)), (first, time(9, 0))]
    old = book("2014.xlsx", [(last, time(9, 0)), *night])
    new = book("2015.xlsx", night)
    assert list(merge_intraday([old, new])["timestamp"]) == [
        datetime(2014, 12, 30, 9, 0),
        datetime(2014, 12, 30, 17, 0),
        datetime(2014, 12, 31, 1, 0),
        datetime(2015, 1, 5, 9, 0),
    ]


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


def test_old_format_split_sheets_and_evening_is_previous_day(tmp_path):
    # 旧形式（2011年以前）: 日足シートなし、1min①/②分割、夕場は前取引日の夕方
    wb = Workbook()
    ws = wb.active
    ws.title = "1min①"
    ws.append(["日付", "時間", "始値", "高値", "安値", "終値", "出来高"])
    ws.append([datetime(2009, 1, 5), time(9, 0), 9220, 9220, 9220, 9220, 0])
    ws.append([datetime(2009, 1, 5), time(20, 0), 9300, 9300, 9300, 9300, 10])
    ws2 = wb.create_sheet("1min②")
    ws2.append(["日付", "時間", "始値", "高値", "安値", "終値", "出来高"])
    ws2.append([datetime(2009, 1, 6), time(9, 0), 9350, 9360, 9340, 9350, 5])
    ws2.append([datetime(2009, 1, 6), time(16, 30), 9230, 9230, 9230, 9230, 5])
    path = tmp_path / "old.xlsx"
    wb.save(path)
    assert read_daily(path) is None
    df = read_intraday(path, "1min")
    assert list(df["timestamp"]) == [
        datetime(2009, 1, 5, 9, 0),
        datetime(2009, 1, 2, 20, 0),  # 先頭の取引日は前営業日で近似
        datetime(2009, 1, 6, 9, 0),
        datetime(2009, 1, 5, 16, 30),  # 1/6取引日の夕場は1/5の夕方
    ]


def test_zip_containing_xls(tmp_path, monkeypatch):
    # 2012〜2015年分は zip の中に xls が入っている
    import import_225labo

    class FakeSheet:
        nrows = 2

        def row_values(self, i):
            if i == 0:
                return ["日付", "時間", 1, 1, 1, 1, 0]
            return [
                datetime(2012, 1, 4),
                datetime(2012, 1, 4, 9, 0),
                8500,
                8510,
                8490,
                8500,
                10,
            ]

        def cell_type(self, i, c):
            return 1

    class FakeBook:
        datemode = 0

        def sheet_names(self):
            return ["1min"]

        def sheet_by_name(self, name):
            return FakeSheet()

        def unload_sheet(self, name):
            pass

    seen = {}

    def fake_open(path=None, file_contents=None, on_demand=False):
        seen["file_contents"] = file_contents
        return FakeBook()

    monkeypatch.setattr(import_225labo.xlrd, "open_workbook", fake_open)
    zpath = tmp_path / "N225f_2012.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("N225f_2012.xls", b"fake-xls")
    df = read_intraday(zpath, "1min")
    assert seen["file_contents"] == b"fake-xls"
    assert list(df["timestamp"]) == [datetime(2012, 1, 4, 9, 0)]


def test_zero_price_rows_dropped(tmp_path):
    wb = Workbook()
    ws = wb.active
    ws.title = "1min"
    ws.append(["日付", "時間", "始値", "高値", "安値", "終値", "出来高"])
    ws.append([datetime(2001, 9, 12), time(9, 0), 0, 0, 0, 0, 0])
    ws.append([datetime(2001, 9, 12), time(9, 46), 9600, 9610, 9590, 9600, 5])
    path = tmp_path / "zero.xlsx"
    wb.save(path)
    df = read_intraday(path, "1min")
    assert list(df["timestamp"]) == [datetime(2001, 9, 12, 9, 46)]


def test_high_low_expanded_to_include_open_close(tmp_path):
    wb = Workbook()
    ws = wb.active
    ws.title = "5min"
    ws.append(["日付", "時間", "始値", "高値", "安値", "終値", "出来高"])
    ws.append([datetime(2008, 1, 9), time(18, 10), 14530, 14530, 14530, 14540, 57])
    ws.append([datetime(2008, 1, 9), time(18, 15), 14540, 14550, 14540, 0, 10])
    path = tmp_path / "hl.xlsx"
    wb.save(path)
    df = read_intraday(path, "5min")
    assert len(df) == 1  # 終値0の行は落とす
    assert df["high"].iloc[0] == 14540


def test_check_evening_order_detects_shifted_night_session():
    days = pd.bdate_range("2020-01-06", periods=60)
    close = 20_000 + 200 * np.arange(60) * np.where(np.arange(60) % 2, 1, -1)
    day = pd.DataFrame(
        {"timestamp": days + pd.Timedelta(hours=15), "open": close, "close": close}
    )
    night = day.assign(timestamp=days + pd.Timedelta(hours=16, minutes=30))
    check_evening_order(pd.concat([day, night]))
    # 夜間の足を1取引日後ろに置くと検出する
    late = night.assign(timestamp=night["timestamp"].shift(-1)).dropna()
    with pytest.raises(ValueError, match="夜間"):
        check_evening_order(pd.concat([day, late]))
