from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from nlp_project.data.wrds_extract import (
    WrdsExtractionError,
    add_return_coverage,
    build_call_security_map,
    load_call_scope,
    resolve_unmapped_calls,
    validate_frame,
)


def _stocknames() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "permno": [10001, 10002, 10003, 10004],
            "permco": [10, 20, 30, 30],
            "namedt": pd.to_datetime(["2020-01-01", "2022-01-01", "2010-01-01", "2015-01-01"]),
            "nameenddt": pd.to_datetime(["2025-12-31", "2025-12-31", "2014-12-31", "2025-12-31"]),
            "ticker": ["AAA", "BBB", "CCC", "CCC"],
            "issuernm": ["A", "B", "C", "C"],
            "primaryexch": ["N", "Q", "N", "N"],
            "shareclass": ["A", "A", "A", "B"],
            "sharetype": ["NS", "NS", "NS", "NS"],
            "securitytype": ["EQTY", "EQTY", "EQTY", "EQTY"],
            "securitysubtype": ["COM", "COM", "COM", "COM"],
            "usincflg": ["Y", "Y", "Y", "Y"],
            "issuertype": ["ACOR", "ACOR", "ACOR", "ACOR"],
            "siccd": [1000, 2000, 3000, 3000],
        }
    )


def test_load_call_scope_filters_dates_and_validates_ids(tmp_path: Path) -> None:
    path = tmp_path / "calls.parquet"
    pd.DataFrame(
        {
            "call_id": ["c1", "c2"],
            "symbol": [" aaa ", "BBB"],
            "call_date": pd.to_datetime(["2020-02-01", "2026-01-01"]),
        }
    ).to_parquet(path)
    result = load_call_scope(path, start_date=date(2020, 1, 1), end_date=date(2025, 12, 31))
    assert result["call_id"].tolist() == ["c1"]
    assert result["symbol"].tolist() == ["AAA"]


def test_build_call_security_map_preserves_ambiguity() -> None:
    calls = pd.DataFrame(
        {
            "call_id": ["a", "b", "c", "d"],
            "symbol": ["AAA", "BBB", "CCC", "DDD"],
            "call_date": pd.to_datetime(["2021-01-01", "2021-01-01", "2009-01-01", "2021-01-01"]),
        }
    )
    result = build_call_security_map(calls, _stocknames()).set_index("call_id")
    assert result.loc["a", "permno"] == 10001
    assert result.loc["a", "mapping_method"] == "active_ticker"
    assert result.loc["b", "permno"] == 10002
    assert result.loc["b", "mapping_method"] == "unique_ticker_history"
    assert pd.isna(result.loc["c", "permno"])
    assert result.loc["c", "mapping_method"] == "ambiguous_ticker_history"
    assert result.loc["d", "mapping_method"] == "unmatched_ticker"


def test_share_class_alias_maps_ciz_base_ticker() -> None:
    names = _stocknames()
    brown_forman = pd.DataFrame(
        {
            column: [value, value]
            for column, value in {
                "permno": 29938,
                "permco": 20340,
                "namedt": pd.Timestamp("2000-01-01"),
                "nameenddt": pd.Timestamp("2025-12-31"),
                "ticker": "BF",
                "issuernm": "BROWN FORMAN CORP",
                "primaryexch": "N",
                "shareclass": "A",
                "sharetype": "NS",
                "securitytype": "EQTY",
                "securitysubtype": "COM",
                "usincflg": "Y",
                "issuertype": "ACOR",
                "siccd": 2080,
            }.items()
        }
    )
    brown_forman.loc[1, "permno"] = 29946
    brown_forman.loc[1, "shareclass"] = "B"
    calls = pd.DataFrame(
        {
            "call_id": ["bf"],
            "symbol": ["BF.B"],
            "company_name": ["Brown-Forman Corporation"],
            "call_date": pd.to_datetime(["2024-01-01"]),
        }
    )
    result = build_call_security_map(calls, pd.concat([names, brown_forman], ignore_index=True))
    assert result.loc[0, "permno"] == 29946
    assert result.loc[0, "mapping_method"] == "share_class_active_ticker"


def test_resolve_unmapped_uses_issuer_name() -> None:
    mapping = pd.DataFrame(
        {
            "call_id": ["meta"],
            "symbol": ["META"],
            "company_name": ["Meta Platforms, Inc."],
            "call_date": pd.to_datetime(["2020-01-01"]),
            "permno": pd.array([None], dtype="Int64"),
            "mapping_method": ["ambiguous_ticker_history"],
            "candidate_count": [2],
            "candidate_permnos": ["[76947, 13407]"],
        }
    )
    names = pd.concat(
        [
            _stocknames(),
            pd.DataFrame(
                {
                    "permno": [76947, 13407],
                    "permco": [10961, 54084],
                    "namedt": pd.to_datetime(["1991-01-01", "2022-01-01"]),
                    "nameenddt": pd.to_datetime(["2002-01-01", "2025-12-31"]),
                    "ticker": ["META", "META"],
                    "issuernm": ["METATEC CORP", "META PLATFORMS INC"],
                    "primaryexch": ["Q", "Q"],
                    "shareclass": [None, "A"],
                    "sharetype": ["NS", "NS"],
                    "securitytype": ["EQTY", "EQTY"],
                    "securitysubtype": ["COM", "COM"],
                    "usincflg": ["Y", "Y"],
                    "issuertype": ["ACOR", "ACOR"],
                    "siccd": [1000, 7370],
                }
            ),
        ],
        ignore_index=True,
    )
    result = resolve_unmapped_calls(mapping, names, pd.DataFrame())
    assert result.loc[0, "permno"] == 13407
    assert result.loc[0, "mapping_method"] == "issuer_name"


def test_resolve_latest_history_ignores_other_tickers_for_same_permno() -> None:
    mapping = pd.DataFrame(
        {
            "call_id": ["jacobs"],
            "symbol": ["J"],
            "company_name": [None],
            "call_date": pd.to_datetime(["2018-01-01"]),
            "permno": pd.array([None], dtype="Int64"),
            "mapping_method": ["ambiguous_ticker_history"],
            "candidate_count": [2],
            "candidate_permnos": ["[11850, 52329]"],
        }
    )
    names = pd.DataFrame(
        {
            "permno": [11850, 11850, 52329],
            "permco": [1, 1, 2],
            "namedt": pd.to_datetime(["1960-01-01", "1973-01-01", "2019-01-01"]),
            "nameenddt": pd.to_datetime(["1972-12-31", "2025-12-31", "2025-12-31"]),
            "ticker": ["J", "XOM", "J"],
            "issuernm": ["STANDARD OIL CO N J", "EXXON MOBIL CORP", "JACOBS SOLUTIONS INC"],
            "primaryexch": ["N", "N", "N"],
            "shareclass": [None, None, None],
            "sharetype": ["NS", "NS", "NS"],
            "securitytype": ["EQTY", "EQTY", "EQTY"],
            "securitysubtype": ["COM", "COM", "COM"],
            "usincflg": ["Y", "Y", "Y"],
            "issuertype": ["ACOR", "ACOR", "ACOR"],
            "siccd": [1000, 1000, 2000],
        }
    )
    result = resolve_unmapped_calls(mapping, names, pd.DataFrame())
    assert result.loc[0, "permno"] == 52329
    assert result.loc[0, "mapping_method"] == "latest_ticker_history"


def test_return_coverage_counts_valid_rows() -> None:
    mapping = pd.DataFrame(
        {
            "call_id": ["a"],
            "symbol": ["AAA"],
            "call_date": pd.to_datetime(["2024-05-01"]),
            "permno": pd.array([10001], dtype="Int64"),
            "mapping_method": ["active_ticker"],
            "candidate_count": [1],
            "candidate_permnos": ["[10001]"],
        }
    )
    dates = pd.bdate_range("2024-01-02", "2024-05-10")
    daily = pd.DataFrame({"permno": 10001, "date": dates, "ret": 0.01})
    result = add_return_coverage(mapping, daily, lookback_days=120, lookforward_days=10)
    assert result.loc[0, "pre_return_rows"] >= 60
    assert result.loc[0, "post_return_rows"] >= 2
    assert bool(result.loc[0, "window_coverage"])


def test_validate_frame_rejects_duplicate_keys() -> None:
    frame = pd.DataFrame({"permno": [1, 1], "date": ["2024-01-01", "2024-01-01"]})
    with pytest.raises(WrdsExtractionError, match="duplicate rows"):
        validate_frame(frame, {"permno", "date"}, name="daily", unique_key=["permno", "date"])
