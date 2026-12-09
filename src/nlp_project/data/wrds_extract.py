"""Scoped, validated extraction of CRSP CIZ data through WRDS."""

from __future__ import annotations

import json
import os
import re
import shutil
from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

import numpy as np
import pandas as pd

from nlp_project.manifests import sha256_file

CALL_INDEX_COLUMNS = {"call_id", "symbol", "call_date"}
STOCKNAMES_COLUMNS = {
    "permno",
    "permco",
    "namedt",
    "nameenddt",
    "ticker",
    "issuernm",
    "primaryexch",
    "shareclass",
    "sharetype",
    "securitytype",
    "securitysubtype",
    "usincflg",
    "issuertype",
    "siccd",
}
DAILY_COLUMNS = {
    "permno",
    "permco",
    "date",
    "ret",
    "retx",
    "price",
    "volume",
    "shares_outstanding",
    "market_cap",
    "return_missing_flag",
    "conditional_type",
    "trading_status",
    "primary_exchange",
}
MARKET_COLUMNS = {"date", "vwretd", "vwretx", "ewretd", "ewretx", "sprtrn", "spindx"}

STOCKNAMES_SQL = """
select
    permno, permco, namedt, nameenddt, ticker, issuernm, primaryexch,
    shareclass, sharetype, securitytype, securitysubtype, usincflg,
    issuertype, siccd
from crsp.stocknames_v2
where upper(trim(ticker)) = any(%(tickers)s)
order by ticker, namedt, permno
""".strip()

DAILY_SQL = """
select
    permno,
    permco,
    dlycaldt as date,
    dlyret as ret,
    dlyretx as retx,
    dlyprc as price,
    dlyvol as volume,
    shrout as shares_outstanding,
    dlycap as market_cap,
    dlyretmissflg as return_missing_flag,
    conditionaltype as conditional_type,
    tradingstatusflg as trading_status,
    primaryexch as primary_exchange
from crsp.dsf_v2
where permno = any(%(permnos)s)
  and dlycaldt between %(start_date)s and %(end_date)s
  and conditionaltype = 'RW'
  and tradingstatusflg = 'A'
order by permno, dlycaldt
""".strip()

MARKET_SQL = """
select
    dlycaldt as date, vwretd, vwretx, ewretd, ewretx, sprtrn, spindx
from crsp.wrds_dailyindexret_query
where dlycaldt between %(start_date)s and %(end_date)s
order by dlycaldt
""".strip()

MAX_DATES_SQL = """
select
    (select max(dlycaldt) from crsp.dsf_v2) as stock_max_date,
    (select max(dlycaldt) from crsp.wrds_dailyindexret_query) as market_max_date
""".strip()


class WrdsExtractionError(RuntimeError):
    """Raised when WRDS inputs or outputs violate the extraction contract."""


class WrdsClient(Protocol):
    """Subset of the WRDS client used by the extractor."""

    def raw_sql(self, sql: str, **kwargs: Any) -> pd.DataFrame: ...


def _normalize_symbol(value: object) -> str:
    return str(value).strip().upper()


def _ticker_query_values(symbols: Iterable[str]) -> list[str]:
    values: set[str] = set()
    for symbol in symbols:
        normalized = _normalize_symbol(symbol)
        values.add(normalized)
        if match := re.fullmatch(r"([A-Z0-9]+)[.\-/]([A-Z])", normalized):
            values.add(match.group(1))
    return sorted(values)


def _candidate_rows(names: pd.DataFrame, symbol: str) -> tuple[pd.DataFrame, bool]:
    exact = names.loc[names["ticker"].eq(symbol)]
    if not exact.empty:
        return exact, False
    match = re.fullmatch(r"([A-Z0-9]+)[.\-/]([A-Z])", symbol)
    if match:
        share_class = names.loc[
            names["ticker"].eq(match.group(1)) & names["shareclass"].eq(match.group(2))
        ]
        if not share_class.empty:
            return share_class, True
    return names.iloc[0:0], False


def load_call_scope(
    call_index_path: str | Path,
    *,
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    """Load, validate, and date-filter the transcript call index."""
    if start_date > end_date:
        raise ValueError("start_date must not be after end_date")
    path = Path(call_index_path)
    if not path.is_file():
        raise WrdsExtractionError(f"Call index does not exist: {path}")
    calls = pd.read_parquet(path)
    missing = sorted(CALL_INDEX_COLUMNS.difference(calls.columns))
    if missing:
        raise WrdsExtractionError(f"Call index is missing columns: {', '.join(missing)}")
    if calls["call_id"].isna().any() or calls["call_id"].duplicated().any():
        raise WrdsExtractionError("call_id must be non-null and unique")
    calls = calls.copy()
    calls["call_date"] = pd.to_datetime(calls["call_date"], errors="raise").dt.normalize()
    calls["symbol"] = calls["symbol"].map(_normalize_symbol)
    if (calls["symbol"] == "").any():
        raise WrdsExtractionError("Call index contains an empty symbol")
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    calls = calls.loc[calls["call_date"].between(start, end)].copy()
    if calls.empty:
        raise WrdsExtractionError("No calls fall inside the requested date range")
    return calls.sort_values(["call_date", "symbol", "call_id"]).reset_index(drop=True)


def _standard_equity(rows: pd.DataFrame) -> pd.DataFrame:
    mask = (
        rows["sharetype"].eq("NS")
        & rows["securitytype"].eq("EQTY")
        & rows["securitysubtype"].eq("COM")
        & rows["usincflg"].eq("Y")
    )
    return rows.loc[mask]


def _choose_permno(candidates: pd.DataFrame, call_date: pd.Timestamp) -> tuple[int | None, str]:
    if candidates.empty:
        return None, "unmatched_ticker"
    namedt = candidates["namedt"].fillna(pd.Timestamp.min)
    nameenddt = candidates["nameenddt"].fillna(pd.Timestamp.max)
    active = candidates.loc[namedt.le(call_date) & nameenddt.ge(call_date)]

    for rows, method in (
        (active, "active_ticker"),
        (_standard_equity(active), "active_standard_equity"),
    ):
        permnos = rows["permno"].dropna().astype(int).unique()
        if len(permnos) == 1:
            return int(permnos[0]), method
    if not active.empty:
        return None, "ambiguous_active_ticker"

    for rows, method in (
        (candidates, "unique_ticker_history"),
        (_standard_equity(candidates), "unique_standard_equity_history"),
    ):
        permnos = rows["permno"].dropna().astype(int).unique()
        if len(permnos) == 1:
            return int(permnos[0]), method
    return None, "ambiguous_ticker_history"


def build_call_security_map(calls: pd.DataFrame, stocknames: pd.DataFrame) -> pd.DataFrame:
    """Map transcript tickers to PERMNO while preserving ambiguity diagnostics."""
    validate_frame(stocknames, STOCKNAMES_COLUMNS, name="crsp_stocknames")
    names = stocknames.copy()
    names["ticker"] = names["ticker"].map(_normalize_symbol)
    names["namedt"] = pd.to_datetime(names["namedt"], errors="coerce")
    names["nameenddt"] = pd.to_datetime(names["nameenddt"], errors="coerce")
    rows: list[dict[str, object]] = []
    call_columns = ["call_id", "symbol", "call_date"]
    has_company_name = "company_name" in calls.columns
    if has_company_name:
        call_columns.append("company_name")
    for call in calls[call_columns].itertuples(index=False):
        candidates, used_share_class = _candidate_rows(names, call.symbol)
        permno, method = _choose_permno(candidates, call.call_date)
        if used_share_class and permno is not None:
            method = "share_class_" + method
        candidate_permnos = sorted(candidates["permno"].dropna().astype(int).unique().tolist())
        rows.append(
            {
                "call_id": call.call_id,
                "symbol": call.symbol,
                "company_name": call.company_name if has_company_name else None,
                "call_date": call.call_date,
                "permno": permno,
                "mapping_method": method,
                "candidate_count": len(candidate_permnos),
                "candidate_permnos": json.dumps(candidate_permnos),
            }
        )
    mapping = pd.DataFrame(rows)
    mapping["permno"] = pd.array(mapping["permno"], dtype="Int64")
    if mapping["call_id"].duplicated().any():
        raise WrdsExtractionError("Call-security map has duplicate call_id values")
    return mapping


def _normalized_company_name(value: object) -> str:
    words = re.findall(r"[A-Z0-9]+", str(value or "").upper())
    suffixes = {
        "A",
        "CO",
        "COMPANY",
        "CORP",
        "CORPORATION",
        "INC",
        "INCORPORATED",
        "LTD",
        "LIMITED",
        "NEW",
        "NV",
        "PLC",
        "THE",
    }
    return " ".join(word for word in words if word not in suffixes)


def _issuer_name_choice(candidates: pd.DataFrame, company_name: object) -> int | None:
    source = _normalized_company_name(company_name)
    if not source:
        return None
    scores: list[tuple[float, int]] = []
    for permno, rows in candidates.groupby("permno"):
        score = max(
            SequenceMatcher(None, source, _normalized_company_name(name)).ratio()
            for name in rows["issuernm"].dropna()
        )
        scores.append((score, int(permno)))
    scores.sort(reverse=True)
    if not scores or scores[0][0] < 0.55:
        return None
    if len(scores) > 1 and scores[0][0] - scores[1][0] < 0.15:
        return None
    return scores[0][1]


def _market_cap_choice(
    candidates: pd.DataFrame,
    daily: pd.DataFrame,
    call_date: pd.Timestamp,
) -> int | None:
    permnos = candidates["permno"].dropna().astype(int).unique().tolist()
    window = daily.loc[
        daily["permno"].isin(permnos)
        & pd.to_datetime(daily["date"]).between(call_date - pd.Timedelta(days=30), call_date)
    ]
    market_caps = window.groupby("permno")["market_cap"].median().dropna().sort_values()
    if market_caps.empty:
        return None
    return int(market_caps.index[-1])


def resolve_unmapped_calls(
    mapping: pd.DataFrame,
    stocknames: pd.DataFrame,
    daily: pd.DataFrame,
) -> pd.DataFrame:
    """Resolve safe ticker collisions using issuer, share-class, and market evidence."""
    result = mapping.copy()
    names = stocknames.copy()
    names["namedt"] = pd.to_datetime(names["namedt"], errors="coerce")
    names["nameenddt"] = pd.to_datetime(names["nameenddt"], errors="coerce")

    for index, row in result.loc[result["permno"].isna()].iterrows():
        candidate_permnos = json.loads(row["candidate_permnos"])
        if not candidate_permnos:
            continue
        candidates, _ = _candidate_rows(names, row["symbol"])
        candidates = candidates.loc[candidates["permno"].isin(candidate_permnos)]
        choice = _issuer_name_choice(candidates, row["company_name"])
        method = "issuer_name"

        call_date = pd.Timestamp(row["call_date"])
        if choice is None:
            active = candidates.loc[
                candidates["namedt"].fillna(pd.Timestamp.min).le(call_date)
                & candidates["nameenddt"].fillna(pd.Timestamp.max).ge(call_date)
            ]
            if active["permco"].nunique() == 1 and active["permno"].nunique() > 1:
                choice = _market_cap_choice(active, daily, call_date)
                method = "active_primary_by_market_cap"

        if choice is None:
            latest_end = candidates.groupby("permno")["nameenddt"].max()
            if not latest_end.empty:
                latest_permnos = latest_end.loc[latest_end.eq(latest_end.max())].index.tolist()
                if len(latest_permnos) == 1:
                    choice = int(latest_permnos[0])
                    method = "latest_ticker_history"

        if choice is not None:
            result.at[index, "permno"] = choice
            result.at[index, "mapping_method"] = method
    result["permno"] = pd.array(result["permno"], dtype="Int64")
    return result


def validate_frame(
    frame: pd.DataFrame,
    required_columns: set[str],
    *,
    name: str,
    unique_key: Iterable[str] | None = None,
) -> None:
    """Validate required columns and an optional uniqueness contract."""
    missing = sorted(required_columns.difference(frame.columns))
    if missing:
        raise WrdsExtractionError(f"{name} is missing columns: {', '.join(missing)}")
    if unique_key is not None:
        keys = list(unique_key)
        duplicate_count = int(frame.duplicated(keys).sum())
        if duplicate_count:
            raise WrdsExtractionError(f"{name} has {duplicate_count} duplicate rows for key {keys}")


def _chunks(values: list[int], size: int) -> Iterable[list[int]]:
    if size < 1:
        raise ValueError("chunk size must be positive")
    for start in range(0, len(values), size):
        yield values[start : start + size]


def query_stocknames(client: WrdsClient, tickers: list[str]) -> pd.DataFrame:
    """Retrieve complete identifier histories for the requested transcript tickers."""
    frame = client.raw_sql(
        STOCKNAMES_SQL,
        params={"tickers": sorted(set(tickers))},
        date_cols=["namedt", "nameenddt"],
    )
    validate_frame(
        frame,
        STOCKNAMES_COLUMNS,
        name="crsp_stocknames",
        unique_key=["permno", "ticker", "namedt", "nameenddt"],
    )
    return frame


def query_daily_returns(
    client: WrdsClient,
    permnos: list[int],
    *,
    start_date: date,
    end_date: date,
    chunk_size: int = 100,
) -> pd.DataFrame:
    """Retrieve active, regular-way CIZ daily observations in PERMNO chunks."""
    frames = [
        client.raw_sql(
            DAILY_SQL,
            params={
                "permnos": chunk,
                "start_date": start_date,
                "end_date": end_date,
            },
            date_cols=["date"],
        )
        for chunk in _chunks(sorted(set(permnos)), chunk_size)
    ]
    if not frames:
        raise WrdsExtractionError("No mapped PERMNOs are available for the daily query")
    daily = pd.concat(frames, ignore_index=True)
    validate_frame(
        daily,
        DAILY_COLUMNS,
        name="crsp_daily",
        unique_key=["permno", "date"],
    )
    return daily.sort_values(["permno", "date"]).reset_index(drop=True)


def query_market_returns(
    client: WrdsClient,
    *,
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    """Retrieve CRSP CIZ daily market-index returns."""
    market = client.raw_sql(
        MARKET_SQL,
        params={"start_date": start_date, "end_date": end_date},
        date_cols=["date"],
    )
    validate_frame(market, MARKET_COLUMNS, name="crsp_market", unique_key=["date"])
    return market.sort_values("date").reset_index(drop=True)


def add_return_coverage(
    mapping: pd.DataFrame,
    daily: pd.DataFrame,
    *,
    lookback_days: int,
    lookforward_days: int,
) -> pd.DataFrame:
    """Count usable pre/post observations for each mapped call."""
    result = mapping.copy()
    result["pre_return_rows"] = 0
    result["post_return_rows"] = 0
    groups: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for permno, rows in daily.groupby("permno", sort=False):
        ordered = rows.sort_values("date")
        dates = pd.to_datetime(ordered["date"]).values.astype("datetime64[ns]")
        valid = ordered["ret"].notna().to_numpy(dtype=np.int64)
        groups[int(permno)] = (dates, np.concatenate(([0], np.cumsum(valid))))

    for index, row in result.loc[result["permno"].notna()].iterrows():
        permno = int(row["permno"])
        if permno not in groups:
            continue
        dates, prefix = groups[permno]
        call_date = np.datetime64(pd.Timestamp(row["call_date"]), "ns")
        pre_start = call_date - np.timedelta64(lookback_days, "D")
        post_end = call_date + np.timedelta64(lookforward_days, "D")
        pre_left = int(np.searchsorted(dates, pre_start, side="left"))
        pre_right = int(np.searchsorted(dates, call_date, side="left"))
        post_left = int(np.searchsorted(dates, call_date, side="left"))
        post_right = int(np.searchsorted(dates, post_end, side="right"))
        result.at[index, "pre_return_rows"] = int(prefix[pre_right] - prefix[pre_left])
        result.at[index, "post_return_rows"] = int(prefix[post_right] - prefix[post_left])
    result["window_coverage"] = (
        result["permno"].notna()
        & result["pre_return_rows"].ge(60)
        & result["post_return_rows"].ge(2)
    )
    return result


def _frame_audit(frame: pd.DataFrame, *, keys: list[str]) -> dict[str, object]:
    return {
        "rows": len(frame),
        "duplicate_key_rows": int(frame.duplicated(keys).sum()),
        "missingness": {column: int(value) for column, value in frame.isna().sum().items()},
    }


def extract_wrds_snapshot(
    client: WrdsClient,
    *,
    call_index_path: str | Path,
    output_dir: str | Path,
    start_date: date,
    end_date: date,
    lookback_days: int = 120,
    lookforward_days: int = 10,
    permno_chunk_size: int = 100,
) -> dict[str, Any]:
    """Build one immutable local WRDS snapshot and provenance manifest."""
    if lookback_days < 90:
        raise ValueError("lookback_days must be at least 90 calendar days")
    if lookforward_days < 5:
        raise ValueError("lookforward_days must be at least 5 calendar days")
    call_index = Path(call_index_path)
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError(f"WRDS snapshot already exists: {destination}")
    calls = load_call_scope(call_index, start_date=start_date, end_date=end_date)

    stocknames = query_stocknames(client, _ticker_query_values(calls["symbol"].unique()))
    mapping = build_call_security_map(calls, stocknames)
    permnos = sorted(
        {int(permno) for encoded in mapping["candidate_permnos"] for permno in json.loads(encoded)}
    )
    query_start = start_date - timedelta(days=lookback_days)
    query_end = end_date + timedelta(days=lookforward_days)
    daily = query_daily_returns(
        client,
        permnos,
        start_date=query_start,
        end_date=query_end,
        chunk_size=permno_chunk_size,
    )
    market = query_market_returns(client, start_date=query_start, end_date=query_end)
    max_dates = client.raw_sql(MAX_DATES_SQL, date_cols=["stock_max_date", "market_max_date"])
    mapping = resolve_unmapped_calls(mapping, stocknames, daily)
    mapping = add_return_coverage(
        mapping,
        daily,
        lookback_days=lookback_days,
        lookforward_days=lookforward_days,
    )

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.parent / f".{destination.name}.staging-{uuid4().hex}"
    staging.mkdir()
    try:
        outputs = {
            "crsp_stocknames.parquet": stocknames,
            "call_security_map.parquet": mapping,
            "crsp_daily.parquet": daily,
            "crsp_market.parquet": market,
        }
        for filename, frame in outputs.items():
            frame.to_parquet(staging / filename, compression="zstd", index=False)

        mapping_counts = {
            str(method): int(count)
            for method, count in mapping["mapping_method"].value_counts().items()
        }
        output_checksums = {
            filename: {
                "bytes": (staging / filename).stat().st_size,
                "sha256": sha256_file(staging / filename),
            }
            for filename in outputs
        }
        manifest: dict[str, Any] = {
            "schema_version": 1,
            "created_at": datetime.now(UTC).isoformat(),
            "source": "WRDS CRSP Stock and Indexes CIZ",
            "tables": {
                "stocknames": "crsp.stocknames_v2",
                "daily": "crsp.dsf_v2",
                "market": "crsp.wrds_dailyindexret_query",
            },
            "database_max_dates": {
                column: (
                    pd.Timestamp(max_dates.iloc[0][column]).date().isoformat()
                    if pd.notna(max_dates.iloc[0][column])
                    else None
                )
                for column in ("stock_max_date", "market_max_date")
            },
            "call_index": {
                "path": str(call_index),
                "sha256": sha256_file(call_index),
                "total_rows": len(pd.read_parquet(call_index, columns=["call_id"])),
                "scoped_rows": len(calls),
                "distinct_symbols": int(calls["symbol"].nunique()),
            },
            "requested_period": {"start": start_date.isoformat(), "end": end_date.isoformat()},
            "query_period": {"start": query_start.isoformat(), "end": query_end.isoformat()},
            "lookback_days": lookback_days,
            "lookforward_days": lookforward_days,
            "mapping": {
                "method_counts": mapping_counts,
                "mapped_calls": int(mapping["permno"].notna().sum()),
                "unmapped_calls": int(mapping["permno"].isna().sum()),
                "window_covered_calls": int(mapping["window_coverage"].sum()),
                "distinct_permnos": int(mapping["permno"].nunique()),
            },
            "audits": {
                "stocknames": _frame_audit(
                    stocknames, keys=["permno", "ticker", "namedt", "nameenddt"]
                ),
                "daily": _frame_audit(daily, keys=["permno", "date"]),
                "market": _frame_audit(market, keys=["date"]),
            },
            "queries": {
                "stocknames": STOCKNAMES_SQL,
                "daily": DAILY_SQL,
                "market": MARKET_SQL,
            },
            "optional_ibes": "not_requested",
            "output_files": output_checksums,
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.rename(staging, destination)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return manifest
