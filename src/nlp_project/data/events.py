"""Event-time alignment, abnormal returns, and pre-call market controls."""

from __future__ import annotations

import numpy as np
import pandas as pd

PRE_VOL_DAYS = 60
MIN_PRE_VOL_OBS = 40
LAG_RETURN_DAYS = 5
MARKET_VOL_DAYS = 20


def _window_sum(values: np.ndarray, start: int, stop: int) -> float:
    if start < 0 or stop > len(values):
        return np.nan
    window = values[start:stop]
    return float(window.sum()) if not np.isnan(window).any() else np.nan


def compute_event_outcomes(
    calls: pd.DataFrame,
    daily: pd.DataFrame,
    market: pd.DataFrame,
) -> pd.DataFrame:
    """Return one row of market-adjusted event outcomes and controls per mapped call.

    Day 0 is the first trading session on or after the call date, so the [0, +1]
    window contains the first full reaction for both pre-open and post-close calls.
    Every control uses sessions strictly before day 0.
    """
    calendar = pd.to_datetime(market["date"]).to_numpy(dtype="datetime64[ns]")
    if not np.all(calendar[1:] > calendar[:-1]):
        raise ValueError("Market calendar must be strictly increasing")
    market_ret = market["vwretd"].to_numpy(dtype=float)
    position = pd.Series(np.arange(len(calendar)), index=pd.DatetimeIndex(calendar))

    rows: list[dict[str, object]] = []
    daily = daily.assign(date=pd.to_datetime(daily["date"]))
    mapped = calls.loc[calls["permno"].notna()].copy()
    mapped["permno"] = mapped["permno"].astype(int)
    for permno, firm_calls in mapped.groupby("permno"):
        firm = daily.loc[daily["permno"] == permno]
        ret = np.full(len(calendar), np.nan)
        cap = np.full(len(calendar), np.nan)
        idx = position.reindex(firm["date"]).to_numpy()
        keep = ~np.isnan(idx)
        ret[idx[keep].astype(int)] = firm["ret"].to_numpy(dtype=float)[keep]
        cap[idx[keep].astype(int)] = firm["market_cap"].to_numpy(dtype=float)[keep]
        abnormal = ret - market_ret

        for call in firm_calls.itertuples(index=False):
            call_day = np.datetime64(pd.Timestamp(call.call_date), "ns")
            d0 = int(np.searchsorted(calendar, call_day, side="left"))
            record: dict[str, object] = {"call_id": call.call_id, "permno": permno}
            if d0 >= len(calendar):
                rows.append(record | {"event_status": "after_market_data"})
                continue
            pre = abnormal[max(0, d0 - PRE_VOL_DAYS) : d0]
            pre = pre[~np.isnan(pre)]
            mkt_pre = market_ret[max(0, d0 - MARKET_VOL_DAYS) : d0]
            record.update(
                event_date=pd.Timestamp(calendar[d0]),
                car_0=_window_sum(abnormal, d0, d0 + 1),
                car_0_1=_window_sum(abnormal, d0, d0 + 2),
                car_0_2=_window_sum(abnormal, d0, d0 + 3),
                sigma_pre=float(pre.std(ddof=1)) if len(pre) >= MIN_PRE_VOL_OBS else np.nan,
                pre_obs=len(pre),
                lag_car_5=_window_sum(abnormal, d0 - LAG_RETURN_DAYS, d0),
                mkt_ret_5=_window_sum(market_ret, d0 - LAG_RETURN_DAYS, d0),
                mkt_vol_20=float(mkt_pre.std(ddof=1)) if len(mkt_pre) > 2 else np.nan,
                log_mcap=float(np.log(cap[d0 - 1])) if d0 > 0 and cap[d0 - 1] > 0 else np.nan,
            )
            if np.isnan(record["car_0_1"]):
                status = "missing_event_return"
            elif np.isnan(record["sigma_pre"]) or np.isnan(record["lag_car_5"]):
                status = "insufficient_pre_history"
            else:
                status = "ok"
            record["event_status"] = status
            rows.append(record)

    events = pd.DataFrame(rows)
    ok = events["event_status"].eq("ok")
    events.loc[ok, "impact"] = np.log1p(
        events.loc[ok, "car_0_1"].abs() / events.loc[ok, "sigma_pre"]
    )
    events.loc[ok, "car_up"] = (events.loc[ok, "car_0_1"] > 0).astype(float)
    return events


def add_prior_impact(table: pd.DataFrame, history: int = 4) -> pd.DataFrame:
    """Add each firm's mean reaction magnitude over its previous ``history`` calls."""
    ordered = table.sort_values(["permno", "event_date", "call_id"]).copy()
    ordered["prior_impact"] = ordered.groupby("permno")["impact"].transform(
        lambda s: s.shift(1).rolling(history, min_periods=1).mean()
    )
    return ordered
