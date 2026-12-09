import numpy as np
import pandas as pd
from scipy import sparse

from nlp_project.data.events import compute_event_outcomes
from nlp_project.features.text import TrainOnlyTfidf
from nlp_project.features.topic_surprise import topic_surprise


def test_topic_surprise_uses_only_prior_calls() -> None:
    keys = pd.DataFrame(
        {
            "permno": [1] * 4,
            "event_date": pd.to_datetime(["2020-01-01", "2020-04-01", "2020-07-01", "2020-10-01"]),
        }
    )
    theta = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
    base = topic_surprise(keys, theta, history=4, min_history=2)
    changed = theta.copy()
    changed[3] = [0.0, 1.0]
    after = topic_surprise(keys, changed, history=4, min_history=2)
    assert np.isnan(base["topic_surprise"][:2]).all()
    assert base["topic_surprise"][2] == after["topic_surprise"][2]
    assert base["topic_surprise"][2] > 0.9


def test_tfidf_vocabulary_ignores_evaluation_rows() -> None:
    counts = sparse.csr_matrix(np.array([[1, 0], [1, 0], [0, 5]]))
    tfidf = TrainOnlyTfidf(min_df=1, max_df=1.0, max_features=None).fit(counts, np.array([0, 1]))
    assert tfidf.columns_.tolist() == [0]


def test_event_window_starts_on_or_after_call_and_controls_are_pre_call() -> None:
    dates = pd.bdate_range("2020-01-01", periods=80)
    market = pd.DataFrame({"date": dates, "vwretd": 0.0})
    rng = np.random.default_rng(0)
    ret = rng.normal(0, 0.01, len(dates))
    monday = next(i for i in range(65, 75) if dates[i].weekday() == 0)
    saturday = dates[monday] - pd.Timedelta(days=2)
    ret[monday], ret[monday + 1] = 0.05, 0.02
    daily = pd.DataFrame({"permno": 1, "date": dates, "ret": ret, "market_cap": 100.0})
    calls = pd.DataFrame(
        {
            "call_id": ["weekend", "trading_day"],
            "call_date": [saturday, dates[monday]],
            "permno": [1, 1],
        }
    )
    out = compute_event_outcomes(calls, daily, market).set_index("call_id")
    for call_id in ("weekend", "trading_day"):
        assert out.loc[call_id, "event_date"] == dates[monday]
        assert np.isclose(out.loc[call_id, "car_0_1"], 0.07)
        assert np.isclose(out.loc[call_id, "lag_car_5"], ret[monday - 5 : monday].sum())
