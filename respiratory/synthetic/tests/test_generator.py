import numpy as np
import pandas as pd
import pytest

from respiratory.synthetic.common import TEST_START
from respiratory.synthetic.fit import PARAMS, fit_observation
from respiratory.synthetic.generate import HOLDOUT_CAL, HOLDOUT_SEASONS, segment_rows
from respiratory.synthetic.world import Params, simulate_series

pytestmark = pytest.mark.skipif(not (PARAMS / "dynamics.json").exists(), reason="run respiratory.synthetic.fit first")


@pytest.fixture(scope="module")
def params():
    return Params.load("holdout")


@pytest.fixture(scope="module")
def templates(params):
    s = params.series
    return s[s.series_id.isin(["NHSN|INFLUENZA|HOSPITALIZATIONS|state|51", "NSSP|RSV|PERCENT_ED_VISITS|state|48",
                               "NSSP|COVID-19|PERCENT_ED_VISITS|national|US",
                               "RESP_NET|COVID-19|HOSPITALIZATION_RATE|state|06"])]


def test_deterministic(params, templates):
    a = simulate_series(params, templates, HOLDOUT_CAL, 1, "W")
    b = simulate_series(params, templates, HOLDOUT_CAL, 1, "W")
    c = simulate_series(params, templates, HOLDOUT_CAL, 2, "W")
    assert a.value.equals(b.value)
    assert not a.value.equals(c.value)


def test_reporting_precision(params, templates):
    s = simulate_series(params, templates, HOLDOUT_CAL, 3, "W")
    nhsn = s[s.source == "NHSN"].value
    assert (nhsn == nhsn.round()).all() and (nhsn >= 0).all()
    nssp = s[s.source == "NSSP"].value
    assert np.allclose(nssp, nssp.round(2))
    rn = s[s.source == "RESP_NET"].value
    assert np.allclose(rn, rn.round(1))


def test_outbreak_rows_follow_real_conventions(params, templates):
    s = simulate_series(params, templates, HOLDOUT_CAL, 4, "W")
    rows, meta = segment_rows(s, 900001, HOLDOUT_SEASONS)
    real_cols = pd.read_csv("respiratory/data/outbreaks_respiratory.csv", nrows=1).columns
    assert list(rows.columns) == list(real_cols)
    assert len(rows) > 0 and set(meta.season) <= set(HOLDOUT_SEASONS)
    v = rows[[str(i) for i in range(60)]].to_numpy(float)
    n = (~np.isnan(v)).sum(1)
    assert ((rows.duration >= 8) & (rows.duration <= 51)).all()
    # core (duration + 1 weeks) plus up to 4 weeks of padding on each side
    assert ((n >= rows.duration + 1) & (n <= rows.duration + 9)).all()
    assert np.allclose(rows.total, np.nansum(v, 1))
    untrunc = ~meta.truncated.to_numpy()
    assert (n[untrunc] == rows.duration.to_numpy()[untrunc] + 9).all()


def test_fit_ignores_holdout_weeks():
    dates = pd.date_range("2022-07-02", "2026-06-27", freq="7D")
    rng = np.random.default_rng(0)
    y = 100 + 50 * np.sin(np.arange(len(dates)) / 8) + rng.normal(0, 5, len(dates))
    base = pd.DataFrame({"series_id": "X", "source": "NHSN", "disease": "INFLUENZA", "event": "HOSPITALIZATIONS",
                         "geo_level": "state", "location": "X", "location_fips": "51", "target": "",
                         "date": dates, "value": y})
    changed = base.copy()
    changed.loc[changed.date >= TEST_START, "value"] *= 100
    a, b = fit_observation(base), fit_observation(changed)
    pd.testing.assert_frame_equal(a, b)
