"""Synthetic calibration data. No archive or model downloads."""
import numpy as np
import pytest

from flakepipeline.reliable_review import resolve
from flakepipeline.review_calibration import choose_cutoff, fit


@pytest.mark.parametrize("score", [np.bool_(True), np.array([.56]), True, np.inf, "0.61"])
def test_malformed_scores_cannot_accept(score):
    trace = dict(guard="", second=dict(action="ACCEPT"))
    result = resolve(trace, score, .5)
    assert result["guard"] == "resolution_failure" and result["action"] == "REVIEW"


def test_cutoff_breaks_ties_and_rejects_bad_inputs():
    assert choose_cutoff([.2, .4, .6, .9], [0, 0, 1, 1]) == .5
    with pytest.raises(ValueError):
        choose_cutoff([.1, np.nan], [0, 1])
    with pytest.raises(ValueError):
        choose_cutoff([.2, .7], [1, 1])


def test_group_fit_and_exclusion_of_secondary_cases():
    pytest.importorskip("sklearn")
    rows = [dict(id=str(n), rank=k, accept=n % 2, features=dict(x=n % 2, z=3))
            for n in range(25) for k in (0, 1)]
    model, threshold, audit = fit(rows)
    assert len(audit) == len({r["id"] for r in audit}) == 25
    assert {r["fold"] for r in audit} == set(range(5))
    assert model(dict(x=0, z=3)) < threshold < model(dict(z=3, x=1))
    with pytest.raises(ValueError):
        fit(rows[1:])
    with pytest.raises(ValueError):
        fit(rows + rows[:1])
    with pytest.raises(ValueError):
        fit(rows[:5])
    with pytest.raises(ValueError):
        model(dict(x=np.nan, z=3))
