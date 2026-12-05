"""Pin MoLA's fitted parameters against reference values.

``tests/fixtures/mola_reference.npz`` was generated from the implementation at
tag ``paper1-revision`` -- the code behind the fits reported in the submitted
paper 1 revision. These tests exist so that refactors which route MoLA's static
path through shared machinery can be shown not to have moved its output.

A test comparing MoLA against MoLAHMM cannot do that job: both would move
together and still agree. This compares against values recorded before the
change.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.mola import MoLA

FIXTURE = Path(__file__).parent / "fixtures" / "mola_reference.npz"

CASES = {
    "rand": dict(init="random"),
    "kmeans": dict(init="k-means"),
    "pseudo": dict(init="random", pseudo_likelihood=True),
}


@pytest.fixture(scope="module")
def reference():
    if not FIXTURE.exists():  # pragma: no cover
        pytest.skip(f"reference fixture missing: {FIXTURE}")
    return np.load(FIXTURE)


@pytest.mark.parametrize("tag", sorted(CASES))
def test_static_fit_matches_paper1_reference(reference, tag):
    Q = reference["Q"]
    X = reference["X"]

    m = MoLA(Q.copy(), n_components=3, max_iter=20, random_state=404, **CASES[tag])
    m.fit(X.copy())

    np.testing.assert_allclose(
        m.mu, reference[f"{tag}_mu"], rtol=1e-12, atol=1e-14,
        err_msg=f"[{tag}] mu moved relative to the paper 1 reference",
    )
    np.testing.assert_allclose(
        m.theta, reference[f"{tag}_theta"], rtol=1e-12, atol=1e-14,
        err_msg=f"[{tag}] theta moved relative to the paper 1 reference",
    )
    np.testing.assert_allclose(
        m.pi, reference[f"{tag}_pi"], rtol=1e-12, atol=1e-14,
        err_msg=f"[{tag}] pi moved relative to the paper 1 reference",
    )
    np.testing.assert_allclose(
        np.asarray(m.nll_trace), reference[f"{tag}_nll"], rtol=1e-12, atol=1e-12,
        err_msg=f"[{tag}] the NLL trace moved relative to the paper 1 reference",
    )
