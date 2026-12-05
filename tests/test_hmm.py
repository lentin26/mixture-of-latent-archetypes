"""Tests for the hidden Markov extension (``src/mola/hmm.py``).

Run from the repo root:

    pytest tests/test_hmm.py -q

The central test is ``test_identity_transitions_reduce_to_mola``: the dynamic
model is only a faithful generalization if pinning its chain to the identity
reproduces the static fit. Every downstream comparison between MoLA and
MoLA-HMM -- whether the transition layer lowers the selected number of
archetypes, whether a likelihood-ratio bootstrap favors it -- attributes a
difference in fits to the model. That inference is only available if the two
share one emission implementation and agree exactly in the degenerate case.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.mola import MoLA, MoLAHMM

# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
N_LEARNERS = 120
N_OCCASIONS = 4
N_ITEMS = 12
N_SKILLS = 3
N_COMPONENTS = 3
SEED = 11


def _toy_q(rng: np.random.Generator) -> np.ndarray:
    """Single-skill-per-item Q-matrix with every skill used at least once."""
    Q = np.zeros((N_ITEMS, N_SKILLS))
    Q[np.arange(N_ITEMS), rng.integers(0, N_SKILLS, size=N_ITEMS)] = 1.0
    for k in range(N_SKILLS):
        if Q[:, k].sum() == 0:
            Q[rng.integers(0, N_ITEMS), k] = 1.0
    return Q


def _static_responses(rng: np.random.Generator):
    """One response vector per learner, ~20% missing, NaN-coded."""
    Q = _toy_q(rng)
    mu_true = rng.uniform(0.1, 0.9, size=(N_COMPONENTS, N_SKILLS))
    z = rng.integers(0, N_COMPONENTS, size=N_LEARNERS)
    prob = (mu_true[z] @ Q.T) / Q.sum(axis=1)
    X = (rng.random((N_LEARNERS, N_ITEMS)) < prob).astype(float)
    X[rng.random(X.shape) < 0.2] = np.nan
    return X, Q


def _sequential_responses(rng: np.random.Generator):
    """
    Row-stacked responses generated from a genuinely moving chain.

    Each learner walks a sticky chain over archetypes across ``N_OCCASIONS``
    occasions; rows are emitted in chronological order and ``occasions`` holds
    the learner id per row.
    """
    Q = _toy_q(rng)
    mu_true = rng.uniform(0.1, 0.9, size=(N_COMPONENTS, N_SKILLS))

    Lam = np.full((N_COMPONENTS, N_COMPONENTS), 0.15)
    np.fill_diagonal(Lam, 0.7)
    Lam /= Lam.sum(axis=1, keepdims=True)

    rows, ids = [], []
    for n in range(N_LEARNERS):
        state = rng.integers(0, N_COMPONENTS)
        for _ in range(N_OCCASIONS):
            prob = (mu_true[state] @ Q.T) / Q.sum(axis=1)
            rows.append((rng.random(N_ITEMS) < prob).astype(float))
            ids.append(n)
            state = rng.choice(N_COMPONENTS, p=Lam[state])

    X = np.asarray(rows)
    X[rng.random(X.shape) < 0.2] = np.nan
    return X, np.asarray(ids), Q


@pytest.fixture
def static_data():
    return _static_responses(np.random.default_rng(SEED))


@pytest.fixture
def sequential_data():
    return _sequential_responses(np.random.default_rng(SEED))


# --------------------------------------------------------------------------- #
# the reduction
# --------------------------------------------------------------------------- #
def test_identity_transitions_reduce_to_mola(static_data):
    """
    MoLA-HMM with the chain pinned to the identity is static MoLA.

    Since the collapse this is a check that the two configurations agree, not
    that two implementations agree -- both now reach the same vectorized
    static path. The guard against that shared path having *moved* is
    ``tests/test_mola_regression.py``, which pins it to values recorded at
    tag ``paper1-revision``.
    """
    X, Q = static_data
    kw = dict(
        n_components=N_COMPONENTS,
        max_iter=15,
        random_state=SEED,
        init="random",
    )

    static = MoLA(Q.copy(), **kw)
    static.fit(X.copy())

    dynamic = MoLAHMM(Q.copy(), transitions="identity", **kw)
    dynamic.fit(X.copy())

    np.testing.assert_allclose(dynamic.mu, static.mu, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(
        dynamic.theta, static.theta, rtol=1e-10, atol=1e-12
    )
    np.testing.assert_allclose(dynamic.pi, static.pi, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(
        dynamic.nll_trace, static.nll_trace, rtol=1e-10, atol=1e-10
    )


def test_one_occasion_per_learner_ignores_transitions(static_data):
    """
    With one occasion each, no transition is ever taken, so an estimated chain
    must give the same fit as a fixed one.
    """
    X, Q = static_data
    kw = dict(
        n_components=N_COMPONENTS,
        max_iter=15,
        random_state=SEED,
        init="random",
    )

    fixed = MoLAHMM(Q.copy(), transitions="identity", **kw)
    fixed.fit(X.copy())

    free = MoLAHMM(Q.copy(), transitions="estimate", **kw)
    free.fit(X.copy())

    np.testing.assert_allclose(free.mu, fixed.mu, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(free.pi, fixed.pi, rtol=1e-10, atol=1e-12)


def test_mola_and_molahmm_differ_only_in_a_default(sequential_data):
    """
    The chain is reachable from MoLA by configuration alone; MoLAHMM only
    changes which value of ``transitions`` is the default.
    """
    X, ids, Q = sequential_data
    kw = dict(
        n_components=N_COMPONENTS,
        max_iter=20,
        random_state=SEED,
        init="random",
    )

    via_config = MoLA(Q.copy(), transitions="estimate", **kw)
    via_config.fit(X.copy(), occasions=ids)

    via_class = MoLAHMM(Q.copy(), **kw)
    via_class.fit(X.copy(), occasions=ids)

    np.testing.assert_allclose(via_config.mu, via_class.mu, rtol=1e-12)
    np.testing.assert_allclose(via_config.theta, via_class.theta, rtol=1e-12)
    np.testing.assert_allclose(via_config.pi, via_class.pi, rtol=1e-12)
    np.testing.assert_allclose(
        via_config.transition_frame(), via_class.transition_frame(), rtol=1e-12
    )


def test_mola_defaults_to_no_transitions(sequential_data):
    """
    MoLA's default must stay static even when occasions are supplied, so that
    existing callers who pass sequential data get the model they asked for.
    """
    X, ids, Q = sequential_data
    m = MoLA(
        Q,
        n_components=N_COMPONENTS,
        max_iter=10,
        random_state=SEED,
        init="random",
    )
    assert m.transitions == "identity"
    m.fit(X, occasions=ids)
    np.testing.assert_allclose(m.transition_frame(), np.eye(N_COMPONENTS))


# --------------------------------------------------------------------------- #
# the dynamic fit
# --------------------------------------------------------------------------- #
def test_nll_decreases_monotonically(sequential_data):
    """
    EM plus the inherited MM surrogates cannot increase the negative
    log-likelihood, and forward-backward computes the exact E-step, so the
    guarantee survives the extension.
    """
    X, ids, Q = sequential_data
    m = MoLAHMM(
        Q,
        n_components=N_COMPONENTS,
        transitions="estimate",
        max_iter=25,
        random_state=SEED,
        init="random",
    )
    m.fit(X, occasions=ids)

    trace = np.asarray(m.nll_trace)
    assert trace.size > 1
    diffs = np.diff(trace)
    assert (diffs <= 1e-6).all(), (
        f"NLL increased during EM; worst step {diffs.max():.3e}"
    )


def test_transition_matrix_is_a_valid_stochastic_matrix(sequential_data):
    X, ids, Q = sequential_data
    m = MoLAHMM(
        Q,
        n_components=N_COMPONENTS,
        transitions="estimate",
        max_iter=15,
        random_state=SEED,
        init="random",
    )
    m.fit(X, occasions=ids)

    Lam = m.transition_frame()
    assert Lam.shape == (N_COMPONENTS, N_COMPONENTS)
    assert (Lam >= 0).all()
    np.testing.assert_allclose(Lam.sum(axis=1), 1.0, rtol=1e-10, atol=1e-10)


def test_identity_transitions_stay_identity(sequential_data):
    """``transitions="identity"`` constrains the M-step, not just the start."""
    X, ids, Q = sequential_data
    m = MoLAHMM(
        Q,
        n_components=N_COMPONENTS,
        transitions="identity",
        max_iter=15,
        random_state=SEED,
        init="random",
    )
    m.fit(X, occasions=ids)
    np.testing.assert_allclose(m.transition_frame(), np.eye(N_COMPONENTS))


def test_estimated_chain_fits_moving_learners_better(sequential_data):
    """
    On data generated from a moving chain, allowing transitions must reach a
    lower negative log-likelihood than pinning the chain to the identity.
    Both are the same emission model on the same rows, so the comparison
    isolates the transition layer.
    """
    X, ids, Q = sequential_data
    kw = dict(
        n_components=N_COMPONENTS,
        max_iter=30,
        random_state=SEED,
        init="random",
    )

    pinned = MoLAHMM(Q.copy(), transitions="identity", **kw)
    pinned.fit(X.copy(), occasions=ids)

    free = MoLAHMM(Q.copy(), transitions="estimate", **kw)
    free.fit(X.copy(), occasions=ids)

    assert free.nll_trace[-1] < pinned.nll_trace[-1]


def test_readouts_use_the_fitted_chain_not_a_static_fallback(sequential_data):
    """
    The inherited read-outs call ``predict_proba(X)`` with one argument. That
    must reuse the fitted grouping rather than treating every row as its own
    learner, which would silently return chain-free posteriors from a fitted
    chain -- wrong, and quiet about it.
    """
    X, ids, Q = sequential_data
    m = MoLAHMM(
        Q,
        n_components=N_COMPONENTS,
        transitions="estimate",
        max_iter=20,
        random_state=SEED,
        init="random",
    )
    m.fit(X, occasions=ids)

    implicit = m.predict_proba(X)
    explicit = m.predict_proba(X, occasions=ids)
    np.testing.assert_allclose(implicit, explicit, rtol=1e-12, atol=1e-14)

    # And it must actually differ from the per-row grouping, or the test above
    # would pass for the wrong reason.
    per_row = m.predict_proba(X, occasions=np.arange(X.shape[0]))
    assert not np.allclose(implicit, per_row, rtol=1e-6, atol=1e-8)

    # The inherited skill read-out goes through predict_proba, so it inherits
    # the fix rather than needing its own.
    np.testing.assert_allclose(
        m.predict_skill_proba(X), explicit @ m.get_mu_slice(), rtol=1e-10
    )


def test_readouts_do_not_disturb_the_fitted_grouping(sequential_data):
    """A read-out must not leave the model describing sequences it never saw."""
    X, ids, Q = sequential_data
    m = MoLAHMM(
        Q,
        n_components=N_COMPONENTS,
        transitions="estimate",
        max_iter=15,
        random_state=SEED,
        init="random",
    )
    m.fit(X, occasions=ids)

    before = m.get_nll()
    groups_before = [g.copy() for g in m._row_groups]

    m.predict_proba(X, occasions=np.arange(X.shape[0]))
    m.predict_skill_proba(X)
    m.score(X)

    assert len(m._row_groups) == len(groups_before)
    for a, b in zip(m._row_groups, groups_before):
        np.testing.assert_array_equal(a, b)
    assert m.get_nll() == pytest.approx(before, rel=1e-12)


def test_unknown_grouping_raises_rather_than_guessing(sequential_data):
    X, ids, Q = sequential_data
    m = MoLAHMM(
        Q,
        n_components=N_COMPONENTS,
        max_iter=10,
        random_state=SEED,
        init="random",
    )
    m.fit(X, occasions=ids)
    with pytest.raises(ValueError, match="pass `occasions`"):
        m.predict_proba(X[: X.shape[0] // 2])


def test_avg_nll_uses_the_chain_likelihood(sequential_data):
    """
    ``get_avg_nll_from_data`` must report the chain's likelihood, which for a
    model fitted with real transitions is lower than the static marginal.
    """
    X, ids, Q = sequential_data
    m = MoLAHMM(
        Q,
        n_components=N_COMPONENTS,
        transitions="estimate",
        max_iter=25,
        random_state=SEED,
        init="random",
    )
    m.fit(X, occasions=ids)

    chain_nll, n_obs = m.get_avg_nll_from_data(X)
    per_row_nll, _ = m.get_avg_nll_from_data(
        X, occasions=np.arange(X.shape[0])
    )

    assert n_obs > 0
    assert chain_nll < per_row_nll

    # Deliberately not compared against `get_nll()`: that reports the cached
    # emission matrix from the last E-step under the current parameters, while
    # this recomputes emissions from the current mu and theta. The two are one
    # M-step apart by design, so they agree in meaning but not in value.
    assert np.isfinite(chain_nll)


def test_smoothed_posteriors_have_one_row_per_occasion(sequential_data):
    X, ids, Q = sequential_data
    m = MoLAHMM(
        Q,
        n_components=N_COMPONENTS,
        max_iter=10,
        random_state=SEED,
        init="random",
    )
    m.fit(X, occasions=ids)

    post = m.predict_proba(X, occasions=ids)
    assert post.shape == (X.shape[0], N_COMPONENTS)
    np.testing.assert_allclose(post.sum(axis=1), 1.0, rtol=1e-8, atol=1e-8)


# --------------------------------------------------------------------------- #
# construction
# --------------------------------------------------------------------------- #
def test_unknown_transitions_raises(static_data):
    _, Q = static_data
    with pytest.raises(ValueError, match="transitions must be one of"):
        MoLAHMM(Q, transitions="markov")


def test_self_transition_init_out_of_range_raises(static_data):
    _, Q = static_data
    with pytest.raises(ValueError, match="self_transition_init"):
        MoLAHMM(Q, self_transition_init=1.0)


def test_occasions_length_mismatch_raises(static_data):
    X, Q = static_data
    m = MoLAHMM(Q, n_components=N_COMPONENTS, max_iter=2, init="random")
    with pytest.raises(ValueError, match="one learner id is required per"):
        m.fit(X, occasions=np.zeros(X.shape[0] + 1))
