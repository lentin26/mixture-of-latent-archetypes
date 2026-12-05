"""
Latent-chain machinery shared by MoLA and MoLA-HMM.

Plain functions rather than a mixin, deliberately. ``MoLA`` defines
``predict_proba``, ``score`` and friends on itself, and a class's own methods
precede any base in the MRO -- so a mixin could not override them and would
have to be threaded in ahead of ``MoLA``, which is more structure than this
needs. Functions keep one implementation of the recursions with no bearing on
the class hierarchy: ``MoLA`` calls them when a fit has occasions and falls
through to its inherited static path when it does not.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

TRANSITIONS = ("identity", "estimate")


def build_row_groups(occasions, n_rows):
    """
    Resolve ``occasions`` into one array of row indices per learner.

    ``occasions=None`` gives every row its own length-1 sequence, which is the
    static case. Otherwise rows are grouped by learner id; a stable sort keeps
    each learner's rows in the order they were supplied, which is the
    chronological order the caller is responsible for.
    """
    if occasions is None:
        return [np.array([r]) for r in range(n_rows)]

    ids = np.asarray(occasions)
    if ids.shape[0] != n_rows:
        raise ValueError(
            f"occasions has length {ids.shape[0]} but X has {n_rows} rows; "
            "one learner id is required per (learner, occasion) row"
        )

    uniq, inv = np.unique(ids, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(uniq.shape[0] + 1))
    return [order[bounds[i]:bounds[i + 1]] for i in range(uniq.shape[0])]


def max_sequence_length(row_groups):
    """Longest sequence in a grouping; 1 means there is nothing to transition."""
    if not row_groups:
        return 0
    return max(len(g) for g in row_groups)


def init_transition_matrix(n_components, transitions, self_transition_init):
    """
    Starting transition matrix.

    ``"identity"`` pins each learner to one archetype. Otherwise the start is
    sticky: it begins near the static model and lets the data move it off the
    diagonal, rather than starting uniform, which would assert that a
    learner's archetype is independent from one occasion to the next.
    """
    M = n_components
    if transitions == "identity" or M == 1:
        return np.eye(M)
    off = (1.0 - self_transition_init) / (M - 1)
    Lam = np.full((M, M), off)
    np.fill_diagonal(Lam, self_transition_init)
    return Lam


def log_chain_params(pi, Lambda):
    """
    ``log pi`` and ``log Lambda``, with structural zeros allowed.

    A fixed identity chain makes every off-diagonal transition impossible, so
    its log is correctly ``-inf``; ``logsumexp`` consumes that without
    complaint, and the divide warning numpy raises en route is noise.
    """
    with np.errstate(divide="ignore"):
        return np.log(pi).ravel(), np.log(Lambda)


def forward_backward(log_e, row_groups, log_pi, log_Lam, n_components):
    """
    Smoothed marginals, pairwise marginal sums, and occupancy counts.

    ``log_e`` is the (n_rows, n_components) per-row emission log-likelihood;
    under the long-form stacking its rows are the occasion-level terms the
    recursions consume. Everything is carried in log space: an occasion's
    emission term is a product over every item observed at that occasion and
    underflows quickly in the raw scale.

    Returns ``(log_post, xi_sum, gamma_first, gamma_from)``, where ``log_post``
    is aligned row-for-row with ``log_e`` so the caller's inherited
    sufficient-statistic accumulation consumes it unchanged.
    """
    M = n_components
    log_post = np.empty_like(log_e)
    xi_sum = np.zeros((M, M))
    gamma_first = np.zeros(M)
    gamma_from = np.zeros(M)

    for rows in row_groups:
        le = log_e[rows]
        T = le.shape[0]

        # Forward pass.
        la = np.empty((T, M))
        la[0] = log_pi + le[0]
        for t in range(1, T):
            la[t] = le[t] + logsumexp(la[t - 1][:, None] + log_Lam, axis=0)

        # Backward pass; omega at the final occasion is 1, i.e. log 0.
        lo = np.zeros((T, M))
        for t in range(T - 2, -1, -1):
            lo[t] = logsumexp(log_Lam + (le[t + 1] + lo[t + 1])[None, :], axis=1)

        ll = logsumexp(la[T - 1])
        lg = la + lo - ll
        log_post[rows] = lg

        g = np.exp(lg)
        gamma_first += g[0]

        if T > 1:
            for t in range(T - 1):
                xi_sum += np.exp(
                    la[t][:, None]
                    + log_Lam
                    + (le[t + 1] + lo[t + 1])[None, :]
                    - ll
                )
            gamma_from += g[:-1].sum(axis=0)

    return log_post, xi_sum, gamma_first, gamma_from


def chain_loglik(log_e, row_groups, log_pi, log_Lam):
    """
    Observed-data log-likelihood summed over learners, forward pass only.

    Separate from ``forward_backward`` because the convergence check needs the
    likelihood under the *current* parameters, after the M-step has moved them,
    while the smoothed marginals belong to the E-step that preceded it. Only
    the forward messages are needed for the likelihood.
    """
    total = 0.0
    for rows in row_groups:
        le = log_e[rows]
        acc = log_pi + le[0]
        for t in range(1, le.shape[0]):
            acc = le[t] + logsumexp(acc[:, None] + log_Lam, axis=0)
        total += logsumexp(acc)
    return total


def update_transition_matrix(Lambda, xi_sum, gamma_from):
    """
    Normalized expected transition counts, conditional on occupancy.

    Rows with no expected occupancy carry no information this iteration and
    keep their previous values rather than dividing by zero.
    """
    occupied = gamma_from > 0
    if not occupied.any():
        return Lambda
    Lam = Lambda.copy()
    Lam[occupied] = xi_sum[occupied] / gamma_from[occupied, None]
    row_sums = Lam.sum(axis=1, keepdims=True)
    return np.where(row_sums > 0, Lam / row_sums, Lam)
