"""
MoLA with a latent Markov chain over the archetypes.

MoLA assigns each learner one archetype for the whole response record.
``MoLAHMM`` lets that assignment change between *occasions*, so within-learner
change is modeled by the chain rather than absorbed by the emission parameters
or by extra components. The emission model is MoLA's unchanged: an archetype's
skill profile ``mu`` and an item's difficulty ``theta`` are shared across every
occasion, which is what makes a transition interpretable as a change in the
learner rather than a relabeling of the components.

Representation
--------------
Occasions are carried in *long form*. ``X`` is row-stacked, one row per
(learner, occasion) pair, and ``fit``'s ``occasions`` argument gives the learner
id for each row, with rows in chronological order within a learner. This is
what lets sequences be ragged -- learners with 3 and 300 occasions cost what
they cost, with no padding -- and it is why the inherited machinery applies
without modification: ``get_log_likelihood`` already returns a per-row,
per-component matrix, which under this stacking *is* the occasion-level
emission likelihood, and ``compute_sufficient_stats`` already accumulates
posterior-weighted sums over rows, which is exactly what the dynamic model's
sufficient statistics are once they gain a sum over occasions.

``occasions=None`` means one occasion per learner. The chain then has no
transitions to take, the forward-backward recursion collapses to a single
normalization, and the fit is static MoLA -- bit for bit, which
``tests/test_hmm_reduces_to_mola.py`` asserts.

Performance note
----------------
The forward-backward pass loops over learners in Python. That is fine for the
simulation studies and for moderate samples, but it is the first thing to
vectorize (group sequences by length and run the recursions batched over a
leading learner axis) before pointing this at the full EdNet record.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from src.mola.model import MoLA


class MoLAHMM(MoLA):
    """
    MoLA with transitions between archetypes across occasions.

    Parameters
    ----------
    transitions : {"estimate", "identity"}
        ``"estimate"`` fits the transition matrix. ``"identity"`` fixes it to
        the identity and excludes it from the M-step, which pins each learner
        to one archetype for the whole sequence and recovers static MoLA. The
        distinction is a constraint on the M-step, not just a starting value,
        which is why it is a separate argument from ``model`` -- ``model``
        selects the response function and composes with either choice.
    self_transition_init : float
        Initial diagonal mass of the transition matrix when estimating it. The
        remaining mass is spread uniformly over the other archetypes. A sticky
        start is deliberate: it begins near the static model and lets the data
        move it off the diagonal, rather than starting from a uniform matrix
        that treats a learner's archetype as independent across occasions.

    All other parameters are inherited from :class:`src.mola.MoLA` and keep
    their meanings; ``pi`` is now the distribution over archetypes at a
    learner's *first* occasion.
    """

    _TRANSITIONS = ("estimate", "identity")

    def __init__(
        self,
        Q=None,
        n_components: int = 3,
        *,
        transitions: str = "estimate",
        self_transition_init: float = 0.8,
        max_iter: int = 50,
        tol: float = 1e-5,
        pseudo_likelihood: bool = False,
        mu_prior: tuple = (2, 2),
        theta_prior: tuple = (2, 2),
        pi_prior: float = 1.0,
        random_state: int | None = 746,
        model: str = "MoLA-id",
        init: str = "k-means",
        anchor_items=None,
        anchor_easiness=None,
    ):
        super().__init__(
            Q,
            n_components,
            max_iter=max_iter,
            tol=tol,
            pseudo_likelihood=pseudo_likelihood,
            mu_prior=mu_prior,
            theta_prior=theta_prior,
            pi_prior=pi_prior,
            random_state=random_state,
            model=model,
            init=init,
            anchor_items=anchor_items,
            anchor_easiness=anchor_easiness,
        )

        if transitions not in self._TRANSITIONS:
            raise ValueError(
                f"transitions must be one of {self._TRANSITIONS}, "
                f"got {transitions!r}"
            )
        if not 0.0 < self_transition_init < 1.0:
            raise ValueError(
                "self_transition_init must lie in (0, 1), got "
                f"{self_transition_init!r}"
            )

        self.transitions = transitions
        self.self_transition_init = self_transition_init

        # Chain state, populated by _init_fit / e_step.
        self.Lambda = None
        self._row_groups = None
        self._n_fit_rows = None
        self._xi_sum = None
        self._gamma_first = None
        self._gamma_from = None

    # ------------------------------------------------------------------
    # Occasion bookkeeping
    # ------------------------------------------------------------------

    @staticmethod
    def _build_row_groups(occasions, n_rows):
        """
        Resolve ``occasions`` into one array of row indices per learner.

        Pure: it returns the grouping rather than storing it. Only ``fit``
        installs a grouping on the instance, so a read-out cannot leave the
        fitted model describing sequences it was not fitted on.

        ``occasions=None`` gives every row its own length-1 sequence. Otherwise
        rows are grouped by learner id; a stable sort keeps each learner's rows
        in the order they were supplied, which is the chronological order the
        caller is responsible for.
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

    def _resolve_row_groups(self, occasions, n_rows):
        """
        Pick the grouping a read-out should use.

        An explicit ``occasions`` always wins. Otherwise the grouping fitted by
        ``fit`` is reused when the row count matches, which is what makes the
        inherited read-outs correct: they call ``predict_proba(X)`` with one
        argument, and without this they would silently evaluate every row as
        its own learner and return chain-free posteriors from a fitted chain.

        When neither applies there is no defensible default, so this raises
        rather than guessing: a quietly static answer from a dynamic model is
        worse than an error.
        """
        if occasions is not None:
            return self._build_row_groups(occasions, n_rows)
        if self._row_groups is not None and self._n_fit_rows == n_rows:
            return self._row_groups
        if self._row_groups is None:
            return self._build_row_groups(None, n_rows)
        raise ValueError(
            f"X has {n_rows} rows but the fitted data had {self._n_fit_rows}; "
            "pass `occasions` to say how these rows group into learners, since "
            "the fitted grouping does not apply to them"
        )

    def _init_lambda(self):
        M = self.n_components
        if self.transitions == "identity":
            self.Lambda = np.eye(M)
            return
        off = (1.0 - self.self_transition_init) / (M - 1) if M > 1 else 0.0
        self.Lambda = np.full((M, M), off)
        np.fill_diagonal(self.Lambda, self.self_transition_init)
        if M == 1:
            self.Lambda = np.ones((1, 1))

    def _init_fit(self, X=None, Q_matrix=None):
        super()._init_fit(X, Q_matrix)
        self._init_lambda()
        self._xi_sum = None
        self._gamma_first = None
        self._gamma_from = None

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, X, occasions=None, A=None):
        """
        Fit by EM, with forward-backward supplying the E-step.

        X : (n_rows, n_items) responses, one row per (learner, occasion).
        occasions : (n_rows,) learner id per row, chronological within learner.
            ``None`` treats every row as its own learner and recovers the
            static fit.
        A : (n_rows, n_items) attempt-number matrix, as in MoLA.
        """
        self._row_groups = self._build_row_groups(occasions, X.shape[0])
        self._n_fit_rows = X.shape[0]
        return super().fit(X, A)

    def _forward_backward(self, log_e, row_groups):
        """
        Smoothed marginals, pairwise marginals and the chain log-likelihood.

        ``log_e`` is the (n_rows, n_components) per-row emission log-likelihood
        from ``get_log_likelihood``; under the long-form stacking its rows are
        the occasion-level terms the recursions consume. Everything is carried
        in log space: an occasion's emission term is a product over every item
        observed at that occasion and underflows quickly in the raw scale.
        """
        M = self.n_components
        log_pi, log_Lam = self._log_chain_params()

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
                lo[t] = logsumexp(
                    log_Lam + (le[t + 1] + lo[t + 1])[None, :], axis=1
                )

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

    def _log_chain_params(self):
        """
        ``log pi`` and ``log Lambda`` with structural zeros allowed.

        A fixed identity chain makes every off-diagonal transition impossible,
        so its log is correctly ``-inf``; ``logsumexp`` consumes that without
        complaint, and the divide warning numpy raises on the way there is
        noise rather than signal.
        """
        with np.errstate(divide="ignore"):
            return np.log(self.pi).ravel(), np.log(self.Lambda)

    def _chain_loglik(self, log_e, row_groups):
        """
        Observed-data log-likelihood summed over learners, forward pass only.

        Separate from ``_forward_backward`` because the convergence check needs
        the likelihood under the *current* parameters, after the M-step has
        moved them, while the smoothed marginals belong to the E-step that
        preceded it. Only the forward messages are needed for the likelihood.
        """
        log_pi, log_Lam = self._log_chain_params()
        total = 0.0
        for rows in row_groups:
            le = log_e[rows]
            acc = log_pi + le[0]
            for t in range(1, le.shape[0]):
                acc = le[t] + logsumexp(acc[:, None] + log_Lam, axis=0)
            total += logsumexp(acc)
        return total

    def e_step(self, X1, X2, X1Q=None, X2Q=None, obs_mask=None):
        """
        Replace the per-row normalization with forward-backward.

        ``self.log_post`` is left holding the smoothed state marginals, in the
        same (n_rows, n_components) layout the static E-step produces, so
        ``compute_sufficient_stats`` consumes it unchanged.
        """
        self.log_likelihood = self.get_log_likelihood(
            X1, X2, X1Q=X1Q, X2Q=X2Q, obs_mask=obs_mask
        )
        (
            self.log_post,
            self._xi_sum,
            self._gamma_first,
            self._gamma_from,
        ) = self._forward_backward(self.log_likelihood, self._row_groups)

    def update_model_params(self, I_mk, R_mk, I_jm, R_jm, I_m, R_m):
        """
        Inherit the mu/theta updates; replace pi and add the transition update.

        The superclass derives ``pi`` from the responsibilities pooled over all
        rows, which under the chain is the wrong quantity: the initial
        distribution is identified by first occasions alone. The mu and theta
        updates it performs are correct as they stand, because the
        posterior-weighted statistics it consumes already carry the sum over
        occasions and neither update depends on ``pi``.
        """
        super().update_model_params(I_mk, R_mk, I_jm, R_jm, I_m, R_m)

        n_seq = len(self._row_groups)
        M = self.n_components
        self.pi = (
            (self._gamma_first + self.pi_prior)
            / (n_seq + self.pi_prior * M)
        ).reshape(-1, 1)

        if self.transitions == "identity":
            return

        # Rows with no expected occupancy carry no information this iteration;
        # leave them at their previous values rather than dividing by zero.
        denom = self._gamma_from
        occupied = denom > 0
        if occupied.any():
            Lam = self.Lambda.copy()
            Lam[occupied] = self._xi_sum[occupied] / denom[occupied, None]
            row_sums = Lam.sum(axis=1, keepdims=True)
            Lam = np.where(row_sums > 0, Lam / row_sums, Lam)
            self.Lambda = Lam

    def get_nll(self):
        """
        Negative observed-data log-likelihood of the chain.

        The superclass marginalizes a single latent assignment per row, which
        is not this model's likelihood once rows are linked. It is evaluated
        here under the current parameters against the emission matrix cached by
        the E-step, matching the superclass's convention so that the two agree
        exactly when the chain is the identity, and so the monotonicity of
        ``nll_trace`` remains a valid check on the EM/MM iteration.
        """
        if self._row_groups is None or self.log_likelihood is None:
            return super().get_nll()
        return -self._chain_loglik(self.log_likelihood, self._row_groups)

    # ------------------------------------------------------------------
    # Read-outs
    # ------------------------------------------------------------------

    def predict_proba(self, X, occasions=None):
        """
        Smoothed archetype posteriors, one row per (learner, occasion).

        Unlike MoLA's, these condition on a learner's whole sequence rather
        than on one response vector, so a row's posterior reflects evidence
        from occasions after it as well as before.

        ``occasions`` may be omitted for the data the model was fitted on, in
        which case the fitted grouping is reused; see ``_resolve_row_groups``.
        The fitted grouping is never modified here, so the inherited read-outs
        that call this with a single argument stay consistent with the fit.
        """
        X = self._prepare_X(X)
        row_groups = self._resolve_row_groups(occasions, X.shape[0])
        X1, X2, _ = self.create_X1_X2_X_mask(X)
        log_e = self.get_log_likelihood(X1, X2)
        log_post, *_ = self._forward_backward(log_e, row_groups)
        return np.exp(log_post)

    def get_avg_nll_from_data(self, X, occasions=None):
        """
        Total negative log-likelihood and observed-response count.

        Overridden because the superclass marginalizes one latent assignment
        per row, which is the static model's likelihood; once rows are linked
        the chain's is the right quantity. Without this the value would be
        silently computed under a model that was not fitted.
        """
        X = self._prepare_X(X)
        row_groups = self._resolve_row_groups(occasions, X.shape[0])
        X1, X2 = self.create_X1_and_X2(X)
        log_e = self.get_log_likelihood(X1, X2)
        total_nll = -self._chain_loglik(log_e, row_groups)
        n_obs = len(X.data) if hasattr(X, "data") else int((~np.isnan(X)).sum())
        return total_nll, n_obs

    def transition_frame(self):
        """
        The fitted transition matrix, rows indexed by origin archetype.

        Returned as a plain array; interpreting an entry as learning rather
        than relabeling means reading it against the archetypes' skill
        profiles, since the component index carries no metric of its own.
        """
        if self.Lambda is None:
            raise ValueError("model is not fitted; call fit first")
        return self.Lambda.copy()
