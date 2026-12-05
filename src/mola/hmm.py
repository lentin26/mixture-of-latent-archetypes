"""
MoLA with a latent Markov chain over the archetypes.

The model is implemented in :class:`src.mola.MoLA` and in
:mod:`src.mola._chain`; static MoLA is the configuration in which no occasion
is linked to another, so there is one EM loop and one emission implementation
rather than two. ``MoLAHMM`` exists to give the dynamic configuration a name
and a default.

Representation
--------------
Occasions are carried in *long form*. ``X`` is row-stacked, one row per
(learner, occasion) pair, and ``fit``'s ``occasions`` argument gives the
learner id for each row, with rows in chronological order within a learner.
This is what lets sequences be ragged -- learners with 3 and 300 occasions
cost what they cost, with no padding -- and it is why the inherited machinery
applies without modification: ``get_log_likelihood`` already returns a
per-row, per-component matrix, which under this stacking *is* the
occasion-level emission likelihood, and ``compute_sufficient_stats`` already
accumulates posterior-weighted sums over rows, which is what the dynamic
model's sufficient statistics are once they gain a sum over occasions.

The emission model is MoLA's, unchanged: an archetype's skill profile ``mu``
and an item's difficulty ``theta`` are shared across every occasion, which is
what makes a transition interpretable as a change in the learner rather than a
relabeling of the components.

Performance note
----------------
The forward-backward pass loops over learners in Python. Fits with no linked
occasions bypass it entirely and keep the vectorized static path, so the
static model pays nothing for its presence. Genuine dynamic fits do pay, and
batching the recursions by sequence length over a leading learner axis is the
first thing to do before pointing this at the full EdNet record.
"""

from __future__ import annotations

from src.mola.model import MoLA


class MoLAHMM(MoLA):
    """
    MoLA with transitions between archetypes across occasions.

    Identical to :class:`src.mola.MoLA` but for the default of
    ``transitions``, which is ``"estimate"`` here and ``"identity"`` there.
    Everything else -- the response function selected by ``model``, the priors,
    the anchors, the read-outs -- is inherited and composes with either choice.

    Parameters
    ----------
    transitions : {"estimate", "identity"}
        ``"estimate"`` fits the transition matrix. ``"identity"`` fixes it and
        excludes it from the M-step, pinning each learner to one archetype;
        with ``occasions`` supplied that is a dynamic model constrained to be
        static, which is the comparison the nested tests rely on.

    See :class:`src.mola.MoLA` for the remaining parameters.
    """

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
            transitions=transitions,
            self_transition_init=self_transition_init,
            anchor_items=anchor_items,
            anchor_easiness=anchor_easiness,
        )
