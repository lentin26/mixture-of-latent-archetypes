"""Does a static mixture inflate the number of archetypes when learners move?

Run from the repository root so that ``import src...`` resolves:

    python -m src.experiments.m_inflation --seeds 5

The question
------------
MoLA assigns one archetype to a learner for the whole response record. If a
learner's mastery pattern changes while they practice, that assignment is
misspecified and the model has to absorb the change somewhere: either by
choosing an archetype that time-averages the trajectory, or by spending extra
components on trajectory segments, which are then read as learner types. The
second possibility is testable -- it predicts that the selected number of
archetypes is too large.

Design
------
Responses are generated from MoLA-HMM's own generative model: ``M_true``
archetypes, a sticky but genuinely moving transition matrix, and MoLA's item
response function as the emission. Nothing about the emission is misspecified,
so any inflation is attributable to the chain alone.

Items are partitioned into ``T`` disjoint blocks and a learner answers block
``t`` at occasion ``t``. That keeps the two representations exactly
comparable: the same responses appear once in each.

``pooled``
    One row per learner, every item answered once. This is the realistic
    static baseline -- it is the matrix a practitioner builds from a practice
    log -- and it is where inflation is predicted.
``rows``
    One row per (learner, occasion), occasions ignored. A control: each row is
    generated from a single archetype, so a correct selection here shows that
    any inflation in ``pooled`` comes from collapsing a moving learner rather
    than from the data.
``hmm``
    One row per (learner, occasion), occasions supplied.

Selection uses the held-out negative log-likelihood and the one-standard-error
rule of ``src.experiments.m_selection``: the smallest candidate within one
standard error of the best. Held-out responses are the same set in all three
arms, so the curves are directly comparable and no parameter count enters.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from src.experiments.m_selection import _select
from src.mola import MoLA, MoLAHMM
from src.simulations.dgp import archetype_means, item_easiness
from src.simulations.metrics import masked_nll
from src.simulations.run import _mean_nll_se

CACHE = Path("data/m_inflation.json")

M_TRUE = 3
N_LEARNERS = 2000
N_OCCASIONS = 6
N_ITEMS = 42
N_SKILLS = 8
SELF_TRANSITION = 0.6
M_GRID = (2, 3, 4, 5, 6, 7)
SEPARATION = "medium"
HOLDOUT_FRAC = 0.2
MAX_ITER = 40
DEFAULT_TOL = 0.002


def _q_matrix(rng: np.random.Generator) -> np.ndarray:
    """One skill per item, every skill used at least once."""
    Q = np.zeros((N_ITEMS, N_SKILLS))
    Q[np.arange(N_ITEMS), rng.integers(0, N_SKILLS, N_ITEMS)] = 1.0
    for k in range(N_SKILLS):
        if Q[:, k].sum() == 0:
            Q[rng.integers(0, N_ITEMS), k] = 1.0
    return Q


def _transition_matrix(m_true: int) -> np.ndarray:
    off = (1.0 - SELF_TRANSITION) / (m_true - 1)
    Lam = np.full((m_true, m_true), off)
    np.fill_diagonal(Lam, SELF_TRANSITION)
    return Lam


def _item_probs(mu: np.ndarray, beta: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """MoLA's response function: (M, J) probability of a correct response."""
    n_j = Q.sum(axis=1)
    theta = (Q @ logit(mu).T).T / n_j          # (M, J)
    return expit(theta - logit(beta)[None, :])


def generate(seed: int, m_true: int = M_TRUE, separation: str = SEPARATION):
    """Sequential responses in both representations, from the same draws."""
    rng = np.random.default_rng(seed)
    Q = _q_matrix(rng)
    # Reuse the simulation study's separation-controlled placement rather than
    # drawing mu uniformly: randomly placed archetypes can sit arbitrarily
    # close together, in which case the true M is not recoverable by any rule
    # and the comparison measures nothing.
    mu = archetype_means(m_true, N_SKILLS, separation, rng)
    beta = item_easiness(N_ITEMS, rng).ravel()
    P = _item_probs(mu, beta, Q)
    Lam = _transition_matrix(m_true)

    # Disjoint item block per occasion, so each item is answered exactly once.
    order = rng.permutation(N_ITEMS)
    blocks = np.array_split(order, N_OCCASIONS)

    X_long = np.full((N_LEARNERS * N_OCCASIONS, N_ITEMS), np.nan)
    X_pool = np.full((N_LEARNERS, N_ITEMS), np.nan)
    ids = np.repeat(np.arange(N_LEARNERS), N_OCCASIONS)
    states = np.empty((N_LEARNERS, N_OCCASIONS), dtype=int)

    for n in range(N_LEARNERS):
        state = rng.integers(0, m_true)
        for t, block in enumerate(blocks):
            states[n, t] = state
            draw = (rng.random(block.size) < P[state, block]).astype(float)
            X_long[n * N_OCCASIONS + t, block] = draw
            X_pool[n, block] = draw
            state = rng.choice(m_true, p=Lam[state])

    n_visited = np.array([np.unique(s).size for s in states])
    return {
        "Q": Q,
        "X_long": X_long,
        "X_pool": X_pool,
        "ids": ids,
        "mean_archetypes_visited": float(n_visited.mean()),
    }


def _split(data: dict, seed: int):
    """Hide the same responses in both representations."""
    rng = np.random.default_rng(seed + 10_000)
    observed = np.flatnonzero(~np.isnan(data["X_long"]))
    n_hold = max(int(np.floor(HOLDOUT_FRAC * observed.size)), 1)
    hold_ix = rng.choice(observed, size=n_hold, replace=False)

    hold_long = np.zeros(data["X_long"].shape, dtype=bool)
    hold_long.ravel()[hold_ix] = True
    long_train = data["X_long"].copy()
    long_train[hold_long] = np.nan

    # Map each held-out (learner, occasion, item) to its (learner, item) cell.
    rows, cols = np.nonzero(hold_long)
    hold_pool = np.zeros(data["X_pool"].shape, dtype=bool)
    hold_pool[data["ids"][rows], cols] = True
    pool_train = data["X_pool"].copy()
    pool_train[hold_pool] = np.nan

    return long_train, hold_long, pool_train, hold_pool


def _score(model, X_train, hold_mask, X_full):
    """
    Held-out NLL and its standard error.

    No ``occasions`` argument: ``predict_item_proba`` routes through
    ``predict_proba``, which reuses the grouping installed by ``fit`` when the
    row count matches. A chain-fitted model therefore scores with smoothed
    posteriors here without the caller restating the grouping.
    """
    y_prob = model.predict_item_proba(X_train)[hold_mask]
    y_true = X_full[hold_mask]
    return masked_nll(y_true, y_prob), _mean_nll_se(y_true, y_prob)


def run_one(seed: int, m_true: int = M_TRUE, tol: float = DEFAULT_TOL,
            separation: str = SEPARATION) -> dict:
    data = generate(seed, m_true, separation)
    long_train, hold_long, pool_train, hold_pool = _split(data, seed)
    Q = data["Q"]
    kw = dict(max_iter=MAX_ITER, random_state=seed, init="k-means")

    curves: dict[str, list] = {"pooled": [], "rows": [], "hmm": []}
    for m in M_GRID:
        pooled = MoLA(Q.copy(), n_components=m, **kw)
        pooled.fit(pool_train.copy())
        nll, se = _score(pooled, pool_train, hold_pool, data["X_pool"])
        curves["pooled"].append((m, nll, se, np.nan))

        rows = MoLA(Q.copy(), n_components=m, **kw)
        rows.fit(long_train.copy())
        nll, se = _score(rows, long_train, hold_long, data["X_long"])
        curves["rows"].append((m, nll, se, np.nan))

        chain = MoLAHMM(Q.copy(), n_components=m, **kw)
        chain.fit(long_train.copy(), occasions=data["ids"])
        nll, se = _score(chain, long_train, hold_long, data["X_long"])
        curves["hmm"].append((m, nll, se, np.nan))
        print(
            f"    m={m}: pooled={curves['pooled'][-1][1]:.5f} "
            f"rows={curves['rows'][-1][1]:.5f} hmm={curves['hmm'][-1][1]:.5f}",
            flush=True,
        )

    row = {
        "seed": seed,
        "true_m": m_true,
        "mean_archetypes_visited": data["mean_archetypes_visited"],
    }
    for arm, curve in curves.items():
        picked = _select(sorted(curve), tol)
        row[f"{arm}_one_se"] = picked["one_se"]
        row[f"{arm}_argmin"] = picked["argmin"]
        row[f"{arm}_err_one_se"] = picked["one_se"] - m_true
        row[f"{arm}_nll_curve"] = [float(n) for _, n, _, _ in sorted(curve)]
    return row


def run(seeds: int = 5, m_true: int = M_TRUE, tol: float = DEFAULT_TOL,
        separation: str = SEPARATION) -> pd.DataFrame:
    rows = []
    for seed in range(seeds):
        print(f"  seed {seed}", flush=True)
        rows.append(run_one(seed, m_true, tol, separation))
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for arm in ("pooled", "rows", "hmm"):
        out.append(
            {
                "arm": arm,
                "mean_m_one_se": df[f"{arm}_one_se"].mean(),
                "median_m_one_se": df[f"{arm}_one_se"].median(),
                "mean_m_argmin": df[f"{arm}_argmin"].mean(),
                "exact_one_se": (df[f"{arm}_err_one_se"] == 0).mean(),
                "inflated_one_se": (df[f"{arm}_err_one_se"] > 0).mean(),
            }
        )
    return pd.DataFrame(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--true-m", type=int, default=M_TRUE)
    ap.add_argument("--tol", type=float, default=DEFAULT_TOL)
    ap.add_argument("--separation", default=SEPARATION,
                    choices=("low", "medium", "high"))
    args = ap.parse_args(argv)

    df = run(args.seeds, args.true_m, args.tol, args.separation)
    summary = summarize(df)

    print(f"\ntrue M = {args.true_m}, "
          f"mean archetypes visited per learner = "
          f"{df['mean_archetypes_visited'].mean():.2f}\n")
    print(summary.to_string(index=False))

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(
        json.dumps(
            {"per_seed": df.to_dict(orient="records"),
             "summary": summary.to_dict(orient="records")},
            indent=2,
        )
    )
    print(f"\nwrote {CACHE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
