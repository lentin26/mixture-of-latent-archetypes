"""Does the fitted chain depend on the order of the occasions?

Run from the repository root so that ``import src...`` resolves:

    python -m src.experiments.order_placebo --seeds 5 --shuffles 10

The test
--------
A fitted transition matrix with mass off its diagonal shows that archetype
membership varies across a learner's occasions. It does not show that the
variation is ordered in time: the same mass arises if a learner simply looks
like different archetypes at different moments for reasons with no direction.

Shuffling the occasions within a learner separates the two. It preserves every
learner's multiset of occasions -- the same responses, the same number of them,
the same marginal archetype mixture -- and destroys only the order. Anything
that survives the shuffle was never about time.

What the shuffle does and does not remove
-----------------------------------------
It does not remove mobility. A learner who looks like archetype 1 at some
occasions and archetype 2 at others still visits both after shuffling, so
off-diagonal mass largely persists. Reporting mobility against a shuffled
baseline would therefore show nothing, and that is the point: mobility is the
wrong statistic for a directional claim.

What the shuffle does remove is dependence on order itself, which shows up in
the asymmetry of the flow matrix, in stickiness, and in held-out likelihood.
Whether it removes *direction* is a separate question, and measuring direction
turned out to be harder than measuring order-dependence; see the note on
``drift`` below.

``drift``
    Mean proficiency rank under the stationary distribution of the fitted
    chain, minus the mean rank under the fitted initial distribution:
    positive when learners begin below where the chain eventually takes them.
    This is the right estimand in principle, and it does not work at this
    design's scale. Measured against known truth it is heavily attenuated
    (0.10 where the generating drift is roughly 0.4), mildly positive where
    the truth is zero (0.045 under ``directional_settled``), and null where
    the truth is positive (-0.002 under ``exchangeable_low``), and its
    permutation test reaches no significance in any condition (p between 0.13
    and 0.43 with 19 shuffles). Plausible causes are the Dirichlet smoothing
    on ``pi``, which is estimated from first occasions alone, the sensitivity
    of a fitted chain's stationary distribution to error in its entries, and
    the quality of archetype recovery, on which the proficiency ranking
    depends. Directionality is therefore an open measurement problem, not a
    solved one.
``up_flow``
    Share of off-diagonal transition flow that raises proficiency rank.
    Retained as a cautionary measure, not as evidence: it reports distance
    from stationarity rather than directionality. A perfectly symmetric
    transition matrix yields 0.60 from a low-proficiency start, and at
    stationarity *every* irreducible chain yields 0.5 however directional its
    transitions are, because net flow across any cut is then zero.
``mean_step``
    Mean signed rank change per transition; shares up_flow's confound.
``asymmetry``
    Normalized L1 distance between the flow matrix and its transpose.
    Exchangeable order implies 0.
``mobility``
    Off-diagonal share of the flow. Included as a presumed null control, and
    measured to be nothing of the kind: shuffled fits are consistently *more*
    mobile than real ones (0.47 against 0.43, 0.52 against 0.45, 0.48 against
    0.43 across the three processes). Shuffling destroys the tendency of
    consecutive occasions to share a state, so the fitted chain needs more
    off-diagonal mass to explain the same responses. Real sequences are
    stickier than exchangeable ones, which makes this a signal rather than a
    control.

Calibration
-----------
The test is run against two generating processes, because a placebo test needs
its own false-positive check:

``directional_low``
    Transitions biased up a proficiency ordering, learners starting low. The
    drift should be positive and should separate real from shuffled.
``directional_settled``
    The same transitions, but learners start at the chain's stationary
    distribution. Nothing is drifting, so the drift should be near 0 even
    though the transition rule is just as directional -- which is the point:
    a settled population cannot be shown to be learning from flow alone.
``exchangeable_low``
    Symmetric transitions, learners starting low. Proficiency genuinely rises,
    so the drift should be positive, but no directional transition rule
    produced it. This separates "the population moved up" from "the transition
    rule prefers moving up," which flow statistics conflate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from src.mola import MoLAHMM
from src.simulations.dgp import archetype_means, item_easiness
from src.simulations.metrics import masked_nll

CACHE = Path("data/order_placebo.json")

M_TRUE = 4
N_LEARNERS = 800
N_OCCASIONS = 6
N_ITEMS = 48
N_SKILLS = 8
SEPARATION = "medium"
HOLDOUT_FRAC = 0.2
MAX_ITER = 40
STAY = 0.55
PROCESSES = ("directional_low", "directional_settled", "exchangeable_low")


def _q_matrix(rng: np.random.Generator) -> np.ndarray:
    Q = np.zeros((N_ITEMS, N_SKILLS))
    Q[np.arange(N_ITEMS), rng.integers(0, N_SKILLS, N_ITEMS)] = 1.0
    for k in range(N_SKILLS):
        if Q[:, k].sum() == 0:
            Q[rng.integers(0, N_ITEMS), k] = 1.0
    return Q


def _lambda(kind: str, m_true: int, order: np.ndarray) -> np.ndarray:
    """
    Transition matrix over archetypes, in archetype-index space.

    ``order`` ranks the archetypes by generated proficiency, so "up" is well
    defined before anything is fitted. ``directional`` sends most of the moving
    mass one rank up and little of it down; ``exchangeable`` splits it evenly,
    giving the same mobility with no direction.
    """
    rank = np.empty(m_true, dtype=int)
    rank[order] = np.arange(m_true)
    Lam = np.zeros((m_true, m_true))
    for m in range(m_true):
        Lam[m, m] = STAY
        moving = 1.0 - STAY
        up = [l for l in range(m_true) if rank[l] > rank[m]]
        down = [l for l in range(m_true) if rank[l] < rank[m]]
        if kind == "directional":
            w_up, w_down = 0.85, 0.15
        else:
            w_up, w_down = 0.5, 0.5
        if up and down:
            for l in up:
                Lam[m, l] += moving * w_up / len(up)
            for l in down:
                Lam[m, l] += moving * w_down / len(down)
        elif up:
            for l in up:
                Lam[m, l] += moving / len(up)
        elif down:
            for l in down:
                Lam[m, l] += moving / len(down)
        else:
            Lam[m, m] = 1.0
    return Lam / Lam.sum(axis=1, keepdims=True)


def generate(seed: int, process: str, m_true: int = M_TRUE):
    kind, start = process.rsplit("_", 1)
    rng = np.random.default_rng(seed)
    Q = _q_matrix(rng)
    mu = archetype_means(m_true, N_SKILLS, SEPARATION, rng)
    beta = item_easiness(N_ITEMS, rng).ravel()
    n_j = Q.sum(axis=1)
    theta = (Q @ logit(mu).T).T / n_j
    P = expit(theta - logit(beta)[None, :])

    order = np.argsort(logit(mu).mean(axis=1))      # low to high proficiency
    Lam = _lambda(kind, m_true, order)
    w, v = np.linalg.eig(Lam.T)
    stat = np.real(v[:, int(np.argmax(np.real(w)))])
    stat = np.abs(stat) / np.abs(stat).sum()

    blocks = np.array_split(rng.permutation(N_ITEMS), N_OCCASIONS)
    X = np.full((N_LEARNERS * N_OCCASIONS, N_ITEMS), np.nan)
    ids = np.repeat(np.arange(N_LEARNERS), N_OCCASIONS)
    for n in range(N_LEARNERS):
        if start == "settled":
            state = int(rng.choice(m_true, p=stat))
        else:
            state = int(order[0]) if rng.random() < 0.7 else int(order[1])
        for t, block in enumerate(blocks):
            X[n * N_OCCASIONS + t, block] = (
                rng.random(block.size) < P[state, block]
            ).astype(float)
            state = rng.choice(m_true, p=Lam[state])
    return {"Q": Q, "X": X, "ids": ids, "Lambda_true": Lam}


def _split(X, seed):
    rng = np.random.default_rng(seed + 20_000)
    observed = np.flatnonzero(~np.isnan(X))
    n_hold = max(int(np.floor(HOLDOUT_FRAC * observed.size)), 1)
    mask = np.zeros(X.shape, dtype=bool)
    mask.ravel()[rng.choice(observed, size=n_hold, replace=False)] = True
    train = X.copy()
    train[mask] = np.nan
    return train, mask


def _shuffle_within_learner(train, full, mask, ids, rng):
    """
    Permute each learner's occasions, carrying responses and mask together.

    The held-out responses are therefore the same responses, sitting at
    different positions in the sequence; only the order is destroyed.
    """
    perm = np.arange(train.shape[0])
    for learner in np.unique(ids):
        rows = np.flatnonzero(ids == learner)
        perm[rows] = rng.permutation(rows)
    return train[perm], full[perm], mask[perm]


def _statistics(model, train, full, mask) -> dict:
    F = model.transition_flow()
    M = F.shape[0]
    off = F.copy()
    np.fill_diagonal(off, 0.0)
    total_off = off.sum()

    # Rank the fitted archetypes by proficiency; "up" is defined on the fit,
    # as it would have to be in an application.
    rank = np.empty(M, dtype=int)
    rank[np.argsort(logit(np.clip(model.mu, 1e-9, 1 - 1e-9)).mean(axis=1))] = np.arange(M)
    dr = rank[None, :] - rank[:, None]

    up = off[dr > 0].sum()
    down = off[dr < 0].sum()
    y_prob = model.predict_item_proba(train)[mask]

    # Drift: where the chain sends learners, minus where it starts them, on a
    # [0, 1] proficiency-rank scale.
    Lam = model.transition_frame()
    w, v = np.linalg.eig(Lam.T)
    stat = np.real(v[:, int(np.argmax(np.real(w)))])
    stat = np.abs(stat) / np.abs(stat).sum()
    pi0 = np.asarray(model.pi).ravel()
    pi0 = pi0 / pi0.sum()
    scale = max(M - 1, 1)
    drift = float((stat @ rank - pi0 @ rank) / scale)

    return {
        "drift": drift,
        "up_flow": float(up / (up + down)) if (up + down) > 0 else np.nan,
        "mean_step": float((off * dr).sum() / total_off) if total_off > 0 else np.nan,
        "asymmetry": float(np.abs(F - F.T).sum() / F.sum()),
        "mobility": float(total_off / F.sum()),
        "holdout_nll": float(masked_nll(full[mask], y_prob)),
    }


def _fit(Q, X, ids, m, seed):
    model = MoLAHMM(
        Q.copy(), n_components=m, transitions="estimate",
        max_iter=MAX_ITER, random_state=seed, init="k-means",
    )
    model.fit(X.copy(), occasions=ids)
    return model


def run_one(seed: int, process: str, shuffles: int, m_true: int = M_TRUE) -> list[dict]:
    data = generate(seed, process, m_true)
    train, mask = _split(data["X"], seed)
    Q, ids = data["Q"], data["ids"]

    rows = []
    model = _fit(Q, train, ids, m_true, seed)
    rows.append({"seed": seed, "process": process, "arm": "real", "draw": 0,
                 **_statistics(model, train, data["X"], mask)})

    rng = np.random.default_rng(seed + 30_000)
    for d in range(shuffles):
        s_train, s_full, s_mask = _shuffle_within_learner(
            train, data["X"], mask, ids, rng
        )
        model = _fit(Q, s_train, ids, m_true, seed)
        rows.append({"seed": seed, "process": process, "arm": "shuffled", "draw": d,
                     **_statistics(model, s_train, s_full, s_mask)})
    return rows


def run(seeds: int = 5, shuffles: int = 10, m_true: int = M_TRUE) -> pd.DataFrame:
    rows = []
    for process in PROCESSES:
        for seed in range(seeds):
            print(f"  {process} seed {seed}", flush=True)
            rows.extend(run_one(seed, process, shuffles, m_true))
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    stats = ("drift", "up_flow", "mean_step", "asymmetry", "mobility", "holdout_nll")
    out = []
    for process, g in df.groupby("process", sort=False):
        real = g[g.arm == "real"]
        shuf = g[g.arm == "shuffled"]
        row = {"process": process}
        for s in stats:
            row[f"{s}_real"] = real[s].mean()
            row[f"{s}_shuffled"] = shuf[s].mean()
        # One-sided permutation p-value per seed, pooled by averaging: how
        # often a shuffled draw reaches the real up_flow.
        ps = []
        for seed, gs in g.groupby("seed"):
            r = gs[gs.arm == "real"]["drift"].iloc[0]
            sh = gs[gs.arm == "shuffled"]["drift"].to_numpy()
            ps.append((1 + (sh >= r).sum()) / (1 + sh.size))
        row["drift_p_mean"] = float(np.mean(ps))
        out.append(row)
    return pd.DataFrame(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--shuffles", type=int, default=10)
    ap.add_argument("--true-m", type=int, default=M_TRUE)
    args = ap.parse_args(argv)

    df = run(args.seeds, args.shuffles, args.true_m)
    summary = summarize(df)

    pd.set_option("display.width", 200)
    print("\n=== real vs order-shuffled ===\n")
    for _, r in summary.iterrows():
        print(f"{r['process']}:")
        for s in ("drift", "up_flow", "mean_step", "asymmetry", "mobility", "holdout_nll"):
            print(f"    {s:12s} real={r[f'{s}_real']:8.4f}   shuffled={r[f'{s}_shuffled']:8.4f}")
        print(f"    drift permutation p (mean over seeds) = {r['drift_p_mean']:.4f}\n")

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(
        {"per_fit": df.to_dict(orient="records"),
         "summary": summary.to_dict(orient="records")}, indent=2))
    print(f"wrote {CACHE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
