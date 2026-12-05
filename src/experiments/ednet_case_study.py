"""What a fitted transition matrix says about EdNet learners.

Run from the repository root so that ``import src...`` resolves:

    python -m src.experiments.ednet_case_study --learners 1000

Reads the local EdNet-KT1 cache, cuts each learner's chronological attempt
log into fixed-size practice occasions, and fits MoLA-HMM. The outputs are the
ones a transition matrix supports without a directional claim, since
directionality is not currently measurable (see ``order_placebo``):

``dwell``
    Expected occupancy of each archetype, ``1/(1 - lambda_mm)`` occasions.
    Every longitudinal diagnostic model assumes something about persistence;
    this estimates it.
``absorbing``
    Archetypes whose occupants rarely leave. The most directly actionable
    output: it names where practice has stopped moving learners, without
    claiming to know why.
``reachability``
    The near-zero cells -- which archetype-to-archetype changes do not occur.
    An empirical map of the routes learners take, constrained by the Q-matrix
    but not determined by it.
``forecast``
    A learner's smoothed posterior times the transition matrix, which is the
    next-occasion archetype distribution a serving system would act on.

Two controls are reported alongside, because the headline reading is otherwise
unfalsifiable:

The order-shuffle placebo refits on occasion-permuted sequences. If the
asymmetry, stickiness and held-out likelihood of the real fit are matched by
shuffled fits, the transition structure is not about time.

The practice-alignment diagnostic asks, for each archetype, whether its
occupants were practicing the attributes they had not mastered. A long dwell
time among learners who were drilling their weak attributes is a stall; the
same dwell time among learners practicing elsewhere is selection, since
EdNet practice is learner-chosen rather than assigned.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from src.experiments.m_selection import _select
from src.mola import MoLA, MoLAHMM
from src.simulations.metrics import masked_nll
from src.simulations.run import _mean_nll_se
from src.utils.ednet import derive_correctness, sample_eligible_learners

CACHE = Path("data/ednet_case_study.json")

ATTEMPTS_PER_OCCASION = 60
MIN_OCCASIONS = 5
MAX_OCCASIONS = 12
MIN_RESPONSES = 300
MIN_ITEM_RESPONSES = 50
M_GRID = (2, 3, 4, 5, 6, 8)
HOLDOUT_FRAC = 0.2
MAX_ITER = 40
ABSORBING_AT = 0.90
UNREACHABLE_AT = 0.01


# ----------------------------------------------------------------------
# data
# ----------------------------------------------------------------------

def build_occasions(n_learners: int, seed: int = 0) -> dict:
    """Cut each learner's chronological log into fixed-size practice blocks.

    Occasions are indexed by practice volume rather than wall-clock time: an
    occasion is a fixed number of attempts, so learners who practice in bursts
    and learners who trickle are on the same footing. Blocks are capped per
    learner so that the handful of learners with thousands of attempts do not
    dominate the transition counts.
    """
    responses, Q, questions = sample_eligible_learners(
        n_learners,
        min_responses=MIN_RESPONSES,
        min_item_responses=MIN_ITEM_RESPONSES,
        seed=seed,
    )
    responses = derive_correctness(responses, questions)
    col_of = {qid: i for i, qid in enumerate(questions.index)}

    responses = responses.sort_values(["user_id", "timestamp"], kind="stable")
    responses["attempt_ix"] = responses.groupby("user_id").cumcount()
    responses["occasion"] = responses["attempt_ix"] // ATTEMPTS_PER_OCCASION
    responses = responses[responses["occasion"] < MAX_OCCASIONS]

    # Keep only complete occasions, and only learners with enough of them.
    sizes = responses.groupby(["user_id", "occasion"]).size()
    complete = sizes[sizes == ATTEMPTS_PER_OCCASION].index
    responses = responses.set_index(["user_id", "occasion"]).loc[
        responses.set_index(["user_id", "occasion"]).index.isin(complete)
    ].reset_index()
    counts = responses.groupby("user_id")["occasion"].nunique()
    keep = counts[counts >= MIN_OCCASIONS].index
    responses = responses[responses["user_id"].isin(keep)]

    # Row index per (learner, occasion), learners contiguous and in order.
    responses = responses.sort_values(["user_id", "occasion", "timestamp"],
                                      kind="stable")
    key = responses[["user_id", "occasion"]].drop_duplicates().reset_index(drop=True)
    key["row"] = np.arange(len(key))
    responses = responses.merge(key, on=["user_id", "occasion"], how="left")
    responses["col"] = responses["question_id"].map(col_of)

    repeat_rate = float(
        1 - responses.groupby(["row", "col"]).ngroups / len(responses)
    )
    cells = responses.drop_duplicates(["row", "col"], keep="first")

    n_rows, J = len(key), Q.shape[0]
    return {
        "Q": Q,
        "questions": questions,
        "rows": cells["row"].to_numpy(),
        "cols": cells["col"].to_numpy(),
        "vals": cells["correct"].to_numpy(float),
        "ids": key["user_id"].to_numpy(),
        "n_rows": n_rows,
        "J": J,
        "n_learners": int(key["user_id"].nunique()),
        "n_responses": int(len(cells)),
        "within_occasion_repeat_rate": repeat_rate,
        "occasions_per_learner": key.groupby("user_id").size().describe().to_dict(),
    }


def _sparse(rows, cols, vals, shape):
    """CSR in MoLA's internal encoding: stored 0 = incorrect, absent = missing.

    Built through the -1/1 intermediate that ``_to_sparse`` uses, so that
    incorrect responses survive as explicitly stored zeros instead of being
    dropped as structural ones.
    """
    X = csr_matrix((np.where(vals == 1, 1.0, -1.0), (rows, cols)), shape=shape)
    X.data = (X.data + 1.0) / 2.0
    return X


def split(data: dict, seed: int = 0):
    rng = np.random.default_rng(seed + 40_000)
    n = data["rows"].size
    hold = np.zeros(n, dtype=bool)
    hold[rng.choice(n, size=max(int(HOLDOUT_FRAC * n), 1), replace=False)] = True
    shape = (data["n_rows"], data["J"])
    X_train = _sparse(data["rows"][~hold], data["cols"][~hold],
                      data["vals"][~hold], shape)
    return X_train, hold


# ----------------------------------------------------------------------
# scoring
# ----------------------------------------------------------------------

def score_cells(model, X_train, rows, cols, vals, occasions=None):
    """Held-out NLL evaluated only at the held-out cells.

    ``predict_item_proba`` would materialize an (n_rows, n_items) dense matrix,
    which at EdNet's item count is hundreds of megabytes for no reason: the
    probability at one cell is the posterior for that row dotted with the
    item's per-archetype response probabilities.
    """
    post = model.predict_proba(X_train) if occasions is None else \
        model.predict_proba(X_train, occasions=occasions)
    P_jm = model.compute_P_jm()
    p = np.einsum("rm,rm->r", post[rows], P_jm[cols])
    return masked_nll(vals, p), _mean_nll_se(vals, p)


# ----------------------------------------------------------------------
# readings of Lambda
# ----------------------------------------------------------------------

def read_lambda(model, post, data) -> dict:
    Lam = model.transition_frame()
    F = model.transition_flow()
    M = Lam.shape[0]
    diag = np.diag(Lam)
    occupancy = post.mean(axis=0)

    order = np.argsort(model.mu.mean(axis=1))        # weakest to strongest

    # Expected occupancy. A self-transition that reaches 1 within numerical
    # tolerance means no exit was observed at all, which is a qualitatively
    # different statement from a long dwell time and is reported as such
    # rather than as the enormous number the reciprocal would give.
    exits = 1.0 - diag
    no_exit = exits <= 1e-6
    dwell = np.where(no_exit, np.nan, 1.0 / np.maximum(exits, 1e-12))

    off = Lam.copy()
    np.fill_diagonal(off, 0.0)
    unreachable = [
        (int(m), int(l)) for m in range(M) for l in range(M)
        if m != l and Lam[m, l] < UNREACHABLE_AT
    ]

    # Practice alignment: did an archetype's occupants drill what they had not
    # mastered? Exposure is the Q-weighted count of attributes their observed
    # items touched, weighted by posterior membership.
    Q = data["Q"]
    rows, cols = data["rows"], data["cols"]
    exposure = np.zeros((M, Q.shape[1]))
    for m in range(M):
        w = post[rows, m]
        np.add.at(exposure, m, (w[:, None] * Q[cols]).sum(axis=0))
    exposure /= np.clip(exposure.sum(axis=1, keepdims=True), 1e-12, None)
    weakness = 1.0 - model.mu
    practiced_weakness = (exposure * weakness).sum(axis=1)
    overall_weakness = weakness.mean(axis=1)

    return {
        "Lambda": Lam.tolist(),
        "flow": F.tolist(),
        "self_transition": diag.tolist(),
        "dwell_occasions": [None if np.isnan(x) else float(x) for x in dwell],
        "no_exit_observed": [int(m) for m in np.flatnonzero(no_exit)],
        "occupancy": occupancy.tolist(),
        "mean_mastery": model.mu.mean(axis=1).tolist(),
        "proficiency_order_weak_to_strong": order.tolist(),
        "absorbing": [int(m) for m in range(M) if diag[m] >= ABSORBING_AT],
        "unreachable_pairs": unreachable,
        "n_unreachable": len(unreachable),
        "practiced_weakness": practiced_weakness.tolist(),
        "overall_weakness": overall_weakness.tolist(),
        "practice_alignment": (practiced_weakness - overall_weakness).tolist(),
    }


def time_to_target(model, reading) -> dict:
    """Expected practice until a learner reaches the most proficient archetype.

    Treating the target as absorbing, ``(I - Q)^-1`` over the remaining states
    gives both the expected number of occasions to reach it from each starting
    archetype and, cell by cell, how much of that time is spent in each state
    on the way. The second is the more useful of the two: it locates the
    bottleneck, which need not be the weakest archetype, and weighting it by
    where learners actually are says where curriculum effort would pay.
    """
    Lam = np.asarray(reading["Lambda"])
    mastery = np.asarray(reading["mean_mastery"])
    occupancy = np.asarray(reading["occupancy"])
    target = int(np.argmax(mastery))
    rest = [m for m in range(Lam.shape[0]) if m != target]
    if not rest:
        return {}

    N = np.linalg.inv(np.eye(len(rest)) - Lam[np.ix_(rest, rest)])
    hitting = N.sum(axis=1)
    w = occupancy[rest] / max(occupancy[rest].sum(), 1e-12)
    en_route = w @ N

    return {
        "target": target,
        "states": rest,
        "occasions_to_target": hitting.tolist(),
        "attempts_to_target": (hitting * ATTEMPTS_PER_OCCASION).tolist(),
        "expected_occasions_in_state": N.tolist(),
        "en_route_share": (en_route / en_route.sum()).tolist(),
        "bottleneck": int(rest[int(np.argmax(en_route))]),
        "population_occasions_to_target": float(w @ hitting),
        "population_attempts_to_target": float((w @ hitting) * ATTEMPTS_PER_OCCASION),
    }


# ----------------------------------------------------------------------
# placebo
# ----------------------------------------------------------------------

def placebo(data, X_train, hold, m, shuffles, seed):
    rows, cols, vals = data["rows"][hold], data["cols"][hold], data["vals"][hold]
    ids = data["ids"]

    def stats(model, Xt, r, c, v, occ):
        F = model.transition_flow()
        off = F.copy(); np.fill_diagonal(off, 0.0)
        nll, _ = score_cells(model, Xt, r, c, v, occasions=occ)
        return {
            "asymmetry": float(np.abs(F - F.T).sum() / F.sum()),
            "mobility": float(off.sum() / F.sum()),
            "holdout_nll": float(nll),
        }

    real = MoLAHMM(data["Q"].copy(), n_components=m, transitions="estimate",
                   max_iter=MAX_ITER, random_state=seed, init="k-means")
    real.fit(X_train, occasions=ids)
    out = [{"arm": "real", "draw": 0, **stats(real, X_train, rows, cols, vals, ids)}]

    rng = np.random.default_rng(seed + 50_000)
    for d in range(shuffles):
        perm = np.arange(data["n_rows"])
        for learner in np.unique(ids):
            ix = np.flatnonzero(ids == learner)
            perm[ix] = rng.permutation(ix)
        inv = np.empty_like(perm); inv[perm] = np.arange(perm.size)
        model = MoLAHMM(data["Q"].copy(), n_components=m, transitions="estimate",
                        max_iter=MAX_ITER, random_state=seed, init="k-means")
        model.fit(X_train[perm], occasions=ids)
        out.append({"arm": "shuffled", "draw": d,
                    **stats(model, X_train[perm], inv[rows], cols, vals, ids)})
    return real, out


# ----------------------------------------------------------------------
# driver
# ----------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--learners", type=int, default=1000)
    ap.add_argument("--shuffles", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    print("building occasions ...", flush=True)
    data = build_occasions(args.learners, args.seed)
    print(f"  learners={data['n_learners']} rows={data['n_rows']} "
          f"items={data['J']} skills={data['Q'].shape[1]} "
          f"responses={data['n_responses']}")
    print(f"  within-occasion repeat rate = {data['within_occasion_repeat_rate']:.3f}")

    X_train, hold = split(data, args.seed)
    hr, hc, hv = data["rows"][hold], data["cols"][hold], data["vals"][hold]
    ids = data["ids"]

    print("\nselecting M (held-out NLL) ...", flush=True)
    curves = {"static": [], "hmm": []}
    for m in M_GRID:
        s = MoLA(data["Q"].copy(), n_components=m, max_iter=MAX_ITER,
                 random_state=args.seed, init="k-means")
        s.fit(X_train)
        nll, se = score_cells(s, X_train, hr, hc, hv)
        curves["static"].append((m, nll, se, np.nan))

        h = MoLAHMM(data["Q"].copy(), n_components=m, transitions="estimate",
                    max_iter=MAX_ITER, random_state=args.seed, init="k-means")
        h.fit(X_train, occasions=ids)
        nll_h, se_h = score_cells(h, X_train, hr, hc, hv, occasions=ids)
        curves["hmm"].append((m, nll_h, se_h, np.nan))
        print(f"  m={m}: static={nll:.5f} (se {se:.5f})   hmm={nll_h:.5f} (se {se_h:.5f})",
              flush=True)

    picked = {k: _select(sorted(v), 0.002) for k, v in curves.items()}
    m_star = picked["hmm"]["one_se"]
    print(f"\n  static: {picked['static']}\n  hmm:    {picked['hmm']}")
    print(f"  fitting the case study at M = {m_star}")

    print(f"\nplacebo with {args.shuffles} shuffles ...", flush=True)
    model, placebo_rows = placebo(data, X_train, hold, m_star, args.shuffles, args.seed)
    pdf = pd.DataFrame(placebo_rows)
    real = pdf[pdf.arm == "real"].iloc[0]
    shuf = pdf[pdf.arm == "shuffled"]

    post = model.predict_proba(X_train, occasions=ids)
    reading = read_lambda(model, post, data)

    print("\n=== archetypes ===")
    for m in range(m_star):
        d = reading["dwell_occasions"][m]
        dwell = "no exit observed" if d is None else f"{d:.2f} occasions"
        print(f"  {m}: mastery={reading['mean_mastery'][m]:.3f} "
              f"occupancy={reading['occupancy'][m]:.3f} "
              f"stay={reading['self_transition'][m]:.3f} "
              f"dwell={dwell} "
              f"practice_alignment={reading['practice_alignment'][m]:+.4f}")
    print(f"\n  absorbing (stay >= {ABSORBING_AT}): {reading['absorbing'] or 'none'}")
    print(f"  unreachable pairs (lambda < {UNREACHABLE_AT}): "
          f"{reading['n_unreachable']} of {m_star*(m_star-1)}")
    print("\n  Lambda:")
    for row in np.asarray(reading["Lambda"]):
        print("   ", "  ".join(f"{x:.3f}" for x in row))

    ttt = time_to_target(model, reading)
    if ttt:
        print(f"\n=== expected practice to reach A{ttt['target']} "
              f"(the terminal archetype) ===")
        for i, m in enumerate(ttt["states"]):
            print(f"  from A{m}: {ttt['occasions_to_target'][i]:6.1f} occasions "
                  f"= {ttt['attempts_to_target'][i]:6.0f} problems")
        print(f"  population mean: {ttt['population_occasions_to_target']:.1f} "
              f"occasions = {ttt['population_attempts_to_target']:.0f} problems")
        print(f"\n  en-route time by state (bottleneck = A{ttt['bottleneck']}):")
        for i, m in enumerate(ttt["states"]):
            print(f"    A{m} (mastery {reading['mean_mastery'][m]:.3f}): "
                  f"{100*ttt['en_route_share'][i]:5.1f}%  "
                  f"practice_alignment={reading['practice_alignment'][m]:+.4f}")

    print("\n=== placebo: real vs order-shuffled ===")
    for s in ("asymmetry", "mobility", "holdout_nll"):
        print(f"  {s:12s} real={real[s]:.4f}   shuffled={shuf[s].mean():.4f}")

    print("\n=== held-out NLL at the selected M ===")
    st = dict((m, n) for m, n, _, _ in curves["static"])
    hm = dict((m, n) for m, n, _, _ in curves["hmm"])
    print(f"  static={st[m_star]:.5f}   hmm={hm[m_star]:.5f}   "
          f"gain={st[m_star]-hm[m_star]:+.5f} nats/response")

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps({
        "data": {k: v for k, v in data.items()
                 if k not in ("Q", "questions", "rows", "cols", "vals", "ids")},
        "curves": {k: [(int(m), float(n), float(s)) for m, n, s, _ in v]
                   for k, v in curves.items()},
        "selected": {k: {r: int(x) for r, x in p.items()} for k, p in picked.items()},
        "reading": reading,
        "time_to_target": ttt,
        "placebo": placebo_rows,
    }, indent=2))
    print(f"\nwrote {CACHE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
