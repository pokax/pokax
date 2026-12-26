"""Game-theoretic Team Preview decision solvers for 6-choose-3 Singles.

Frames 6-choose-3 selection as a one-shot simultaneous two-player zero-sum game
with payoff matrix `M[i, j] = P(win | own_pick=i, opp_pick=j) - 0.5` (or raw win rate in [0, 1]).

A standalone lightweight neural network (e.g., 2-layer Set/Cross-Attention + pairwise matchup head)
predicts `M` (shape `(60, 60)` or `(120, 120)`), and these solvers compute:
- `solve_zero_sum_nash`: unexploitable minimax mixed strategy (via Hedge / Multiplicative Weights).
- `solve_zero_sum_qre`: entropy-regularized Quantal Response Equilibrium (bounded rationality,
  smooth stochastic lead mixing like Diplomacy Cicero / Poker ReBeL).
- `expected_best_response`: best response against an inferred ladder opponent population prior.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x)
    e = np.exp(z)
    return e / np.sum(e)


def solve_zero_sum_nash(
    payoff_matrix: np.ndarray,
    *,
    iters: int = 400,
    lr: Optional[float] = None,
    row_mask: Optional[np.ndarray] = None,
    col_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Approximate Nash equilibrium `(p_row, p_col, game_value)` of a zero-sum matrix game `M`.

    Uses alternating Hedge (Multiplicative Weights Update) with time-averaged iterates,
    converging at O(sqrt(log(N) / T)) in < 1 ms for 60x60 matrices.
    """
    M = np.asarray(payoff_matrix, dtype=np.float64)
    n_row, n_col = M.shape
    r_mask = np.ones(n_row, dtype=np.bool_) if row_mask is None else np.asarray(row_mask, dtype=np.bool_)
    c_mask = np.ones(n_col, dtype=np.bool_) if col_mask is None else np.asarray(col_mask, dtype=np.bool_)

    if not r_mask.any() or not c_mask.any():
        raise ValueError("row_mask and col_mask must each contain at least one legal action")

    span = float(np.max(M) - np.min(M))
    scale = max(span, 1e-6)
    M_norm = M / scale

    eta = lr if lr is not None else float(np.sqrt(2.0 * np.log(max(n_row, n_col, 2)) / max(iters, 1)))

    row_logits = np.where(r_mask, 0.0, -1e18)
    col_logits = np.where(c_mask, 0.0, -1e18)
    p = _softmax(row_logits)
    q = _softmax(col_logits)
    p_avg = np.zeros_like(p)
    q_avg = np.zeros_like(q)

    for _ in range(iters):
        # Row maximizes p^T M q; Col minimizes p^T M q
        row_grad = M_norm @ q
        row_logits = np.where(r_mask, row_logits + eta * row_grad, -1e18)
        p = _softmax(row_logits)

        col_grad = M_norm.T @ p
        col_logits = np.where(c_mask, col_logits - eta * col_grad, -1e18)
        q = _softmax(col_logits)

        p_avg += p
        q_avg += q

    p_avg /= float(iters)
    q_avg /= float(iters)
    val = float(p_avg @ M @ q_avg)
    return p_avg.astype(np.float32), q_avg.astype(np.float32), val


def solve_zero_sum_qre(
    payoff_matrix: np.ndarray,
    *,
    temperature: float = 0.05,
    iters: int = 200,
    damping: float = 0.5,
    row_mask: Optional[np.ndarray] = None,
    col_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute Quantal Response Equilibrium (entropy-regularized Nash) at `temperature` tau.

    Satisfies fixed point:
      p* = softmax((M @ q*) / tau),   q* = softmax((-M.T @ p*) / tau).
    """
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    M = np.asarray(payoff_matrix, dtype=np.float64)
    n_row, n_col = M.shape
    r_mask = np.ones(n_row, dtype=np.bool_) if row_mask is None else np.asarray(row_mask, dtype=np.bool_)
    c_mask = np.ones(n_col, dtype=np.bool_) if col_mask is None else np.asarray(col_mask, dtype=np.bool_)

    p = r_mask.astype(np.float64)
    p /= p.sum()
    q = c_mask.astype(np.float64)
    q /= q.sum()

    for _ in range(iters):
        r_util = np.where(r_mask, (M @ q) / temperature, -1e18)
        p_next = _softmax(r_util)
        p = (1.0 - damping) * p + damping * p_next

        c_util = np.where(c_mask, -(M.T @ p) / temperature, -1e18)
        q_next = _softmax(c_util)
        q = (1.0 - damping) * q + damping * q_next

    val = float(p @ M @ q)
    return p.astype(np.float32), q.astype(np.float32), val


def expected_best_response(
    payoff_matrix: np.ndarray,
    opp_prior: np.ndarray,
    *,
    temperature: float = 0.0,
    row_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute expected win rate per own pick against `opp_prior` and resulting policy."""
    M = np.asarray(payoff_matrix, dtype=np.float64)
    q = np.asarray(opp_prior, dtype=np.float64)
    q = q / max(float(q.sum()), 1e-12)
    ev = M @ q
    r_mask = np.ones(M.shape[0], dtype=np.bool_) if row_mask is None else np.asarray(row_mask, dtype=np.bool_)
    masked_ev = np.where(r_mask, ev, -1e18)
    if temperature <= 0.0:
        policy = np.zeros(M.shape[0], dtype=np.float32)
        policy[int(np.argmax(masked_ev))] = 1.0
    else:
        policy = _softmax(masked_ev / temperature).astype(np.float32)
    return policy, ev.astype(np.float32)
