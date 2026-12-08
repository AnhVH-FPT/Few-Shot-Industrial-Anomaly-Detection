"""Patch and image scores (frozen plan Section 2.5; amendment v4 draft Section 10.2 for top-k hypotheses).

For test token p and memory M (support tokens with anchor coordinates and a position-reliability flag):
* s_agn(p) = min_m d(p, m), attained at m*_agn;
* s_pos^h(p) = min over {m : ||u(m) - u'_h(p)||_inf <= w, m position-reliable} of d(p, m) for each valid hypothesis
  h in which p maps inside the anchor grid; s_pos(p) = min_h s_pos^h(p) (top-k scoring); if no window is non-empty,
  s_pos(p) = s_agn(p) with m*_pos = m*_agn (plan wording);
* s_cal(p; m*) = d(p, m*) / (sigma(m*) + eps);
* s(p) = max(s_cal(p; m*_agn), gamma * s_cal(p; m*_pos)) for tokens with a valid alignment, else s_cal(p; m*_agn);
* image score = mean of the top-q% patch scores.
``calibrate=False`` gives the uncalibrated variants (a)-(c) of the ablation (sigma := 1, eps := 0).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

EPS = 1e-6


@dataclass
class Memory:
    tokens: torch.Tensor          # (N, C) unit
    anchor_xy: np.ndarray         # (N, 2)
    reliable: np.ndarray          # (N,) bool, position-reliable
    sigma: np.ndarray | None      # (N,) or None
    frame: np.ndarray | None = None   # (N,) frame id of each token (anchor frame = 0); None -> all 0


@dataclass
class PatchScores:
    fused: np.ndarray
    s_agn: np.ndarray
    s_pos: np.ndarray
    pos_used: np.ndarray          # (P,) bool: a non-empty window under a valid hypothesis existed


def top_q_mean(scores: np.ndarray, q: float) -> float:
    n = max(1, int(np.ceil(len(scores) * q / 100.0)))
    return float(np.sort(scores)[-n:].mean())


def score_tokens(test: torch.Tensor, mem: Memory, hyp_xy: list[tuple], w: int,
                 gamma: float, calibrate: bool, position_aware: bool = True) -> PatchScores:
    """test: (P, C) unit tokens; hyp_xy: list over valid hypotheses of (anchor_xy (P, 2), in_anchor (P,) bool[, frame]).
    A hypothesis only compares with memory tokens of its own frame (frame 0 when omitted)."""
    dev = test.device
    d = 1 - test.float() @ mem.tokens.float().T                                  # (P, N)
    s_agn, m_agn = d.min(1)
    P = test.shape[0]
    s_pos = s_agn.clone()
    m_pos = m_agn.clone()
    used = torch.zeros(P, dtype=torch.bool, device=dev)
    if position_aware and hyp_xy:
        mxy = torch.as_tensor(mem.anchor_xy, device=dev, dtype=torch.float32)
        rel = torch.as_tensor(mem.reliable, device=dev)
        mfr = torch.as_tensor(mem.frame if mem.frame is not None else np.zeros(len(mem.reliable), int), device=dev)
        best = torch.full((P,), float("inf"), device=dev)
        arg = torch.zeros(P, dtype=torch.long, device=dev)
        for hx in hyp_xy:
            axy, inside = hx[0], hx[1]
            fr = hx[2] if len(hx) > 2 else 0
            pxy = torch.as_tensor(axy, device=dev, dtype=torch.float32)
            ins = torch.as_tensor(inside, device=dev)
            ok = rel & (mfr == fr)
            win = ((pxy[:, None, :] - mxy[None]).abs().amax(-1) <= w) & ok[None] & ins[:, None]
            dw = d.masked_fill(~win, float("inf"))
            v, a = dw.min(1)
            better = v < best
            best = torch.where(better, v, best)
            arg = torch.where(better, a, arg)
        has = torch.isfinite(best)
        s_pos = torch.where(has, best, s_agn)
        m_pos = torch.where(has, arg, m_agn)
        used = has
    s_agn_n, s_pos_n = s_agn.cpu().numpy(), s_pos.cpu().numpy()
    if calibrate:
        sig = mem.sigma
        cal_agn = s_agn_n / (sig[m_agn.cpu().numpy()] + EPS)
        cal_pos = s_pos_n / (sig[m_pos.cpu().numpy()] + EPS)
    else:
        cal_agn, cal_pos = s_agn_n, s_pos_n
    u = used.cpu().numpy()
    fused = np.where(u, np.maximum(cal_agn, gamma * cal_pos), cal_agn)
    return PatchScores(fused.astype(np.float32), s_agn_n, s_pos_n, u)
