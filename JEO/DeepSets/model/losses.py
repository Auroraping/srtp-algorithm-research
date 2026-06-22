"""
===============================================================
  Losses for DeepSets-Newsvendor (τ-parameterization version)
  Author: YourName
  Description:
      This module defines several Newsvendor losses:
      - Hard loss     (non-smooth piecewise linear)
      - Smooth loss   (softplus surrogate)
      - Huber loss    (robust surrogate)

  IMPORTANT:
      We adopt cost normalization:
          c_p = τ,  c_h = 1 - τ,  thus c_p + c_h = 1
      This removes absolute-scale effects and ensures
      comparability across different τ.
===============================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------
# Smooth Newsvendor loss using softplus
# ------------------------------------------------------------
def smooth_newsvendor(y_pred, y_true, tau, beta=5):
    """
    Smooth surrogate of Newsvendor loss using softplus.

    Parameters:
        y_pred : predicted quantity   (batch,)
        y_true : true demand          (batch,)
        tau    : target quantile τ
        beta   : softplus sharpness (larger → closer to hard)
    """
    c_p, c_h = tau, 1 - tau

    # underage / overage smooth penalty
    under = F.softplus(y_true - y_pred, beta=beta)   # soft max(0, y - y_pred)
    over  = F.softplus(y_pred - y_true, beta=beta)   # soft max(0, y_pred - y)

    return c_p * under + c_h * over


# ------------------------------------------------------------
# Huber-type approximation of Newsvendor loss
# ------------------------------------------------------------
def huber_newsvendor(y_pred, y_true, tau, delta=1.0):
    """
    Huber-smoothed version of Newsvendor loss.
    """
    c_p, c_h = tau, 1 - tau

    diff = y_pred - y_true
    abs_diff = diff.abs()

    # Huber decomposition
    quadratic = torch.clamp(abs_diff, max=delta)
    linear    = abs_diff - quadratic
    huber     = 0.5 * quadratic**2 + delta * linear

    # Assign cost according to under/over decision
    mask_short = (diff < 0).float()
    mask_over  = 1 - mask_short

    return c_p * huber * mask_short + c_h * huber * mask_over


# ------------------------------------------------------------
# Main Loss Class
# ------------------------------------------------------------
class NewsvendorLoss(nn.Module):
    """
    Normalized Newsvendor Loss:
        c_p = tau
        c_h = 1 - tau
    """

    def __init__(self, tau, loss_type="hard"):
        super().__init__()
        self.tau = tau
        self.loss_type = loss_type

    def forward(self, y_pred, y_true):
        tau = self.tau
        c_p, c_h = tau, 1 - tau

        # Hard piecewise linear loss
        if self.loss_type == "hard":
            mask_short = (y_pred < y_true).float()   # underage
            mask_over  = 1 - mask_short              # overage

            loss = (c_p * (y_true - y_pred) * mask_short +
                    c_h * (y_pred - y_true) * mask_over)

        elif self.loss_type == "smooth":
            loss = smooth_newsvendor(y_pred, y_true, tau)

        elif self.loss_type == "huber":
            loss = huber_newsvendor(y_pred, y_true, tau)

        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        return loss.mean()
