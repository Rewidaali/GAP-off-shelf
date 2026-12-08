"""GeoWrap: post-hoc geometric wrapper (Sec. IV-A of the paper), policy-agnostic core.

Canonical config g0 = (R0, c0, S0), current config g = (R, c, S).
    R_rel = R R0^T,  Sigma = S S0^-1
    Phi(p)       = c0 + Sigma^-1 R_rel^T (p - c)      (eq. obs_pos)
    Phi(R_s)     = R_rel^T R_s                         (eq. obs_rot)
    Phi(d)       = R_rel^T d                           (eq. obs_dir)
    Phi^-1(dp)   = R_rel Sigma dp                      (eq. act_delta)
    Phi^-1(a_p)  = c + R_rel Sigma (a_p - c0)          (eq. act_abs)
    Phi^-1(R_a)  = R_rel R_a                           (eq. act_rot)
Works for 2-D (SE(2)) and 3-D (SE(3)) points; rotations are dim x dim matrices.
"""
import numpy as np


def rot2(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


class GeoWrap:
    def __init__(self, R0, c0, S0=None):
        self.R0, self.c0 = np.asarray(R0, float), np.asarray(c0, float)
        self.S0 = np.eye(len(self.c0)) if S0 is None else np.asarray(S0, float)
        self.update(self.R0, self.c0, self.S0)          # identity until told otherwise

    def update(self, R, c, S=None):
        """Call every control step with the current target pose (real-time tracking)."""
        S = self.S0 if S is None else np.asarray(S, float)
        self.R_rel = np.asarray(R, float) @ self.R0.T
        self.Sigma = S @ np.linalg.inv(self.S0)
        self.c = np.asarray(c, float)
        self._A = self.R_rel @ self.Sigma                # canonical -> world linear part
        self._Ainv = np.linalg.inv(self._A)              # = Sigma^-1 R_rel^T

    # ---- observation side: world -> canonical -------------------------------
    def obs_pos(self, p):          # p: (..., dim)
        return self.c0 + (np.asarray(p) - self.c) @ self._Ainv.T

    def obs_rot(self, R_s):
        return self.R_rel.T @ R_s

    def obs_dir(self, d):
        return np.asarray(d) @ self.R_rel               # == (R_rel^T d^T)^T

    # ---- action side: canonical -> world ------------------------------------
    def act_abs(self, a_p):
        return self.c + (np.asarray(a_p) - self.c0) @ self._A.T

    def act_delta(self, dp):
        return np.asarray(dp) @ self._A.T

    def act_rot(self, R_a):
        return self.R_rel @ R_a
