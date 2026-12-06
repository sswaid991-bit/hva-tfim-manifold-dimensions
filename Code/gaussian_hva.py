"""
gaussian_hva.py
===============

Exact free-fermion (Majorana covariance-matrix) simulator of the HVA for the
transverse-field Ising chain, with analytic gradients.  Cost per evaluation is
O(P N^3) instead of O(P N 2^N), so N = 20-100 is routine.

Conventions (identical to depth_hva.py / depth_hva_controls.py)
---------------------------------------------------------------
  H      = -sum_<ij> Z_i Z_j - g sum_i X_i
  layer  = exp(-i beta sum_i X_i)  exp(-i gamma sum_<ij> Z_i Z_j)   (ZZ first)
  start  = |+>^N

Jordan-Wigner with the X axis as the fermion-parity axis:
  a_i = (prod_{j<i} X_j) Z_i ,  b_i = (prod_{j<i} X_j) Y_i
  X_i      =  i a_i b_i
  Z_i Z_i+1 =  i b_i a_{i+1}
  Z_N Z_1   =  s_pbc * i b_N a_1   (s_pbc = -1: antiperiodic, even-parity sector)
Majorana index: a_i -> 2i, b_i -> 2i+1  (i = 0..N-1).

A gate exp(-i t G) with G = i gamma_j gamma_k rotates the Majorana pair by 2t,
so the covariance matrix evolves as  Gamma -> O Gamma O^T  with O a product of
disjoint Givens rotations (the planes of one half-layer are disjoint).

All sign conventions are fixed by validation against the state-vector code
(see validate_gaussian.py), not assumed.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize

# Sign conventions (set by validation).
SIGMA_ZZ = +1
SIGMA_X = +1
S_PBC = -1


# ----------------------------------------------------------------------
# Geometry and parametrizations
# ----------------------------------------------------------------------
def planes(N, boundary, s_pbc=None):
    """Return (xJ,xK) site planes and (zJ,zK) bond planes (index arrays)."""
    s_pbc = S_PBC if s_pbc is None else s_pbc
    xJ = 2 * np.arange(N); xK = xJ + 1
    nb = N - 1 if boundary == "open" else N
    zJ = 2 * np.arange(N - 1) + 1
    zK = 2 * np.arange(N - 1) + 2
    if boundary == "periodic":
        if s_pbc == -1:                       # Z_N Z_1 = - i b_N a_1 = i a_1 b_N
            zJ = np.append(zJ, 0); zK = np.append(zK, 2 * N - 1)
        else:
            zJ = np.append(zJ, 2 * N - 1); zK = np.append(zK, 0)
    assert len(zJ) == nb
    return (xJ, xK), (zJ, zK)


def param_map(kind, N, boundary):
    """Return (zz_map, x_map, n_per_layer): index of each bond / site angle
    inside the per-layer parameter vector.  Orderings match the state-vector
    modules exactly."""
    nb = N - 1 if boundary == "open" else N
    if kind == "tied":
        return np.zeros(nb, int), np.ones(N, int), 2
    if kind == "edge":
        assert boundary == "open" and N >= 4
        zz = np.ones(nb, int); zz[0] = 0; zz[-1] = 0
        x = np.full(N, 3, int); x[0] = 2; x[-1] = 2
        return zz, x, 4
    if kind == "untied":
        return np.arange(nb), nb + np.arange(N), nb + N
    if kind == "refl":
        assert boundary == "open"
        nbi, nsi = (N - 1 + 1) // 2, (N + 1) // 2
        zz = np.array([min(j, N - 2 - j) for j in range(N - 1)])
        x = nbi + np.array([min(i, N - 1 - i) for i in range(N)])
        return zz, x, nbi + nsi
    if kind in ("zt_xe", "zt_xr", "ze_xr"):
        assert boundary == "open" and N >= 4
        nsi = (N + 1) // 2
        orb = np.array([min(i, N - 1 - i) for i in range(N)])
        if kind == "zt_xe":                       # ZZ tied; X: edge sites / bulk sites
            x = np.full(N, 2, int); x[0] = 1; x[-1] = 1
            return np.zeros(nb, int), x, 3
        if kind == "zt_xr":                       # ZZ tied; X by reflection orbit
            return np.zeros(nb, int), 1 + orb, 1 + nsi
        zz = np.ones(nb, int); zz[0] = 0; zz[-1] = 0   # ze_xr: ZZ edge/bulk; X by orbit
        return zz, 2 + orb, 2 + nsi
    raise ValueError(kind)


# ----------------------------------------------------------------------
# Hamiltonian, reference state, fidelity
# ----------------------------------------------------------------------
def h_matrix(N, g, boundary, s_pbc=None):
    """Real antisymmetric h with H = (i/4) sum h_jk gamma_j gamma_k."""
    (xJ, xK), (zJ, zK) = planes(N, boundary, s_pbc)
    h = np.zeros((2 * N, 2 * N))
    h[xJ, xK] += -2 * g;  h[xK, xJ] += 2 * g          # -g * i a b
    # bond term -(Z Z) = -i gamma_J gamma_K  in the plane orientation used
    # for the rotation (J,K); for the open/bulk bonds Z Z = i b a = i J K.
    sgn = np.ones(len(zJ))
    if boundary == "periodic":
        # Z_N Z_1 = s_pbc i b_N a_1.  With s_pbc=-1 the plane is (a_1,b_N),
        # and Z_N Z_1 = i a_1 b_N, i.e. +1 in (J,K) orientation.
        sgn[-1] = 1.0
    h[zJ, zK] += -2 * sgn;  h[zK, zJ] += 2 * sgn
    return h


def ground_cov(N, g, boundary, s_pbc=None):
    """Ground-state covariance via the Hermitian matrix i*h.

    Gamma0 = i * sign(i h).  Do NOT square h: the open chain has an edge
    Majorana mode of energy ~ g^N, and forming h^T h amplifies the error by
    1/eps^2 (orthogonality error 1e-7 at N=16, 1e-3 at N=20)."""
    h = h_matrix(N, g, boundary, s_pbc)
    w, V = np.linalg.eigh(1j * h)
    G0 = (1j * (V * np.sign(w)) @ V.conj().T).real
    E0 = -0.25 * float(np.abs(w).sum())
    return G0, E0


def plus_cov(N):
    G = np.zeros((2 * N, 2 * N))
    for i in range(N):
        G[2 * i, 2 * i + 1] = 1.0; G[2 * i + 1, 2 * i] = -1.0
    return G


def fidelity(G1, G2):
    """|<psi1|psi2>|^2 for two pure Gaussian states of equal parity."""
    n = G1.shape[0]
    M = 0.5 * (np.eye(n) - G1 @ G2)
    sign, logdet = np.linalg.slogdet(M)
    return float(np.exp(0.5 * logdet)) if sign > 0 else 0.0


# ----------------------------------------------------------------------
# Forward / backward
# ----------------------------------------------------------------------
def _rot(n, J, K, phi):
    O = np.eye(n)
    c, s = np.cos(phi), np.sin(phi)
    O[J, J] = c; O[K, K] = c; O[J, K] = s; O[K, J] = -s
    return O


class GaussianHVA:
    def __init__(self, N, g, boundary, kind, s_pbc=None):
        self.N, self.g, self.boundary, self.kind = N, g, boundary, kind
        (self.xJ, self.xK), (self.zJ, self.zK) = planes(N, boundary, s_pbc)
        self.zz_map, self.x_map, self.npl = param_map(kind, N, boundary)
        self.h = h_matrix(N, g, boundary, s_pbc)
        self.G0 = plus_cov(N)
        self.Gt, self.E0 = ground_cov(N, g, boundary, s_pbc)
        self.n = 2 * N

    def n_params(self, P):
        return self.npl * P

    def _forward(self, theta, store=False):
        P = len(theta) // self.npl
        G = self.G0.copy()
        tape = []
        for l in range(P):
            th = theta[l * self.npl:(l + 1) * self.npl]
            for (J, K), m, sg in ((((self.zJ, self.zK)), self.zz_map, SIGMA_ZZ),
                                  (((self.xJ, self.xK)), self.x_map, SIGMA_X)):
                phi = 2.0 * sg * th[m]
                O = _rot(self.n, J, K, phi)
                G = O @ G @ O.T
                if store:
                    tape.append((J, K, m, sg, O, G))
        return G, tape

    def state(self, theta):
        return self._forward(theta)[0]

    def energy(self, theta):
        G = self.state(theta)
        return 0.25 * float(np.sum(self.h * G))

    def fid(self, theta):
        return fidelity(self.state(theta), self.Gt)

    def energy_grad(self, theta):
        G, tape = self._forward(theta, store=True)
        E = 0.25 * float(np.sum(self.h * G))
        W = 0.25 * self.h
        return E, self._backward(theta, tape, W)

    def infid_grad(self, theta):
        G, tape = self._forward(theta, store=True)
        M = 0.5 * (np.eye(self.n) - G @ self.Gt)
        sign, logdet = np.linalg.slogdet(M)
        f = float(np.exp(0.5 * logdet)) if sign > 0 else 0.0
        # d f = -1/4 f tr(Gt M^-1 dG)  ->  W = df/dG = -1/4 f (Gt M^-1)^T
        W = -0.25 * f * (self.Gt @ np.linalg.inv(M)).T
        grad = self._backward(theta, tape, W)
        return 1.0 - f, -grad

    def _backward(self, theta, tape, W):
        grad = np.zeros_like(theta)
        P = len(theta) // self.npl
        for idx in range(len(tape) - 1, -1, -1):
            J, K, m, sg, O, Gout = tape[idx]
            t1 = (W[J, :] * Gout[K, :]).sum(1) - (W[K, :] * Gout[J, :]).sum(1)
            t2 = (W[:, K] * Gout[:, J]).sum(0) - (W[:, J] * Gout[:, K]).sum(0)
            gphi = t1 - t2
            layer = idx // 2
            off = layer * self.npl
            np.add.at(grad, off + m, 2.0 * sg * gphi)
            W = O.T @ W @ O
        return grad


# ----------------------------------------------------------------------
# Multistart driver (same start protocol as the state-vector code)
# ----------------------------------------------------------------------
def multistart(model, P, n_random=48, seed_offset=0, objective="energy",
               maxiter=20000, include_identity=False, ftol=1e-15, gtol=1e-10):
    n = model.n_params(P)
    starts = [np.random.default_rng(seed_offset + i).uniform(0, 2 * np.pi, n)
              for i in range(n_random)]
    if include_identity:
        starts.append(np.pi * np.ones(n))
    fun = model.energy_grad if objective == "energy" else model.infid_grad
    out = []
    for x0 in starts:
        res = minimize(fun, x0, jac=True, method="L-BFGS-B",
                       options=dict(maxiter=maxiter, maxfun=10 * maxiter,
                                    ftol=ftol, gtol=gtol, maxcor=30))
        out.append(dict(F=model.fid(res.x), E=float(model.energy(res.x)),
                        nit=int(res.nit), nfev=int(res.nfev),
                        status=int(res.status), msg=str(res.message),
                        theta=res.x))
    return out
