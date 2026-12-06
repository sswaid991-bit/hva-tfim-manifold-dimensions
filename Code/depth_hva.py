"""
depth_hva.py
============

Standalone numerical core for the depth paper:
    "Boundary conditions and the depth of the Hamiltonian
     Variational Ansatz for the transverse-field Ising chain"

Implements fast tensor-network state-vector simulation of:
  * bit-basis Z eigenvalues
  * diagonal of H_A = sum Z_i Z_j on a bond set
  * tied-parameter HVA state preparation
  * <H> without materialising H
  * exact ground state by dense diagonalization for N <= 12
  * L-BFGS-B multistart optimizer for the tied ansatz

Conventions
-----------
* Basis ordering: state index s in [0, 2^N) maps to a bitstring where
  bit (N-1-i) is qubit i (so qubit 0 is the MSB). Matches Qiskit.
* Hamiltonian: H = -sum_<ij> Z_i Z_j - g * sum_i X_i  (J = 1).
* HVA layer order (matches the notebook's fast simulator):
      U_p = exp(-i beta_p * sum_i X_i) * exp(-i gamma_p * sum_<ij> Z_i Z_j)
  i.e. ZZ rotation first, then X rotation.
* Parameter vector: theta = [gamma_1, beta_1, gamma_2, beta_2, ...].

Naming vs manuscript
--------------------
The manuscript writes the layer as
      U_p = prod_i R_x(2 gamma_p) * prod_<ij> R_zz(2 beta_p)
naming the X-rotation parameter gamma_p and the ZZ-rotation parameter
beta_p.  This module uses the OPPOSITE naming (gamma multiplies ZZ, beta
multiplies X).  The physics is identical; only the labels differ.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize


def bit_z_values(N: int) -> np.ndarray:
    """(2^N, N) array of Z eigenvalues; qubit 0 is the MSB."""
    states = np.arange(2 ** N, dtype=np.int64)
    z = np.empty((2 ** N, N), dtype=np.int8)
    for i in range(N):
        z[:, i] = 1 - 2 * ((states >> (N - 1 - i)) & 1)
    return z


def build_diag_HA(z: np.ndarray, N: int, boundary: str) -> np.ndarray:
    """Diagonal of H_A = sum_<ij> Z_i Z_j for the given boundary."""
    if boundary not in ("open", "periodic"):
        raise ValueError(f"unknown boundary: {boundary!r}")
    diag = np.zeros(2 ** N, dtype=np.float64)
    for i in range(N - 1):
        diag += z[:, i] * z[:, i + 1]
    if boundary == "periodic":
        diag += z[:, N - 1] * z[:, 0]
    return diag


def _apply_HB(psi: np.ndarray, N: int, beta: float) -> np.ndarray:
    """Apply exp(-i beta sum_i X_i) to a statevector."""
    c = np.cos(beta)
    s = -1j * np.sin(beta)
    M = np.array([[c, s], [s, c]])
    psi = psi.reshape([2] * N)
    for i in range(N):
        psi = np.moveaxis(psi, i, 0)
        psi = np.tensordot(M, psi, axes=([1], [0]))
        psi = np.moveaxis(psi, 0, i)
    return psi.reshape(-1)


def _apply_HA(psi: np.ndarray, HA_diag: np.ndarray, gamma: float) -> np.ndarray:
    """Apply exp(-i gamma H_A) to a statevector (H_A diagonal)."""
    return np.exp(-1j * gamma * HA_diag) * psi


def hva_state(params: np.ndarray, N: int, HA_diag: np.ndarray,
              psi0: np.ndarray) -> np.ndarray:
    """Tied HVA state. params = [gamma_1, beta_1, ..., gamma_P, beta_P]."""
    P = len(params) // 2
    psi = psi0.copy()
    for l in range(P):
        psi = _apply_HA(psi, HA_diag, params[2 * l])
        psi = _apply_HB(psi, N, params[2 * l + 1])
    return psi


def energy_of(psi: np.ndarray, HA_diag: np.ndarray,
              g: float, N: int) -> float:
    """<psi|H|psi> with H = -H_A - g * H_B, without materialising H."""
    prob = np.abs(psi) ** 2
    eA = float(np.sum(prob * HA_diag))

    psi_h = psi.reshape([2] * N)
    hmat = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    for i in range(N):
        psi_h = np.moveaxis(psi_h, i, 0)
        psi_h = np.tensordot(hmat, psi_h, axes=([1], [0]))
        psi_h = np.moveaxis(psi_h, 0, i)
    psi_h = psi_h.reshape(-1)
    prob_h = np.abs(psi_h) ** 2

    states = np.arange(2 ** N, dtype=np.int64)
    eB = 0.0
    for i in range(N):
        bit = (states >> (N - 1 - i)) & 1
        eB += float(prob_h[bit == 0].sum() - prob_h[bit == 1].sum())
    return -eA - g * eB


def exact_ground_state(N: int, g: float, boundary: str):
    """(psi0, E0) via dense diagonalization.  Intended for N <= 12."""
    from scipy.sparse import csr_matrix
    dim = 2 ** N
    z = bit_z_values(N)
    HA_diag = build_diag_HA(z, N, boundary)

    X = np.array([[0, 1], [1, 0]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    HB = csr_matrix((dim, dim), dtype=complex)
    for i in range(N):
        ops = [I2] * N
        ops[i] = X
        m = ops[0]
        for op in ops[1:]:
            m = np.kron(m, op)
        HB += csr_matrix(m)

    H = csr_matrix(np.diag(-HA_diag.astype(complex))) - g * HB
    evals, evecs = eigh(H.toarray(), subset_by_index=[0, 0])
    psi0 = evecs[:, 0]
    idx = int(np.argmax(np.abs(psi0)))
    psi0 = psi0 / (psi0[idx] / np.abs(psi0[idx]))
    return psi0, float(evals[0])


def multistart_optimize_tied(N: int, P: int, g: float, boundary: str,
                             n_random_seeds: int = 30,
                             seed_offset: int = 200_000,
                             maxiter: int = 500,
                             objective: str = "energy",
                             include_identity_start: bool = True) -> dict:
    """
    L-BFGS-B from an identity start plus n_random_seeds random starts.

    Random starts use numpy default_rng(seed_offset + i) for i in
    range(n_random_seeds) -- this matches the notebook's T5 convention
    (seed_offset = 200_000).  Pass a different seed_offset to change
    the seed set.

    objective : "energy" -> minimise <H>
                "infidelity" -> minimise 1 - |<psi|psi0>|^2
    """
    if objective not in ("energy", "infidelity"):
        raise ValueError(objective)

    z = bit_z_values(N)
    HA_diag = build_diag_HA(z, N, boundary)
    psi_init = np.ones(2 ** N, dtype=complex) / np.sqrt(2 ** N)
    psi_exact, E0 = exact_ground_state(N, g, boundary)

    def state_of(theta):
        return hva_state(theta, N, HA_diag, psi_init)

    if objective == "energy":
        def cost(theta):
            return energy_of(state_of(theta), HA_diag, g, N)
    else:
        def cost(theta):
            psi = state_of(theta)
            return 1.0 - abs(np.vdot(psi, psi_exact)) ** 2

    starts = []
    if include_identity_start:
        starts.append(np.pi * np.ones(2 * P))
    for i in range(n_random_seeds):
        rng = np.random.default_rng(seed_offset + i)
        starts.append(rng.uniform(0, 2 * np.pi, size=2 * P))

    best_F = 0.0
    best_E = float("inf")
    all_F = []
    for x0 in starts:
        try:
            res = minimize(cost, x0, method="L-BFGS-B",
                           options={"maxiter": maxiter,
                                    "ftol": 1e-10, "gtol": 1e-8})
            psi = state_of(res.x)
            F = float(abs(np.vdot(psi, psi_exact)) ** 2)
            E = energy_of(psi, HA_diag, g, N)
            all_F.append(F)
            if F > best_F:
                best_F, best_E = F, E
        except Exception:
            all_F.append(float("nan"))

    return {"N": N, "P": P, "g": g, "boundary": boundary,
            "objective": objective, "n_seeds": len(starts),
            "seed_offset": seed_offset,
            "best_fidelity": best_F, "best_energy": best_E,
            "exact_energy": E0, "all_fidelities": all_F}
