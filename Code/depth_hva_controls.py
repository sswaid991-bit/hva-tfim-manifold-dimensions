"""
depth_hva_controls.py
=====================

Edge-aware and untied HVA variants for the depth paper, plus a generic
multistart driver.  Depends on depth_hva.py for the basis, Hamiltonian
and exact-diagonalization helpers.

Layer structure
---------------
For all variants, a single layer applies, in this order:
    (1) the diagonal ZZ-rotation,   exp(-i * sum_bonds gamma_b Z_b)
    (2) the per-site X-rotation,    exp(-i * sum_sites beta_i X_i)

Parameter vectors per layer
---------------------------
tied:         [gamma, beta]                          -> 2 params/layer
edge-aware:   [gamma_edge, gamma_bulk,
               beta_edge,  beta_bulk]                -> 4 params/layer
untied:       [gamma_1..gamma_nb, beta_1..beta_N]    -> (nb + N) params/layer

where nb = N-1 for open boundaries and N for periodic boundaries.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from depth_hva import (
    bit_z_values,
    build_diag_HA,
    energy_of,
    exact_ground_state,
)


# ==================================================================
# 1. Single-qubit X rotation applied at site i
# ==================================================================
def _apply_Xi(psi: np.ndarray, N: int, i: int, theta: float) -> np.ndarray:
    """Apply  exp(-i theta X_i)  to a statevector."""
    c = np.cos(theta)
    s = -1j * np.sin(theta)
    M = np.array([[c, s], [s, c]])
    psi = psi.reshape([2] * N)
    psi = np.moveaxis(psi, i, 0)
    psi = np.tensordot(M, psi, axes=([1], [0]))
    psi = np.moveaxis(psi, 0, i)
    return psi.reshape(-1)


# ==================================================================
# 2. Per-bond ZZ diagonals (needed for edge-aware / untied)
# ==================================================================
def build_bond_diags(z: np.ndarray, N: int, boundary: str) -> np.ndarray:
    """
    Array of shape (n_bonds, 2^N), row b = Z_b Z_{b+1}.

    open:     n_bonds = N - 1
    periodic: n_bonds = N     (last row is Z_{N-1} Z_0)
    """
    if boundary not in ("open", "periodic"):
        raise ValueError(f"unknown boundary: {boundary!r}")
    n_bonds = N - 1 if boundary == "open" else N
    diags = np.empty((n_bonds, 2 ** N), dtype=np.float64)
    for b in range(N - 1):
        diags[b] = z[:, b] * z[:, b + 1]
    if boundary == "periodic":
        diags[N - 1] = z[:, N - 1] * z[:, 0]
    return diags


# ==================================================================
# 3. Edge-aware HVA (open chain only)
# ==================================================================
def hva_state_edge_aware(
    params: np.ndarray,
    N: int,
    HA_diag_edges: np.ndarray,   # sum of Z_b Z_{b+1} over the two edge bonds
    HA_diag_bulk: np.ndarray,    # sum over the interior bonds
    psi0: np.ndarray,
) -> np.ndarray:
    """
    params = [gamma_edge_l, gamma_bulk_l, beta_edge_l, beta_bulk_l] per layer.
    4 parameters per layer.
    """
    if N < 4:
        raise ValueError("edge-aware requires N >= 4")
    P = len(params) // 4
    psi = psi0.copy()
    for l in range(P):
        off = 4 * l
        g_edge = params[off + 0]
        g_bulk = params[off + 1]
        b_edge = params[off + 2]
        b_bulk = params[off + 3]

        # ZZ (diagonal -> commute, order irrelevant)
        phase = np.exp(-1j * (g_edge * HA_diag_edges + g_bulk * HA_diag_bulk))
        psi = phase * psi

        # X, per site
        psi = _apply_Xi(psi, N, 0, b_edge)
        psi = _apply_Xi(psi, N, N - 1, b_edge)
        for i in range(1, N - 1):
            psi = _apply_Xi(psi, N, i, b_bulk)
    return psi


# ==================================================================
# 4. Untied HVA
# ==================================================================
def hva_state_untied(
    params: np.ndarray,
    N: int,
    bond_diags: np.ndarray,       # shape (nb, 2^N), one row per bond
    psi0: np.ndarray,
) -> np.ndarray:
    """
    params = [gamma_1, ..., gamma_nb, beta_1, ..., beta_N] per layer.
    nb = bond_diags.shape[0] (N-1 for open, N for periodic).
    Total parameters per layer: nb + N.
    """
    nb = bond_diags.shape[0]
    per_layer = nb + N
    P = len(params) // per_layer
    psi = psi0.copy()
    for l in range(P):
        off = l * per_layer
        gammas = params[off : off + nb]
        betas  = params[off + nb : off + nb + N]

        # ZZ (diagonal -> one elementwise multiplication)
        phase = np.exp(-1j * (gammas @ bond_diags))
        psi = phase * psi

        # X, per site
        for i in range(N):
            psi = _apply_Xi(psi, N, i, betas[i])
    return psi


# ==================================================================
# 5. Generic multistart driver
# ==================================================================
def multistart_optimize_generic(
    N: int,
    num_params: int,
    state_builder,
    g: float,
    boundary: str,
    n_random_seeds: int = 15,
    seed_offset: int = 200_000,
    maxiter: int = 500,
    objective: str = "energy",
) -> dict:
    """
    L-BFGS-B from an identity start plus n_random_seeds random starts.

    state_builder(theta) -> statevector of the same length as psi0.
    objective : "energy" | "infidelity"

    Returns best_fidelity, best_energy, exact_energy, all_fidelities.
    """
    if objective not in ("energy", "infidelity"):
        raise ValueError(objective)

    z = bit_z_values(N)
    HA_diag = build_diag_HA(z, N, boundary)
    psi_exact, E0 = exact_ground_state(N, g, boundary)

    if objective == "energy":
        def cost(theta):
            return energy_of(state_builder(theta), HA_diag, g, N)
    else:
        def cost(theta):
            psi = state_builder(theta)
            return 1.0 - abs(np.vdot(psi, psi_exact)) ** 2

    starts = [np.pi * np.ones(num_params)]
    for i in range(n_random_seeds):
        rng = np.random.default_rng(seed_offset + i)
        starts.append(rng.uniform(0, 2 * np.pi, size=num_params))

    best_F = 0.0
    best_E = float("inf")
    all_F: list[float] = []
    for x0 in starts:
        try:
            res = minimize(cost, x0, method="L-BFGS-B",
                           options={"maxiter": maxiter,
                                    "ftol": 1e-10, "gtol": 1e-8})
            psi = state_builder(res.x)
            F = float(abs(np.vdot(psi, psi_exact)) ** 2)
            E = energy_of(psi, HA_diag, g, N)
            all_F.append(F)
            if F > best_F:
                best_F, best_E = F, E
        except Exception:
            all_F.append(float("nan"))

    return {"N": N, "num_params": num_params, "g": g, "boundary": boundary,
            "objective": objective, "n_seeds": len(starts),
            "seed_offset": seed_offset,
            "best_fidelity": best_F, "best_energy": best_E,
            "exact_energy": E0, "all_fidelities": all_F}
