import itertools, numpy as np
import gaussian_hva as G
from depth_hva import bit_z_values, build_diag_HA, hva_state, exact_ground_state, energy_of
from depth_hva_controls import (build_bond_diags, hva_state_edge_aware,
                                hva_state_untied, _apply_Xi)

def sv_state(kind, N, boundary, theta, z, psi_init):
    if kind == "tied":
        return hva_state(theta, N, build_diag_HA(z, N, boundary), psi_init)
    bd = build_bond_diags(z, N, boundary)
    if kind == "untied":
        return hva_state_untied(theta, N, bd, psi_init)
    if kind == "edge":
        return hva_state_edge_aware(theta, N, bd[0] + bd[-1], bd[1:-1].sum(0), psi_init)
    if kind == "refl":
        nbi, nsi = (N - 1 + 1) // 2, (N + 1) // 2
        npl = nbi + nsi; P = len(theta) // npl; psi = psi_init.copy()
        for l in range(P):
            gi = theta[l*npl:l*npl+nbi]; bi = theta[l*npl+nbi:(l+1)*npl]
            gg = np.array([gi[min(j, N-2-j)] for j in range(N-1)])
            psi = np.exp(-1j * (gg @ bd)) * psi
            for i in range(N):
                psi = _apply_Xi(psi, N, i, bi[min(i, N-1-i)])
        return psi

def run(N, P=3, seed=1):
    z = bit_z_values(N); psi_init = np.ones(2**N, complex) / np.sqrt(2**N)
    rng = np.random.default_rng(seed)
    cases = [("tied","open"),("tied","periodic"),("edge","open"),
             ("untied","open"),("untied","periodic"),("refl","open")]
    for kind, bnd in cases:
        psi0, E0 = exact_ground_state(N, 0.5, bnd)
        HA = build_diag_HA(z, N, bnd)
        m = G.GaussianHVA(N, 0.5, bnd, kind)
        theta = rng.uniform(0, 2*np.pi, m.n_params(P))
        psi = sv_state(kind, N, bnd, theta, z, psi_init)
        E_sv = energy_of(psi, HA, 0.5, N); F_sv = abs(np.vdot(psi0, psi))**2
        dE = abs(m.energy(theta) - E_sv); dF = abs(m.fid(theta) - F_sv)
        dE0 = abs(m.E0 - E0)
        ok = dE < 1e-9 and dF < 1e-9 and dE0 < 1e-9
        print(f"N={N} {kind:7s} {bnd:9s} n={len(theta):3d}  "
              f"{'MATCH' if ok else 'NO MATCH'}  |dE|={dE:.1e} |dF|={dF:.1e} |dE0|={dE0:.1e}")
