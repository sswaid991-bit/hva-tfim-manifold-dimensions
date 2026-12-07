# Reproducibility package: exact manifold dimensions of the HVA for the TFIM chain


## Contents
- `Manuscript/manuscript.tex`, `Manuscript/figures/`
- `Code/gaussian_hva.py`   exact free-fermion (Majorana covariance) simulator with analytic gradients
- `Code/tangent_rank.py`   exact forward-mode Jacobian and rank (also imported by make_figures.py)
- `Code/validate_gaussian.py`, `Code/check_grad.py`   validation against the state-vector code and finite differences
- `Code/depth_hva.py`, `Code/depth_hva_controls.py`   state-vector reference code used for validation
- `Code/run_scaling.py`   multistart driver (tiers: quick, core, extended, prereg, prereg3, curve, scandown)
- `Code/explore_table.py`, `Code/check_prereg_v3.py`, `Code/summarize_scaling.py`, `Code/reeval_scaling.py`   analysis
- `Code/rank_sat.py`, `Code/rank_tol.py`, `Code/rank_vs_P.py`   rank-saturation tables
- `Code/appendix_check.py`, `Code/appendix_exact.py`   Lie-algebra and orbit dimensions (appendix); appendix_exact.py is exact (finite-field) arithmetic
- `Code/make_figures.py`   all figures, generated from the saved JSON files
- `Code/preregistration_v2.json`, `Code/preregistration_v3.json` and their SHA-256 files
- `Data/*.zip`   per-start results (every start stores 1-F, energy, iterations, stop reason, theta)

## Reproduce
Python 3.x with numpy, scipy, matplotlib [Python 3.10, NumPy 1.24, SciPy 1.10, Matplotlib 3.7].
    python validate_gaussian.py            # needs depth_hva*.py in the same folder
    python run_scaling.py --tier prereg3 --workers 4
    python check_prereg_v3.py out_scaling_prereg3_g0.5
    python run_scaling.py --tier curve --workers 4      # add --g 0.3 / --g 0.8 for other couplings
    python explore_table.py out_scaling_curve_g0.5
    python make_figures.py
    python appendix_exact.py                 # exact Lie-algebra / orbit dimensions, N = 4..16 (a few minutes)
The full runs take hours on a 4-worker machine.

## Integrity
SHA-256 of preregistration_v2.json: 7928052cebab35f19681c59740ad43b5783c424c903101837c0784947f2f81c2
SHA-256 of preregistration_v3.json: abdb9f421ccc6eb47c0d847698d2a2ec853b9c16c6241825f34092e02c9f289b
Result archives: see the Data availability section of the manuscript.
Note: the `created` field inside the preregistration files comes from a clock that is not reliable; rely on the hashes and file-system timestamps.
Note: an early version of the reference-state routine lost precision for open chains (edge mode); it was corrected, and `reeval_scaling.py` re-evaluates stored parameters with the corrected routine.

## Provenance and AI assistance
The author designed the research, formulated the scientific questions, and wrote the manuscript. An AI model (Claude, Anthropic) was used as a coding assistant to help draft and debug the numerical simulation and analysis scripts. The author independently executed, validated, and verified all code and numerical results, and takes full responsibility for the content.

## License and DOI
License: Code is licensed under the MIT License. Data is licensed under CC BY 4.0.
DOI: The permanent archive of this repository is available at https://doi.org/10.5281/zenodo.24901208
