# SHG-repo

Companion code for

> O. M. Shir, *Local geometry and linear convergence on the second-harmonic-generation control landscape*. An earlier version is available as arXiv:2610.03788 [quant-ph].
In the arXiv preprint this landscape is called the *Quantum Sphere* (`qsphere`); the journal version uses the SHG control-landscape terminology.

The code evaluates the second-harmonic-generation (SHG) yield of a phase-shaped pulse on N spectral pixels. It also checks numerically the paper's results on the yield gap G = Y(0) − Y: the exact sin² shell representation, the quarter-wave sandwich, the white-box PL and gradient-descent results, the comb witness, and the black-box convergence of the (1+1)-ES.

## Contents

| File | Purpose | Paper |
|---|---|---|
| `testShells.py` | four-point shell structure, circular (DFT) model (T1–T5) | Table II |
| `testSandwich.py` | sin² identity, gauge kernel, Hessian, sandwich, sharpness, ramp (S1–S6) | Table III |
| `assessWhiteBoxTheorems2_3.py` | white-box validation W1–W4 (Theorems 2–3) | Table IV |
| `es1p1.py` | (1+1)-ES with the per-step success rule, α↑ = e^0.1, α↓ = e^−0.025 | Theorem 4 |
| `assess1p1ESconvergence.py` | black-box validation E0–E5: rates on G, Q and the Sphere; rank sweep; balance identity; gauge walk; G-vs-Q acceptance mismatch | Tables V–VI |
| `testBlackBoxLemmas.py` | lattice, barrier, star shape, improvability (B1–B4); L-BFGS trap search (B5) | App. F, Sec. IV(e) |
| `checks/t_w3.py` | gradient descent from 33 starts per size, N ∈ {12,…,80} | Table IV, row W3 |
| `checks/t_secant.py`, `t_pl_theta.py`, `t_errata.py` | secant form, PL constant, errata of the earlier version | App. C–F, H |
| `checks/qs.py` | independent class-form implementation used by `checks/` | — |
| `exactSHG.py` | analytic Hessian cross-check, H = −H_SHG | Remark H.2 |
| `physicalSHG.py` | laboratory-units forward model (pixelized vs. spline phase, glass, noise) | Sec. V (reference model) |
| `directory.txt` | per-test procedure directory, conventions, seeds | — |

## Requirements

Python ≥ 3.10, NumPy, Matplotlib. SciPy is needed only for `testBlackBoxLemmas.py`, `physicalSHG.py` and `checks/t_errata.py`.

## Reproducing the tables

```bash
for n in 32 64 80 160; do python3 testShells.py $n;   done   # Table II
for n in 32 64 80 160; do python3 testSandwich.py $n; done   # Table III
python3 assessWhiteBoxTheorems2_3.py W1 W2 W4 32 64 80 160   # Table IV (hours at N=160)
(cd checks && python3 t_w3.py)                               # Table IV, row W3
python3 assess1p1ESconvergence.py                            # Tables V-VI, Sec. IV(b)-(d)
python3 testBlackBoxLemmas.py                                # App. F lemmas, Sec. IV(e)
python3 exactSHG.py                                          # Remark H.2
```

All seeds are fixed in the source files. See `directory.txt` for pass criteria and outputs.

## AI assistance

The code was developed with the assistance of Claude Code (Anthropic). The scripts in `checks/` were written with Claude. The author reviewed all code and re-ran every check that the paper reports.

## License

MIT; see `LICENSE`.

## Citation

arXiv:2610.03788 [quant-ph]
