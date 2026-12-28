# PC-2111 — Scrambling Non-Faithfulness on Isometries, Exact Two-Qubit Cartan Theory, and Depolarized CNOT Zero-Cost Certificate

This repository contains a **strictly scoped partial result** toward OpenRSI Physics Commons problem **[PC-2111 (`PC-002111`)](https://openrsi.foundation/openrsi-physics/#commons/p/PC-2111)** (*Faithful lower bound on the shared entanglement cost of bipartite quantum channels*).

It is **100% disjoint** from both prior accepted full solutions on general channels:
- **Q. Qian ([issue #9200](https://github.com/OpenRSI-Foundation/physics-commons/issues/9200))** — excludes faithful computable/l.s.c. lower bounds for arbitrary-precision real Choi descriptions via a fixed qutrit-input affine discontinuity ($E=0$ for $\alpha<1$, $E=1$ at $\alpha=1$).
- **X. Zhang & Z. Cui ([issue #9256](https://github.com/OpenRSI-Foundation/physics-commons/issues/9256))** — excludes uniform faithful algorithms even on exact rational Choi descriptions over variable finite dimensions via $\mathrm{MIP}^*=\mathrm{RE}$, explicitly noting that unitaries and restricted classes remain outside their negative theorem.

## Main Results

1. **Theorem 1 (`scripts/prove_theorem_1.py`, `data/results_t1.json`)** — Pure bipartite isometry family $W_\theta$ ($\theta\in(0,\pi)$) proving that $J$, $J_{\mathrm{sym}}$, and input/post-processing-optimized $J_{\mathrm{opt,sym}}$ all vanish identically while $E(W_\theta) \ge -\log_2((1+\max(|\cos(\theta/2)|,|\sin(\theta/2)|))/2) > 0$ (at BB84 $\theta=\pi/2$: $2-\log_2(2+\sqrt{2}) = 0.228446696836\dots$ bits $\le E(\mathcal{N}_{\mathrm{BB84}})\le 1$); plus reset-channel $A\leftrightarrow B$ asymmetry ($J(\mathcal{N}\otimes\mathcal{R}_A)=J(\mathcal{N})-2\log_2 d_R$ vs $J(\mathcal{N}\otimes\mathcal{R}_B)=J(\mathcal{N})$) and $16\times 16$ unitary extension contrast ($J(U_{\mathrm{ext}})=2.6310871036$).
2. **Theorem 2 (`scripts/prove_theorem_2.py`, `data/results_t2.json`)** — Exact KAK/Cartan formula $J(U(c))=H(p(c))+H(q(c))-2$ for all $U\in U(4)$; zero-tolerance Weyl+Sylvester Arb Hessian + mean-value BnB proof that $\max_{U\in U(4)} J(U)/2 = h(\cos^2(\pi/8)) = 0.600876036693\dots$ uniquely at the Berkeley $B$ gate in $\mathcal{W}_+$; Haar-measure-zero proof of the zero-cost locus; exact Weyl Haar mean $\mathbb{E}_{\mathrm{Haar}(4)}[J(U)/2] = 0.555169029059$ (`gl36` vs `gl48` diff `4.441e-16`, MC $z=0.083$, `2.41x` above Cleve–May `CC/2 ≈ 0.230`); and evaluation of all 13 Cleve–May Fig. 2 gates (`Dagwood Bumstead` `7.26x`, $\sqrt{\mathrm{SWAP}}$ `1.83x`) plus the printed Appendix A Eq. (120) erratum matrix.
3. **Theorem 3 (`scripts/prove_theorem_3.py`, `data/results_t3.json`)** — Exact $J(\mathrm{CSWAP}) = 2 - \frac{5}{8}\log_2 5 = 0.548794940695\dots$; proof that $I(A:C)_{\rho(\Psi^+,|\phi\rangle)} \equiv \log_2 d$ for all pure $|\phi\rangle_{B'}$ and $0$ for $\phi=\pi$ on every perfect-tensor unitary (plus numerical corroboration for general $P_{AA'}$ at $d=3$); exact symbolic 4D active-subspace characteristic polynomial for Hasegawa–May Theorem 13's $U_d$ sequence ($J(U_{100})=0.0202464967$ vs $J_{\mathrm{sub}}(U_{100})=3.1699250014$, `156.6x` gain); and exact non-unitary `CC` failure examples.
4. **Theorem 4 (`scripts/prove_theorem_4.py`, `data/results_t4.json`)** — Monotonicity of $J_{\mathrm{sub}}$, 80-dps certified global depolarizing zero-crossings $p_J(U)$, local input-noise asymmetry on CNOT/CSWAP ($J_{\mathrm{sym}}$ gains `1.105843` bits on $\mathcal{D}_A\circ\mathrm{CSWAP}$), elementary $E=0$ channel classes (CC, one-sided input/output), and an exact SymPy-verified **7-protocol** zero-entanglement, at-most-one-way-round certificate (rev. 1 replacement for the withdrawn 9-protocol rev. 0 certificate whose 4 two-round terms had $J_{\mathrm{sym}}=1$) proving $p_E^*(\mathrm{CNOT}) \in [0.152563931935,\, 8/11 = 0.727272727273]$ with zero residual on the full $16\times 16$ Choi matrix.
5. **Primary-source audit (`scripts/audit_literature.py`, `data/audit_report.json`)** — Dynamic audit with zero hardcoded booleans: `11` `checked_by_calculation` (`5` flagged) and `7` `manual_reading_only` entries across `arXiv:2602.00255v4`, `arXiv:2611.23378v1`, `arXiv:2605.02840v4`, `arXiv:1210.4359`, and issues `#9200`/`#9256`.

## Reproduction

Requires Python 3.11+ with `sympy`, `python-flint`, `mpmath`, `numpy`, `scipy`, and `g++` (C++17). No PDFs, `.tex` sources, or third-party checkers are redistributed.

```bash
./verify.sh
```

To recompute all JSON datasets and C++17 outputs from scratch (without overwriting `manifest.json`):

```bash
python3 -B scripts/check_all.py --recompute --skip-manifest
```

Note: `python3 -O` and `PYTHONOPTIMIZE=1` are intentionally refused so assertions cannot be stripped.

## Files

- `proof.md` — complete self-contained proofs and certified tables.
- `scripts/common.py` — shared exact/80-dps Arb/`mpmath.iv` helpers and `-O` guard.
- `scripts/prove_theorem_{1,2,3,4}.py` — Theorems 1–4.
- `scripts/crosscheck.cpp` — independent zero-dependency ISO C++17 cross-check (`-std=c++17 -O2 -Wall -Wextra -Werror`).
- `scripts/audit_literature.py` — dynamic primary-source audit.
- `scripts/check_all.py` — master runner, Python vs C++17 agreement check, 26 adversarial tamper tests, and SHA-256 manifest verifier.
- `data/` — deterministic JSON outputs and C++17 output text.
- `trace/events.jsonl` — redacted `pc-trace/1` provenance log.
- `log.md` — chronological research and bug-catch log.
- `manifest.json` — SHA-256 digests of all repository files.

## License

Text and data: **CC BY 4.0**. Code: **Apache-2.0**.
