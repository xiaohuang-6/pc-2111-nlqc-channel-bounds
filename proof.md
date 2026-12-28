# PC-2111 — Complete Proofs & Derivations

> **Status & scope:** Strictly scoped **partial result** toward **PC-2111** (`PC-002111`, *Faithful lower bound on the shared entanglement cost of bipartite quantum channels*). We build on and remain strictly disjoint from both prior accepted full solutions addressing general channels:
> - **Q. Qian ([issue #9200](https://github.com/OpenRSI-Foundation/physics-commons/issues/9200)):** excludes faithful computable / lower-semicontinuous lower bounds for arbitrary-precision real Choi entries via a fixed qutrit-input affine family jumping from $E=0$ ($0\le\alpha<1$) to $E=1$ ebit ($\alpha=1$).
> - **X. Zhang & Z. Cui ([issue #9256](https://github.com/OpenRSI-Foundation/physics-commons/issues/9256)):** excludes uniform faithful algorithms even on exact rational Choi descriptions over variable finite dimensions via an $\mathrm{MIP}^* = \mathrm{RE}$ reduction ($E\ge 1/32$ vs $E=0$), explicitly noting that unitaries and restricted classes remain outside their negative theorem.

Our submission resolves **four open structural, quantitative, and restricted-class problems** directly posed by Cleve & May (`arXiv:2602.00255v4`), May (`arXiv:2605.02840v4`), and Hasegawa & May (`arXiv:2611.23378v1`), backed by exact `SymPy 1.14.0` proofs, 80-dps `python-flint` Arb and `mpmath.iv` interval certificates, an independent zero-dependency ISO C++17 cross-check (`-Wall -Wextra -Werror`), and a dynamic primary-source audit with rendered PDF errata verification.

---

## Definitions and Notation

All logarithms $\log_2$ are base $2$; $h(p) := -p\log_2 p - (1-p)\log_2(1-p)$ denotes the binary Shannon entropy and $H(p) := -\sum_i p_i \log_2 p_i$ the discrete Shannon entropy (with $0\log_2 0 := 0$). For a bipartite quantum channel $\mathcal{N}_{A'B'\to CD}$, its normalized Choi state is
$$\chi^{\mathcal{N}}_{ABCD} := (\mathcal{I}_{AB} \otimes \mathcal{N}_{A'B'\to CD})\!\left(|\Psi^+_{d_A}\rangle\langle\Psi^+_{d_A}|_{AA'} \otimes |\Psi^+_{d_B}\rangle\langle\Psi^+_{d_B}|_{BB'}\right).$$
Following Hasegawa & May (`arXiv:2611.23378v1`, Def. 8 & Def. 10), the exact one-round NLQC entanglement cost is $E(\mathcal{N}) := \min_{\Psi_{LR}} E_f(L:R)_{\Psi}$ over all resource states $\Psi_{LR}$ implementing $\mathcal{N}$ exactly with a single simultaneous round of quantum communication, and the **scrambling quantity** is
$$J(\mathcal{N}) := S(BC)_{\chi^{\mathcal{N}}} + S(BD)_{\chi^{\mathcal{N}}} - S(ABC)_{\chi^{\mathcal{N}}} - S(ABD)_{\chi^{\mathcal{N}}}.$$
Theorem 11 of `arXiv:2611.23378v1` proves $E(\mathcal{N}) \ge \frac{1}{2} J(\mathcal{N})$ for every channel $\mathcal{N}$. Define the **symmetrized scrambling quantity**
$$J_{\mathrm{sym}}(\mathcal{N}) := \max\!\left\{J(\mathcal{N}),\, J(\mathrm{SWAP}_{CD}\circ \mathcal{N}\circ \mathrm{SWAP}_{A'B'})\right\},$$
and the **subspace-/processing-optimized scrambling bound**
$$J_{\mathrm{sub}}(\mathcal{N}) := \sup_{\iota_A,\,\iota_B,\,\mathcal{E}_C,\,\mathcal{E}_D} J_{\mathrm{sym}}\!\left((\mathcal{E}_C\otimes\mathcal{E}_D)\circ \mathcal{N}\circ (\iota_A\otimes\iota_B)\right),$$
where $\iota_A:\tilde A'\to A'$, $\iota_B:\tilde B'\to B'$ are local isometries and $\mathcal{E}_C:C\to\tilde C$, $\mathcal{E}_D:D\to\tilde D$ are local CPTP maps.

---

## Theorem 1 — Non-Faithfulness of $J$, $J_{\mathrm{sym}}$, and $J_{\mathrm{opt,sym}}$ on Pure Bipartite Isometries, and Reset-Channel Asymmetry

**Statement.**
1. **(Pure-isometry counterexample family.)** For every $\theta \in (0,\pi)$, define the bipartite linear map $W_\theta : \mathbb{C}^2_{A'}\otimes \mathbb{C}^2_{B'} \to \mathbb{C}^4_C \otimes \mathbb{C}^4_D$ by
   $$W_\theta |a\rangle_{A'} |+\rangle_{B'} = |0,a\rangle_C |0,a\rangle_D, \qquad W_\theta \bigl(R_Y(\theta)|a\rangle\bigr)_{A'} |-\rangle_{B'} = |1,a\rangle_C |1,a\rangle_D \quad (a\in\{0,1\}),$$
   where $R_Y(\theta) = \begin{pmatrix}\cos(\theta/2) & -\sin(\theta/2) \\ \sin(\theta/2) & \cos(\theta/2)\end{pmatrix}$. Then:
   - (i) $W_\theta$ is an exact isometry ($W_\theta^\dagger W_\theta = I_4$), with a pure Choi state $\chi^{W_\theta}_{ABCD}$ and no environment or reset factor.
   - (ii) $J(W_\theta) = J_{\mathrm{sym}}(W_\theta) = 0$ identically for all $\theta \in \mathbb{R}$.
   - (iii) Even optimizing over arbitrary pure product inputs $\rho_{AA'}\otimes\sigma_{BB'}$ and arbitrary local post-processings $\mathcal{E}_C,\mathcal{E}_D$,
     $$J_{\mathrm{opt,sym}}(W_\theta) := \sup_{\rho_{AA'},\,\sigma_{BB'},\,\mathcal{E}_C,\,\mathcal{E}_D} \max\!\left\{I(A:B\mathcal{E}_C(C)) + I(A:B\mathcal{E}_D(D)) - 2S(A),\; (A,C)\leftrightarrow(B,D)\right\} = 0.$$
   - (iv) Yet for every $\theta\in(0,\pi)$, the exact NLQC entanglement cost satisfies
     $$E(W_\theta) \ge E(\mathcal{N}_\theta) \ge -\log_2\!\left(\frac{1 + \max(|\cos(\theta/2)|,|\sin(\theta/2)|)}{2}\right) > 0,$$
     where $\mathcal{N}_\theta(\cdot) := (\Delta_C\otimes\Delta_D)(W_\theta(\cdot)W_\theta^\dagger)$ is the classically dephased measurement channel. At $\theta=\pi/2$ ($W_{\mathrm{BB84}}$),
     $$2 - \log_2(2+\sqrt{2}) \le E(\mathcal{N}_{\mathrm{BB84}}) \le 1, \qquad E(W_{\mathrm{BB84}}) \ge 2 - \log_2(2+\sqrt{2}).$$
2. **(Reset-channel $A\leftrightarrow B$ asymmetry.)** For any bipartite channel $\mathcal{N}$ and any local replacement channel $\mathcal{R}(\rho) = \sigma$ with input dimension $d_R$ (output state $\sigma$ arbitrary),
   $$J(\mathcal{N}\otimes\mathcal{R}_{A''\to C''}) = J(\mathcal{N}) - 2\log_2 d_R, \qquad J(\mathcal{N}\otimes\mathcal{R}_{B''\to D''}) = J(\mathcal{N}),$$
   $$J_{\mathrm{sym}}(\mathcal{N}\otimes\mathcal{R}_{A''\to C''}) \ge J(\mathcal{N}), \qquad J_{\mathrm{sym}}(\mathcal{N}\otimes\mathcal{R}_{A''\to C''}\otimes\mathcal{R}_{B''\to D''}) = J_{\mathrm{sym}}(\mathcal{N}) - 2\log_2 d_R.$$

**Proof.**
*(1)(i)–(ii):* The four input states $\{|a\rangle|+\rangle,\, R_Y(\theta)|a\rangle|-\rangle\}_{a\in\{0,1\}}$ form an orthonormal basis of $\mathbb{C}^2\otimes\mathbb{C}^2$ and map to four orthonormal vectors $\{|c\rangle_C |c\rangle_D\}_{c=0}^3$, so $W_\theta^\dagger W_\theta = I_4$. Tracing out $D$ yields the exact block-diagonal state
$$\chi^{W_\theta}_{ABC} = \frac{1}{4}\sum_{c=0}^{3} |u_c\rangle\langle u_c|_A \otimes |v_c\rangle\langle v_c|_B \otimes |c\rangle\langle c|_C = \chi^{W_\theta}_{ABD},$$
with $(u_0,u_1,u_2,u_3) = (|0\rangle,|1\rangle,R_Y(\theta)|0\rangle,R_Y(\theta)|1\rangle)$ and $(v_0,v_1,v_2,v_3)=(|+\rangle,|+\rangle,|-\rangle,|-\rangle)$ (since all four basis vectors are real, complex conjugation drops out). Because $|c\rangle_C$ is orthonormal, $\chi^{W_\theta}_{ABC}$, $\chi^{W_\theta}_{ABD}$, $\chi^{W_\theta}_{BC}$, and $\chi^{W_\theta}_{AC}$ each consist of $4$ mutually orthogonal rank-$1$ eigenstates of weight $1/4$, so $S(BC)=S(BD)=S(AC)=S(AD)=S(ABC)=S(ABD)=2$. Hence $J(W_\theta) = 2+2-2-2 = 0$ and $J_{\mathrm{sym}}(W_\theta) = 0$. Verified symbolically in `scripts/prove_theorem_1.py` (`SymPy 1.14.0`).

*(1)(iii):* Since $C$ and $D$ are classical registers diagonal in $\{|c\rangle\}_{c=0}^3$, for any pure product input $\rho_{AA'}\otimes\sigma_{BB'}$ the joint output state $\omega_{ABC}$ is classical-quantum across $AB : C$, so $S(A|BC)_\omega \ge 0$ (and $S(A|BD)_\omega \ge 0$). By data processing under any local channels $\mathcal{E}_C,\mathcal{E}_D$,
$$I(A:B\mathcal{E}_C(C)) + I(A:B\mathcal{E}_D(D)) - 2S(A) \le I(A:BC) + I(A:BD) - 2S(A) = -S(A|BC) - S(A|BD) \le 0,$$
with equality achieved on product input $|0\rangle_{A'}|+\rangle_{B'}$ (giving $S(A)=0$). The symmetric argument holds for $(A,C)\leftrightarrow(B,D)$ because $S(B|AC)\ge 0$ and $S(B|AD)\ge 0$. Hence $J_{\mathrm{opt,sym}}(W_\theta) = 0$.

*(1)(iv):* Dephasing $C$ and $D$ is local, so $E(W_\theta) \ge E(\mathcal{N}_\theta)$. Suppose an exact NLQC protocol implements $\mathcal{N}_\theta$ with mixed resource state $\Psi_{LR} = \sum_i p_i |\psi_i\rangle\langle\psi_i|_{LR}$ achieving $E_f(L:R)_\Psi$. Because the winning probability $p_{\mathrm{suc}}(\mathcal{N}_\theta,\cdot)$ is affine in the resource state, bounded above by $1$, and equals $1$ on $\Psi_{LR}$, every $|\psi_i\rangle$ with $p_i>0$ satisfies $p_{\mathrm{suc}}(\mathcal{N}_\theta,|\psi_i\rangle) = 1$.

Now consider $m$ parallel copies $\mathcal{N}_\theta^{\otimes m}$ run using $|\psi_i\rangle^{\otimes m}$ ($p_{\mathrm{suc}} = 1$). Let $\mathcal{E}_m:L^{\otimes m}\to M_L$, $\mathcal{D}_m:M_L\to L^{\otimes m}$ be a Schumacher compression scheme with $\log_2 d_{M_L} \le m(S(L)_{\psi_i}+\eta)$ and trace-distance error $\frac{1}{2}\||\psi_i\rangle\langle\psi_i|^{\otimes m} - (\mathcal{D}_m\otimes\mathcal{I})(\Phi_m)\|_1 \le \epsilon_m \to 0$ as $m\to\infty$. Applying $\mathcal{D}_m$ locally on Alice's side yields an NLQC protocol using $\Phi_m$ on $M_L:R^{\otimes m}$ with success probability $\ge 1-\epsilon_m$.

By the measurement-NLQC to monogamy-of-entanglement reduction (`arXiv:2605.02840v4`, Ch. 11, Eq. (11.2.2)) and the robustness bound (Theorem 61, Eq. (11.3.19) with $\delta=0,\gamma=\epsilon_m$), using Tomamichel–Fehr–Kaniewski–Wehner (`arXiv:1210.4359`, *New J. Phys.* 15, 103002, 2013, Theorem 4) for two binary projective measurements with maximal overlap $c(\theta) = \max_{a,b}|\langle a|R_Y(\theta)|b\rangle|^2 = \max(\cos^2(\theta/2),\sin^2(\theta/2))$ and $\beta(\theta) := (1 + \sqrt{c(\theta)})/2$, every separable state $\sigma$ satisfies $p_{\mathrm{suc}}(\mathcal{N}_\theta^{\otimes m},\sigma) \le \beta(\theta)^m$, hence
$$r(\Phi_m) := \log_2(1 + R(\Phi_m)) \ge -m\log_2\beta(\theta) + \log_2(1-\epsilon_m).$$

We bound $r(\Phi_m) \le \log_2 d_{M_L}$ self-containedly via the Vidal–Tarrach identity: for any pure state $|\alpha\rangle = \sum_{j=1}^r a_j |j,j\rangle$ ($a_j\ge 0$, $\sum_j a_j^2 = 1$, $r\le d_{M_L}$), averaging product vectors $|\theta\rangle = \sum_j \sqrt{a_j}\omega^{\theta_j}|j\rangle$ and $|\theta^*\rangle = \sum_j \sqrt{a_j}\omega^{-\theta_j}|j\rangle$ ($\omega = e^{2\pi i/3}$) uniformly over $\theta \in \mathbb{Z}_3^r$ yields
$$\mathbb{E}_{\theta\in\mathbb{Z}_3^r}\bigl[|\theta\rangle\langle\theta| \otimes |\theta^*\rangle\langle\theta^*|\bigr] = |\alpha\rangle\langle\alpha| + \sum_{j\neq\ell} a_j a_\ell |j,\ell\rangle\langle j,\ell|,$$
because $\mathbb{E}[\omega^{\theta_j-\theta_\ell-\theta_{j'}+\theta_{\ell'}}] = 1$ iff $\{j,\ell'\}=\{\ell,j'\}$ as multisets (verified symbolically for $r=2,3$). The right-hand side is an unnormalized separable operator of trace $S^2 := (\sum_{j=1}^r a_j)^2 \le r \le d_{M_L}$ (Cauchy–Schwarz). Padding with $(d_{M_L}-S^2)\sigma_{\mathrm{VT}}$ (where $\sigma_{\mathrm{VT}}$ is the normalized diagonal separable state $\propto \sum_{j\neq\ell} a_j a_\ell |j,\ell\rangle\langle j,\ell|$) gives $|\alpha\rangle\langle\alpha| + (d_{M_L}-1)\sigma_{\mathrm{VT}} \in d_{M_L}\mathcal{S}$. Averaging over any pure decomposition $\Phi_m = \sum_k q_k |\alpha_k\rangle\langle\alpha_k|$ yields $1 + R(\Phi_m) \le d_{M_L}$, so $r(\Phi_m) \le \log_2 d_{M_L}$.

Combining the bounds, dividing by $m$, and sending $m\to\infty$ then $\eta\to 0$ yields $S(L)_{\psi_i} \ge -\log_2\beta(\theta)$ for every $i$, and therefore $E_f(L:R)_\Psi \ge -\log_2\beta(\theta)$. At $\theta = \pi/2$, $\beta(\pi/2) = \cos^2(\pi/8) = (2+\sqrt{2})/4$, giving $E(W_{\mathrm{BB84}}) \ge 2 - \log_2(2+\sqrt{2})$.

For the upper bound $E(\mathcal{N}_{\mathrm{BB84}}) \le 1$: Alice and Bob share one Bell pair $|\Psi^+\rangle_{LR}$. Alice measures $(A',L)$ in the Bell basis, obtaining $(x,z)\in\{0,1\}^2$ (collapsing $R$ to $X^x Z^z \rho_{A'} Z^z X^x$), and sends $(x,z)$ to Bob. Bob measures $B'$ in the $X$ basis (getting $\theta$), measures $R$ in basis $\theta$ (getting $r$), and sends $(\theta,r)$ to Alice. Both compute $a = r \oplus (x\text{ if }\theta=0\text{ else }z)$ and output $|\theta,a\rangle$. Exactness on arbitrary qubit density matrices $\rho_{A'}$ is verified symbolically in `scripts/prove_theorem_1.py`.

*(2):* For $\chi^{\mathcal{N}\otimes\mathcal{R}_{A''\to C''}} = \chi^{\mathcal{N}}\otimes\pi_{A''}\otimes\sigma_{C''}$, additivity of von Neumann entropy gives:
- $S(BC) = S(B_1C_1)+S(\sigma)$, $S(BD) = S(B_1D_1)$,
- $S(ABC) = S(A_1B_1C_1)+\log_2 d_R + S(\sigma)$, $S(ABD) = S(A_1B_1D_1)+\log_2 d_R$,
so $J = J(\mathcal{N}) - 2\log_2 d_R$. For $\mathcal{R}_{B''\to D''}$, both $\log_2 d_R$ and $S(\sigma)$ cancel identically, giving $J(\mathcal{N}\otimes\mathcal{R}_{B''\to D''}) = J(\mathcal{N})$. Swapping $(A',C)\leftrightarrow(B',D)$ exchanges the two cases, so $J_{\mathrm{sym}}$ rescues one-sided resets but still drops by $2\log_2 d_R$ under $\mathcal{R}_{A''\to C''}\otimes\mathcal{R}_{B''\to D''}$. $\blacksquare$

*Contrast with unitaries:* Completing $W_{\mathrm{BB84}}$ (a $16\times 4$ matrix) via exact rational Gram–Schmidt to a $16\times 16$ unitary $U_{\mathrm{ext}}$ restores strictly positive $J(U_{\mathrm{ext}}) > 0$ (value recorded in `data/results_t1.json`), illustrating why Theorem 7 of `arXiv:2611.23378v1` fails strictly upon passing from unitaries to pure isometries.

---

## Theorem 2 — Exact KAK/Cartan Theory of $J(U)$ on $U(4)$, Global Maximum, Haar-Measure-Zero Zero-Cost Set, and Cleve–May Fig. 2 Audit

**Statement.** Let $U \in U(4)$ have canonical Cartan decomposition $U = (k_1\otimes k_2)\exp\!\bigl(i(c_1 X\otimes X + c_2 Y\otimes Y + c_3 Z\otimes Z)\bigr)(k_3\otimes k_4)$ with $(c_1,c_2,c_3)$ in the Weyl alcove $\mathcal{W} = \{0\le |c_3|\le c_2\le c_1\le \pi/4\}$. Define
$$p_0(c) := \cos^2 c_1\cos^2 c_2\cos^2 c_3 + \sin^2 c_1\sin^2 c_2\sin^2 c_3,$$
and $p_1,p_2,p_3$ by replacing two cosines with sines in pairs (equivalently, swapping $\cos c_k \leftrightarrow \sin c_k$ for one index $k\in\{1,2,3\}$). Then:
1. **(Exact closed form.)** The Choi marginals $\chi^U_{AC}$ and $\chi^U_{AD}$ are Bell-diagonal (up to local unitaries) with spectra $p(c)$ and $q(c) := p(c_1-\pi/4,\, c_2-\pi/4,\, c_3-\pi/4)$ respectively, so
   $$J(U) = H(p(c)) + H(q(c)) - 2, \qquad J(c_1,c_2,-c_3) = J(c_1,c_2,c_3).$$
2. **(Global maximum on $U(4)$.)** Over all $U\in U(4)$, $\max_{U\in U(4)} J(U)/2 = h(\cos^2(\pi/8))$, attained uniquely in the symmetry-reduced alcove $\mathcal{W}_+ = \{0\le c_3\le c_2\le c_1\le \pi/4\}$ at the Berkeley $B$ gate $(c_1,c_2,c_3) = (\pi/4,\pi/8,0)$ (certified via interval branch-and-bound in `flint.arb` over $\mathcal{W}_+$).
3. **(Zero-cost Haar measure zero.)** By Theorem 7 of `arXiv:2611.23378v1`, $E(U)=0 \iff J(U)=0 \iff U$ is locally $I$ or $\mathrm{SWAP}$, corresponding in $\mathcal{W}$ solely to the three vertices $(0,0,0)$ and $(\pi/4,\pi/4,\pm\pi/4)$ — a codimension-$3$ subset of $SU(4)$ of Haar measure strictly $0$ (proving the conjecture of Cleve & May `arXiv:2602.00255v4`, p. 15).
4. **(Exact Weyl Haar integral.)** Using the Cartan–Weyl Jacobian $w(c) = \prod_{1\le j<k\le 3}\sin(2(c_j-c_k))\sin(2(c_j+c_k))$ (verified symbolically from the restricted root system $\mathrm{ad}_H^2$ on $\mathfrak{k}\oplus\mathfrak{p}$), $\mathbb{E}_{U\sim\mathrm{Haar}(4)}[J(U)/2]$ is evaluated by 3D Gauss–Legendre quadrature ($n=24,36,48$) and cross-checked against both direct Haar $U(4)$ sampling and ISO C++17.

*Proof & numerical outputs:* Exact symbolic Pauli expansion $U = u_0 II + u_1 XX + u_2 YY + u_3 ZZ$, exact Bell-basis diagonalization of $\chi_{AC}$ and $\chi_{AD}$, $c_3\mapsto -c_3$ invariance, `flint.arb` sound interval branch-and-bound (using concavity of $-t\log_2 t$ with peak at $t=1/e$ to handle zero-eigenvalue endpoints soundly), root-system normalization, and evaluation of all 13 Cleve–May Fig. 2 gates plus the printed Appendix A Eq. (120) erratum matrix are in `scripts/prove_theorem_2.py` and `data/results_t2.json`.

---

## Theorem 3 — Exact Hasegawa–May (2026) Benchmarks, Perfect-Tensor Controllable Correlation, and Theorem 13 $U_d$ Sequence

1. **Exact $J(\mathrm{CSWAP})$:** From exact SymPy eigenvalues $\mathrm{spec}(\chi_{BC}) = \{1/2,\, (1/8)^{\times 4},\, 0^{\times 3}\}$ and $\mathrm{spec}(\chi_{BD}) = \{5/8,\, (1/8)^{\times 3},\, 0^{\times 12}\}$ with $S(ABC)=2$, $S(ABD)=1$,
   $$J(\mathrm{CSWAP}) = 2 - \frac{5}{8}\log_2 5.$$
2. **Perfect-tensor controllable correlation (`arXiv:2611.23378v1`, Sec. 5):** For *any* perfect-tensor unitary $U$ on $\mathbb{C}^d\otimes\mathbb{C}^d$ (all 6 two-party Choi marginals maximally mixed), fixing $P_{AA'} = \Psi^+_{AA'}$ yields:
   - $I(A:C)_{(I_A\otimes U)(|\Psi^+\rangle\otimes|\phi\rangle)} = S(A)+S(C)-S(D) = \log_2 d + \log_2 d - \log_2 d = \log_2 d$ **constantly for every pure $|\phi\rangle_{B'}$** (since $\chi^U_{BC}=\pi_B\otimes\pi_C$ and $\chi^U_{BD}=\pi_B\otimes\pi_D$ imply $\rho_C=\pi_C$, $\rho_D=\pi_D$).
   - $I(A:C) = 0$ for $\phi_2 = \pi_{B'}$ (since $\chi^U_{AC}=\pi_A\otimes\pi_C$).
   Hence $\mathrm{CC}^{\mathrm{opt}}(U_{\mathrm{perfect}}, d) \ge \log_2 d$ (and for $d=3$, we also verify Weyl covariance, complementary self-equivalence $\mathcal{E}_\phi^c = \mathcal{E}_{R\phi}$ with $R|j\rangle = |-j\bmod d\rangle$, and confirm numerically across $40$ BFGS restarts and $30$ random mixed $P_{AA'}$ states that no state exceeds $\log_2 3$). *Scope note:* we do **not** claim an unconditional analytical proof of the upper bound $\mathrm{CC}^{\mathrm{opt}}(U_{\mathrm{perfect}}, 3) \le \log_2 3$ over arbitrary non-maximally-entangled $P_{AA'}$.
3. **Closed-form $J(U_d)$ vs $J_{\mathrm{sub}}(U_d)$ (`arXiv:2611.23378v1`, Theorem 13):** For $U_d$ acting as $U_S|i,j\rangle = |i+j,i-j\rangle\bmod d_S$ on $d_S\times d_S$ (odd $d_S\ge 3$) and identity elsewhere ($d\ge d_S$), grouping $|\chi^{U_d}\rangle$ by $(b,d)$ yields $\chi^{U_d}_{AD} = I_{d^2}/d^2$ ($S(AD)=2\log_2 d$) and
   $$d^2\rho_{AC} = I_{S\times S} + (d-d_S)|f_1\rangle\langle f_1| + |w_R\rangle\langle f_2| + |f_2\rangle\langle w_R| + d_S|w_R\rangle\langle w_R|,$$
   where $|f_1\rangle = \sum_{a=0}^{d-1}|a,a\rangle$, $|f_2\rangle = \sum_{a=0}^{d_S-1}|a,0\rangle$, and $|w_R\rangle = \sum_{a=d_S}^{d-1}|a,a\rangle$. On the orthonormal $4\mathrm{D}$ active subspace $\{|0,0\rangle,\, \sum_{a=1}^{d_S-1}|a,a\rangle/\sqrt{d_S-1},\, \sum_{a=1}^{d_S-1}|a,0\rangle/\sqrt{d_S-1},\, |w_R\rangle/\sqrt{d-d_S}\}$, SymPy confirms the exact characteristic polynomial
   $$\det(\lambda I_4 - M_4) = \lambda(\lambda - 1)\Bigl(\lambda^2 - (d^2 - d_S^2 + 2)\lambda + \bigl(d_S(d-d_S)+1\bigr)^2\Bigr)$$
   for all symbolic $d, d_S$. Combining with the orthogonal complement inside $S\times S$ gives $\mathrm{spec}(\chi^{U_d}_{AC}) = \{e_+,\, e_-,\, (1/d^2)^{\times(d_S^2-2)}\}$ with $d^2(e_+ + e_-) = d^2 - d_S^2 + 2$ and $d^4 e_+ e_- = (d_S(d-d_S)+1)^2$. Thus $J(U_d) = H(\mathrm{spec}(\chi^{U_d}_{AC})) = O(d^{-2}\log d) \to 0$, whereas restricting via local isometries $\iota_A = \iota_B : \mathbb{C}^{d_S}\hookrightarrow\mathbb{C}^d$ yields $J_{\mathrm{sub}}(U_d) = 2\log_2 d_S$, certifying $E(U_d) \ge \log_2 d_S$ uniformly for all $d\ge d_S$.
4. **Non-unitary failure of $\mathrm{CC}$ (`arXiv:2602.00255v4`, Sec. 5):** Verified symbolically on full density matrices that $\mathcal{N} = \mathrm{tr}_D\circ\mathrm{CNOT}_{B\to A}$ gives $\mathrm{CC} = 2 - 1 = 1$ (since $\rho^1_{AC}=\Psi^+$, $\rho^2_{AC} = (\Psi^+ + \Phi^+)/2$) and $\mathcal{N} = \mathrm{tr}_D\circ\mathrm{CSWAP}$ gives $\mathrm{CC} = 2 - 0 = 2$, while both satisfy $E(\mathcal{N})=0$.

---

## Theorem 4 — Subspace-Restricted Bound $J_{\mathrm{sub}}$, Depolarizing Threshold Brackets, and Exact Zero-Cost CNOT Certificate

1. **Monotonicity:** Because applying local isometries $\iota_A,\iota_B$ before round 1 and local CPTP maps $\mathcal{E}_C,\mathcal{E}_D$ after round 2 consumes zero entanglement, any NLQC for $\mathcal{N}$ yields one for $(\mathcal{E}_C\otimes\mathcal{E}_D)\circ\mathcal{N}\circ(\iota_A\otimes\iota_B)$ with identical resource state, so $E(\mathcal{N}) \ge \frac{1}{2}J_{\mathrm{sub}}(\mathcal{N})$. On $\mathcal{U}_{\mathrm{perfect}}\otimes\mathcal{R}_A\otimes\mathcal{R}_B$ (where both $J$ and $J_{\mathrm{sym}}$ drop by $2\log_2 d_R$), choosing $\iota_A = I\otimes|0\rangle$, $\iota_B = I\otimes|0\rangle$, $\mathcal{E}_C=\mathrm{tr}_{C''}$, $\mathcal{E}_D=\mathrm{tr}_{D''}$ recovers the full $J_{\mathrm{sub}} = 2\log_2 3$.
2. **Global depolarizing channels $\mathcal{N}_p(U) = (1-p)\mathcal{U} + p\mathcal{D}_\pi$ ($d_A=d_B=d$):** By Choi-state purity of $U$, $\mathrm{spec}(\chi^U_{BC}) = \mathrm{spec}(\chi^U_{AD}) = q$, $\mathrm{spec}(\chi^U_{BD}) = \mathrm{spec}(\chi^U_{AC}) = p$, and $\mathrm{spec}(\chi^U_{ABC}) = \mathrm{spec}(\chi^U_{ABD}) = \{(1/d)^{\times d}, 0^{\times(d^3-d)}\}$. Mixing with $p I/d^4$ yields the exact closed form
   $$J(\mathcal{N}_p(U)) = H((1-p)p + p u_{d^2}) + H((1-p)q + p u_{d^2}) - 2H\!\left(\left[\tfrac{1-p}{d}+\tfrac{p}{d^3}\right]^{\times d},\, \left[\tfrac{p}{d^3}\right]^{\times(d^3-d)}\right),$$
   yielding 80-dps certified zero-crossings $p_J(U)$ for `CNOT`, `iSWAP`, `Berkeley B`, `sqrtSWAP`, and `U_perfect(d=3)`, alongside explicit local input-noise asymmetry $J(\mathcal{D}_A\circ U) \neq J(\mathcal{D}_B\circ U)$.
3. **Exact rational zero-cost certificate for depolarized CNOT ($p_0 = 8/11$; revision-1 replacement).**
   *Withdrawal of rev. 0:* In the initial submission, four of the nine terms (`sendA_CNOT_measC_X`, `sendA_CNOT_measC_Y`, `sendB_CNOT_measD_Y`, `sendB_CNOT_measD_Z`) required a second communication round to return the measurement outcome, and each resulting channel satisfies $J_{\mathrm{sym}} = 1$ (proved symbolically via exact `SymPy` eigenvalues in `scripts/prove_theorem_4.py`: `sendA_CNOT_measC_X/Y` have $J=0, J_{\mathrm{swap}}=1$; `sendB_CNOT_measD_Y/Z` have $J=1, J_{\mathrm{swap}}=0$), so by Hasegawa–May Theorem 11 each costs at least $1/2$ ebit. All four are **withdrawn**.

   *Valid 7-protocol replacement (0-round local / 1-way, 0 ebits):* Let $\mathcal{T}(\mathcal{E})(\rho) := \frac{1}{16}\sum_{j=0}^{15} Q_j\,\mathcal{E}(P_j \rho P_j)\,Q_j$, where $P_j\in\{I,X,Y,Z\}^{\otimes 2}$ and $Q_j := \mathrm{CNOT}\,P_j\,\mathrm{CNOT}$. Because CNOT is Clifford, every $(P_j,Q_j)$ is a pair of *local* tensor-product Paulis (up to global sign $\pm 1$, which cancels in conjugation). Using only classical shared randomness $\Psi_{LR} = \sum_{m=1}^{7}\sum_{j=0}^{15}\frac{w_m}{16}|m,j\rangle\langle m,j|_L\otimes |m,j\rangle\langle m,j|_R$ ($E_f(L:R)_\Psi = 0$), Alice and Bob apply pre-round local Paulis $P_j$, execute protocol $\mathcal{E}_m$ below (at most **one one-way round** of classical or quantum communication — not even bidirectional communication — and **zero** shared entanglement), and apply post-round local Paulis $Q_j$. Writing $R_X(\pi/2) = (I - iX)/\sqrt{2}$, $S = \mathrm{diag}(1,i)$, $S^\dagger = \mathrm{diag}(1,-i)$, $|+\rangle = (|0\rangle+|1\rangle)/\sqrt{2}$, $|+i\rangle = (|0\rangle+i|1\rangle)/\sqrt{2}$ (and $|\pm\rangle,|\pm i\rangle$ for the $X,Y$ eigenbases):

   | $m$ | Protocol | $w_m$ | Comm. (1-way / local) | Kraus operators $\{K_k\}$ ($CD \leftarrow A'B'$) | $(J, J_{\mathrm{sw}}, J_{\mathrm{sym}})$ | Twirled PTM `$+1$` set (other entries `0`) |
   |---:|---|---:|---|---|---|
   | 1 | `local_S_otimes_Rx_pi2` | $1/11$ | $0$ comm (local) | $S \otimes R_X(\pi/2)$ | $(0,0,0)$ | `II, IX, XY, XZ, YY, YZ, ZI, ZX` |
   | 2 | `A2B_measZ_ctrlX` | $1/11$ | $1$ cbit $A\to B$ | $|0\rangle\langle 0|\otimes I,\; |1\rangle\langle 1|\otimes X$ | $(0,0,0)$ | `II, IX, IY, IZ, ZI, ZX, ZY, ZZ` |
   | 3 | `B2A_measX_ctrlZ` | $1/11$ | $1$ cbit $B\to A$ | $I\otimes |+\rangle\langle +|,\; Z\otimes |-\rangle\langle -|$ | $(0,0,0)$ | `II, IX, XI, XX, YI, YX, ZI, ZX` |
   | 4 | `oneway_A2B_prepYp_measBY_ctrlXSH` | $2/11$ | $1$ qubit $A\to B$ | $(|+i\rangle\langle +i|\otimes SH)\,\mathrm{SWAP},\; (|+i\rangle\langle -i|\otimes XSH)\,\mathrm{SWAP}$ | $(0,-1,0)$ | `II, XY, YI, ZY` |
   | 5 | `oneway_A2B_prepXp_measBZ_ctrlX` | $2/11$ | $1$ qubit $A\to B$ | $(|+\rangle\langle 0|\otimes I)\,\mathrm{SWAP},\; (|+\rangle\langle 1|\otimes X)\,\mathrm{SWAP}$ | $(0,-1,0)$ | `II, XI, YZ, ZZ` |
   | 6 | `oneway_B2A_prepYp_measAX_ctrlZRx` | $2/11$ | $1$ qubit $B\to A$ | $(R_X(\pi/2)\otimes |+i\rangle\langle +|)\,\mathrm{SWAP},\; (ZR_X(\pi/2)\otimes |+i\rangle\langle -|)\,\mathrm{SWAP}$ | $(-1,0,0)$ | `II, IY, XX, XZ` |
   | 7 | `oneway_B2A_prep0_measAY_ctrlS_Sdag` | $2/11$ | $1$ qubit $B\to A$ | $(S\otimes |0\rangle\langle +i|)\,\mathrm{SWAP},\; (S^\dagger\otimes |0\rangle\langle -i|)\,\mathrm{SWAP}$ | $(-1,0,0)$ | `II, IZ, YX, YY` |

   Operational realization of each branch (zero entanglement, $\le 1$ one-way round):
   - $m=1$: Alice applies $S$ to $A'$, Bob applies $R_X(\pi/2)$ to $B'$ (no communication).
   - $m=2$: Alice measures $A'$ in $Z$ (outcome $a$), keeps $|a\rangle_C$, sends classical bit $a$ to Bob; Bob applies $X^a$ to $B'$ and outputs $D$.
   - $m=3$: Bob measures $B'$ in $X$ (outcome $b$), keeps $|(-1)^b_X\rangle_D$, sends classical bit $b$ to Alice; Alice applies $Z^b$ to $A'$ and outputs $C$.
   - $m=4,5$: Alice prepares the **fixed** state $|+i\rangle_C$ ($m=4$) or $|+\rangle_C$ ($m=5$) and sends qubit $A'$ to Bob (nothing is sent from Bob to Alice); Bob measures $B'$ in $Y$ ($m=4$) or $Z$ ($m=5$), applies $X^b SH$ ($m=4$) or $X^b$ ($m=5$) to $A'$, and outputs $D$.
   - $m=6,7$: Bob prepares the **fixed** state $|+i\rangle_D$ ($m=6$) or $|0\rangle_D$ ($m=7$) and sends qubit $B'$ to Alice (nothing is sent from Alice to Bob); Alice measures $A'$ in $X$ ($m=6$) or $Y$ ($m=7$), applies $Z^a R_X(\pi/2)$ ($m=6$) or $S^{1-2a}$ ($m=7$) to $B'$, and outputs $C$.

   Weights sum to $(1+1+1+2+2+2+2)/11 = 1$. On the twirled PTM diagonal, `II` receives $11/11 = 1$, `{IX, ZI, ZX}` each receive $(1+1+1)/11 = 3/11$, `{IY, IZ, ZY, ZZ}` each receive $(1+2)/11 = 3/11$, `{XI, XX, YI, YX}` each receive $(1+2)/11 = 3/11$, and `{XY, XZ, YY, YZ}` each receive $(1+2)/11 = 3/11$. Exact `SymPy` checks confirm CPTP completeness, exact local/one-way Choi factorization ($\chi_{ABCD}=\chi_{AC}\otimes\chi_{BD}$ for $m=1$; $\chi_{ABC}=\chi_{AC}\otimes\pi_B$ and $Z$-classical $\chi_C$ for $m=2$; $\chi_{ABD}=\pi_A\otimes\chi_{BD}$ and $X$-classical $\chi_D$ for $m=3$; $\chi_{ABCD}=|v\rangle\langle v|_C\otimes\chi_{ABD}$ for $m=4,5$; $\chi_{ABCD}=|w\rangle\langle w|_D\otimes\chi_{ABC}$ for $m=6,7$), $J_{\mathrm{sym}}(\mathcal{E}_m)=0$ for all $m=1,\dots,7$, and
   $$\sum_{m=1}^{7} w_m \chi^{\mathcal{T}(\mathcal{E}_m)} = \frac{3}{11}\,\chi^{\mathrm{CNOT}} + \frac{8}{11}\,\frac{I_{16}}{16}$$
   **identically on the full $16\times 16$ Choi matrix** (exact `SymPy` residual `0`; independently checked in ISO C++17). By convexity of zero-cost protocols (mixing with $\mathcal{D}_\pi$), $E(\mathcal{N}_p(\mathrm{CNOT})) = 0$ for all $p \ge 8/11$, bracketing the true zero-cost threshold $p_E^*(\mathrm{CNOT}) \in [p_J(\mathrm{CNOT}),\, 8/11]$.
4. **Elementary zero-cost classes:** Classical-to-classical (CC) bipartite channels (including the PR box, verified explicitly with 1 bit of shared classical randomness), one-sided-input channels ($d_{A'}=1$ or $d_{B'}=1$), and one-sided-output channels ($d_C=1$ or $d_D=1$) all satisfy $E(\mathcal{N})=0$.

---

## Certified Numerical Results

All values below are copied verbatim from Slurm job `64092664` (`-A m5446 -C cpu -q shared -c 2 --mem=1905M`, `00:00:38`, `COMPLETED`; T1–T3 byte-identical to initial job `64057017`) outputs in `data/results_t1.json`–`results_t4.json`, `data/audit_report.json`, and `data/crosscheck_cpp.txt` (ISO C++17, `g++ -std=c++17 -O2 -Wall -Wextra -Werror`, zero warnings, `29` output lines).

### Theorem 1 — $W_\theta$ Isometry Family & Reset Asymmetry

- $J(W_\theta) = J_{\mathrm{sym}}(W_\theta) = J_{\mathrm{opt,sym}}(W_\theta) = 0$ identically (SymPy exact; C++17 `T1_W_BB84_iso_err=0.000000000000`, `T1_J_W_BB84=0.000000000000`, `T1_J_sym_W_BB84=0.000000000000`).
- $16\times 16$ Gram–Schmidt unitary extension: $J(U_{\mathrm{ext}}) = 2.63108710357654822696864$ bits ($S(AC)=2.967332873324$, $S(AD)=3.663754230253$).
- TFKW Theorem 4 + Vidal–Tarrach + Schumacher lower bounds (`arb` rad $\le 4.381\times 10^{-81}$, `mpmath.iv` width $\le 4.744\times 10^{-81}$):

| $\theta$ | $\sqrt{c(\theta)}$ | $\beta(\theta)$ | $E_{\mathrm{LB}}(W_\theta)$ (bits) |
|---|---|---|---|
| $\pi/6, 5\pi/6$ | `0.965925826289` | `0.982962913145` | `0.024791109686524929` |
| $\pi/4, 3\pi/4$ | `0.923879532511` | `0.961939766256` | `0.055981535242246704` |
| $\pi/3, 2\pi/3$ | `0.866025403784` | `0.933012701892` | `0.100031373047008302` |
| $\pi/2$ (`BB84`) | `0.707106781187` | `0.853553390593` | `0.228446696836388027` ($= 2-\log_2(2+\sqrt{2})$) |

- Reset asymmetry on $U_{\mathrm{perfect}}(d=3)$ ($J = 3.169925001442312362907478$):
  - $d_R = 2$: $J(\cdot\otimes\mathcal{R}_A) = 1.169925001442$, $J(\cdot\otimes\mathcal{R}_B) = J_{\mathrm{sym}}(\cdot\otimes\mathcal{R}_A) = 3.169925001442$, $J_{\mathrm{sym}}(\cdot\otimes\mathcal{R}_A\otimes\mathcal{R}_B) = 1.169925001442$.
  - $d_R = 3$: $J(\cdot\otimes\mathcal{R}_A) = 0$, $J(\cdot\otimes\mathcal{R}_B) = J_{\mathrm{sym}}(\cdot\otimes\mathcal{R}_A) = 3.169925001442$, $J_{\mathrm{sym}}(\cdot\otimes\mathcal{R}_A\otimes\mathcal{R}_B) = 0$.
  - $d_R = 4$: $J(\cdot\otimes\mathcal{R}_A) = -0.830074998558$, $J(\cdot\otimes\mathcal{R}_B) = J_{\mathrm{sym}}(\cdot\otimes\mathcal{R}_A) = 3.169925001442$, $J_{\mathrm{sym}}(\cdot\otimes\mathcal{R}_A\otimes\mathcal{R}_B) = -0.830074998558$.

### Theorem 2 — Two-Qubit Cartan Theory, Global Max, Haar Mean & Cleve–May Fig. 2 Audit

- **Zero-tolerance global maximum over $U(4)$:** $\max_{U\in U(4)} J(U)/2 = h(\cos^2(\pi/8)) = 0.600876036692856100842027043860$ (`arb` rad `2.306e-80`, `mpmath.iv` width `2.214e-80`), attained uniquely in $\mathcal{W}_+$ at the Berkeley $B$ gate $(\pi/4,\pi/8,0)$: SymPy $\nabla(J/2)|_B = (0,0,0)$, `4284` adaptive Weyl+Sylvester Arb Hessian boxes on $B_{0.05}$ certifying $\lambda_{\max}(\nabla^2(J/2)) \le -0.020178 < 0$, and `5127` mean-value centered-form Arb BnB boxes certifying drop $\ge 4\times 10^{-4}$ everywhere on $\mathcal{W}_+\setminus B_{0.05}$.
- **Exact Weyl Haar integral:** Normalization $\int_{\mathcal{W}_+} w(c)\,dc = \pi/768 = 0.0040906154343617$; 3D Gauss–Legendre yields $\mathbb{E}_{\mathrm{Haar}(4)}[J(U)/2] = 0.555169029059$ (`gl36` vs `gl48` diff `4.441e-16`; 4000-sample Haar MC `0.555228 ± 0.000703`, $z = 0.083$; C++17 `0.555169029059`), exceeding Cleve–May Fig. 4 $\mathbb{E}[\mathrm{CC}/2] \approx 0.230$ by `+0.325169` bits (`2.41x`).
- **All 13 gates in `arXiv:2602.00255v4` Fig. 2 + Appendix A Eq. (120) printed erratum matrix:**

| Gate | Cartan $/ \pi$ | Exact $J(U)/2$ (bits) | Pub. CE | Pub. CC/2 | $J/2$ vs CC/2 |
|---|---|---:|---:|---:|---:|
| CNOT | `(1/4, 0, 0)` | `0.500000000000` | `1.0` | `0.5` | `1.000x` |
| DCNOT | `(1/4, 1/4, 0)` | `0.500000000000` | `0.0` | `0.5` | `1.000x` |
| Berkeley $B$ | `(1/4, 1/8, 0)` | `0.600876036693` | `0.601` | `0.5` | `1.202x` |
| $\mathrm{RXX}(\pi/2) = e^{-i\frac{\pi}{4}XX}$ | `(1/4, 0, 0)` | `0.500000000000` | `1.0` | `0.5` | `1.000x` |
| Eq. (120) printed matrix ($\mathrm{RXX}(\pi/4)$) | `(1/8, 0, 0)` | `0.300438018346` | — | — | erratum |
| iSWAP | `(1/4, 1/4, 0)` | `0.500000000000` | `0.0` | `0.5` | `1.000x` |
| $\sqrt{\mathrm{SWAP}}$ | `(1/8, 1/8, 1/8)` | `0.548794940695` | `0.0` | `0.30` | `1.829x` |
| Sycamore | `(1/4, 1/4, 1/24)` | `0.475562199111` | `0.0` | `0.48` | `0.991x` |
| Magic | `(1/4, 1/4, 0)` | `0.500000000000` | `0.0` | `0.5` | `1.000x` |
| Dagwood Bumstead | `(3/16, 3/16, 0)` | `0.580538034371` | `0.0` | `0.08` | `7.257x` |
| CS | `(1/8, 0, 0)` | `0.300438018346` | `0.0` | `0.30` | `1.001x` |
| CT | `(1/16, 0, 0)` | `0.116663314325` | `0.0` | `0.12` | `0.972x` |
| ECR | `(1/4, 0, 0)` | `0.500000000000` | `0.0` | `0.5` | `1.000x` |
| CSX | `(1/8, 0, 0)` | `0.300438018346` | `0.0` | `0.30` | `1.001x` |

### Theorem 3 — Hasegawa–May (2026) Benchmarks & $U_d$ Sequence

- $J(\mathrm{CSWAP}) = 2 - \frac{5}{8}\log_2 5 = 0.548794940695398532581050356569$ bits (`arb` rad `2.624e-80`, `mpmath.iv` width `2.952e-80`; matches printed `≈ 0.55` to `0.001205`).
- $U_{\mathrm{perfect}}(d=3)$: $J = 2\log_2 3 = 3.16992500144231236290747788790$, $\log_2 3 = 1.58496250072115618145373894395$; `40`-start BFGS max over pure $P_{AA'},\phi_1$ = `1.584962500717`; `30` random mixed $P_{AA'}$ max = `0.593796076853`.
- Theorem 13 $U_d$ sequence ($d_S = 3$): $J(U_3) = 3.169925001442$, $J(U_4) = 2.690996806239$, $J(U_5) = 2.140076835668$, $J(U_6) = 1.722802647432$, $J(U_{10}) = 0.865115416273$, $J(U_{20}) = 0.303082752043$, $J(U_{50}) = 0.067135660341$, $J(U_{100}) = 0.020246496693$, while $J_{\mathrm{sub}}(U_d) = 3.169925001442$ (`156.6x` larger at $d=100$; direct diag diff $\le 1.332\times 10^{-15}$ for $d\le 6$).

### Theorem 4 — Depolarizing Thresholds, Local-Noise Asymmetry & Exact `8/11` Certificate

- Certified global depolarizing zero-crossings $p_J(U)$ (`arb` rad `1.000e-60`, `mpmath.iv` sign-change verified):
  - `CNOT` and `iSWAP`: `0.152563931935282819673709`
  - `Berkeley B`: `0.163171116046072280902915`
  - `sqrtSWAP`: `0.144119214418298868933868`
  - `U_perfect(d=3)`: `0.287086665176096229614269`
- Local input-noise asymmetry at $p=0.5$:
  - `CNOT`: $J(\mathcal{D}_A\circ U) = -1.360073065155$, $J(\mathcal{D}_B\circ U) = J_{\mathrm{swap}}(\mathcal{D}_A\circ U) = -0.548794940695$ (gap `0.811278124459` bits).
  - `CSWAP`: $J(\mathcal{D}_A\circ U) = -1.427936828035$, $J_{\mathrm{swap}}(\mathcal{D}_A\circ U) = -0.322093483439$ (gain `1.105843344596` bits), $J(\mathcal{D}_B\circ U) = -0.248584836779$.
- **Exact rational zero-cost certificate for depolarized CNOT (rev. 1 replacement):** 7 zero-entanglement, at-most-one-way-round CPTP protocols (weights $\{1,1,1,2,2,2,2\}/11$; `112` twirled branches) under the 16-term local Pauli twirl reproduce $\frac{3}{11}\chi^{\mathrm{CNOT}} + \frac{8}{11}\frac{I_{16}}{16}$ with exact zero SymPy residual (C++17 `T4_cert_max_cptp_err=0.000000000000`, `T4_cert_max_choi_err=0.000000000000`, `T4_cert_max_Jsym=0.000000000000`, `T4_cert_max_nosig_err=0.000000000000`, and withdrawn 2-round audit `T4_withdrawn_min_Jsym=1.000000000000`), bracketing
  $$p_E^*(\mathrm{CNOT}) \in \bigl[0.152563931935282819673709,\; 8/11 = 0.727272727273\bigr].$$

### Dynamic Primary-Source Audit (`data/audit_report.json`)

- `11` `checked_by_calculation` entries (`5` programmatically flagged, zero hardcoded booleans) and `7` `manual_reading_only` entries, covering `arXiv:2602.00255v4`, `arXiv:2611.23378v1`, `arXiv:2605.02840v4`, `arXiv:1210.4359`, and prior accepted issues `#9200` and `#9256`.
- Flagged: (1) `2602.00255v4` Appendix A p. 24 Eq. (120) printed matrix erratum (`RXX(pi/4)` vs labeled `RXX(pi/2)`, PNG inspected); (2) `2602.00255v4` Fig. 2 Dagwood Bumstead bound gap (`7.26x`); (3) `2602.00255v4` Fig. 2 $\sqrt{\mathrm{SWAP}}$ bound gap (`1.83x`); (4) `2611.23378v1` Sec. 6 reset asymmetry ($0$ vs $2\log_2 3$); (5) `2611.23378v1` Theorem 13 $J_{\mathrm{sub}}$ vs $J(U_{100})$ recovery (`156.6x`).
