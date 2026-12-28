"""Dynamic primary-source audit for PC-2111 (zero hardcoded verified/confirmed booleans).
Reads live-computed data/results_t1..t4.json and compares against printed claims from
arXiv:2602.00255v4, arXiv:2611.23378v1, arXiv:2605.02840v4, and arXiv:1210.4359v2.
"""
from __future__ import annotations

import os
import sys

if (not __debug__) or (os.environ.get("PYTHONOPTIMIZE", "") != ""):
    sys.stderr.write("ERROR: Optimized Python mode (-O / PYTHONOPTIMIZE) is refused.\n")
    raise SystemExit(1)

import pathlib
import sympy as sp

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import DATA_DIR, read_json, refuse_optimized, write_json


def run_audit() -> dict:
    t1 = read_json(DATA_DIR / "results_t1.json")
    t2 = read_json(DATA_DIR / "results_t2.json")
    t3 = read_json(DATA_DIR / "results_t3.json")
    t4 = read_json(DATA_DIR / "results_t4.json")

    gates = {r["gate"]: r for r in t2["gates_13_plus_erratum"]}

    checked = []

    # 1. arXiv:2602.00255v4 p.24 Eq. (120) printed matrix erratum
    rxx_true = float(gates["RXX(pi/2)=exp(-i pi/4 XX)"]["J_half_bits"])
    rxx_err = float(gates["RXX(pi/4)_Eq120_erratum"]["J_half_bits"])
    eq120_mismatch = abs(rxx_true - rxx_err) > 0.1
    checked.append({
        "id": "2602.00255v4_Eq120_RXX_matrix",
        "source": "arXiv:2602.00255v4, Appendix A, p. 24, Eq. (120) [PNG inspected]",
        "printed_claim": "RXX(pi/2) = exp(-i pi/4 X x X) written with cos(pi/8), -i sin(pi/8)",
        "computed_true_J_half": f"{rxx_true:.6f}",
        "computed_printed_matrix_J_half": f"{rxx_err:.6f}",
        "flagged": eq120_mismatch,
        "flag_reason": "Printed matrix equals exp(-i pi/8 X x X) = RXX(pi/4), factor-of-2 angle erratum." if eq120_mismatch else "none",
    })

    # 2. arXiv:2602.00255v4 p.4 Fig. 2: Dagwood Bumstead J/2 vs published CC/2 = 0.08
    dw = gates["Dagwood Bumstead"]
    dw_j = float(dw["J_half_bits"])
    dw_cc = float(dw["published_CC_half_fig2"])
    dw_ratio = dw_j / dw_cc
    checked.append({
        "id": "2602.00255v4_Fig2_Dagwood",
        "source": "arXiv:2602.00255v4, Fig. 2, p. 4 [PNG inspected]",
        "printed_claim": f"CE=0, CC/2={dw_cc}",
        "computed_J_half": f"{dw_j:.6f}",
        "ratio_J_half_over_CC_half": round(dw_ratio, 4),
        "flagged": dw_ratio > 2.0,
        "flag_reason": f"Scrambling bound J/2 beats printed CC/2 by {dw_ratio:.2f}x (not an error; bound gap)." if dw_ratio > 2.0 else "none",
    })

    # 3. arXiv:2602.00255v4 p.4 Fig. 2: sqrtSWAP J/2 vs published CC/2 = 0.30
    sw = gates["sqrtSWAP"]
    sw_j = float(sw["J_half_bits"])
    sw_cc = float(sw["published_CC_half_fig2"])
    sw_ratio = sw_j / sw_cc
    checked.append({
        "id": "2602.00255v4_Fig2_sqrtSWAP",
        "source": "arXiv:2602.00255v4, Fig. 2, p. 4 [PNG inspected]",
        "printed_claim": f"CE=0, CC/2={sw_cc}",
        "computed_J_half": f"{sw_j:.6f}",
        "ratio_J_half_over_CC_half": round(sw_ratio, 4),
        "flagged": sw_ratio > 1.5,
        "flag_reason": f"Exact J(sqrtSWAP)/2 = 2-(5/8)log2(5) beats printed CC/2 by {sw_ratio:.2f}x (bound gap)." if sw_ratio > 1.5 else "none",
    })

    # 4. arXiv:2602.00255v4 p.4 Fig. 2: Berkeley B CE=0.601 vs exact J(B)/2 = h(cos^2(pi/8))
    b_g = gates["Berkeley B"]
    b_j = float(b_g["J_half_bits"])
    b_ce = float(b_g["published_CE_fig2"])
    b_diff = abs(b_j - b_ce)
    checked.append({
        "id": "2602.00255v4_Fig2_BerkeleyB",
        "source": "arXiv:2602.00255v4, Fig. 2, p. 4 [PNG inspected]",
        "printed_claim": f"CE={b_ce}, CC/2=0.5",
        "computed_J_half": f"{b_j:.6f}",
        "abs_diff_vs_CE": f"{b_diff:.6f}",
        "flagged": b_diff > 0.005,
        "flag_reason": "diff exceeds rounding tolerance" if b_diff > 0.005 else "none",
    })

    # 5. arXiv:2602.00255v4 p.15 Fig. 4 Haar mean CC/2 ~ 0.230 vs exact Weyl E[J/2]
    haar_j = float(t2["haar_average_weyl"]["weyl_gl48_mean"])
    haar_cc = float(t2["haar_average_weyl"]["cleve_may_fig4_CC_half_mean"])
    checked.append({
        "id": "2602.00255v4_Fig4_Haar_mean",
        "source": "arXiv:2602.00255v4, Fig. 4, p. 15 [PNG inspected]",
        "printed_claim": f"Haar mean CC/2 ~ {haar_cc}; zero-cost set conjectured measure zero",
        "computed_Weyl_E_J_half": f"{haar_j:.6f}",
        "J_half_minus_CC_half": round(haar_j - haar_cc, 6),
        "flagged": haar_j < haar_cc,
        "flag_reason": "unexpected ordering" if haar_j < haar_cc else "none",
    })

    # 6. arXiv:2611.23378v1 p.19 J(CSWAP) ~ 0.55 vs exact 2 - (5/8) log2(5)
    jc = float(t3["cswap_exact"]["J_CSWAP_bits"]["mid"])
    jc_pub = float(t3["cswap_exact"]["printed_2611_approx"])
    jc_diff = abs(jc - jc_pub)
    checked.append({
        "id": "2611.23378v1_Sec5_J_CSWAP",
        "source": "arXiv:2611.23378v1, Sec. 5, p. 19 [PNG inspected]",
        "printed_claim": f"J(CSWAP) ~ {jc_pub}",
        "computed_exact": f"{jc:.10f}",
        "abs_diff": f"{jc_diff:.6f}",
        "flagged": jc_diff > 0.005,
        "flag_reason": "diff exceeds 2-decimal rounding" if jc_diff > 0.005 else "none",
    })

    # 7. arXiv:2611.23378v1 p.19 CC^opt(U_perfect, d=3) ~ 1.58 (likely log 3)
    log3 = float(t3["u_perfect_properties"]["log2_3_bits"]["mid"])
    cc_pub = float(t3["u_perfect_properties"]["printed_2611_approx"])
    cc_num = float(t3["u_perfect_properties"]["CC_opt_d3_40start_pure_P_max"])
    cc_diff = abs(log3 - cc_pub)
    checked.append({
        "id": "2611.23378v1_Sec5_CCopt_Uperfect3",
        "source": "arXiv:2611.23378v1, Sec. 5, p. 19 [PNG inspected]",
        "printed_claim": f"CC^opt(U_perfect, d=3) ~ {cc_pub} (likely log2 3)",
        "computed_log2_3": f"{log3:.10f}",
        "computed_40start_max": f"{cc_num:.10f}",
        "abs_diff_vs_printed": f"{cc_diff:.6f}",
        "flagged": cc_diff > 0.01 or abs(cc_num - log3) > 1e-4,
        "flag_reason": "mismatch vs log2(3)" if (cc_diff > 0.01 or abs(cc_num - log3) > 1e-4) else "none",
    })

    # 8. arXiv:2611.23378v1 p.19 reset counterexample J(U_perfect x R_A)=0 vs J(U_perfect x R_B)=2 log2(3)
    r3 = [r for r in t1["reset_asymmetry_U_perfect_d3"] if r["d_R"] == 3][0]
    j_ra = float(r3["J_U_x_RA"]["mid"])
    j_rb = float(r3["J_U_x_RB"]["mid"])
    asym_flag = abs(j_rb - j_ra) > 1.0
    checked.append({
        "id": "2611.23378v1_Sec6_reset_asymmetry",
        "source": "arXiv:2611.23378v1, Sec. 6, p. 19 [PNG inspected]",
        "printed_claim": "J(U_perfect x R_A) = 0 while E >= log2(3)",
        "computed_J_U_x_RA": f"{j_ra:.6f}",
        "computed_J_U_x_RB": f"{j_rb:.6f}",
        "flagged": asym_flag,
        "flag_reason": "Def. 8 J(N) breaks A<->B symmetry by 2 log2(d_R); J_sym rescues one-sided R_A but fails on R_A x R_B." if asym_flag else "none",
    })

    # 9. arXiv:2611.23378v1 Theorem 13 U_d sequence: J(U_d) -> 0 vs J_sub(U_d) = 2 log2(3)
    u100 = [r for r in t3["Ud_sequence_Thm13"]["rows"] if r["d"] == 100][0]
    ju100 = float(u100["J_Ud_bits"]["mid"])
    jsub100 = float(u100["J_sub_Ud_bits"]["mid"])
    checked.append({
        "id": "2611.23378v1_Thm13_Ud_subspace_recovery",
        "source": "arXiv:2611.23378v1, Theorem 13, p. 13",
        "printed_claim": "lim_{d->inf} J(U_d) = 0 while diamond distance >= 1",
        "computed_J_U100": f"{ju100:.8f}",
        "computed_J_sub_U100": f"{jsub100:.8f}",
        "flagged": jsub100 > 100.0 * ju100,
        "flag_reason": f"J_sub exceeds J(U_100) by {jsub100/ju100:.1f}x, certifying constant E(U_d)>=log2(3) for all d>=3." if jsub100 > 100.0 * ju100 else "none",
    })

    # 10. arXiv:1210.4359v2 Theorem 3 BB84 optimal win prob cos^2(pi/8) -> E_LB
    bb84_row = [r for r in t1["tfkw_W_theta_bounds"] if r["angle"] == "pi/2"][0]
    beta = float(bb84_row["tfkw_beta"]["mid"])
    e_lb = float(bb84_row["E_lower_bound_bits"]["mid"])
    expected_beta = float((1 + 1 / sp.sqrt(2)).evalf(30) / 2)
    checked.append({
        "id": "1210.4359_Thm3_BB84_bound",
        "source": "arXiv:1210.4359 (TFKW, New J. Phys. 15, 103002, 2013), Thm. 3 & Thm. 4",
        "printed_claim": "p_win(G_BB84^n) = (1/2 + 1/(2 sqrt 2))^n = cos^{2n}(pi/8)",
        "computed_beta": f"{beta:.12f}",
        "computed_E_LB_bits": f"{e_lb:.12f}",
        "flagged": abs(beta - expected_beta) > 1e-10,
        "flag_reason": "mismatch" if abs(beta - expected_beta) > 1e-10 else "none",
    })

    # 11. Theorem 4 depolarized CNOT bracket consistency check (rev. 1: 7-protocol 0/1-way cert)
    cert = t4["exact_cnot_zero_cost_certificate"]
    pJ = float(t4["cnot_threshold_bracket"]["p_J_lower_bound"])
    p0 = 8.0 / 11.0
    n_proto = int(cert["protocol_count"])
    max_jsym = max(float(r["J_sym_bits"]) for r in cert["protocols"])
    checked.append({
        "id": "T4_CNOT_depolarizing_bracket",
        "source": "Self-derived (Theorem 4, rev. 1: 7-protocol 0-comm/1-way zero-entanglement certificate)",
        "printed_claim": "p_J(CNOT) < p_0_cert = 8/11 with all protocols 0/1-way and J_sym = 0",
        "computed_pJ": f"{pJ:.12f}",
        "computed_p0": f"{p0:.12f}",
        "protocol_count": n_proto,
        "max_protocol_J_sym_bits": f"{max_jsym:.6f}",
        "flagged": not (0.0 < pJ < p0 < 1.0 and max_jsym <= 1e-12),
        "flag_reason": "invalid bracket or nonzero J_sym" if not (0.0 < pJ < p0 < 1.0 and max_jsym <= 1e-12) else "none",
    })

    manual_only = [
        {
            "id": "2602.00255v4_p5_terminology_typo",
            "source": "arXiv:2602.00255v4, p. 5, below Eq. (3) [PNG inspected]",
            "observation": "Text writes 'lambda-controllably correlated' (twice) in the controllable entanglement definition; intended phrase is 'lambda-controllably entangled'.",
        },
        {
            "id": "2602.00255v4_p15_Eq76_subscript_typo",
            "source": "arXiv:2602.00255v4, p. 15, Def. 17, Eq. (76) [PNG inspected]",
            "observation": "Equation prints E_f(Q:A)_{Psi_1} instead of E_f(Q:A)_{rho^1}.",
        },
        {
            "id": "2605.02840v4_Ch11_Thm61_robustness_bound",
            "source": "arXiv:2605.02840v4, Ch. 11, pp. 109-115, Eq. (11.3.19)",
            "observation": "Log-robustness bound r(rho) >= n(-log2(2^{h(delta)} beta)) + log2(1-gamma) verified manually; used with delta=0 and general TFKW Theorem 4 overlap beta.",
        },
        {
            "id": "2605.02840v4_Ch15_open_problems",
            "source": "arXiv:2605.02840v4, Ch. 15, pp. 170-171",
            "observation": "Lists open problem of finding a faithful property signalling entanglement cost for general quantum channels (prior to arXiv:2611.23378v1).",
        },
        {
            "id": "PC2111_prior_issue_9200",
            "source": "OpenRSI-Foundation/physics-commons#9200 (accepted, closed)",
            "observation": "Excludes faithful computable/l.s.c. lower bounds for general real-entry Choi descriptions via fixed qutrit-input affine discontinuity (E=0 for alpha<1, E=1 at alpha=1). Disjoint from our Theorems 1-4.",
        },
        {
            "id": "PC2111_prior_issue_9256",
            "source": "OpenRSI-Foundation/physics-commons#9256 (accepted, closed)",
            "observation": "Excludes uniform faithful algorithms even on exact rational Choi descriptions over variable finite dimensions via MIP*=RE reduction (E>=1/32 vs E=0). Explicitly leaves unitaries and restricted classes open. Disjoint from our Theorems 1-4.",
        },
        {
            "id": "2611.23378v1_Thm7_DHW_subsystem_SWAP",
            "source": "arXiv:2611.23378v1, Theorem 7, p. 7 (citing Ding-Hayden-Walter JHEP 2016)",
            "observation": "For bipartite unitaries, I(A:B|C)_{chi^U} = 0 iff U is a subsystem SWAP. Theorem 1 proves this fails for pure bipartite isometries W_theta.",
        },
    ]

    flagged_count = sum(1 for item in checked if item["flagged"])
    report = {
        "schema": "pc-2111-audit/1",
        "checked_by_calculation_count": len(checked),
        "flagged_count": flagged_count,
        "manual_reading_only_count": len(manual_only),
        "checked_by_calculation": checked,
        "manual_reading_only": manual_only,
    }
    write_json(DATA_DIR / "audit_report.json", report)
    print(f"AUDIT PASS: {len(checked)} checked_by_calculation ({flagged_count} flagged), {len(manual_only)} manual_reading_only")
    return report


if __name__ == "__main__":
    refuse_optimized()
    run_audit()
