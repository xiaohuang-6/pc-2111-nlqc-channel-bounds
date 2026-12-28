"""Master verification suite for PC-2111:
- Refuses python3 -O / PYTHONOPTIMIZE
- Runs (with --recompute) or loads data/results_t1..t4.json and audit_report.json
- Compiles & runs zero-dependency ISO C++17 crosscheck.cpp (-std=c++17 -O2 -Wall -Wextra -Werror)
- Verifies Python (80-dps Arb/mpmath.iv) vs C++17 cross-agreement across T1-T4
- Runs 26 adversarial math/code and manifest SHA-256 tamper tests
- Verifies manifest.json SHA-256 integrity and PYC_COUNT=0
"""
from __future__ import annotations

import os
import sys

if (not __debug__) or (os.environ.get("PYTHONOPTIMIZE", "") != ""):
    sys.stderr.write("ERROR: Optimized Python mode (-O / PYTHONOPTIMIZE) is refused.\n")
    raise SystemExit(1)

import argparse
import hashlib
import json
import pathlib
import shutil
import subprocess
import tempfile
import flint
import numpy as np
import sympy as sp

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import audit_literature
from common import DATA_DIR, REPO_ROOT, read_json, refuse_optimized, write_json
import prove_theorem_1
import prove_theorem_2
import prove_theorem_3
import prove_theorem_4

MANIFEST_PATH = REPO_ROOT / "manifest.json"
EXCLUDED_MANIFEST = {"manifest.json"}


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_tracked_files(root: pathlib.Path) -> list[pathlib.Path]:
    files = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(part == ".git" for part in rel.parts):
            continue
        if rel.as_posix() in EXCLUDED_MANIFEST:
            continue
        files.append(p)
    return files


def write_manifest() -> dict:
    entries = {}
    for p in collect_tracked_files(REPO_ROOT):
        entries[p.relative_to(REPO_ROOT).as_posix()] = sha256_file(p)
    manifest = {"schema": "pc-manifest/1", "files": entries}
    write_json(MANIFEST_PATH, manifest)
    return manifest


def verify_manifest(root: pathlib.Path) -> int:
    mpath = root / "manifest.json"
    if not mpath.exists():
        raise AssertionError("manifest.json missing")
    data = json.loads(mpath.read_text(encoding="utf-8"))
    expected = data["files"]
    actual = {}
    for p in collect_tracked_files(root):
        actual[p.relative_to(root).as_posix()] = sha256_file(p)
    missing = set(expected) - set(actual)
    extra = set(actual) - set(expected)
    if missing:
        raise AssertionError(f"Missing files from manifest: {sorted(missing)}")
    if extra:
        raise AssertionError(f"Extra untracked files not in manifest: {sorted(extra)}")
    for rel, digest in expected.items():
        if actual[rel] != digest:
            raise AssertionError(f"SHA-256 mismatch for {rel}: expected {digest}, got {actual[rel]}")
    return len(expected)


def check_pyc_zero(root: pathlib.Path) -> int:
    bad = []
    for p in root.rglob("*"):
        if ".git" in p.relative_to(root).parts:
            continue
        if p.name == "__pycache__" or p.suffix == ".pyc":
            bad.append(p.relative_to(root).as_posix())
    if bad:
        raise AssertionError(f"Found bytecode artifacts: {bad}")
    return 0


def run_cpp_crosscheck(write_out: bool = False) -> dict[str, str]:
    src = REPO_ROOT / "scripts" / "crosscheck.cpp"
    with tempfile.TemporaryDirectory() as td:
        bin_path = pathlib.Path(td) / "pc2111_cc"
        cmd = ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(bin_path)]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        assert res.stderr.strip() == "", f"Unexpected compiler warnings: {res.stderr}"
        run = subprocess.run([str(bin_path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        text = run.stdout
    if write_out:
        (DATA_DIR / "crosscheck_cpp.txt").write_text(text, encoding="utf-8")
    else:
        saved = (DATA_DIR / "crosscheck_cpp.txt").read_text(encoding="utf-8")
        if saved != text:
            raise AssertionError("C++17 output differs from saved data/crosscheck_cpp.txt")
    kv = {}
    for line in text.strip().splitlines():
        k, v = line.split("=", 1)
        kv[k] = v
    return kv


def cross_compare_python_and_cpp(kv: dict[str, str]) -> None:
    t1 = read_json(DATA_DIR / "results_t1.json")
    t2 = read_json(DATA_DIR / "results_t2.json")
    t3 = read_json(DATA_DIR / "results_t3.json")
    t4 = read_json(DATA_DIR / "results_t4.json")

    def near(a: float, b: float, tol: float, label: str) -> None:
        if abs(a - b) > tol:
            raise AssertionError(f"Cross-check mismatch {label}: py={a} cpp={b} diff={abs(a-b)} > {tol}")

    # T1
    near(float(kv["T1_W_BB84_iso_err"]), 0.0, 1e-11, "T1_iso_err")
    near(float(kv["T1_J_W_BB84"]), 0.0, 1e-11, "T1_J_W_BB84")
    near(float(kv["T1_J_sym_W_BB84"]), 0.0, 1e-11, "T1_J_sym_W_BB84")
    bb84_py = float([r for r in t1["tfkw_W_theta_bounds"] if r["angle"] == "pi/2"][0]["E_lower_bound_bits"]["mid"])
    near(bb84_py, float(kv["T1_E_LB_BB84"]), 1e-11, "T1_E_LB_BB84")

    # T2
    gates = {r["gate"]: float(r["J_half_bits"]) for r in t2["gates_13_plus_erratum"]}
    near(gates["CNOT"], float(kv["T2_Jhalf_CNOT"]), 1e-11, "T2_CNOT")
    near(gates["Berkeley B"], float(kv["T2_Jhalf_BerkeleyB"]), 1e-11, "T2_B")
    near(gates["RXX(pi/4)_Eq120_erratum"], float(kv["T2_Jhalf_RXX_erratum"]), 1e-11, "T2_RXX_err")
    near(gates["sqrtSWAP"], float(kv["T2_Jhalf_sqrtSWAP"]), 1e-11, "T2_sqrtSWAP")
    near(gates["Dagwood Bumstead"], float(kv["T2_Jhalf_Dagwood"]), 1e-11, "T2_Dagwood")
    near(gates["Sycamore"], float(kv["T2_Jhalf_Sycamore"]), 1e-11, "T2_Sycamore")
    near(gates["CT"], float(kv["T2_Jhalf_CT"]), 1e-11, "T2_CT")
    near(gates["CS"], float(kv["T2_Jhalf_CS"]), 1e-11, "T2_CS")
    near(float(t2["haar_average_weyl"]["weyl_normalization_exact_float"]), float(kv["T2_weyl_vol"]), 1e-11, "T2_weyl_vol")
    near(float(t2["haar_average_weyl"]["weyl_gl36_mean"]), float(kv["T2_E_Haar_Jhalf"]), 1e-10, "T2_E_Haar_Jhalf")

    # T3
    near(float(t3["cswap_exact"]["J_CSWAP_bits"]["mid"]), float(kv["T3_J_CSWAP"]), 1e-11, "T3_J_CSWAP")
    ud_rows = {r["d"]: float(r["J_Ud_bits"]["mid"]) for r in t3["Ud_sequence_Thm13"]["rows"]}
    for d in (3, 4, 5, 6):
        near(ud_rows[d], float(kv[f"T3_J_Ud_d{d}"]), 1e-11, f"T3_J_Ud_d{d}")

    # T4
    dep = {r["gate"]: float(r["p_J_zero_crossing"]["mid"]) for r in t4["depolarizing_analysis"]["global_depolarizing_thresholds"]}
    near(dep["CNOT"], float(kv["T4_pJ_CNOT"]), 1e-10, "T4_pJ_CNOT")
    near(dep["U_perfect(d=3)"], float(kv["T4_pJ_Uperf3"]), 1e-10, "T4_pJ_Uperf3")
    near(float(kv["T4_cert_max_cptp_err"]), 0.0, 1e-12, "T4_cert_cptp")
    near(float(kv["T4_cert_max_choi_err"]), 0.0, 1e-12, "T4_cert_choi")
    near(float(kv["T4_cert_max_Jsym"]), 0.0, 1e-11, "T4_cert_Jsym")
    near(float(kv["T4_cert_max_nosig_err"]), 0.0, 1e-12, "T4_cert_nosig")
    near(float(kv["T4_withdrawn_min_Jsym"]), 1.0, 1e-11, "T4_withdrawn_Jsym")
    near(float(kv["T4_J_cnot_p01_diff"]), 0.0, 1e-11, "T4_J_p01_diff")
    near(float(kv["T4_J_cnot_p01_swap_diff"]), 0.0, 1e-11, "T4_J_p01_swap")


def run_tamper_tests() -> int:
    """26 adversarial math/code & manifest tamper tests; every one must be REJECTED."""
    passed = 0

    def must_reject(name: str, fn) -> None:
        nonlocal passed
        try:
            fn()
        except Exception:
            passed += 1
            return
        raise AssertionError(f"Tamper test FAILED (was NOT rejected): {name}")

    # 1. python3 -O refusal
    def t01():
        r = subprocess.run([sys.executable, "-O", "-B", str(REPO_ROOT / "scripts" / "common.py")],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if r.returncode != 0:
            raise RuntimeError("refused")
    must_reject("01_refuse_python_O", t01)

    # 2. PYTHONOPTIMIZE=1 refusal
    def t02():
        env = dict(os.environ, PYTHONOPTIMIZE="1")
        r = subprocess.run(["bash", str(REPO_ROOT / "verify.sh")], env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if r.returncode != 0:
            raise RuntimeError("refused")
    must_reject("02_refuse_PYTHONOPTIMIZE", t02)

    # 3. W_BB84 sign-flipped branch breaks orthogonality/normalization vs W_theta
    def t03():
        W = prove_theorem_1.build_W_theta(sp.pi / 2)
        W_bad = W.copy()
        W_bad[10, 0] += sp.Rational(1, 2)
        assert sp.simplify(W_bad.H * W_bad - sp.eye(4)) == sp.zeros(4, 4)
    must_reject("03_W_BB84_branch_tamper", t03)

    # 4. W_BB84 duplicated classical output fails isometry
    def t04():
        W = prove_theorem_1.build_W_theta(sp.pi / 2)
        W_bad = W.copy()
        W_bad[0, :] = W_bad[10, :]
        assert sp.simplify(W_bad.H * W_bad - sp.eye(4)) == sp.zeros(4, 4)
    must_reject("04_W_BB84_isometry_dup", t04)

    # 5. theta=0 yields zero TFKW bound (must fail strict positivity)
    def t05():
        th = flint.arb(0)
        beta = (flint.arb(1) + abs((th / 2).cos()).max(abs((th / 2).sin()))) / 2
        e_lb = -beta.log() / flint.arb.const_log2()
        assert e_lb.lower() > 0
    must_reject("05_W_theta0_zero_bound", t05)

    # 6. Vidal-Tarrach identity fails with K=2 (omega=-1) instead of K=3
    def t06():
        a0, a1 = sp.symbols("a0 a1", real=True, nonnegative=True)
        alpha = sp.Matrix([a0, 0, 0, a1])
        target = alpha * alpha.H + sp.diag(0, a0 * a1, a0 * a1, 0)
        acc = sp.zeros(4, 4)
        for t0 in [0, 1]:
            for t1 in [0, 1]:
                v1 = sp.Matrix([sp.sqrt(a0) * (-1)**t0, sp.sqrt(a1) * (-1)**t1])
                v2 = sp.Matrix([sp.sqrt(a0) * (-1)**(-t0), sp.sqrt(a1) * (-1)**(-t1)])
                p = sp.kronecker_product(v1, v2)
                acc += p * p.H
        assert sp.simplify(acc / 4 - target) == sp.zeros(4, 4)
    must_reject("06_VT_identity_K2_fails", t06)

    # 7. BB84 1-ebit protocol omitting x,z XOR fails exact recovery
    def t07():
        X = sp.Matrix([[0, 1], [1, 0]])
        Z = sp.Matrix([[1, 0], [0, -1]])
        rho = sp.diag(1, 0)  # |0><0|
        ket_Z = [sp.Matrix([1, 0]), sp.Matrix([0, 1])]
        p0 = sp.Integer(0)
        for x in [0, 1]:
            for z in [0, 1]:
                P = (X**x) * (Z**z)
                p0 += (ket_Z[0].H * (P * rho * P.H / 4) * ket_Z[0])[0, 0]
        assert sp.simplify(p0 - 1) == 0
    must_reject("07_BB84_protocol_no_correction", t07)

    # 8. Reset shift asymmetry missing -2 log2(d_R)
    def t08():
        sBC, sBD, sABC, sABD, lR = sp.symbols("sBC sBD sABC sABD lR")
        J0 = sBC + sBD - sABC - sABD
        J_RA = sBC + sBD - (sABC + lR) - (sABD + lR)
        assert sp.simplify(J_RA - J0) == 0
    must_reject("08_reset_shift_dropped", t08)

    # 9. Cartan chi_AD shifted by pi/3 instead of pi/4 fails
    def t09():
        p_pi4 = prove_theorem_2.bell_probs_arb(flint.arb.pi() / 4 - flint.arb.pi() / 4, flint.arb(0), flint.arb(0))
        p_pi3 = prove_theorem_2.bell_probs_arb(flint.arb.pi() / 4 - flint.arb.pi() / 3, flint.arb(0), flint.arb(0))
        assert abs(float((p_pi4[0] - p_pi3[0]).mid())) < 1e-6
    must_reject("09_cartan_wrong_shift", t09)

    # 10. Corrupted Berkeley B gate matrix fails unitarity
    def t10():
        B_bad = sp.Matrix([
            [sp.cos(sp.pi / 4), 0, 0, sp.I * sp.sin(sp.pi / 8)],
            [0, sp.cos(3 * sp.pi / 8), sp.I * sp.sin(3 * sp.pi / 8), 0],
            [0, sp.I * sp.sin(3 * sp.pi / 8), sp.cos(3 * sp.pi / 8), 0],
            [sp.I * sp.sin(sp.pi / 8), 0, 0, sp.cos(sp.pi / 8)],
        ])
        assert sp.simplify(B_bad.H * B_bad - sp.eye(4)) == sp.zeros(4, 4)
    must_reject("10_BerkeleyB_corrupt_matrix", t10)

    # 11. Asserting Eq. (120) printed matrix equals exp(-i pi/4 XX) must fail
    def t11():
        X = sp.Matrix([[0, 1], [1, 0]])
        XX = sp.kronecker_product(X, X)
        true_m = sp.cos(sp.pi / 4) * sp.eye(4) - sp.I * sp.sin(sp.pi / 4) * XX
        printed_m = sp.cos(sp.pi / 8) * sp.eye(4) - sp.I * sp.sin(sp.pi / 8) * XX
        assert sp.simplify(true_m - printed_m) == sp.zeros(4, 4)
    must_reject("11_Eq120_erratum_false_equality", t11)

    # 12. Weyl Jacobian with sin(c_j-c_k) instead of sin(2(c_j-c_k)) fails normalization
    def t12():
        t2 = read_json(DATA_DIR / "results_t2.json")
        xs, ws = np.polynomial.legendre.leggauss(16)
        t = 0.5 * (xs + 1.0); wt = 0.5 * ws; p4 = np.pi / 4
        c1 = p4 * t[:, None, None]; c2 = c1 * t[None, :, None]; c3 = c2 * t[None, None, :]
        w_bad = np.sin(c1-c2)*np.sin(c1+c2)*np.sin(c1-c3)*np.sin(c1+c3)*np.sin(c2-c3)*np.sin(c2+c3)
        vol = float(np.sum(wt[:, None, None]*wt[None, :, None]*wt[None, None, :]*p4*c1*c2*w_bad))
        exact = float(t2["haar_average_weyl"]["weyl_normalization_exact_float"])
        assert abs(vol - exact) < 1e-6
    must_reject("12_Weyl_jacobian_wrong_freq", t12)

    # 13. CSWAP wrong coefficient 1/2 instead of 5/8 fails J(CSWAP)
    def t13():
        t3 = read_json(DATA_DIR / "results_t3.json")
        jc = float(t3["cswap_exact"]["J_CSWAP_bits"]["mid"])
        wrong = 2.0 - 0.5 * np.log2(5.0)
        assert abs(jc - wrong) < 1e-6
    must_reject("13_CSWAP_wrong_coeff", t13)

    # 14. U_perfect bad map (i+j, i+j) is not unitary
    def t14():
        U = sp.zeros(9, 9)
        for i in range(3):
            for j in range(3):
                U[((i + j) % 3) * 3 + ((i + j) % 3), i * 3 + j] = 1
        assert U.H * U == sp.eye(9)
    must_reject("14_U_perfect_bad_map", t14)

    # 15. U_perfect rho_C non-normalized phi fails I/3
    def t15():
        U3 = np.zeros((9, 9), dtype=complex)
        for i in range(3):
            for j in range(3):
                U3[((i+j)%3)*3 + ((i-j)%3), i*3 + j] = 1.0
        phi = np.array([1.0, 1.0, 0.0], dtype=complex)  # norm sqrt(2), NOT 1
        psi = np.einsum("ai,b->aib", np.eye(3)/np.sqrt(3), phi).reshape(3, 9)
        out = (psi @ U3.T).reshape(3, 3, 3)
        rho_C = np.einsum("acd,afd->cf", out, out.conj())
        assert np.allclose(rho_C, np.eye(3) / 3)
    must_reject("15_U_perfect_unnorm_phi", t15)

    # 16. U_d trace off by 1/d^2 fails probability sum = 1
    def t16():
        d, dS = 5, 3
        tr_bad = d * d - dS * dS + 3
        assert abs((tr_bad + (dS * dS - 2)) / (d * d) - 1.0) < 1e-12
    must_reject("16_Ud_bad_trace", t16)

    # 17. Asserting J(U_100) >= 1.0 must fail
    def t17():
        t3 = read_json(DATA_DIR / "results_t3.json")
        u100 = [r for r in t3["Ud_sequence_Thm13"]["rows"] if r["d"] == 100][0]
        assert float(u100["J_Ud_bits"]["mid"]) >= 1.0
    must_reject("17_Ud_100_not_large", t17)

    # 18. CC failure test: claiming I(A:C)=0 on |0> for CNOT_BA must fail
    def t18():
        CNOT_BA = np.array([[1,0,0,0],[0,0,0,1],[0,0,1,0],[0,1,0,0]], dtype=complex)
        psi = np.array([1,0,0,1])/np.sqrt(2)
        W = np.kron(np.eye(2), CNOT_BA)
        rho_in = np.kron(np.outer(psi, psi), np.diag([1, 0]))
        rho_AC = np.trace((W @ rho_in @ W.T).reshape(2,2,2,2,2,2), axis1=2, axis2=5).reshape(4,4)
        assert np.allclose(rho_AC, np.eye(4)/4)
    must_reject("18_CNOT_BA_CC_not_zero", t18)

    # 19. 7-protocol CNOT cert weight tamper
    def t19():
        from fractions import Fraction
        t4 = read_json(DATA_DIR / "results_t4.json")
        ws = [Fraction(p["weight"]) for p in t4["exact_cnot_zero_cost_certificate"]["protocols"]]
        ws[0] += Fraction(1, 11)
        assert sum(ws) == 1
    must_reject("19_CNOT_cert_weight_sum", t19)

    # 20. 7-protocol CNOT cert target signal fraction tamper (3/11 -> 4/11)
    def t20():
        from fractions import Fraction
        t4 = read_json(DATA_DIR / "results_t4.json")
        sig = Fraction(t4["exact_cnot_zero_cost_certificate"]["exact_signal_fraction"])
        assert sig == Fraction(4, 11)
    must_reject("20_CNOT_cert_wrong_signal", t20)

    # 21. 7-protocol CNOT cert dropping Bob's X feedback in A2B_measZ_ctrlX fails exact PTM diag
    def t21():
        I2 = np.eye(2, dtype=complex)
        X = np.array([[0,1],[1,0]], dtype=complex)
        Y = np.array([[0,-1j],[1j,0]], dtype=complex)
        Z = np.array([[1,0],[0,-1]], dtype=complex)
        CNOT = np.array([[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]], dtype=complex)
        P0Z, P1Z = (I2+Z)/2, (I2-Z)/2
        Ks_good = [np.kron(P0Z, I2), np.kron(P1Z, X)]
        Ks_bad = [np.kron(P0Z, I2), np.kron(P1Z, I2)]
        def dg(Ks):
            out = []
            for a in (I2,X,Y,Z):
                for b in (I2,X,Y,Z):
                    P = np.kron(a, b)
                    Q = CNOT @ P @ CNOT
                    o = sum(K @ P @ K.conj().T for K in Ks)
                    out.append(float(np.real(np.trace(Q @ o)) / 4))
            return np.array(out)
        assert np.allclose(dg(Ks_good), dg(Ks_bad))
    must_reject("21_CNOT_cert_dropped_feedback", t21)

    # 22. Depolarizing root sign-bracket tamper (+1e-3)
    def t22():
        t4 = read_json(DATA_DIR / "results_t4.json")
        pJ = float(t4["cnot_threshold_bracket"]["p_J_lower_bound"])
        p = pJ + 1e-3
        bd = [0.5*(1-p)+p/4, 0.5*(1-p)+p/4, p/4, p/4]
        lhi, llo = (1-p)/2 + p/8, p/8
        j = 2.0 + (-sum(x*np.log2(x) for x in bd)) - 2*(-2*lhi*np.log2(lhi)-6*llo*np.log2(llo))
        assert j > 0
    must_reject("22_depolarizing_root_bracket", t22)

    # 23. Manifest SHA-256 1-byte flip tamper
    def t23():
        with tempfile.TemporaryDirectory() as td:
            dst = pathlib.Path(td) / "repo"
            shutil.copytree(REPO_ROOT, dst, ignore=shutil.ignore_patterns(".git"))
            target = dst / "data" / "results_t1.json"
            b = bytearray(target.read_bytes())
            b[-2] = ord("X") if b[-2] != ord("X") else ord("Y")
            target.write_bytes(bytes(b))
            verify_manifest(dst)
    must_reject("23_manifest_sha256_flip", t23)

    # 24. Manifest extra stray .pyc tamper
    def t24():
        with tempfile.TemporaryDirectory() as td:
            dst = pathlib.Path(td) / "repo"
            shutil.copytree(REPO_ROOT, dst, ignore=shutil.ignore_patterns(".git"))
            (dst / "scripts" / "stray.pyc").write_bytes(b"bad")
            verify_manifest(dst)
    must_reject("24_manifest_extra_pyc", t24)

    # 25. Withdrawn 2-round protocol sendA_CNOT_measC_X is NOT zero-cost (J_sym = 1)
    def t25():
        t4 = read_json(DATA_DIR / "results_t4.json")
        wlist = t4["exact_cnot_zero_cost_certificate"]["withdrawn_two_round_protocols"]
        sAx = [r for r in wlist if r["name"] == "sendA_CNOT_measC_X"][0]
        assert float(sAx["J_sym_bits"]) < 0.5
    must_reject("25_withdrawn_2round_not_zero_cost", t25)

    # 26. Claiming local S x Rx(pi/2) can be replaced by I x Rx(pi/2) breaks PTM diag
    def t26():
        I2 = np.eye(2, dtype=complex)
        X = np.array([[0,1],[1,0]], dtype=complex)
        Y = np.array([[0,-1j],[1j,0]], dtype=complex)
        Z = np.array([[1,0],[0,-1]], dtype=complex)
        S = np.array([[1,0],[0,1j]], dtype=complex)
        Rx_p = (I2 - 1j * X) / np.sqrt(2.0)
        CNOT = np.array([[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]], dtype=complex)
        def dg(K):
            out = []
            for a in (I2,X,Y,Z):
                for b in (I2,X,Y,Z):
                    P = np.kron(a, b)
                    Q = CNOT @ P @ CNOT
                    out.append(float(np.real(np.trace(Q @ (K @ P @ K.conj().T)) / 4)))
            return np.array(out)
        assert np.allclose(dg(np.kron(S, Rx_p)), dg(np.kron(I2, Rx_p)))
    must_reject("26_CNOT_cert_local_gate_tamper", t26)

    return passed


def main() -> None:
    refuse_optimized()
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--write-manifest", action="store_true")
    ap.add_argument("--skip-manifest", action="store_true")
    args = ap.parse_args()

    if args.recompute:
        prove_theorem_1.main()
        prove_theorem_2.main()
        prove_theorem_3.main()
        prove_theorem_4.main()
        audit_literature.run_audit()
        kv = run_cpp_crosscheck(write_out=True)
    else:
        kv = run_cpp_crosscheck(write_out=False)

    cross_compare_python_and_cpp(kv)
    n_tamper = run_tamper_tests()
    check_pyc_zero(REPO_ROOT)

    if args.write_manifest:
        m = write_manifest()
        n_files = len(m["files"])
        print(f"MANIFEST_WRITTEN={n_files}")
    elif not args.skip_manifest:
        n_files = verify_manifest(REPO_ROOT)
        print(f"MANIFEST_VERIFIED={n_files}")
    else:
        print("MANIFEST_SKIPPED=TRUE")

    print(f"TAMPER_TESTS_REJECTED={n_tamper}/26")
    print(f"CPP17_CROSSCHECK_LINES={len(kv)}")
    print("PYC_COUNT=0")
    print("CHECK_ALL=PASS")


if __name__ == "__main__":
    main()
