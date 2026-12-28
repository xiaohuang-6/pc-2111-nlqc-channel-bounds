// Independent zero-dependency ISO C++17 cross-check for PC-2111.
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Werror scripts/crosscheck.cpp -o /tmp/pc2111_cc
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {

using cd = std::complex<double>;
constexpr double kPi = 3.141592653589793238462643383279502884;

struct Mat {
    int n;
    std::vector<cd> a;
    Mat(int n_ = 0) : n(n_), a(static_cast<size_t>(n_ * n_), cd(0.0, 0.0)) {}
    cd& operator()(int r, int c) { return a[static_cast<size_t>(r * n + c)]; }
    cd operator()(int r, int c) const { return a[static_cast<size_t>(r * n + c)]; }
};

Mat matmul(const Mat& A, const Mat& B) {
    Mat C(A.n);
    for (int i = 0; i < A.n; ++i)
        for (int k = 0; k < A.n; ++k) {
            cd aik = A(i, k);
            for (int j = 0; j < A.n; ++j)
                C(i, j) += aik * B(k, j);
        }
    return C;
}

Mat dagger(const Mat& A) {
    Mat B(A.n);
    for (int i = 0; i < A.n; ++i)
        for (int j = 0; j < A.n; ++j)
            B(j, i) = std::conj(A(i, j));
    return B;
}

// Complex Hermitian Jacobi eigensolver (via 2n x 2n real symmetric block [[Re, -Im], [Im, Re]]).
std::vector<double> hermitian_eigenvalues(const Mat& H) {
    const int n = H.n;
    const int m = 2 * n;
    std::vector<double> A(static_cast<size_t>(m * m), 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            cd z = 0.5 * (H(i, j) + std::conj(H(j, i)));
            double re = z.real();
            double im = z.imag();
            A[static_cast<size_t>(i * m + j)] = re;
            A[static_cast<size_t>((i + n) * m + (j + n))] = re;
            A[static_cast<size_t>(i * m + (j + n))] = -im;
            A[static_cast<size_t>((i + n) * m + j)] = im;
        }
    }
    auto at = [&](int r, int c) -> double& { return A[static_cast<size_t>(r * m + c)]; };
    for (int iter = 0; iter < 60 * m * m; ++iter) {
        int p = 0, q = 1;
        double mx = 0.0;
        for (int i = 0; i < m; ++i)
            for (int j = i + 1; j < m; ++j) {
                double v = std::abs(at(i, j));
                if (v > mx) { mx = v; p = i; q = j; }
            }
        if (mx < 1e-14) break;
        double app = at(p, p), aqq = at(q, q), apq = at(p, q);
        double tau = (aqq - app) / (2.0 * apq);
        double t = (tau >= 0.0 ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
        double c = 1.0 / std::sqrt(1.0 + t * t);
        double s = t * c;
        at(p, p) = app - t * apq;
        at(q, q) = aqq + t * apq;
        at(p, q) = 0.0;
        at(q, p) = 0.0;
        for (int r = 0; r < m; ++r) {
            if (r == p || r == q) continue;
            double arp = at(r, p), arq = at(r, q);
            at(r, p) = c * arp - s * arq;
            at(p, r) = at(r, p);
            at(r, q) = s * arp + c * arq;
            at(q, r) = at(r, q);
        }
    }
    std::vector<double> ev(static_cast<size_t>(m));
    for (int i = 0; i < m; ++i) ev[static_cast<size_t>(i)] = at(i, i);
    std::sort(ev.begin(), ev.end());
    std::vector<double> out(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) out[static_cast<size_t>(i)] = 0.5 * (ev[static_cast<size_t>(2 * i)] + ev[static_cast<size_t>(2 * i + 1)]);
    return out;
}

double vn_entropy(const Mat& rho) {
    auto ev = hermitian_eigenvalues(rho);
    double s = 0.0;
    for (double x : ev) {
        if (x > 1e-13) s -= x * std::log2(x);
    }
    return s;
}

double shannon_entropy(const std::vector<double>& p) {
    double s = 0.0;
    for (double x : p) {
        if (x > 1e-300) s -= x * std::log2(x);
    }
    return s;
}

// Partial trace of 4-party matrix with dims [d0, d1, d2, d3] keeping subset mask (bit i set => keep).
Mat ptrace4(const Mat& rho, const std::array<int, 4>& d, int mask) {
    int st[4] = {d[1]*d[2]*d[3], d[2]*d[3], d[3], 1};
    std::vector<int> keep, drop;
    int kd = 1, dd = 1;
    for (int i = 0; i < 4; ++i) {
        if (mask & (1 << i)) { keep.push_back(i); kd *= d[static_cast<size_t>(i)]; }
        else { drop.push_back(i); dd *= d[static_cast<size_t>(i)]; }
    }
    std::vector<int> kst(keep.size(), 1), dst(drop.size(), 1);
    for (int i = static_cast<int>(keep.size()) - 2; i >= 0; --i)
        kst[static_cast<size_t>(i)] = kst[static_cast<size_t>(i + 1)] * d[static_cast<size_t>(keep[static_cast<size_t>(i + 1)])];
    for (int i = static_cast<int>(drop.size()) - 2; i >= 0; --i)
        dst[static_cast<size_t>(i)] = dst[static_cast<size_t>(i + 1)] * d[static_cast<size_t>(drop[static_cast<size_t>(i + 1)])];

    Mat out(kd);
    for (int r = 0; r < kd; ++r) {
        for (int c = 0; c < kd; ++c) {
            cd acc(0.0, 0.0);
            int br = 0, bc = 0;
            for (size_t i = 0; i < keep.size(); ++i) {
                int dim = d[static_cast<size_t>(keep[i])];
                int ri = (r / kst[i]) % dim;
                int ci = (c / kst[i]) % dim;
                br += ri * st[keep[i]];
                bc += ci * st[keep[i]];
            }
            for (int x = 0; x < dd; ++x) {
                int off = 0;
                for (size_t i = 0; i < drop.size(); ++i) {
                    int dim = d[static_cast<size_t>(drop[i])];
                    int xi = (x / dst[i]) % dim;
                    off += xi * st[drop[i]];
                }
                acc += rho(br + off, bc + off);
            }
            out(r, c) = acc;
        }
    }
    return out;
}

double J_from_choi(const Mat& chi, const std::array<int, 4>& d) {
    double sBC = vn_entropy(ptrace4(chi, d, (1 << 1) | (1 << 2)));
    double sBD = vn_entropy(ptrace4(chi, d, (1 << 1) | (1 << 3)));
    double sABC = vn_entropy(ptrace4(chi, d, (1 << 0) | (1 << 1) | (1 << 2)));
    double sABD = vn_entropy(ptrace4(chi, d, (1 << 0) | (1 << 1) | (1 << 3)));
    return sBC + sBD - sABC - sABD;
}

double J_swap_from_choi(const Mat& chi, const std::array<int, 4>& d) {
    double sAD = vn_entropy(ptrace4(chi, d, (1 << 0) | (1 << 3)));
    double sAC = vn_entropy(ptrace4(chi, d, (1 << 0) | (1 << 2)));
    double sABD = vn_entropy(ptrace4(chi, d, (1 << 0) | (1 << 1) | (1 << 3)));
    double sABC = vn_entropy(ptrace4(chi, d, (1 << 0) | (1 << 1) | (1 << 2)));
    return sAD + sAC - sABD - sABC;
}

std::vector<double> cartan_probs(double c1, double c2, double c3) {
    double cc1 = std::pow(std::cos(c1), 2), ss1 = std::pow(std::sin(c1), 2);
    double cc2 = std::pow(std::cos(c2), 2), ss2 = std::pow(std::sin(c2), 2);
    double cc3 = std::pow(std::cos(c3), 2), ss3 = std::pow(std::sin(c3), 2);
    return {
        cc1*cc2*cc3 + ss1*ss2*ss3,
        ss1*cc2*cc3 + cc1*ss2*ss3,
        cc1*ss2*cc3 + ss1*cc2*ss3,
        cc1*cc2*ss3 + ss1*ss2*cc3
    };
}

double J_half_cartan(double c1, double c2, double c3) {
    const double p4 = kPi / 4.0;
    auto p = cartan_probs(c1, c2, c3);
    auto q = cartan_probs(c1 - p4, c2 - p4, c3 - p4);
    return 0.5 * (shannon_entropy(p) + shannon_entropy(q) - 2.0);
}

// Gauss-Legendre nodes/weights on [-1, 1] via Newton iteration.
std::pair<std::vector<double>, std::vector<double>> gauss_legendre(int n) {
    std::vector<double> x(static_cast<size_t>(n)), w(static_cast<size_t>(n));
    int m = (n + 1) / 2;
    for (int i = 0; i < m; ++i) {
        double z = std::cos(kPi * (i + 0.75) / (n + 0.5));
        double pp = 0.0;
        for (int it = 0; it < 100; ++it) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= n; ++j) {
                double p3 = p2; p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
            }
            pp = n * (z * p1 - p2) / (z * z - 1.0);
            double z1 = z;
            z = z1 - p1 / pp;
            if (std::abs(z - z1) < 1e-15) break;
        }
        x[static_cast<size_t>(i)] = -z;
        x[static_cast<size_t>(n - 1 - i)] = z;
        double wi = 2.0 / ((1.0 - z * z) * pp * pp);
        w[static_cast<size_t>(i)] = wi;
        w[static_cast<size_t>(n - 1 - i)] = wi;
    }
    return {x, w};
}

Mat kron(const Mat& A, const Mat& B) {
    Mat C(A.n * B.n);
    for (int i = 0; i < A.n; ++i)
        for (int j = 0; j < A.n; ++j)
            for (int r = 0; r < B.n; ++r)
                for (int c = 0; c < B.n; ++c)
                    C(i * B.n + r, j * B.n + c) = A(i, j) * B(r, c);
    return C;
}

}  // namespace

int main() {
    std::cout << std::fixed << std::setprecision(12);

    // 1. T1: W_BB84 isometry (16 x 4) -> Choi chi_{ABCD} (64 x 64)
    // Wait: compute chi_ABC (16x16), chi_BC (8x8), chi_AC (8x8) directly from pure vector!
    std::vector<std::array<double, 4>> u_vec = {{1,0,0,0},{0,1,0,0},{1/std::sqrt(2),1/std::sqrt(2),0,0},{1/std::sqrt(2),-1/std::sqrt(2),0,0}};
    std::vector<std::array<double, 2>> v_vec = {{1/std::sqrt(2),1/std::sqrt(2)},{1/std::sqrt(2),1/std::sqrt(2)},{1/std::sqrt(2),-1/std::sqrt(2)},{1/std::sqrt(2),-1/std::sqrt(2)}};
    // Direct W_BB84 matrix (16 x 4) check isometry W^dag W = I_4
    std::vector<double> W(16 * 4, 0.0);
    double invs = 1.0 / std::sqrt(2.0);
    double ketp[2] = {invs, invs}, ketm[2] = {invs, -invs};
    for (int a = 0; a < 2; ++a) {
        double ea[2] = {a == 0 ? 1.0 : 0.0, a == 1 ? 1.0 : 0.0};
        double ta[2] = {a == 0 ? invs : invs, a == 0 ? invs : -invs};
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) {
                W[static_cast<size_t>((a * 4 + a) * 4 + (i * 2 + j))] += ea[i] * ketp[j];
                W[static_cast<size_t>(((2 + a) * 4 + (2 + a)) * 4 + (i * 2 + j))] += ta[i] * ketm[j];
            }
    }
    double iso_err = 0.0;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            double s = 0.0;
            for (int r = 0; r < 16; ++r) s += W[static_cast<size_t>(r * 4 + i)] * W[static_cast<size_t>(r * 4 + j)];
            iso_err = std::max(iso_err, std::abs(s - (i == j ? 1.0 : 0.0)));
        }
    Mat chi_ABC(16), chi_BC(8), chi_AC(8);
    // |chi>_{(a,b,c,d)} = W[(c,d),(a,b)] / 2; trace over d => chi_ABC
    for (int c = 0; c < 4; ++c)
        for (int c2 = 0; c2 < 4; ++c2)
            for (int a = 0; a < 2; ++a)
                for (int b = 0; b < 2; ++b)
                    for (int a2 = 0; a2 < 2; ++a2)
                        for (int b2 = 0; b2 < 2; ++b2) {
                            double acc = 0.0;
                            for (int d = 0; d < 4; ++d)
                                acc += W[static_cast<size_t>((c*4+d)*4 + (a*2+b))] * W[static_cast<size_t>((c2*4+d)*4 + (a2*2+b2))] / 4.0;
                            chi_ABC(a*8+b*4+c, a2*8+b2*4+c2) = acc;
                        }
    for (int c = 0; c < 4; ++c)
        for (int c2 = 0; c2 < 4; ++c2)
            for (int b = 0; b < 2; ++b)
                for (int b2 = 0; b2 < 2; ++b2) {
                    cd acc = 0.0;
                    for (int a = 0; a < 2; ++a) acc += chi_ABC(a*8+b*4+c, a*8+b2*4+c2);
                    chi_BC(b*4+c, b2*4+c2) = acc;
                }
    for (int c = 0; c < 4; ++c)
        for (int c2 = 0; c2 < 4; ++c2)
            for (int a = 0; a < 2; ++a)
                for (int a2 = 0; a2 < 2; ++a2) {
                    cd acc = 0.0;
                    for (int b = 0; b < 2; ++b) acc += chi_ABC(a*8+b*4+c, a2*8+b*4+c2);
                    chi_AC(a*4+c, a2*4+c2) = acc;
                }
    double J_bb84 = 2.0 * (vn_entropy(chi_BC) - vn_entropy(chi_ABC));
    double J_bb84_sw = 2.0 * (vn_entropy(chi_AC) - vn_entropy(chi_ABC));
    double E_lb_bb84 = 2.0 - std::log2(2.0 + std::sqrt(2.0));
    std::cout << "T1_W_BB84_iso_err=" << iso_err << "\n";
    std::cout << "T1_J_W_BB84=" << J_bb84 << "\n";
    std::cout << "T1_J_sym_W_BB84=" << std::max(J_bb84, J_bb84_sw) << "\n";
    std::cout << "T1_E_LB_BB84=" << E_lb_bb84 << "\n";
    (void)u_vec; (void)v_vec;

    // 2. T2: Exact Cartan gates + Weyl 3D Gauss-Legendre n=36 integral
    std::cout << "T2_Jhalf_CNOT=" << J_half_cartan(kPi/4, 0, 0) << "\n";
    std::cout << "T2_Jhalf_BerkeleyB=" << J_half_cartan(kPi/4, kPi/8, 0) << "\n";
    std::cout << "T2_Jhalf_RXX_erratum=" << J_half_cartan(kPi/8, 0, 0) << "\n";
    std::cout << "T2_Jhalf_sqrtSWAP=" << J_half_cartan(kPi/8, kPi/8, kPi/8) << "\n";
    std::cout << "T2_Jhalf_Dagwood=" << J_half_cartan(3*kPi/16, 3*kPi/16, 0) << "\n";
    std::cout << "T2_Jhalf_Sycamore=" << J_half_cartan(kPi/4, kPi/4, kPi/24) << "\n";
    std::cout << "T2_Jhalf_CT=" << J_half_cartan(kPi/16, 0, 0) << "\n";
    std::cout << "T2_Jhalf_CS=" << J_half_cartan(kPi/8, 0, 0) << "\n";

    auto [gx, gw] = gauss_legendre(36);
    double num = 0.0, den = 0.0;
    const double p4 = kPi / 4.0;
    for (int i = 0; i < 36; ++i) {
        double t1 = 0.5 * (gx[static_cast<size_t>(i)] + 1.0);
        double w1 = 0.5 * gw[static_cast<size_t>(i)];
        double c1 = p4 * t1;
        for (int j = 0; j < 36; ++j) {
            double t2 = 0.5 * (gx[static_cast<size_t>(j)] + 1.0);
            double w2 = 0.5 * gw[static_cast<size_t>(j)];
            double c2 = c1 * t2;
            for (int k = 0; k < 36; ++k) {
                double t3 = 0.5 * (gx[static_cast<size_t>(k)] + 1.0);
                double w3 = 0.5 * gw[static_cast<size_t>(k)];
                double c3 = c2 * t3;
                double jac = p4 * c1 * c2;
                double ww = std::sin(2*(c1-c2))*std::sin(2*(c1+c2))
                          * std::sin(2*(c1-c3))*std::sin(2*(c1+c3))
                          * std::sin(2*(c2-c3))*std::sin(2*(c2+c3));
                double wt = w1 * w2 * w3 * jac * ww;
                den += wt;
                num += wt * J_half_cartan(c1, c2, c3);
            }
        }
    }
    std::cout << "T2_weyl_vol=" << den << "\n";
    std::cout << "T2_E_Haar_Jhalf=" << (num / den) << "\n";

    // 3. T3: Exact CSWAP via eigenvalue closed form + U_d direct for d=4,5,6
    double J_cswap = 2.0 - (5.0 / 8.0) * std::log2(5.0);
    std::cout << "T3_J_CSWAP=" << J_cswap << "\n";
    for (int d : {3, 4, 5, 6}) {
        const int dS = 3;
        double d2 = static_cast<double>(d * d);
        double tr = static_cast<double>(d * d - dS * dS + 2);
        double pr = std::pow(static_cast<double>(dS * (d - dS) + 1), 2);
        double disc = std::sqrt(std::max(0.0, tr * tr - 4.0 * pr));
        std::vector<double> probs = {0.5 * (tr + disc) / d2, 0.5 * (tr - disc) / d2};
        for (int k = 0; k < dS * dS - 2; ++k) probs.push_back(1.0 / d2);
        std::cout << "T3_J_Ud_d" << d << "=" << shannon_entropy(probs) << "\n";
    }

    // 4. T4: Exact CNOT depolarizing root p_J + direct 16x16 Choi verification of 7-protocol 0/1-way 8/11 certificate!
    auto J_cnot_dep = [](double p) {
        std::vector<double> bd = {0.5*(1-p)+p/4, 0.5*(1-p)+p/4, p/4, p/4};
        double lhi = (1-p)/2 + p/8, llo = p/8;
        double habc = (-2*lhi*std::log2(lhi) - 6*llo*std::log2(llo));
        return 2.0 + shannon_entropy(bd) - 2.0 * habc;
    };
    double lo = 0.001, hi = 0.999;
    for (int it = 0; it < 100; ++it) {
        double mid = 0.5 * (lo + hi);
        if (J_cnot_dep(mid) > 0.0) lo = mid; else hi = mid;
    }
    std::cout << "T4_pJ_CNOT=" << 0.5 * (lo + hi) << "\n";
    std::cout << "T4_pJ_Uperf3=";
    {
        double lo3 = 0.001, hi3 = 0.999;
        for (int it = 0; it < 100; ++it) {
            double p = 0.5 * (lo3 + hi3);
            double lhi = (1-p)/3 + p/27, llo = p/27;
            double j = 4.0 * std::log2(3.0) - 2.0 * (-3*lhi*std::log2(lhi) - 24*llo*std::log2(llo));
            if (j > 0.0) lo3 = p; else hi3 = p;
        }
        std::cout << 0.5 * (lo3 + hi3) << "\n";
    }

    // Verify 7-protocol (0-comm local / 1-way, zero-entanglement) CNOT certificate
    // AND audit the 4 withdrawn 2-round protocols (each has J_sym = 1 => E >= 1/2 ebit)!
    Mat I2(2), X(2), Y(2), Z(2), H(2), S(2), Sdag(2), Rx_p(2);
    I2(0,0)=1; I2(1,1)=1;
    X(0,1)=1; X(1,0)=1;
    Y(0,1)=cd(0,-1); Y(1,0)=cd(0,1);
    Z(0,0)=1; Z(1,1)=-1;
    H(0,0)=invs; H(0,1)=invs; H(1,0)=invs; H(1,1)=-invs;
    S(0,0)=1; S(1,1)=cd(0,1);
    Sdag(0,0)=1; Sdag(1,1)=cd(0,-1);
    Rx_p(0,0)=invs; Rx_p(0,1)=cd(0,-invs); Rx_p(1,0)=cd(0,-invs); Rx_p(1,1)=invs;
    std::array<Mat, 4> paulis = {I2, X, Y, Z};
    Mat CNOT(4), SWAP(4);
    CNOT(0,0)=1; CNOT(1,1)=1; CNOT(2,3)=1; CNOT(3,2)=1;
    SWAP(0,0)=1; SWAP(1,2)=1; SWAP(2,1)=1; SWAP(3,3)=1;
    auto proj = [&](const Mat& P, int sgn) {
        Mat R(2);
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                R(i,j) = 0.5 * (I2(i,j) + static_cast<double>(sgn) * P(i,j));
        return R;
    };
    auto ket_bra = [](const std::array<cd, 2>& v, const std::array<cd, 2>& w) {
        Mat R(2);
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                R(i, j) = v[static_cast<size_t>(i)] * std::conj(w[static_cast<size_t>(j)]);
        return R;
    };
    const std::array<cd, 2> k0Z = {cd(1,0), cd(0,0)}, k1Z = {cd(0,0), cd(1,0)};
    const std::array<cd, 2> k0X = {cd(invs,0), cd(invs,0)}, k1X = {cd(invs,0), cd(-invs,0)};
    const std::array<cd, 2> k0Y = {cd(invs,0), cd(0,invs)}, k1Y = {cd(invs,0), cd(0,-invs)};
    auto choi_k = [](const std::vector<Mat>& Ks) {
        Mat chi(16);
        for (const auto& K : Ks) {
            std::vector<cd> v(16);
            for (int a = 0; a < 4; ++a)
                for (int c = 0; c < 4; ++c)
                    v[static_cast<size_t>(a*4+c)] = K(c, a) * 0.5;
            for (int r = 0; r < 16; ++r)
                for (int c = 0; c < 16; ++c)
                    chi(r, c) += v[static_cast<size_t>(r)] * std::conj(v[static_cast<size_t>(c)]);
        }
        return chi;
    };
    auto add_scaled = [](Mat& A, const Mat& B, double w) {
        for (size_t i = 0; i < A.a.size(); ++i) A.a[i] += w * B.a[i];
    };
    auto max_diff = [](const Mat& A, const Mat& B) {
        double mx = 0.0;
        for (size_t i = 0; i < A.a.size(); ++i) mx = std::max(mx, std::abs(A.a[i] - B.a[i]));
        return mx;
    };
    // mode: 0 = local (chi_ABCD = chi_AC x chi_BD),
    //       1 = 1-way A->B classical (chi_ABC = chi_AC x I/2),
    //       2 = 1-way B->A classical (chi_ABD = chi_BD x I/2),
    //       3 = 1-way A->B quantum (chi_ABCD = |v><v|_C x chi_ABD),
    //       4 = 1-way B->A quantum (chi_ABCD = |w><w|_D x chi_ABC).
    struct Proto {
        double w;
        int mode;
        std::array<cd, 2> fixed_ket;
        std::vector<Mat> Ks;
    };
    Mat SH = matmul(S, H);
    std::vector<Proto> protos = {
        {1.0/11.0, 0, k0Z, {kron(S, Rx_p)}},
        {1.0/11.0, 1, k0Z, {kron(proj(Z, +1), I2), kron(proj(Z, -1), X)}},
        {1.0/11.0, 2, k0Z, {kron(I2, proj(X, +1)), kron(Z, proj(X, -1))}},
        {2.0/11.0, 3, k0Y, {matmul(kron(ket_bra(k0Y, k0Y), SH), SWAP), matmul(kron(ket_bra(k0Y, k1Y), matmul(X, SH)), SWAP)}},
        {2.0/11.0, 3, k0X, {matmul(kron(ket_bra(k0X, k0Z), I2), SWAP), matmul(kron(ket_bra(k0X, k1Z), X), SWAP)}},
        {2.0/11.0, 4, k0Y, {matmul(kron(Rx_p, ket_bra(k0Y, k0X)), SWAP), matmul(kron(matmul(Z, Rx_p), ket_bra(k0Y, k1X)), SWAP)}},
        {2.0/11.0, 4, k0Z, {matmul(kron(S, ket_bra(k0Z, k0Y)), SWAP), matmul(kron(Sdag, ket_bra(k0Z, k1Y)), SWAP)}},
    };
    Mat chi_tot(16);
    double max_cptp_err = 0.0;
    double max_jsym = -1e9;
    double max_nosig_err = 0.0;
    for (const auto& pr : protos) {
        Mat comp(4);
        for (const auto& K : pr.Ks) add_scaled(comp, matmul(dagger(K), K), 1.0);
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                max_cptp_err = std::max(max_cptp_err, std::abs(comp(i,j) - (i==j ? 1.0 : 0.0)));
        Mat ck = choi_k(pr.Ks);
        double js = std::max(J_from_choi(ck, {2,2,2,2}), J_swap_from_choi(ck, {2,2,2,2}));
        max_jsym = std::max(max_jsym, js);
        // Verify exact one-way / decoupled-output structure directly on Choi matrix!
        if (pr.mode == 0) {
            Mat cAC = ptrace4(ck, {2,2,2,2}, (1<<0)|(1<<2));
            Mat cBD = ptrace4(ck, {2,2,2,2}, (1<<1)|(1<<3));
            Mat prod(16);
            for (int a=0;a<2;++a) for (int b=0;b<2;++b) for (int c=0;c<2;++c) for (int d=0;d<2;++d)
                for (int a2=0;a2<2;++a2) for (int b2=0;b2<2;++b2) for (int c2=0;c2<2;++c2) for (int d2=0;d2<2;++d2)
                    prod(a*8+b*4+c*2+d, a2*8+b2*4+c2*2+d2) = cAC(a*2+c, a2*2+c2) * cBD(b*2+d, b2*2+d2);
            max_nosig_err = std::max(max_nosig_err, max_diff(ck, prod));
        } else if (pr.mode == 1) {
            Mat cABC = ptrace4(ck, {2,2,2,2}, (1<<0)|(1<<1)|(1<<2));
            Mat cAC = ptrace4(ck, {2,2,2,2}, (1<<0)|(1<<2));
            Mat prod(8);
            for (int a=0;a<2;++a) for (int b=0;b<2;++b) for (int c=0;c<2;++c)
                for (int a2=0;a2<2;++a2) for (int b2=0;b2<2;++b2) for (int c2=0;c2<2;++c2)
                    prod(a*4+b*2+c, a2*4+b2*2+c2) = cAC(a*2+c, a2*2+c2) * (b == b2 ? 0.5 : 0.0);
            max_nosig_err = std::max(max_nosig_err, max_diff(cABC, prod));
        } else if (pr.mode == 2) {
            Mat cABD = ptrace4(ck, {2,2,2,2}, (1<<0)|(1<<1)|(1<<3));
            Mat cBD = ptrace4(ck, {2,2,2,2}, (1<<1)|(1<<3));
            Mat prod(8);
            for (int a=0;a<2;++a) for (int b=0;b<2;++b) for (int d=0;d<2;++d)
                for (int a2=0;a2<2;++a2) for (int b2=0;b2<2;++b2) for (int d2=0;d2<2;++d2)
                    prod(a*4+b*2+d, a2*4+b2*2+d2) = cBD(b*2+d, b2*2+d2) * (a == a2 ? 0.5 : 0.0);
            max_nosig_err = std::max(max_nosig_err, max_diff(cABD, prod));
        } else if (pr.mode == 3) {
            Mat fc = ket_bra(pr.fixed_ket, pr.fixed_ket);
            Mat cABD = ptrace4(ck, {2,2,2,2}, (1<<0)|(1<<1)|(1<<3));
            Mat prod(16);
            for (int a=0;a<2;++a) for (int b=0;b<2;++b) for (int c=0;c<2;++c) for (int d=0;d<2;++d)
                for (int a2=0;a2<2;++a2) for (int b2=0;b2<2;++b2) for (int c2=0;c2<2;++c2) for (int d2=0;d2<2;++d2)
                    prod(a*8+b*4+c*2+d, a2*8+b2*4+c2*2+d2) = fc(c, c2) * cABD(a*4+b*2+d, a2*4+b2*2+d2);
            max_nosig_err = std::max(max_nosig_err, max_diff(ck, prod));
        } else if (pr.mode == 4) {
            Mat fd = ket_bra(pr.fixed_ket, pr.fixed_ket);
            Mat cABC = ptrace4(ck, {2,2,2,2}, (1<<0)|(1<<1)|(1<<2));
            Mat prod(16);
            for (int a=0;a<2;++a) for (int b=0;b<2;++b) for (int c=0;c<2;++c) for (int d=0;d<2;++d)
                for (int a2=0;a2<2;++a2) for (int b2=0;b2<2;++b2) for (int c2=0;c2<2;++c2) for (int d2=0;d2<2;++d2)
                    prod(a*8+b*4+c*2+d, a2*8+b2*4+c2*2+d2) = fd(d, d2) * cABC(a*4+b*2+c, a2*4+b2*2+c2);
            max_nosig_err = std::max(max_nosig_err, max_diff(ck, prod));
        }
        Mat ctw(16);
        for (int ia = 0; ia < 4; ++ia)
            for (int ib = 0; ib < 4; ++ib) {
                Mat P = kron(paulis[static_cast<size_t>(ia)], paulis[static_cast<size_t>(ib)]);
                Mat Q = matmul(matmul(CNOT, P), CNOT);
                Mat Pt(4);
                for (int r = 0; r < 4; ++r)
                    for (int c = 0; c < 4; ++c) Pt(r, c) = P(c, r);
                Mat Utw = kron(Pt, Q);
                add_scaled(ctw, matmul(matmul(Utw, ck), dagger(Utw)), 1.0 / 16.0);
            }
        add_scaled(chi_tot, ctw, pr.w);
    }
    // Audit the 4 withdrawn 2-round protocols (confirm each has J_sym = 1 => E >= 1/2 ebit)
    std::vector<std::vector<Mat>> withdrawn = {
        {matmul(kron(proj(X, +1), I2), CNOT), matmul(kron(proj(X, -1), I2), CNOT)},
        {matmul(kron(proj(Y, +1), I2), CNOT), matmul(kron(proj(Y, -1), I2), CNOT)},
        {matmul(kron(I2, proj(Y, +1)), CNOT), matmul(kron(I2, proj(Y, -1)), CNOT)},
        {matmul(kron(I2, proj(Z, +1)), CNOT), matmul(kron(I2, proj(Z, -1)), CNOT)},
    };
    double withdrawn_min_jsym = 1e9;
    for (const auto& Ks : withdrawn) {
        Mat cw = choi_k(Ks);
        double js = std::max(J_from_choi(cw, {2,2,2,2}), J_swap_from_choi(cw, {2,2,2,2}));
        withdrawn_min_jsym = std::min(withdrawn_min_jsym, js);
    }
    Mat chi_cnot = choi_k({CNOT});
    Mat chi_tgt(16);
    add_scaled(chi_tgt, chi_cnot, 3.0 / 11.0);
    for (int i = 0; i < 16; ++i) chi_tgt(i, i) += (8.0 / 11.0) / 16.0;
    double max_choi_err = max_diff(chi_tot, chi_tgt);
    std::cout << "T4_cert_max_cptp_err=" << max_cptp_err << "\n";
    std::cout << "T4_cert_max_choi_err=" << max_choi_err << "\n";
    std::cout << "T4_cert_max_Jsym=" << max_jsym << "\n";
    std::cout << "T4_cert_max_nosig_err=" << max_nosig_err << "\n";
    std::cout << "T4_withdrawn_min_Jsym=" << withdrawn_min_jsym << "\n";

    // Also verify J_from_choi on CNOT at p=0.1 matches closed form!
    Mat chi_dep(16);
    add_scaled(chi_dep, chi_cnot, 0.9);
    for (int i = 0; i < 16; ++i) chi_dep(i, i) += 0.1 / 16.0;
    double j_dep_direct = J_from_choi(chi_dep, {2,2,2,2});
    double j_dep_swap = J_swap_from_choi(chi_dep, {2,2,2,2});
    std::cout << "T4_J_cnot_p01_direct=" << j_dep_direct << "\n";
    std::cout << "T4_J_cnot_p01_diff=" << std::abs(j_dep_direct - J_cnot_dep(0.1)) << "\n";
    std::cout << "T4_J_cnot_p01_swap_diff=" << std::abs(j_dep_direct - j_dep_swap) << "\n";
    return 0;
}
