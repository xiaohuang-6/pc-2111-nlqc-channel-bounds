"""Shared exact arithmetic, interval certification, and deterministic IO helpers for PC-2111."""
from __future__ import annotations

import json
import os
import pathlib
import sys

if (not __debug__) or (os.environ.get("PYTHONOPTIMIZE", "") != ""):
    sys.stderr.write("ERROR: Optimized Python mode (-O / PYTHONOPTIMIZE) is refused.\n")
    raise SystemExit(1)

import flint
import mpmath as mp
import sympy as sp

DPS = 80
flint.ctx.dps = DPS
mp.mp.dps = DPS
mp.iv.dps = DPS

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"


def refuse_optimized() -> None:
    if (not __debug__) or (os.environ.get("PYTHONOPTIMIZE", "") != ""):
        raise RuntimeError("Optimized Python mode (-O / PYTHONOPTIMIZE) is refused.")


def arb_fmt(x: flint.arb, digits: int = 30) -> str:
    return x.str(digits, radius=False)


def arb_rad_str(x: flint.arb) -> str:
    rad = x.rad()
    if rad == 0:
        return "0"
    return f"{float(rad.upper()):.3e}"


def arb_cert_dict(x: flint.arb, iv_x=None, digits: int = 30) -> dict:
    out = {
        "mid": arb_fmt(x, digits),
        "arb_radius_upper": arb_rad_str(x),
    }
    if iv_x is not None:
        a = mp.mpf(iv_x.a)
        b = mp.mpf(iv_x.b)
        out["mpmath_iv_width"] = f"{float(b - a):.3e}"
        mid_iv = (a + b) / 2
        diff = abs(float(mp.mpf(x.mid().str(40, radius=False)) - mid_iv))
        assert diff < 1e-35, f"arb vs mpmath.iv mismatch: {diff}"
        out["arb_vs_iv_diff"] = f"{diff:.3e}"
    return out


def arb_h_bin(p: flint.arb) -> flint.arb:
    """Binary Shannon entropy h(p) = -p log2(p) - (1-p) log2(1-p) in Arb with endpoint guard."""
    ln2 = flint.arb.const_log2()
    one = flint.arb(1)
    q = one - p
    out = flint.arb(0)
    if p.lower() > 0:
        out -= p * p.log()
    elif p.upper() <= 0:
        pass
    else:
        raise ValueError(f"Unresolved zero endpoint in arb_h_bin: p={p}")
    if q.lower() > 0:
        out -= q * q.log()
    elif q.upper() <= 0:
        pass
    else:
        raise ValueError(f"Unresolved one endpoint in arb_h_bin: 1-p={q}")
    return out / ln2


def iv_h_bin(p):
    """Binary Shannon entropy in 80-dps mpmath.iv."""
    ln2 = mp.iv.log(2)
    q = mp.iv.mpf(1) - p
    out = mp.iv.mpf(0)
    if p.a > 0:
        out -= p * mp.iv.log(p)
    elif p.b > 0:
        raise ValueError("Unresolved zero endpoint in iv_h_bin")
    if q.a > 0:
        out -= q * mp.iv.log(q)
    elif q.b > 0:
        raise ValueError("Unresolved one endpoint in iv_h_bin")
    return out / ln2


def arb_entropy_vec(probs: list[flint.arb]) -> flint.arb:
    ln2 = flint.arb.const_log2()
    out = flint.arb(0)
    for p in probs:
        if p.upper() <= 0:
            continue
        if p.lower() <= 0:
            raise ValueError(f"Unresolved zero probability interval: {p}")
        out -= p * p.log()
    return out / ln2


def iv_entropy_vec(probs: list) -> object:
    ln2 = mp.iv.log(2)
    out = mp.iv.mpf(0)
    for p in probs:
        if p.b <= 0:
            continue
        if p.a <= 0:
            raise ValueError(f"Unresolved zero probability interval: {p}")
        out -= p * mp.iv.log(p)
    return out / ln2


def sympy_partial_trace(rho: sp.Matrix, dims: list[int], keep: list[int]) -> sp.Matrix:
    """Exact symbolic partial trace of a multipartite density matrix."""
    n = len(dims)
    drop = [i for i in range(n) if i not in keep]
    out_dim = 1
    for k in keep:
        out_dim *= dims[k]
    strides = [1] * n
    for i in range(n - 2, -1, -1):
        strides[i] = strides[i + 1] * dims[i + 1]

    def idx_to_multi(idx: int) -> list[int]:
        res = [0] * n
        for i in range(n):
            res[i] = (idx // strides[i]) % dims[i]
        return res

    def multi_to_idx(coords: list[int]) -> int:
        s = 0
        for i in range(n):
            s += coords[i] * strides[i]
        return s

    keep_strides = [1] * len(keep)
    for i in range(len(keep) - 2, -1, -1):
        keep_strides[i] = keep_strides[i + 1] * dims[keep[i + 1]]

    def keep_multi(kidx: int) -> list[int]:
        return [(kidx // keep_strides[i]) % dims[keep[i]] for i in range(len(keep))]

    def iter_drop():
        total = 1
        for d in drop:
            total *= dims[d]
        for x in range(total):
            coords = {}
            rem = x
            for d in reversed(drop):
                coords[d] = rem % dims[d]
                rem //= dims[d]
            yield coords

    drop_list = list(iter_drop())
    M = sp.zeros(out_dim, out_dim)
    for r in range(out_dim):
        rc = keep_multi(r)
        for c in range(out_dim):
            cc = keep_multi(c)
            acc = sp.Integer(0)
            for dc in drop_list:
                row_m = [0] * n
                col_m = [0] * n
                for pos, k in enumerate(keep):
                    row_m[k] = rc[pos]
                    col_m[k] = cc[pos]
                for d, v in dc.items():
                    row_m[d] = v
                    col_m[d] = v
                acc += rho[multi_to_idx(row_m), multi_to_idx(col_m)]
            M[r, c] = sp.simplify(acc)
    return M


def sympy_choi_from_isom(W: sp.Matrix, dA: int, dB: int) -> sp.Matrix:
    """Exact pure Choi state chi_{ABCD} of an isometry W_{A'B'->CD}."""
    dC_dD = W.rows
    assert W.cols == dA * dB
    vec = sp.zeros(dA * dB * dC_dD, 1)
    norm = sp.sqrt(sp.Integer(dA * dB))
    for a in range(dA):
        for b in range(dB):
            in_col = a * dB + b
            base = (a * dB + b) * dC_dD
            for o in range(dC_dD):
                vec[base + o, 0] = W[o, in_col] / norm
    return vec * vec.H


def write_json(path: pathlib.Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, sort_keys=True, indent=2) + "\n"
    path.write_text(text, encoding="utf-8")


def read_json(path: pathlib.Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
