"""
Math 3 - Numerical Analysis Project
Core (everything except the GUI) for solving linear systems  A x = b  with  Jacobi  vs  Gauss-Seidel.

Sections:
  1) Numerical methods : jacobi, gauss_seidel, checks, compare
  2) Equation parser   : turns typed equations into A and b
  3) Analysis          : summary text + comparison figure used by the GUI
"""
import re
import time

import numpy as np
from matplotlib.figure import Figure



# ======================================================================
# 1) NUMERICAL METHODS
# ======================================================================
# ---------------------------------------------------------------- checks
def validate_system(A, b):
    """Basic input validation. Raises ValueError with a clear message."""
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float).flatten()
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("Matrix A must be square (n x n).")
    if b.size != A.shape[0]:
        raise ValueError("Vector b must have the same length as the number of rows of A.")
    if np.any(np.diag(A) == 0):
        raise ValueError("A has a zero on the main diagonal. Reorder the equations "
                         "(row swapping) so that no diagonal element is zero.")
    return A, b


def is_diagonally_dominant(A):
    """Strict row diagonal dominance: |a_ii| > sum_{j!=i} |a_ij|  (sufficient for convergence)."""
    d = np.abs(np.diag(A))
    off = np.sum(np.abs(A), axis=1) - d
    return bool(np.all(d > off))


def spectral_radius(A, method):
    """Spectral radius of the iteration matrix. The method converges for every x0 iff rho < 1."""
    D = np.diag(np.diag(A))
    L = np.tril(A, -1)
    U = np.triu(A, 1)
    if method == "jacobi":
        T = -np.linalg.inv(D) @ (L + U)
    else:  # gauss-seidel
        T = -np.linalg.inv(D + L) @ U
    return float(np.max(np.abs(np.linalg.eigvals(T))))


def reorder_rows(A, b):
    """
    Reorder the equations (rows) so the diagonal is as dominant as possible.
    Brute force for n <= 8, greedy otherwise. Returns (A2, b2, order, changed).
    """
    from itertools import permutations
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float).flatten()
    n = len(b)

    def score(perm):
        worst = np.inf
        for i, r in enumerate(perm):
            off = np.sum(np.abs(A[r])) - abs(A[r, i])
            worst = min(worst, abs(A[r, i]) / off if off > 0 else np.inf)
        return worst

    if n <= 8:
        best = max(permutations(range(n)), key=score)
    else:                                  # greedy: give each column the largest remaining pivot
        left, best = list(range(n)), []
        for i in range(n):
            r = max(left, key=lambda r: abs(A[r, i]))
            best.append(r)
            left.remove(r)
    order = list(best)
    return A[order], b[order], order, order != list(range(n))


# ---------------------------------------------------------------- methods
def jacobi(A, b, x0=None, tol=1e-6, max_iter=100):
    """x_i^(k+1) = ( b_i - sum_{j!=i} a_ij * x_j^(k) ) / a_ii   (uses only OLD values)"""
    A, b = validate_system(A, b)
    n = len(b)
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float).flatten()
    history = []          # list of (iteration, x copy, error)
    start = time.perf_counter()
    converged = False
    for k in range(1, max_iter + 1):
        x_new = np.empty(n)
        for i in range(n):
            s = sum(A[i, j] * x[j] for j in range(n) if j != i)
            x_new[i] = (b[i] - s) / A[i, i]
        err = float(np.max(np.abs(x_new - x)))            # infinity-norm of change
        history.append((k, x_new.copy(), err))
        x = x_new
        if err < tol:
            converged = True
            break
        if not np.all(np.isfinite(x)):                    # diverged to inf / nan
            break
    elapsed = time.perf_counter() - start
    return _result("Jacobi", A, b, x, history, converged, elapsed)


def gauss_seidel(A, b, x0=None, tol=1e-6, max_iter=100):
    """x_i^(k+1) = ( b_i - sum_{j<i} a_ij x_j^(k+1) - sum_{j>i} a_ij x_j^(k) ) / a_ii  (uses NEWEST values)"""
    A, b = validate_system(A, b)
    n = len(b)
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float).flatten()
    history = []
    start = time.perf_counter()
    converged = False
    for k in range(1, max_iter + 1):
        x_old = x.copy()
        for i in range(n):
            s1 = sum(A[i, j] * x[j] for j in range(i))            # already updated
            s2 = sum(A[i, j] * x_old[j] for j in range(i + 1, n)) # not yet updated
            x[i] = (b[i] - s1 - s2) / A[i, i]
        err = float(np.max(np.abs(x - x_old)))
        history.append((k, x.copy(), err))
        if err < tol:
            converged = True
            break
        if not np.all(np.isfinite(x)):
            break
    elapsed = time.perf_counter() - start
    return _result("Gauss-Seidel", A, b, x, history, converged, elapsed)


def _result(name, A, b, x, history, converged, elapsed):
    residual = float(np.max(np.abs(A @ x - b))) if np.all(np.isfinite(x)) else float("inf")
    return {
        "method": name,
        "x": x,
        "iterations": len(history),
        "converged": converged,
        "final_error": history[-1][2] if history else float("nan"),
        "residual": residual,          # max |A x - b|
        "time": elapsed,               # seconds
        "history": history,
    }


# ---------------------------------------------------------------- comparison
def compare(A, b, x0=None, tol=1e-6, max_iter=100):
    """Run both methods + exact solution and return everything needed for tables/graphs."""
    A, b = validate_system(A, b)
    try:
        exact = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        exact = None                                   # singular matrix
    rj = jacobi(A, b, x0, tol, max_iter)
    rg = gauss_seidel(A, b, x0, tol, max_iter)
    for r in (rj, rg):
        r["true_error"] = (float(np.max(np.abs(r["x"] - exact)))
                           if exact is not None and np.all(np.isfinite(r["x"])) else None)
    info = {
        "diagonally_dominant": is_diagonally_dominant(A),
        "rho_jacobi": spectral_radius(A, "jacobi"),
        "rho_gauss_seidel": spectral_radius(A, "gauss-seidel"),
    }
    return {"A": A, "b": b, "exact": exact, "jacobi": rj, "gauss_seidel": rg, "info": info}


def format_report(res):
    """Plain-text report (summary table + iteration tables)."""
    lines = []
    info = res["info"]
    lines.append(f"Strictly diagonally dominant : {info['diagonally_dominant']}")
    lines.append(f"Spectral radius  Jacobi      : {info['rho_jacobi']:.6f}  "
                 f"({'converges' if info['rho_jacobi'] < 1 else 'DIVERGES'})")
    lines.append(f"Spectral radius  Gauss-Seidel : {info['rho_gauss_seidel']:.6f}  "
                 f"({'converges' if info['rho_gauss_seidel'] < 1 else 'DIVERGES'})")
    if res["exact"] is not None:
        lines.append("Exact solution (numpy)        : " + np.array2string(res["exact"], precision=8))
    lines.append("")
    hdr = f"{'Method':<14}{'Iterations':>11}{'Converged':>11}{'Last change':>14}{'|Ax-b|max':>13}{'True error':>13}{'Time (s)':>12}"
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for r in (res["jacobi"], res["gauss_seidel"]):
        te = "n/a" if r["true_error"] is None else f"{r['true_error']:.2e}"
        lines.append(f"{r['method']:<14}{r['iterations']:>11}{str(r['converged']):>11}"
                     f"{r['final_error']:>14.2e}{r['residual']:>13.2e}{te:>13}{r['time']:>12.6f}")
    for r in (res["jacobi"], res["gauss_seidel"]):
        lines.append("")
        lines.append(f"--- {r['method']} iterations ---")
        for k, xk, err in r["history"]:
            lines.append(f"k={k:<3} x={np.array2string(xk, precision=6)}  change={err:.2e}")
    return "\n".join(lines)


# ======================================================================
# 2) EQUATION PARSER
# ======================================================================
_VAR = r"[A-Za-z_]\w*"
_NUM = r"(?:\d+\.?\d*|\.\d+)"
_FRAC = rf"{_NUM}(?:/{_NUM})?"


def _num(text):
    if "/" in text:
        p, q = text.split("/")
        if float(q) == 0:
            raise ValueError("division by zero")
        return float(p) / float(q)
    return float(text)


def _parse_side(side, line_no):
    """Return (dict var->coef, constant) for one side of an equation."""
    coefs, const = {}, 0.0
    s = side.replace(" ", "").replace("\u2212", "-").replace("\u00d7", "*")
    if s == "":
        raise ValueError(f"Equation {line_no}: one side of '=' is empty.")
    if "(" in s or ")" in s:
        raise ValueError(f"Equation {line_no}: parentheses are not supported, please expand them.")
    terms = re.findall(r"[+-]?[^+-]+", s)
    if "".join(terms) != s:
        raise ValueError(f"Equation {line_no}: could not understand '{side.strip()}'.")
    for t in terms:
        sign = -1.0 if t.startswith("-") else 1.0
        body = t.lstrip("+-")
        m = re.fullmatch(rf"({_FRAC})?\*?({_VAR})", body)          # 3x  /  3*x  /  x  /  1/2x
        m2 = re.fullmatch(rf"({_VAR})/({_NUM})", body)             # x/2
        mc = re.fullmatch(_FRAC, body)                             # constant
        try:
            if m:
                c = _num(m.group(1)) if m.group(1) else 1.0
                v = m.group(2)
                coefs[v] = coefs.get(v, 0.0) + sign * c
            elif m2:
                c = 1.0 / _num(m2.group(2))
                coefs[m2.group(1)] = coefs.get(m2.group(1), 0.0) + sign * c
            elif mc:
                const += sign * _num(body)
            else:
                raise ValueError
        except ValueError:
            raise ValueError(f"Equation {line_no}: could not understand the term '{t}'.")
    return coefs, const


def _natural_key(name):
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", name)]


def parse_equations(text):
    """
    Returns (A, b, variables).  Variables are sorted naturally (x1, x2, x10 ...).
    Raises ValueError with a readable message on any problem.
    """
    lines = [ln.strip() for ln in text.replace(";", "\n").splitlines()]
    lines = [ln for ln in lines if ln and not ln.startswith("#")]
    if not lines:
        raise ValueError("Please type at least one equation.")
    parsed = []
    for i, ln in enumerate(lines, 1):
        if ln.count("=") != 1:
            raise ValueError(f"Equation {i} must contain exactly one '=' sign:  {ln}")
        left, right = ln.split("=")
        cl, kl = _parse_side(left, i)
        cr, kr = _parse_side(right, i)
        row = dict(cl)
        for v, c in cr.items():
            row[v] = row.get(v, 0.0) - c
        parsed.append((row, kr - kl))              # sum(coef*var) = kr - kl

    variables = sorted({v for row, _ in parsed for v in row}, key=_natural_key)
    n = len(lines)
    if len(variables) == 0:
        raise ValueError("No variables found in the equations.")
    if len(variables) != n:
        raise ValueError(f"The system has {n} equation(s) but {len(variables)} variable(s) "
                         f"({', '.join(variables)}). They must be equal to get a square system.")
    A = np.array([[row.get(v, 0.0) for v in variables] for row, _ in parsed], dtype=float)
    b = np.array([rhs for _, rhs in parsed], dtype=float)
    return A, b, variables


def parse_vector(text, n, default=0.0):
    """Parse an initial guess like '0, 0, 0' (empty -> all zeros)."""
    text = text.strip()
    if not text:
        return np.full(n, default)
    parts = [p for p in re.split(r"[,\s;]+", text) if p]
    try:
        vals = [_num(p) for p in parts]
    except ValueError:
        raise ValueError("Initial guess must be numbers separated by commas, e.g. 0, 0, 0")
    if len(vals) != n:
        raise ValueError(f"Initial guess needs {n} value(s) but {len(vals)} were given.")
    return np.array(vals, dtype=float)


def format_system(A, b, variables):
    """Pretty text version of the parsed system (to show the user what was understood)."""
    out = []
    for i in range(len(b)):
        terms = []
        for j, v in enumerate(variables):
            c = A[i, j]
            if c == 0:
                continue
            sgn = "-" if c < 0 else "+"
            mag = abs(c)
            ctext = "" if mag == 1 else f"{mag:g}"
            terms.append((sgn, f"{ctext}{v}"))
        if not terms:
            out.append(f"0 = {b[i]:g}")
            continue
        s = ("-" if terms[0][0] == "-" else "") + terms[0][1]
        for sgn, t in terms[1:]:
            s += f" {sgn} {t}"
        out.append(f"{s} = {b[i]:g}")
    return "\n".join(out)


# ======================================================================
# 3) ANALYSIS (used by the GUI)
# ======================================================================
def run_analysis(eq_text, x0_text="", tol_text="1e-6", iter_text="100", auto_reorder=True):
    """Parse the user's input, solve with both methods and return everything the GUI needs."""
    # ---- parameters
    try:
        tol = float(tol_text)
        if tol <= 0:
            raise ValueError
    except ValueError:
        raise ValueError("Tolerance must be a positive number, e.g. 1e-6 or 0.001")
    try:
        max_iter = int(float(iter_text))
        if max_iter < 1:
            raise ValueError
    except ValueError:
        raise ValueError("Maximum iterations must be a whole number >= 1")

    # ---- equations
    A, b, variables = parse_equations(eq_text)
    x0 = parse_vector(x0_text, len(variables))

    notes = []
    if auto_reorder:
        A2, b2, order, changed = reorder_rows(A, b)
        if changed:
            notes.append("Equations were reordered automatically to make the diagonal as dominant "
                         "as possible (new order = original equations " +
                         ", ".join(str(i + 1) for i in order) + ").")
            A, b = A2, b2
    if np.any(np.diag(A) == 0):
        raise ValueError("A zero appears on the main diagonal, so Jacobi / Gauss-Seidel cannot start.\n"
                         "Try reordering the equations (or tick the automatic reorder option).")

    res = compare(A, b, x0=x0, tol=tol, max_iter=max_iter)
    res.update({"variables": variables, "notes": notes, "tol": tol, "max_iter": max_iter, "x0": x0})
    res["summary"] = build_summary(res)
    return res


def _conclusion(res):
    rj, rg = res["jacobi"], res["gauss_seidel"]
    cj, cg = rj["converged"], rg["converged"]
    if cj and cg:
        ij, ig = rj["iterations"], rg["iterations"]
        if ig < ij:
            s = (f"Both methods converged. Gauss-Seidel needed {ig} iterations vs {ij} for Jacobi "
                 f"(about {ij / ig:.1f}x fewer), because it uses the newest values immediately.")
        elif ig == ij:
            s = f"Both methods converged in the same number of iterations ({ij})."
        else:
            s = (f"Both methods converged. Here Jacobi was faster ({ij} vs {ig} iterations), "
                 f"which can happen for some matrices.")
        return s
    if cg and not cj:
        return "Only Gauss-Seidel converged; Jacobi did not reach the tolerance (it may diverge or be too slow)."
    if cj and not cg:
        return "Only Jacobi converged; Gauss-Seidel did not reach the tolerance."
    return ("Neither method converged within the limit. Check the diagonal dominance / spectral radius "
            "above, reorder the equations, or increase the maximum iterations.")


def build_summary(res):
    A, b, vs = res["A"], res["b"], res["variables"]
    info = res["info"]
    L = []
    L.append("SYSTEM (as understood" + (", after reordering" if res["notes"] else "") + ")")
    L.append(format_system(A, b, vs))
    L.append("")
    for n in res["notes"]:
        L.append("Note: " + n)
    if res["notes"]:
        L.append("")
    L.append(f"Tolerance = {res['tol']:g}    Max iterations = {res['max_iter']}    "
             f"Initial guess = {np.array2string(res['x0'], precision=4)}")
    L.append("")
    L.append("CONVERGENCE CHECK")
    L.append(f"  Strictly diagonally dominant : {'Yes' if info['diagonally_dominant'] else 'No'}"
             + ("" if info["diagonally_dominant"] else "  (not guaranteed, but may still converge)"))
    for name, key in (("Jacobi", "rho_jacobi"), ("Gauss-Seidel", "rho_gauss_seidel")):
        r = info[key]
        L.append(f"  Spectral radius {name:<13}: {r:.6f}  -> "
                 + ("converges (rho < 1)" if r < 1 else "will DIVERGE (rho >= 1)"))
    L.append("")
    L.append("COMPARISON")
    hdr = f"{'Method':<14}{'Iterations':>11}{'Converged':>11}{'Last change':>13}{'Residual':>12}{'True error':>12}{'Time (ms)':>11}"
    L.append(hdr)
    L.append("-" * len(hdr))
    for r in (res["jacobi"], res["gauss_seidel"]):
        te = "n/a" if r["true_error"] is None else f"{r['true_error']:.2e}"
        L.append(f"{r['method']:<14}{r['iterations']:>11}{('Yes' if r['converged'] else 'No'):>11}"
                 f"{r['final_error']:>13.2e}{r['residual']:>12.2e}{te:>12}{r['time'] * 1000:>11.3f}")
    L.append("")
    L.append("SOLUTION")
    w = max(len(v) for v in vs)
    ex = res["exact"]
    L.append(f"  {'':<{w}}  {'Jacobi':>16}{'Gauss-Seidel':>16}{'Exact':>16}")
    for i, v in enumerate(vs):
        e = f"{ex[i]:>16.8f}" if ex is not None else f"{'n/a':>16}"
        L.append(f"  {v:<{w}}  {res['jacobi']['x'][i]:>16.8f}{res['gauss_seidel']['x'][i]:>16.8f}{e}")
    L.append("")
    L.append("CONCLUSION")
    L.append("  " + _conclusion(res))
    return "\n".join(L)


def build_figure(res):
    """Two plots: error vs iteration (log scale) and number of iterations."""
    fig = Figure(figsize=(8, 4.2), dpi=100)
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)
    colors = {"Jacobi": "#d9534f", "Gauss-Seidel": "#2a7fbf"}
    for r in (res["jacobi"], res["gauss_seidel"]):
        ks = [h[0] for h in r["history"]]
        errs = [max(h[2], 1e-16) if np.isfinite(h[2]) else np.nan for h in r["history"]]
        ax1.semilogy(ks, errs, marker="o", ms=3, lw=1.5, label=r["method"], color=colors[r["method"]])
    ax1.axhline(res["tol"], color="gray", ls="--", lw=1, label="tolerance")
    ax1.set_xlabel("Iteration k")
    ax1.set_ylabel("max |x(k) - x(k-1)|")
    ax1.set_title("Convergence")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend()

    names = [res["jacobi"]["method"], res["gauss_seidel"]["method"]]
    its = [res["jacobi"]["iterations"], res["gauss_seidel"]["iterations"]]
    bars = ax2.bar(names, its, color=[colors[n] for n in names])
    for bar, r in zip(bars, (res["jacobi"], res["gauss_seidel"])):
        label = str(r["iterations"]) + ("" if r["converged"] else "\n(not converged)")
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), label,
                 ha="center", va="bottom", fontsize=9)
    ax2.set_ylabel("Iterations")
    ax2.set_title("Iterations needed")
    ax2.set_ylim(0, max(its) * 1.25 + 1)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    # quick console demo (no GUI)
    A = [[10, -1, 2, 0], [-1, 11, -1, 3], [2, -1, 10, -1], [0, 3, -1, 8]]
    b = [6, 25, -11, 15]
    print(format_report(compare(A, b, tol=1e-6, max_iter=100)))
