# Jacobi vs Gauss-Seidel - Linear Systems Solver

A desktop application (Python + Tkinter) that solves a system of linear equations `A x = b` with the **Jacobi** and **Gauss-Seidel** iterative methods, then compares them side by side: number of iterations, accuracy, time, and convergence behaviour.

> Math 3 - Numerical Analysis project.

## Features

- **Type equations naturally**, one per line (for example `4x + y - z = 7`). The program builds `A` and `b` for you.
- **Runs both methods** and compares them against the exact solution from NumPy.
- **Convergence check before solving:** strict diagonal dominance and the spectral radius of each iteration matrix (a method converges for every starting point when the spectral radius is below 1).
- **Automatic row reordering** to make the diagonal as dominant as possible (can be switched off).
- **Four result tabs:**
  - *Summary & Comparison*: parsed system, convergence check, comparison table, solutions, and a written conclusion.
  - *Step-by-Step*: replays every calculation, either per variable or per iteration, with Play / Pause / Next / Prev / Reset / Show all and a speed slider.
  - *Iterations*: a table of every iteration for each method.
  - *Graphs*: error versus iteration (log scale) and iterations needed, with the Matplotlib toolbar.
- **Clear error messages** for invalid input (non-square system, missing variables, zero on the diagonal, bad tolerance, and so on).
- Keyboard shortcut: `Ctrl + Enter` = Solve & Compare.

## Project structure

| File | Purpose |
|---|---|
| `gui_appN.py` | The Tkinter graphical interface |
| `solver_core.py` | Everything except the GUI: the two methods, convergence checks, equation parser, report text, and the comparison figure |

`solver_core.py` can also be used on its own. Running `python solver_core.py` prints a console comparison for a demo system.

## Requirements

- Python 3.8 or newer
- `numpy`
- `matplotlib`
- Tkinter (included with Python on Windows and macOS; on Linux install it with `sudo apt install python3-tk`)

```bash
pip install numpy matplotlib
```

## Run

Put both files in the same folder, then:

```bash
python gui_appN.py
```

## How to use

1. Type your equations in the box (or press **Load example**).
2. Set the parameters, or keep the defaults:

   | Parameter | Default | Meaning |
   |---|---|---|
   | Tolerance | `1e-6` | Stop when the largest change between two iterations is below this value |
   | Maximum iterations | `100` | Safety limit |
   | Initial guess | empty (all zeros) | Example: `0, 0, 0`, in the sorted variable order |
   | Reorder equations automatically | on | Rearranges rows for a more dominant diagonal |

3. Press **Solve & Compare**.

### Input format

- One equation per line (a semicolon `;` also separates equations). Lines starting with `#` are ignored.
- Any variable names: `x`, `y`, `x1`, `x2`, ... Variables are sorted naturally (`x1, x2, x10`).
- Decimals and fractions work: `0.5x`, `1/2x`, `x/2`, `3*x`.
- Variables and constants may appear on both sides of `=`.
- Parentheses are not supported, so expand them first.
- The number of equations must equal the number of variables.

## The methods

Jacobi uses only the values of the previous iteration:

```
x_i(k+1) = ( b_i - sum_{j != i} a_ij * x_j(k) ) / a_ii
```

Gauss-Seidel uses the newest values as soon as they are available:

```
x_i(k+1) = ( b_i - sum_{j < i} a_ij * x_j(k+1) - sum_{j > i} a_ij * x_j(k) ) / a_ii
```

Both stop when the largest change between two iterations drops below the tolerance, when the maximum number of iterations is reached, or when the values blow up (divergence).

## Example

Input (the built-in example):

```
10x1 - x2 + 2x3 = 6
-x1 + 11x2 - x3 + 3x4 = 25
2x1 - x2 + 10x3 - x4 = -11
3x2 - x3 + 8x4 = 15
```

Result with the default settings (tolerance `1e-6`, initial guess zeros):

| Method | Iterations | Converged | Spectral radius | Residual `max abs(Ax - b)` |
|---|---|---|---|---|
| Jacobi | 18 | Yes | 0.4264 | 3.69e-06 |
| Gauss-Seidel | 8 | Yes | 0.0898 | 4.22e-07 |

Exact solution: `x1 = 1, x2 = 2, x3 = -1, x4 = 1`. Gauss-Seidel needs about 2.2 times fewer iterations because it reuses the newest values immediately.

### Why reordering matters

The system `x + 3y = 5`, `2x + y = 5` is not diagonally dominant as typed, and both methods diverge (spectral radii 2.45 and 6.0). With automatic reordering the equations are swapped and both methods converge: 18 iterations for Jacobi and 10 for Gauss-Seidel.

## Author

- **Mostafa Embaby** — Computer Science (Machine Learning), Monufia National University  
  Email: `fawzymostafa646@gmail.com`
