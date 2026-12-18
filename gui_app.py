"""
Math 3 - Numerical Analysis Project
GUI: Jacobi vs Gauss-Seidel for solving linear systems.
Run:  python gui_app.py      (needs: numpy, matplotlib; Tkinter comes with Python)
"""
import tkinter as tk
from tkinter import ttk, messagebox
from tkinter.scrolledtext import ScrolledText

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from solver_core import run_analysis, build_figure

# ------------------------------------------------------------------ theme
C = {
    "bg":       "#F1F4F9",   # window background
    "card":     "#FFFFFF",   # panels
    "header":   "#14213D",   # top bar
    "header_fg": "#FFFFFF",
    "sub_fg":   "#AAB6D3",
    "accent":   "#2563EB",   # primary buttons
    "accent_h": "#1D4ED8",
    "accent_p": "#1E40AF",
    "text":     "#1F2937",
    "muted":    "#6B7280",
    "border":   "#D8DEE9",
    "ok":       "#15803D",
    "err":      "#B91C1C",
    "jacobi":   "#2563EB",
    "gs":       "#EA580C",
    "stripe":   "#F5F8FF",
    "sel":      "#DBEAFE",
}
FONT = ("Segoe UI", 10)
FONT_B = ("Segoe UI", 10, "bold")
FONT_H = ("Segoe UI", 11, "bold")
MONO = ("Consolas", 11)

EXAMPLE = """10x1 - x2 + 2x3 = 6
-x1 + 11x2 - x3 + 3x4 = 25
2x1 - x2 + 10x3 - x4 = -11
3x2 - x3 + 8x4 = 15"""

HELP = ("One equation per line, e.g.\n"
        "    4x + y - z = 7\n"
        "    x + 5y + 2z = -3\n"
        "    2x - y + 6z = 10\n"
        "Any variable names work (x, y, z, x1, x2 ...). Decimals and\n"
        "fractions (1/2) are allowed. Number of equations must equal\n"
        "number of variables.")


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Jacobi vs Gauss-Seidel - Linear Systems Solver")
        self.geometry("1280x780")
        self.minsize(1050, 660)
        self.configure(bg=C["bg"])
        self.canvas = None
        self.toolbar = None
        self._setup_style()
        self._build_header()
        self._build_statusbar()          # packed before body so it stays at the bottom
        body = ttk.Frame(self, style="Bg.TFrame")
        body.pack(fill="both", expand=True, padx=14, pady=14)
        self._build_left(body)
        self._build_right(body)
        self.bind("<Control-Return>", lambda e: self.solve())
        self.set_status("Ready. Enter a system of equations or load the example.")

    # ------------------------------------------------------------ styling
    def _setup_style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".", font=FONT, background=C["bg"], foreground=C["text"])
        s.configure("Bg.TFrame", background=C["bg"])
        s.configure("Card.TFrame", background=C["card"], relief="solid",
                    borderwidth=1, bordercolor=C["border"])
        s.configure("Inner.TFrame", background=C["card"])
        s.configure("Card.TLabel", background=C["card"], foreground=C["text"])
        s.configure("Title.TLabel", background=C["card"], foreground=C["header"], font=FONT_H)
        s.configure("Muted.TLabel", background=C["card"], foreground=C["muted"], font=("Segoe UI", 9))
        s.configure("TCheckbutton", background=C["card"], foreground=C["text"])
        s.map("TCheckbutton", background=[("active", C["card"])])

        s.configure("TEntry", fieldbackground="#FFFFFF", bordercolor=C["border"],
                    lightcolor=C["border"], darkcolor=C["border"], padding=5)
        s.map("TEntry", bordercolor=[("focus", C["accent"])], lightcolor=[("focus", C["accent"])])

        s.configure("Accent.TButton", background=C["accent"], foreground="#FFFFFF",
                    font=FONT_B, padding=(12, 9), borderwidth=0, focusthickness=0)
        s.map("Accent.TButton",
              background=[("pressed", C["accent_p"]), ("active", C["accent_h"])])
        s.configure("Ghost.TButton", background="#E8EDF5", foreground=C["text"],
                    padding=(12, 6), borderwidth=0, focusthickness=0)
        s.map("Ghost.TButton", background=[("pressed", "#CBD5E1"), ("active", "#DCE4F0")])

        s.configure("TNotebook", background=C["bg"], borderwidth=0, tabmargins=(0, 0, 0, 0))
        s.configure("TNotebook.Tab", background="#DDE3EE", foreground=C["muted"],
                    padding=(18, 9), font=FONT_B, borderwidth=0)
        s.map("TNotebook.Tab",
              background=[("selected", C["card"]), ("active", "#E9EEF7")],
              foreground=[("selected", C["accent"])])

        s.configure("Treeview", background="#FFFFFF", fieldbackground="#FFFFFF",
                    foreground=C["text"], rowheight=26, borderwidth=0, font=("Consolas", 10))
        s.configure("Treeview.Heading", background=C["header"], foreground="#FFFFFF",
                    font=FONT_B, padding=(6, 6), borderwidth=0, relief="flat")
        s.map("Treeview.Heading", background=[("active", "#1F3260")])
        s.map("Treeview", background=[("selected", C["sel"])], foreground=[("selected", C["text"])])

        s.configure("Jac.TLabelframe", background=C["card"], bordercolor=C["jacobi"])
        s.configure("Jac.TLabelframe.Label", background=C["card"], foreground=C["jacobi"], font=FONT_H)
        s.configure("GS.TLabelframe", background=C["card"], bordercolor=C["gs"])
        s.configure("GS.TLabelframe.Label", background=C["card"], foreground=C["gs"], font=FONT_H)

        s.configure("Vertical.TScrollbar", background="#CBD5E1", troughcolor=C["bg"],
                    bordercolor=C["bg"], arrowcolor=C["muted"])
        s.configure("Horizontal.TScrollbar", background="#CBD5E1", troughcolor=C["bg"],
                    bordercolor=C["bg"], arrowcolor=C["muted"])

    # ------------------------------------------------------------ header / status bar
    def _build_header(self):
        bar = tk.Frame(self, bg=C["header"])
        bar.pack(side="top", fill="x")
        inner = tk.Frame(bar, bg=C["header"])
        inner.pack(fill="x", padx=20, pady=12)
        tk.Label(inner, text="Linear Systems Solver", bg=C["header"], fg=C["header_fg"],
                 font=("Segoe UI", 17, "bold")).pack(side="left")
        tk.Label(inner, text="  Jacobi  vs  Gauss-Seidel", bg=C["header"], fg=C["sub_fg"],
                 font=("Segoe UI", 12)).pack(side="left", pady=(4, 0))
        tk.Label(inner, text="Math 3 - Numerical Analysis", bg=C["header"], fg=C["sub_fg"],
                 font=("Segoe UI", 10)).pack(side="right")
        tk.Frame(bar, bg=C["accent"], height=3).pack(fill="x")

    def _build_statusbar(self):
        bar = tk.Frame(self, bg="#E3E8F1")
        bar.pack(side="bottom", fill="x")
        self.status_dot = tk.Label(bar, text="\u25CF", bg="#E3E8F1", fg=C["muted"], font=("Segoe UI", 10))
        self.status_dot.pack(side="left", padx=(12, 4), pady=5)
        self.status = tk.Label(bar, text="", bg="#E3E8F1", fg=C["text"], font=("Segoe UI", 9), anchor="w")
        self.status.pack(side="left", fill="x", expand=True)
        tk.Label(bar, text="Ctrl+Enter = Solve", bg="#E3E8F1", fg=C["muted"],
                 font=("Segoe UI", 9)).pack(side="right", padx=12)

    def set_status(self, text, kind="info"):
        color = {"info": C["muted"], "ok": C["ok"], "err": C["err"]}[kind]
        self.status_dot.config(fg=color)
        self.status.config(text=text)

    # ------------------------------------------------------------ input panel
    def _build_left(self, parent):
        card = ttk.Frame(parent, style="Card.TFrame", padding=16)
        card.pack(side="left", fill="y")

        ttk.Label(card, text="1  Enter your equations", style="Title.TLabel").pack(anchor="w")
        ttk.Label(card, text=HELP, style="Muted.TLabel", justify="left").pack(anchor="w", pady=(4, 8))

        self.eq_box = ScrolledText(card, width=44, height=11, font=("Consolas", 12), undo=True,
                                   bg="#FBFCFE", fg=C["text"], insertbackground=C["accent"],
                                   relief="flat", padx=8, pady=8,
                                   highlightthickness=1, highlightbackground=C["border"],
                                   highlightcolor=C["accent"], selectbackground=C["sel"],
                                   selectforeground=C["text"])
        self.eq_box.pack(fill="x")

        row = ttk.Frame(card, style="Inner.TFrame")
        row.pack(fill="x", pady=8)
        ttk.Button(row, text="Load example", style="Ghost.TButton",
                   command=self.load_example).pack(side="left")
        ttk.Button(row, text="Clear", style="Ghost.TButton",
                   command=self.clear).pack(side="left", padx=6)

        ttk.Separator(card).pack(fill="x", pady=10)
        ttk.Label(card, text="2  Parameters", style="Title.TLabel").pack(anchor="w", pady=(0, 6))

        grid = ttk.Frame(card, style="Inner.TFrame")
        grid.pack(fill="x")
        self.tol_var = tk.StringVar(value="1e-6")
        self.iter_var = tk.StringVar(value="100")
        self.x0_var = tk.StringVar(value="")
        self.reorder_var = tk.BooleanVar(value=True)
        for r, (text, var) in enumerate((("Tolerance", self.tol_var),
                                         ("Max iterations", self.iter_var),
                                         ("Initial guess (blank = zeros)", self.x0_var))):
            ttk.Label(grid, text=text, style="Card.TLabel").grid(row=r, column=0, sticky="w", pady=4)
            ttk.Entry(grid, textvariable=var, width=18).grid(row=r, column=1, sticky="e", padx=(10, 0))
        grid.columnconfigure(0, weight=1)
        ttk.Label(card, text="Initial guess example: 0, 0, 0  (in the sorted variable order)",
                  style="Muted.TLabel").pack(anchor="w", pady=(2, 0))
        ttk.Checkbutton(card, text="Reorder equations automatically if needed",
                        variable=self.reorder_var).pack(anchor="w", pady=(10, 0))

        ttk.Button(card, text="Solve & Compare", style="Accent.TButton",
                   command=self.solve).pack(fill="x", pady=(18, 4))

    # ------------------------------------------------------------ results panel
    def _build_right(self, parent):
        right = ttk.Frame(parent, style="Bg.TFrame")
        right.pack(side="left", fill="both", expand=True, padx=(14, 0))
        self.nb = ttk.Notebook(right)
        self.nb.pack(fill="both", expand=True)

        self.tab_sum = ttk.Frame(self.nb, style="Inner.TFrame")
        self.tab_it = ttk.Frame(self.nb, style="Inner.TFrame")
        self.tab_plot = ttk.Frame(self.nb, style="Inner.TFrame")
        self.nb.add(self.tab_sum, text="  Summary & Comparison  ")
        self.nb.add(self.tab_it, text="  Iterations  ")
        self.nb.add(self.tab_plot, text="  Graphs  ")

        self.summary = ScrolledText(self.tab_sum, font=MONO, state="disabled", wrap="none",
                                    bg="#FFFFFF", fg=C["text"], relief="flat", padx=14, pady=12,
                                    highlightthickness=0, selectbackground=C["sel"],
                                    selectforeground=C["text"])
        self.summary.pack(fill="both", expand=True)
        self.summary.tag_configure("head", foreground=C["header"], font=("Consolas", 11, "bold"))
        self.summary.tag_configure("jac", foreground=C["jacobi"])
        self.summary.tag_configure("gs", foreground=C["gs"])

        self.trees = {}
        for name, style in (("Jacobi", "Jac.TLabelframe"), ("Gauss-Seidel", "GS.TLabelframe")):
            box = ttk.LabelFrame(self.tab_it, text=" " + name + " iterations ", style=style, padding=6)
            box.pack(fill="both", expand=True, padx=8, pady=6)
            tree = ttk.Treeview(box, show="headings", height=8)
            ys = ttk.Scrollbar(box, orient="vertical", command=tree.yview)
            xs = ttk.Scrollbar(box, orient="horizontal", command=tree.xview)
            tree.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
            ys.pack(side="right", fill="y")
            xs.pack(side="bottom", fill="x")
            tree.pack(fill="both", expand=True)
            tree.tag_configure("odd", background=C["stripe"])
            tree.tag_configure("even", background="#FFFFFF")
            tree.tag_configure("last", background="#DCFCE7", foreground=C["ok"])
            self.trees[name] = tree

        self.plot_hint = ttk.Label(self.tab_plot, text="Solve a system to see the graphs.",
                                   style="Card.TLabel", font=("Segoe UI", 11))
        self.plot_hint.pack(pady=40)

    # ------------------------------------------------------------ actions
    def load_example(self):
        self.clear()
        self.eq_box.insert("1.0", EXAMPLE)
        self.set_status("Example loaded. Press Solve & Compare.")

    def clear(self):
        self.eq_box.delete("1.0", "end")
        self.set_status("Cleared.")

    def solve(self):
        try:
            res = run_analysis(self.eq_box.get("1.0", "end"), self.x0_var.get(),
                               self.tol_var.get(), self.iter_var.get(), self.reorder_var.get())
        except ValueError as e:
            self.set_status("Input error: " + str(e).splitlines()[0], "err")
            messagebox.showerror("Input error", str(e))
            return
        except Exception as e:                      # unexpected problem: show it instead of crashing
            self.set_status("Unexpected error: " + repr(e), "err")
            messagebox.showerror("Unexpected error", repr(e))
            return
        self._show_summary(res)
        self._show_iterations(res)
        self._show_plot(res)
        self.set_status("Done. Variables (in order): " + ", ".join(res["variables"]), "ok")
        self.nb.select(self.tab_sum)

    def _show_summary(self, res):
        self.summary.config(state="normal")
        self.summary.delete("1.0", "end")
        self.summary.insert("1.0", res["summary"])
        # light colour hints: section lines and per-method lines
        last = int(self.summary.index("end-1c").split(".")[0])
        for ln in range(1, last + 1):
            text = self.summary.get(f"{ln}.0", f"{ln}.end")
            low = text.lower()
            if text.strip().startswith(("=", "#")) or (text.strip() and text.strip() == text.strip().upper()
                                                       and any(c.isalpha() for c in text)):
                self.summary.tag_add("head", f"{ln}.0", f"{ln}.end")
            elif "jacobi" in low and "gauss" not in low:
                self.summary.tag_add("jac", f"{ln}.0", f"{ln}.end")
            elif "gauss" in low:
                self.summary.tag_add("gs", f"{ln}.0", f"{ln}.end")
        self.summary.config(state="disabled")

    def _show_iterations(self, res):
        vs = res["variables"]
        for key, name in (("jacobi", "Jacobi"), ("gauss_seidel", "Gauss-Seidel")):
            tree = self.trees[name]
            tree.delete(*tree.get_children())
            cols = ["k"] + list(vs) + ["change"]
            tree["columns"] = cols
            for c in cols:
                tree.heading(c, text=c)
                tree.column(c, width=60 if c == "k" else 120, anchor="center", stretch=False)
            hist = res[key]["history"]
            for i, (k, xk, err) in enumerate(hist):
                tag = "last" if i == len(hist) - 1 else ("odd" if i % 2 else "even")
                tree.insert("", "end", tags=(tag,),
                            values=[k] + [f"{v:.6f}" for v in xk] + [f"{err:.3e}"])
            if hist:
                tree.see(tree.get_children()[-1])

    def _show_plot(self, res):
        for w in self.tab_plot.winfo_children():
            w.destroy()
        fig = build_figure(res)
        fig.patch.set_facecolor("#FFFFFF")
        bar = tk.Frame(self.tab_plot, bg=C["card"])
        bar.pack(side="bottom", fill="x")
        self.canvas = FigureCanvasTkAgg(fig, master=self.tab_plot)
        self.canvas.draw()
        self.toolbar = NavigationToolbar2Tk(self.canvas, bar)
        self.toolbar.update()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)


if __name__ == "__main__":
    App().mainloop()
