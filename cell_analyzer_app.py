#!/usr/bin/env python3
"""
Cell Analyzer - healthy vs cancer cell fluorescence data
=========================================================
A desktop window (tkinter) for loading fluorescence measurements and running:
  * data inspection and cleaning
  * exploratory data analysis (EDA)
  * statistical tests between groups
  * Logistic Regression and SVM classification with cross-validated tuning
  * export of all tables, plots and trained models

Run:
    python cell_analyzer_app.py          (or press Run in Spyder)

Requirements:
    pip install pandas numpy scipy scikit-learn matplotlib seaborn openpyxl joblib

Data format:
    One row per cell/sample, one column with the class (e.g. healthy / cancer),
    and numeric fluorescence feature columns (intensity, area, ratio, ...).
"""

import queue
import sys
import threading
import traceback
import tkinter as tk
import tkinter.font as tkfont
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import joblib
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, auc, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ----------------------------------------------------------------------------
# Look and feel
# ----------------------------------------------------------------------------
BG = "#f3f5fa"
NAVY = "#1b2540"
NAVY_LIGHT = "#2c3a5e"
ACCENT = "#14a38b"
ACCENT_DARK = "#0e7c6a"
TEXT_MUTED = "#6b7280"
FONT = "Segoe UI"
PALETTE = ["#14a38b", "#e76f51", "#457b9d", "#e9c46a", "#8d6a9f", "#6c757d"]
CANCER_WORDS = ("cancer", "tumor", "tumour", "malig", "patient", "disease")
HEALTHY_WORDS = ("healthy", "normal", "benign", "control")
LABEL_NAMES = ("label", "class", "target", "diagnosis", "type", "group", "status",
               "cell_type", "celltype", "category", "condition", "y")


def class_colors(classes):
    cols = {}
    for c in classes:
        n = str(c).lower()
        if any(k in n for k in CANCER_WORDS):
            cols[c] = "#e76f51"
        elif any(k in n for k in HEALTHY_WORDS):
            cols[c] = "#14a38b"
    for c in classes:
        if c not in cols:
            cols[c] = next((p for p in PALETTE if p not in cols.values()), "#6c757d")
    return cols


# ----------------------------------------------------------------------------
# Data helpers
# ----------------------------------------------------------------------------
def read_table(path, sheet=None):
    p = Path(path)
    ext = p.suffix.lower()
    if ext in (".xlsx", ".xlsm", ".xls"):
        df = pd.read_excel(p, sheet_name=sheet or 0)
    else:
        df, last = None, None
        for enc in ("utf-8-sig", "utf-8", "cp1256", "latin-1"):
            try:
                if ext == ".tsv":
                    df = pd.read_csv(p, sep="\t", encoding=enc)
                else:
                    df = pd.read_csv(p, sep=None, engine="python", encoding=enc)
                break
            except UnicodeDecodeError as e:
                last = e
        if df is None:
            raise last
    # numbers stored as text (e.g. decimal commas) -> numeric
    for c in df.columns:
        if df[c].dtype == object and df[c].nunique() > 10:
            conv = pd.to_numeric(df[c], errors="coerce")
            if conv.notna().mean() < 0.9:
                conv = pd.to_numeric(df[c].astype(str).str.replace(",", ".", regex=False),
                                     errors="coerce")
            if conv.notna().mean() >= 0.9:
                df[c] = conv
    return df


def guess_label(df):
    for c in df.columns:
        if str(c).strip().lower() in LABEL_NAMES:
            return c
    for c in df.columns:
        if (df[c].dtype == object or df[c].dtype == bool) and df[c].nunique() <= 20:
            return c
    for c in df.columns:
        if df[c].nunique() <= 5:
            return c
    return df.columns[-1]


def guess_positive(classes):
    for c in classes:
        if any(k in str(c).lower() for k in CANCER_WORDS):
            return c
    return classes[-1] if classes else ""


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------
def benjamini_hochberg(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    prev = 1.0
    for rank, idx in enumerate(order[::-1], start=1):
        i = n - rank + 1
        prev = min(prev, p[idx] * n / i)
        adj[idx] = prev
    return adj


def statistical_analysis(d, label, feats, neg, pos):
    rows = []
    for c in feats:
        a = d.loc[d[label] == neg, c].dropna().values
        b = d.loc[d[label] == pos, c].dropna().values
        if len(a) < 3 or len(b) < 3:
            continue
        try:
            normal = stats.shapiro(a[:5000]).pvalue > 0.05 and stats.shapiro(b[:5000]).pvalue > 0.05
        except Exception:
            normal = False
        try:
            if normal:
                test, p = "Welch t-test", stats.ttest_ind(a, b, equal_var=False).pvalue
            else:
                test, p = "Mann-Whitney U", stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
        except Exception:
            test, p = "n/a", 1.0
        pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                         / (len(a) + len(b) - 2))
        dval = (b.mean() - a.mean()) / pooled if pooled > 0 else np.nan
        rows.append({"feature": c, f"mean_{neg}": a.mean(), f"mean_{pos}": b.mean(),
                     "test": test, "p_value": p, "cohens_d": dval})
    res = pd.DataFrame(rows)
    if res.empty:
        return None
    res["p_adj_BH"] = benjamini_hochberg(res["p_value"].fillna(1.0).values)
    res["significant"] = res["p_adj_BH"] < 0.05
    return res.sort_values("p_adj_BH").reset_index(drop=True)


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
def build_models(seed, thorough):
    def pipe(clf):
        return Pipeline([("imputer", SimpleImputer(strategy="median")),
                         ("scaler", StandardScaler()), ("clf", clf)])

    if thorough:
        lr_grid = {"clf__C": [0.01, 0.1, 1, 10, 100], "clf__class_weight": [None, "balanced"]}
        svm_grid = [
            {"clf__kernel": ["linear"], "clf__C": [0.1, 1, 10, 100],
             "clf__class_weight": [None, "balanced"]},
            {"clf__kernel": ["rbf"], "clf__C": [0.1, 1, 10, 100],
             "clf__gamma": ["scale", 0.01, 0.1, 1], "clf__class_weight": [None, "balanced"]},
        ]
    else:
        lr_grid = {"clf__C": [0.1, 1, 10], "clf__class_weight": [None, "balanced"]}
        svm_grid = [
            {"clf__kernel": ["linear"], "clf__C": [0.1, 1, 10]},
            {"clf__kernel": ["rbf"], "clf__C": [1, 10], "clf__gamma": ["scale"]},
        ]
    return {
        "Logistic Regression": (pipe(LogisticRegression(max_iter=5000, random_state=seed)), lr_grid),
        "SVM": (pipe(SVC(random_state=seed)), svm_grid),
    }


def run_analysis(df, label, feats, opts, log):
    res = {"label": label}

    # --- cleaning ---
    d = df.dropna(subset=[label]).copy()
    log(f"Rows without a label removed: {len(df) - len(d)}")
    n1 = len(d)
    d = d.drop_duplicates().reset_index(drop=True)
    log(f"Duplicate rows removed: {n1 - len(d)}")
    d[label] = d[label].astype(str)
    feats = [c for c in feats if d[c].notna().any()]
    if not feats:
        raise ValueError("No usable numeric feature columns.")

    rows = []
    for c in feats:
        q1, q3 = d[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((d[c] < lo) | (d[c] > hi)).sum())
        rows.append({"feature": c, "lower": lo, "upper": hi, "n_outliers": n_out})
        if opts["clip"] and n_out:
            d[c] = d[c].clip(lo, hi)
    res["outliers"] = pd.DataFrame(rows)
    log(f"Outliers found (1.5*IQR): {int(res['outliers']['n_outliers'].sum())} "
        f"({'clipped' if opts['clip'] else 'kept'})")

    classes = sorted(d[label].unique())
    if len(classes) < 2:
        raise ValueError("The label column needs at least two classes.")
    if len(classes) > 20:
        raise ValueError("The label column has too many unique values - is it a class column?")
    binary = len(classes) == 2
    if binary:
        pos = opts.get("positive") if opts.get("positive") in classes else classes[-1]
        neg = [c for c in classes if c != pos][0]
        class_names = [neg, pos]
    else:
        class_names = classes
        neg = pos = None
    idx = {c: i for i, c in enumerate(class_names)}
    y = d[label].map(idx).values
    X = d[feats].astype(float)
    res.update(clean=d, feats=feats, class_names=class_names, binary=binary, neg=neg, pos=pos)
    log(f"Classes: {class_names}   counts: {dict(zip(class_names, np.bincount(y)))}")
    if binary:
        log(f"Positive class (used for precision/recall): {pos}")

    # --- statistics ---
    if binary:
        res["stats"] = statistical_analysis(d, label, feats, neg, pos)
        if res["stats"] is not None:
            n_sig = int(res["stats"]["significant"].sum())
            log(f"Significant features (BH-adjusted p < 0.05): {n_sig} of {len(res['stats'])}")
    else:
        res["stats"] = None
        log("Statistical tests skipped (they need exactly two classes).")
    res["corr"] = d[feats].corr() if len(feats) > 1 else None

    # --- split ---
    try:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=opts["test_size"], stratify=y, random_state=opts["seed"])
    except ValueError as e:
        raise ValueError(f"Could not split the data (a class has too few samples?): {e}")
    cv_n = min(opts["cv"], int(np.bincount(y_tr).min()))
    if cv_n < 2:
        raise ValueError("The smallest class has too few training samples for cross-validation.")
    if cv_n != opts["cv"]:
        log(f"CV folds reduced to {cv_n} (smallest class is small).")
    cv = StratifiedKFold(n_splits=cv_n, shuffle=True, random_state=opts["seed"])
    scoring = "roc_auc" if binary else "f1_weighted"
    log(f"Train: {len(y_tr)}   Test: {len(y_te)}   CV folds: {cv_n}   scoring: {scoring}")

    # --- models ---
    models = {}
    avg = "binary" if binary else "weighted"
    for name, (pipe, grid) in build_models(opts["seed"], opts["thorough"]).items():
        if name not in opts["models"]:
            continue
        log(f"Tuning {name} ...")
        gs = GridSearchCV(pipe, grid, cv=cv, scoring=scoring, n_jobs=1)
        gs.fit(X_tr, y_tr)
        est = gs.best_estimator_
        pred = est.predict(X_te)
        score = est.decision_function(X_te)
        m = {"Model": name,
             "Accuracy": accuracy_score(y_te, pred),
             "Precision": precision_score(y_te, pred, average=avg, zero_division=0),
             "Recall": recall_score(y_te, pred, average=avg, zero_division=0),
             "F1": f1_score(y_te, pred, average=avg, zero_division=0),
             "ROC-AUC": roc_auc_score(y_te, score) if binary else np.nan,
             "CV score": gs.best_score_}
        coef = getattr(est.named_steps["clf"], "coef_", None)
        models[name] = {"est": est, "params": gs.best_params_, "metrics": m,
                        "pred": pred, "score": score,
                        "coef": None if coef is None else np.asarray(coef)}
        log(f"  best params: {gs.best_params_}")
        log(f"  CV {scoring}: {gs.best_score_:.4f}   test accuracy: {m['Accuracy']:.4f}"
            + (f"   test AUC: {m['ROC-AUC']:.4f}" if binary else ""))
    if not models:
        raise ValueError("Select at least one model.")
    res.update(models=models, y_test=y_te, X_test=X_te)
    key = "ROC-AUC" if binary else "F1"
    res["best"] = max(models, key=lambda n: models[n]["metrics"][key])
    res["summary"] = pd.DataFrame([v["metrics"] for v in models.values()])
    log(f"Best model on the test set: {res['best']}")
    return res


# ----------------------------------------------------------------------------
# Plot functions (all draw onto a matplotlib Figure)
# ----------------------------------------------------------------------------
def _finish(fig):
    try:
        fig.tight_layout()
    except Exception:
        pass


def draw_message(fig, text):
    fig.clear()
    fig.text(0.5, 0.5, text, ha="center", va="center", color=TEXT_MUTED, fontsize=12)


def draw_class_dist(fig, d, label, classes, colors):
    ax = fig.add_subplot(111)
    counts = [int((d[label] == c).sum()) for c in classes]
    bars = ax.bar(classes, counts, color=[colors[c] for c in classes], width=0.55)
    for b, n in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, n, str(n), ha="center", va="bottom", fontsize=10)
    ax.set_title("Class distribution")
    ax.set_ylabel("Number of cells")
    ax.spines[["top", "right"]].set_visible(False)
    _finish(fig)


def draw_hist(fig, d, label, feat, classes, colors):
    ax = fig.add_subplot(111)
    vals = d[feat].dropna()
    bins = np.histogram_bin_edges(vals, bins=30)
    xs = np.linspace(bins[0], bins[-1], 200)
    for c in classes:
        v = d.loc[d[label] == c, feat].dropna().values
        if len(v) == 0:
            continue
        ax.hist(v, bins=bins, alpha=0.4, density=True, color=colors[c], label=f"{c} (n={len(v)})")
        if len(v) > 2 and np.std(v) > 0:
            try:
                ax.plot(xs, stats.gaussian_kde(v)(xs), color=colors[c], lw=2)
            except Exception:
                pass
    ax.set_title(f"Distribution of {feat}")
    ax.set_xlabel(feat)
    ax.set_ylabel("Density")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    _finish(fig)


def _groups(d, label, feat, classes, min_n=2):
    keep = [c for c in classes if (d[label] == c).sum() >= min_n]
    return keep, [d.loc[d[label] == c, feat].dropna().values for c in keep]


def draw_box(fig, d, label, feat, classes, colors):
    ax = fig.add_subplot(111)
    keep, data = _groups(d, label, feat, classes, 1)
    bp = ax.boxplot(data, patch_artist=True, widths=0.5)
    for patch, c in zip(bp["boxes"], keep):
        patch.set_facecolor(colors[c])
        patch.set_alpha(0.6)
    for med in bp["medians"]:
        med.set_color("#222222")
    ax.set_xticks(range(1, len(keep) + 1))
    ax.set_xticklabels(keep)
    ax.set_title(f"{feat} by class")
    ax.set_ylabel(feat)
    ax.spines[["top", "right"]].set_visible(False)
    _finish(fig)


def draw_violin(fig, d, label, feat, classes, colors):
    ax = fig.add_subplot(111)
    keep, data = _groups(d, label, feat, classes, 2)
    parts = ax.violinplot(data, showmedians=True)
    for body, c in zip(parts["bodies"], keep):
        body.set_facecolor(colors[c])
        body.set_alpha(0.6)
    ax.set_xticks(range(1, len(keep) + 1))
    ax.set_xticklabels(keep)
    ax.set_title(f"{feat} by class")
    ax.set_ylabel(feat)
    ax.spines[["top", "right"]].set_visible(False)
    _finish(fig)


def draw_scatter(fig, d, label, f1, f2, classes, colors):
    ax = fig.add_subplot(111)
    for c in classes:
        s = d[d[label] == c]
        ax.scatter(s[f1], s[f2], s=14, alpha=0.6, color=colors[c], label=c)
    ax.set_xlabel(f1)
    ax.set_ylabel(f2)
    ax.set_title(f"{f2} vs {f1}")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    _finish(fig)


def draw_corr(fig, d, feats):
    if len(feats) < 2:
        draw_message(fig, "Select at least two features.")
        return
    ax = fig.add_subplot(111)
    sns.heatmap(d[feats].corr(), cmap="coolwarm", center=0, vmin=-1, vmax=1,
                annot=len(feats) <= 12, fmt=".2f", annot_kws={"size": 8},
                cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Feature correlation")
    _finish(fig)


def draw_effects(fig, st, neg, pos):
    ax = fig.add_subplot(111)
    r = st.sort_values("cohens_d", key=np.abs).tail(20)
    names = [f"{f} *" if s else f for f, s in zip(r["feature"], r["significant"])]
    ax.barh(names, r["cohens_d"], color=["#e76f51" if v > 0 else "#14a38b" for v in r["cohens_d"]])
    ax.axvline(0, color="#444", lw=0.8)
    ax.set_xlabel(f"Cohen's d  ({pos} - {neg});  * = significant after BH correction")
    ax.set_title("Effect size per feature")
    ax.spines[["top", "right"]].set_visible(False)
    _finish(fig)


def draw_confusion(fig, res):
    names = res["class_names"]
    items = list(res["models"].items())
    axes = np.atleast_1d(fig.subplots(1, len(items)))
    for ax, (name, m) in zip(axes, items):
        cm = confusion_matrix(res["y_test"], m["pred"], labels=range(len(names)))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=names, yticklabels=names, annot_kws={"size": 14})
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{name}\naccuracy {m['metrics']['Accuracy']:.3f}")
    _finish(fig)


def draw_roc(fig, res):
    if not res["binary"]:
        draw_message(fig, "ROC curves are shown for two-class problems only.")
        return
    ax = fig.add_subplot(111)
    for name, m in res["models"].items():
        fpr, tpr, _ = roc_curve(res["y_test"], m["score"])
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#999")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves (test set)")
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    _finish(fig)


def draw_importance(fig, res):
    items = [(n, m) for n, m in res["models"].items() if m["coef"] is not None]
    if not items:
        draw_message(fig, "No linear coefficients available for the chosen models.")
        return
    axes = np.atleast_1d(fig.subplots(1, len(items)))
    for ax, (name, m) in zip(axes, items):
        coef = m["coef"]
        coef = coef.ravel() if coef.shape[0] == 1 else np.abs(coef).mean(axis=0)
        order = np.argsort(np.abs(coef))[-15:]
        feats = np.array(res["feats"])[order]
        vals = coef[order]
        ax.barh(feats, vals, color=["#e76f51" if v > 0 else "#14a38b" for v in vals])
        ax.axvline(0, color="#444", lw=0.8)
        ax.set_title(f"{name}: standardized coefficients")
        if res["binary"]:
            ax.set_xlabel(f"towards '{res['pos']}'  >")
        ax.spines[["top", "right"]].set_visible(False)
    _finish(fig)


def draw_metrics(fig, res):
    ax = fig.add_subplot(111)
    cols = ["Accuracy", "Precision", "Recall", "F1"] + (["ROC-AUC"] if res["binary"] else [])
    summ = res["summary"].set_index("Model")[cols]
    x = np.arange(len(cols))
    w = 0.8 / len(summ)
    for i, (name, row) in enumerate(summ.iterrows()):
        bars = ax.bar(x + i * w - 0.4 + w / 2, row.values, w, label=name,
                      color=PALETTE[i % len(PALETTE)])
        for b, v in zip(bars, row.values):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(cols)
    ax.set_ylim(0, 1.1)
    ax.set_title("Test-set metrics")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    _finish(fig)


# ----------------------------------------------------------------------------
# Widgets
# ----------------------------------------------------------------------------
class PlotPane(ttk.Frame):
    def __init__(self, parent, figsize=(7, 4.5)):
        super().__init__(parent)
        self.fig = Figure(figsize=figsize, dpi=100, facecolor="white")
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self, pack_toolbar=False)
        self.toolbar.update()
        self.toolbar.pack(side="bottom", fill="x")
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def show(self, fn, *args):
        self.fig.clear()
        try:
            fn(self.fig, *args)
        except Exception as e:
            draw_message(self.fig, f"Could not draw this plot:\n{e}")
        self.canvas.draw_idle()

    def message(self, text):
        self.show(draw_message, text)


def make_table(parent, height=10):
    frame = ttk.Frame(parent)
    tree = ttk.Treeview(frame, show="headings", height=height)
    vs = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
    hs = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
    tree.configure(yscrollcommand=vs.set, xscrollcommand=hs.set)
    tree.grid(row=0, column=0, sticky="nsew")
    vs.grid(row=0, column=1, sticky="ns")
    hs.grid(row=1, column=0, sticky="ew")
    frame.rowconfigure(0, weight=1)
    frame.columnconfigure(0, weight=1)
    return frame, tree


def _fmt(v):
    if isinstance(v, (float, np.floating)):
        return "" if np.isnan(v) else f"{v:.4g}"
    return str(v)


def fill_table(tree, df, max_rows=300, min_w=90):
    tree.delete(*tree.get_children())
    cols = [str(c) for c in df.columns]
    tree["columns"] = cols
    for c in cols:
        tree.heading(c, text=c)
        tree.column(c, width=max(min_w, min(220, 9 * len(c) + 30)), anchor="w", stretch=False)
    for row in df.head(max_rows).itertuples(index=False):
        tree.insert("", "end", values=[_fmt(v) for v in row])


# ----------------------------------------------------------------------------
# Application
# ----------------------------------------------------------------------------
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Cell Analyzer - healthy vs cancer fluorescence")
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w, h = min(1380, sw - 60), min(840, sh - 90)
        self.geometry(f"{w}x{h}+{max(0, (sw - w) // 2)}+{max(0, (sh - h) // 3)}")
        self.minsize(1000, 620)
        self.configure(bg=BG)

        self.df = None
        self.res = None
        self.numeric_cols = []
        self.q = queue.Queue()
        self.running = False

        self.var_file = tk.StringVar(value="No file loaded")
        self.var_sheet = tk.StringVar()
        self.var_label = tk.StringVar()
        self.var_pos = tk.StringVar()
        self.var_test = tk.DoubleVar(value=0.2)
        self.var_cv = tk.IntVar(value=5)
        self.var_seed = tk.IntVar(value=42)
        self.var_grid = tk.StringVar(value="Quick")
        self.var_clip = tk.BooleanVar(value=False)
        self.var_lr = tk.BooleanVar(value=True)
        self.var_svm = tk.BooleanVar(value=True)
        self.var_status = tk.StringVar(value="Open a data file to begin.")
        self.var_kind = tk.StringVar(value="Class distribution")
        self.var_f1 = tk.StringVar()
        self.var_f2 = tk.StringVar()
        self.var_view = tk.StringVar(value="Confusion matrices")

        self._style()
        self._build_sidebar()
        self._build_main()
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self.after(120, self._poll)

    # ---------------- styling ----------------
    def _style(self):
        base = tkfont.nametofont("TkDefaultFont")
        base.configure(family=FONT, size=10)
        tkfont.nametofont("TkTextFont").configure(family=FONT, size=10)
        s = ttk.Style(self)
        try:
            s.theme_use("clam")
        except tk.TclError:
            pass
        s.configure("TFrame", background=BG)
        s.configure("TLabel", background=BG)
        s.configure("Side.TFrame", background=NAVY)
        s.configure("Side.TLabel", background=NAVY, foreground="#c9d3f0")
        s.configure("SideHead.TLabel", background=NAVY, foreground="#7f8fba",
                    font=(FONT, 8, "bold"))
        s.configure("Brand.TLabel", background=NAVY, foreground="white", font=(FONT, 17, "bold"))
        s.configure("BrandSub.TLabel", background=NAVY, foreground="#9fb0dd", font=(FONT, 9))
        s.configure("Side.TCheckbutton", background=NAVY, foreground="#c9d3f0")
        s.map("Side.TCheckbutton", background=[("active", NAVY)])
        s.configure("Side.TButton", background=NAVY_LIGHT, foreground="white",
                    padding=7, borderwidth=0)
        s.map("Side.TButton", background=[("active", "#3a4b78")])
        s.configure("Accent.TButton", background=ACCENT, foreground="white",
                    font=(FONT, 11, "bold"), padding=10, borderwidth=0)
        s.map("Accent.TButton", background=[("active", ACCENT_DARK), ("disabled", "#8aa39e")])
        s.configure("Header.TLabel", font=(FONT, 16, "bold"), foreground=NAVY)
        s.configure("Sub.TLabel", foreground=TEXT_MUTED)
        s.configure("TNotebook", background=BG, borderwidth=0)
        s.configure("TNotebook.Tab", padding=(18, 9), font=(FONT, 10, "bold"),
                    background="#dfe4f0", foreground="#44506e")
        s.map("TNotebook.Tab", background=[("selected", "white")],
              foreground=[("selected", ACCENT_DARK)])
        s.configure("Card.TFrame", background="white")
        s.configure("CardValue.TLabel", background="white", font=(FONT, 20, "bold"),
                    foreground=NAVY)
        s.configure("CardCap.TLabel", background="white", foreground=TEXT_MUTED)
        s.configure("Pane.TFrame", background="white")
        s.configure("Pane.TLabel", background="white")
        s.configure("Treeview", rowheight=24, background="white", fieldbackground="white",
                    borderwidth=0)
        s.configure("Treeview.Heading", font=(FONT, 10, "bold"), background="#e8ecf5",
                    padding=5)
        s.map("Treeview", background=[("selected", "#cfeee8")], foreground=[("selected", NAVY)])
        s.configure("Horizontal.TProgressbar", background=ACCENT, troughcolor="#dfe4f0",
                    borderwidth=0)

    # ---------------- sidebar ----------------
    def _head(self, parent, text):
        ttk.Label(parent, text=text.upper(), style="SideHead.TLabel").pack(
            anchor="w", pady=(14, 4))

    def _build_sidebar(self):
        side = ttk.Frame(self, style="Side.TFrame", width=320, padding=(18, 16))
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        self.side = side

        ttk.Label(side, text="Cell Analyzer", style="Brand.TLabel").pack(anchor="w")
        ttk.Label(side, text="Healthy vs cancer fluorescence",
                  style="BrandSub.TLabel").pack(anchor="w")

        # bottom buttons first so they stay visible
        bottom = ttk.Frame(side, style="Side.TFrame")
        bottom.pack(side="bottom", fill="x")
        self.progress = ttk.Progressbar(bottom, mode="indeterminate")
        self.btn_run = ttk.Button(bottom, text="Run analysis", style="Accent.TButton",
                                  command=self.start_analysis)
        self.btn_run.pack(fill="x")
        self.progress.pack(fill="x", pady=(6, 0))
        self.btn_export = ttk.Button(bottom, text="Export results...", style="Side.TButton",
                                     command=self.export_results, state="disabled")
        self.btn_export.pack(fill="x", pady=(8, 0))

        self._head(side, "1  Data")
        ttk.Button(side, text="Open data file...", style="Side.TButton",
                   command=self.browse).pack(fill="x")
        ttk.Label(side, textvariable=self.var_file, style="Side.TLabel",
                  wraplength=280).pack(anchor="w", pady=(4, 0))
        self.sheet_cb = ttk.Combobox(side, textvariable=self.var_sheet, state="disabled")
        self.sheet_cb.pack(fill="x", pady=(4, 0))
        self.sheet_cb.bind("<<ComboboxSelected>>", lambda e: self.load_path(self.path, self.var_sheet.get()))

        self._head(side, "2  Class column")
        self.label_cb = ttk.Combobox(side, textvariable=self.var_label, state="readonly")
        self.label_cb.pack(fill="x")
        self.label_cb.bind("<<ComboboxSelected>>", self.on_label_change)
        row = ttk.Frame(side, style="Side.TFrame")
        row.pack(fill="x", pady=(6, 0))
        ttk.Label(row, text="Positive class:", style="Side.TLabel").pack(side="left")
        self.pos_cb = ttk.Combobox(row, textvariable=self.var_pos, state="readonly", width=14)
        self.pos_cb.pack(side="left", padx=(8, 0), fill="x", expand=True)

        self._head(side, "3  Features")
        lbf = ttk.Frame(side, style="Side.TFrame")
        lbf.pack(fill="both", expand=True)
        self.lb = tk.Listbox(lbf, selectmode="extended", exportselection=False, height=6,
                             bg="#f3f5fa", relief="flat", highlightthickness=0,
                             activestyle="none", selectbackground=ACCENT, selectforeground="white")
        sb = ttk.Scrollbar(lbf, orient="vertical", command=self.lb.yview)
        self.lb.configure(yscrollcommand=sb.set)
        self.lb.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        br = ttk.Frame(side, style="Side.TFrame")
        br.pack(fill="x", pady=(4, 0))
        ttk.Button(br, text="All", style="Side.TButton", width=6,
                   command=lambda: self.lb.select_set(0, "end")).pack(side="left")
        ttk.Button(br, text="None", style="Side.TButton", width=6,
                   command=lambda: self.lb.select_clear(0, "end")).pack(side="left", padx=6)

        self._head(side, "4  Settings")
        g = ttk.Frame(side, style="Side.TFrame")
        g.pack(fill="x")
        ttk.Label(g, text="Test size", style="Side.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Spinbox(g, from_=0.1, to=0.5, increment=0.05, textvariable=self.var_test,
                    width=6).grid(row=0, column=1, padx=(6, 14))
        ttk.Label(g, text="CV folds", style="Side.TLabel").grid(row=0, column=2, sticky="w")
        ttk.Spinbox(g, from_=2, to=10, textvariable=self.var_cv, width=5).grid(
            row=0, column=3, padx=6)
        ttk.Label(g, text="Tuning", style="Side.TLabel").grid(row=1, column=0, sticky="w", pady=6)
        ttk.Combobox(g, textvariable=self.var_grid, values=["Quick", "Thorough"],
                     state="readonly", width=8).grid(row=1, column=1, padx=(6, 14))
        ttk.Label(g, text="Seed", style="Side.TLabel").grid(row=1, column=2, sticky="w")
        ttk.Spinbox(g, from_=0, to=9999, textvariable=self.var_seed, width=5).grid(
            row=1, column=3, padx=6)
        ttk.Checkbutton(side, text="Logistic Regression", variable=self.var_lr,
                        style="Side.TCheckbutton").pack(anchor="w", pady=(6, 0))
        ttk.Checkbutton(side, text="SVM", variable=self.var_svm,
                        style="Side.TCheckbutton").pack(anchor="w")
        ttk.Checkbutton(side, text="Clip outliers (1.5 x IQR)", variable=self.var_clip,
                        style="Side.TCheckbutton").pack(anchor="w")

    # ---------------- main area ----------------
    def _build_main(self):
        main = ttk.Frame(self, padding=(20, 16, 20, 16))
        main.pack(side="left", fill="both", expand=True)

        head = ttk.Frame(main)
        head.pack(fill="x")
        ttk.Label(head, text="Analysis workspace", style="Header.TLabel").pack(side="left")
        ttk.Label(head, textvariable=self.var_status, style="Sub.TLabel").pack(side="right")

        self.nb = ttk.Notebook(main)
        self.nb.pack(fill="both", expand=True, pady=(12, 0))

        # Data tab
        t = ttk.Frame(self.nb, padding=14, style="Pane.TFrame")
        self.nb.add(t, text="Data")
        tiles = ttk.Frame(t, style="Pane.TFrame")
        tiles.pack(fill="x")
        self.tiles = {}
        for i, cap in enumerate(["Rows", "Columns", "Missing values", "Duplicate rows", "Classes"]):
            f = ttk.Frame(tiles, style="Card.TFrame", padding=(16, 10))
            f.grid(row=0, column=i, padx=(0, 10), sticky="ew")
            tiles.columnconfigure(i, weight=1)
            v = ttk.Label(f, text="-", style="CardValue.TLabel")
            v.pack(anchor="w")
            ttk.Label(f, text=cap, style="CardCap.TLabel").pack(anchor="w")
            self.tiles[cap] = v
        self.lbl_counts = ttk.Label(t, text="", style="Pane.TLabel", foreground=TEXT_MUTED)
        self.lbl_counts.pack(anchor="w", pady=(10, 6))
        fr, self.tree_data = make_table(t)
        fr.pack(fill="both", expand=True)

        # Explore tab
        t = ttk.Frame(self.nb, padding=10, style="Pane.TFrame")
        self.nb.add(t, text="Explore")
        bar = ttk.Frame(t, style="Pane.TFrame")
        bar.pack(fill="x", pady=(0, 6))
        kinds = ["Class distribution", "Histogram + KDE", "Boxplot", "Violin",
                 "Scatter (feature vs feature)", "Correlation heatmap"]
        ttk.Label(bar, text="Plot:", style="Pane.TLabel").pack(side="left")
        c = ttk.Combobox(bar, textvariable=self.var_kind, values=kinds, state="readonly", width=26)
        c.pack(side="left", padx=(6, 14))
        c.bind("<<ComboboxSelected>>", self.refresh_explore)
        ttk.Label(bar, text="Feature:", style="Pane.TLabel").pack(side="left")
        self.f1_cb = ttk.Combobox(bar, textvariable=self.var_f1, state="readonly", width=22)
        self.f1_cb.pack(side="left", padx=(6, 14))
        self.f1_cb.bind("<<ComboboxSelected>>", self.refresh_explore)
        ttk.Label(bar, text="Y feature (scatter):", style="Pane.TLabel").pack(side="left")
        self.f2_cb = ttk.Combobox(bar, textvariable=self.var_f2, state="readonly", width=22)
        self.f2_cb.pack(side="left", padx=6)
        self.f2_cb.bind("<<ComboboxSelected>>", self.refresh_explore)
        self.explore = PlotPane(t)
        self.explore.pack(fill="both", expand=True)
        self.explore.message("Open a data file to explore it.")

        # Statistics tab
        t = ttk.Frame(self.nb, padding=10, style="Pane.TFrame")
        self.nb.add(t, text="Statistics")
        pw = ttk.PanedWindow(t, orient="vertical")
        pw.pack(fill="both", expand=True)
        top = ttk.Frame(pw, style="Pane.TFrame")
        fr, self.tree_stats = make_table(top, height=8)
        fr.pack(fill="both", expand=True)
        pw.add(top, weight=1)
        self.stats_plot = PlotPane(pw)
        self.stats_plot.message("Run the analysis to see statistical tests.")
        pw.add(self.stats_plot, weight=2)

        # Models tab
        t = ttk.Frame(self.nb, padding=10, style="Pane.TFrame")
        self.nb.add(t, text="Models")
        fr, self.tree_models = make_table(t, height=4)
        fr.pack(fill="x")
        self.lbl_params = ttk.Label(t, text="", style="Pane.TLabel", foreground=TEXT_MUTED,
                                    wraplength=1000, justify="left")
        self.lbl_params.pack(anchor="w", pady=6)
        bar = ttk.Frame(t, style="Pane.TFrame")
        bar.pack(fill="x", pady=(0, 6))
        ttk.Label(bar, text="View:", style="Pane.TLabel").pack(side="left")
        c = ttk.Combobox(bar, textvariable=self.var_view, state="readonly", width=26,
                         values=["Confusion matrices", "ROC curves", "Feature importance",
                                 "Metric comparison"])
        c.pack(side="left", padx=6)
        c.bind("<<ComboboxSelected>>", self.refresh_models)
        self.models_plot = PlotPane(t)
        self.models_plot.pack(fill="both", expand=True)
        self.models_plot.message("Run the analysis to train the models.")

        # Log tab
        t = ttk.Frame(self.nb, padding=10, style="Pane.TFrame")
        self.nb.add(t, text="Log")
        self.log_text = tk.Text(t, wrap="word", bg="#101828", fg="#d6e4ff", relief="flat",
                                font=("Consolas", 10), padx=10, pady=8)
        ls = ttk.Scrollbar(t, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=ls.set, state="disabled")
        self.log_text.pack(side="left", fill="both", expand=True)
        ls.pack(side="left", fill="y")

    # ---------------- helpers ----------------
    def log(self, msg):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", msg + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _selected_feats(self):
        return [self.lb.get(i) for i in self.lb.curselection()]

    def _labeled_df(self):
        label = self.var_label.get()
        if self.df is None or label not in self.df.columns:
            return None
        d = self.df.dropna(subset=[label]).copy()
        d[label] = d[label].astype(str)
        return d

    # ---------------- loading ----------------
    def browse(self):
        path = filedialog.askopenfilename(
            parent=self, title="Select your data file",
            filetypes=[("Data files", "*.csv *.xlsx *.xlsm *.xls *.tsv *.txt"), ("All files", "*.*")])
        if not path:
            return
        self.path = path
        sheet = None
        if Path(path).suffix.lower() in (".xlsx", ".xlsm", ".xls"):
            try:
                names = pd.ExcelFile(path).sheet_names
            except Exception as e:
                messagebox.showerror("Error", f"Could not read the Excel file:\n{e}")
                return
            self.sheet_cb.configure(values=names, state="readonly")
            self.var_sheet.set(names[0])
            sheet = names[0]
        else:
            self.sheet_cb.configure(values=[], state="disabled")
            self.var_sheet.set("")
        self.load_path(path, sheet)

    def load_path(self, path, sheet=None):
        self.path = path
        try:
            df = read_table(path, sheet)
        except Exception as e:
            messagebox.showerror("Error", f"Could not read the file:\n{e}")
            return
        if df.shape[1] < 2:
            messagebox.showerror("Error", "The file needs at least two columns (features + class).")
            return
        self.df = df
        self.res = None
        self.btn_export.configure(state="disabled")
        self.var_file.set(f"{Path(path).name}\n{df.shape[0]} rows x {df.shape[1]} columns")
        self.label_cb.configure(values=[str(c) for c in df.columns])
        self.var_label.set(str(guess_label(df)))
        self.log(f"Loaded {path}  ->  {df.shape[0]} rows x {df.shape[1]} columns")
        self.var_status.set("Data loaded. Check the class column and features, then run the analysis.")
        self.on_label_change()
        self.nb.select(0)

    def on_label_change(self, *_):
        if self.df is None:
            return
        label = self.var_label.get()
        if label not in self.df.columns:
            return
        # features
        self.numeric_cols = [c for c in self.df.select_dtypes(include=[np.number]).columns
                             if c != label]
        self.lb.delete(0, "end")
        for c in self.numeric_cols:
            self.lb.insert("end", c)
        self.lb.select_set(0, "end")
        self.f1_cb.configure(values=self.numeric_cols)
        self.f2_cb.configure(values=self.numeric_cols)
        if self.numeric_cols:
            self.var_f1.set(self.numeric_cols[0])
            self.var_f2.set(self.numeric_cols[1] if len(self.numeric_cols) > 1
                            else self.numeric_cols[0])
        # classes
        classes = sorted(self.df[label].dropna().astype(str).unique())
        self.pos_cb.configure(values=classes)
        self.var_pos.set(guess_positive(classes))
        # tiles
        df = self.df
        self.tiles["Rows"].configure(text=f"{len(df):,}")
        self.tiles["Columns"].configure(text=str(df.shape[1]))
        self.tiles["Missing values"].configure(text=f"{int(df.isna().sum().sum()):,}")
        self.tiles["Duplicate rows"].configure(text=f"{int(df.duplicated().sum()):,}")
        self.tiles["Classes"].configure(text=str(len(classes)))
        counts = df[label].astype(str).value_counts()
        if len(classes) > 20:
            self.lbl_counts.configure(text="Warning: this column has many unique values - "
                                           "is it really the class column?")
        else:
            self.lbl_counts.configure(
                text="Class counts:   " + "     ".join(f"{k}: {v}" for k, v in counts.items()))
        fill_table(self.tree_data, df)
        self.refresh_explore()

    # ---------------- explore ----------------
    def refresh_explore(self, *_):
        d = self._labeled_df()
        if d is None:
            return
        label = self.var_label.get()
        classes = sorted(d[label].unique())
        if len(classes) > 20:
            self.explore.message("The class column has too many unique values.")
            return
        colors = class_colors(classes)
        kind, f1, f2 = self.var_kind.get(), self.var_f1.get(), self.var_f2.get()
        need_feat = kind not in ("Class distribution", "Correlation heatmap")
        if need_feat and f1 not in d.columns:
            self.explore.message("No numeric feature columns available.")
            return
        if kind == "Class distribution":
            self.explore.show(draw_class_dist, d, label, classes, colors)
        elif kind == "Histogram + KDE":
            self.explore.show(draw_hist, d, label, f1, classes, colors)
        elif kind == "Boxplot":
            self.explore.show(draw_box, d, label, f1, classes, colors)
        elif kind == "Violin":
            self.explore.show(draw_violin, d, label, f1, classes, colors)
        elif kind.startswith("Scatter"):
            self.explore.show(draw_scatter, d, label, f1, f2, classes, colors)
        else:
            feats = self._selected_feats() or self.numeric_cols
            self.explore.show(draw_corr, d, feats)

    # ---------------- analysis ----------------
    def start_analysis(self):
        if self.running:
            return
        if self.df is None:
            messagebox.showwarning("No data", "Open a data file first.")
            return
        label = self.var_label.get()
        feats = self._selected_feats()
        if not feats:
            messagebox.showwarning("No features", "Select at least one feature column.")
            return
        models = [n for n, v in (("Logistic Regression", self.var_lr), ("SVM", self.var_svm))
                  if v.get()]
        if not models:
            messagebox.showwarning("No model", "Select at least one model.")
            return
        try:
            opts = {"test_size": float(self.var_test.get()), "cv": int(self.var_cv.get()),
                    "seed": int(self.var_seed.get())}
        except (tk.TclError, ValueError):
            messagebox.showwarning("Settings", "Please check the numbers in Settings.")
            return
        opts.update(clip=self.var_clip.get(), thorough=self.var_grid.get() == "Thorough",
                    models=models, positive=self.var_pos.get())
        self.running = True
        self.btn_run.configure(state="disabled")
        self.progress.start(12)
        self.var_status.set("Running analysis ...")
        self.nb.select(self.nb.index("end") - 1)  # Log tab
        self.log("=" * 50)
        self.log(f"Analysis started: label='{label}', {len(feats)} features, models={models}")
        threading.Thread(target=self._worker, args=(self.df.copy(), label, feats, opts),
                         daemon=True).start()

    def _worker(self, df, label, feats, opts):
        try:
            res = run_analysis(df, label, feats, opts, lambda m: self.q.put(("log", m)))
            self.q.put(("done", res))
        except Exception as e:
            self.q.put(("error", (str(e), traceback.format_exc())))

    def _poll(self):
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "log":
                    self.log(payload)
                elif kind == "done":
                    self._finish_ok(payload)
                elif kind == "error":
                    self._finish_error(*payload)
        except queue.Empty:
            pass
        self.after(120, self._poll)

    def _finish_error(self, msg, tb):
        self.running = False
        self.progress.stop()
        self.btn_run.configure(state="normal")
        self.log(tb)
        self.var_status.set("Analysis failed - see the Log tab.")
        messagebox.showerror("Analysis failed", msg)

    def _finish_ok(self, res):
        self.running = False
        self.progress.stop()
        self.btn_run.configure(state="normal")
        self.btn_export.configure(state="normal")
        self.res = res

        # statistics
        if res["stats"] is not None:
            fill_table(self.tree_stats, res["stats"])
            self.stats_plot.show(draw_effects, res["stats"], res["neg"], res["pos"])
        else:
            fill_table(self.tree_stats, pd.DataFrame({"info": ["Not available for this data"]}))
            self.stats_plot.message("Statistical tests need exactly two classes.")

        # models
        fill_table(self.tree_models, res["summary"], min_w=95)
        self.lbl_params.configure(text="Best parameters:   " + "      ".join(
            f"{n}: {m['params']}" for n, m in res["models"].items()))
        self.refresh_models()

        best = res["best"]
        bm = res["models"][best]["metrics"]
        self.var_status.set(f"Done. Best model: {best}   accuracy {bm['Accuracy']:.3f}"
                            + (f"   AUC {bm['ROC-AUC']:.3f}" if res["binary"] else ""))
        self.nb.select(3)  # Models tab

    def refresh_models(self, *_):
        if self.res is None:
            return
        fn = {"Confusion matrices": draw_confusion, "ROC curves": draw_roc,
              "Feature importance": draw_importance,
              "Metric comparison": draw_metrics}[self.var_view.get()]
        self.models_plot.show(fn, self.res)

    # ---------------- export ----------------
    def export_results(self):
        if self.res is None:
            return
        folder = filedialog.askdirectory(parent=self, title="Choose a folder for the results")
        if not folder:
            return
        out = Path(folder) / "cell_analyzer_results"
        out.mkdir(exist_ok=True)
        r = self.res
        try:
            r["clean"].to_csv(out / "cleaned_data.csv", index=False)
            r["outliers"].to_csv(out / "outlier_report.csv", index=False)
            r["summary"].to_csv(out / "summary_metrics.csv", index=False)
            if r["stats"] is not None:
                r["stats"].to_csv(out / "statistical_tests.csv", index=False)
            if r["corr"] is not None:
                r["corr"].to_csv(out / "correlation_matrix.csv")
            for name, m in r["models"].items():
                joblib.dump({"model": m["est"], "class_names": r["class_names"],
                             "features": r["feats"]},
                            out / f"model_{name.lower().replace(' ', '_')}.joblib")

            def save(fn, fname, size, *args):
                fig = Figure(figsize=size, facecolor="white")
                fn(fig, *args)
                fig.savefig(out / fname, dpi=200)

            n = len(r["models"])
            d = r["clean"]
            label = r["label"]
            classes = sorted(d[label].unique())
            colors = class_colors(classes)
            save(draw_confusion, "confusion_matrices.png", (4.6 * n, 4.2), r)
            save(draw_roc, "roc_curves.png", (6, 5), r)
            save(draw_importance, "feature_importance.png", (6 * n, 5), r)
            save(draw_metrics, "metric_comparison.png", (7, 4.5), r)
            save(draw_class_dist, "class_distribution.png", (5, 4.2), d, label, classes, colors)
            save(draw_corr, "correlation_heatmap.png", (7, 6), d, r["feats"])
            if r["stats"] is not None:
                save(draw_effects, "effect_sizes.png", (7, 6), r["stats"], r["neg"], r["pos"])
        except Exception as e:
            self.log(traceback.format_exc())
            messagebox.showerror("Export failed", str(e))
            return
        self.log(f"Results exported to {out}")
        messagebox.showinfo("Export complete", f"Saved to:\n{out}")


def main():
    try:  # sharper text on Windows high-DPI screens
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
