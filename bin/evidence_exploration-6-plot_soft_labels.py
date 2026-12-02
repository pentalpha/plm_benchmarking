import os
import sys
import json
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.path as mpath
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
from matplotlib.colors import to_rgba
import seaborn as sns
from scipy import stats
import openpyxl

try:
    from mlxtend.frequent_patterns import apriori, association_rules
    HAS_MLXTEND = True
except ImportError:
    HAS_MLXTEND = False

# =============================================================================
# CONSTANTS & LABEL MAPPINGS
# =============================================================================
SOFT_LABEL_COLORS = {
    "phylo": "#250C6F",             # Deep Ultramarine Navy
    "curated": "#2D5CCB",           # Bright Royal Blue
    "conditional_not": "#6D863C",   # Olive Green
    "Random False Val": "#FFF200",  # Luminous Golden Yellow
    "curated_not": "#ff5d00",       # Bright Tangerine-Orange
    "derived_not": "#d90429",       # Pure Crimson Red
    "phylo_not": "#4D1400",         # Deep Espresso / Umber
}

# Explicit intuitive legend order requested for Panel A: py-, de-, cu-, rd-, co-, cu+, py+
LEGEND_LABEL_ORDER = [
    "phylo_not",
    "derived_not",
    "curated_not",
    "Random False Val",
    "conditional_not",
    "curated",
    "phylo",
]

NEG_LABELS = [
    "conditional_not",
    "Random False Val",
    "curated_not",
    "derived_not",
    "phylo_not",
]

POS_LABELS = [
    "phylo",
    "curated",
]

REAL_NEG_COLS = ["derived_not", "phylo_not", "curated_not"]
VIRT_NEG_COLS = ["Random False Val", "conditional_not"]
ONTOLOGIES = ["MF", "BP", "CC"]
ONTOLOGY_TITLES = {
    "MF": "Molecular Function (MF)",
    "BP": "Biological Process (BP)",
    "CC": "Cellular Component (CC)",
}

ELITE_THRESHOLD = 0.90

# Nuclear rules ordered strictly by ascending BH-adjusted p-value (A = lowest p-value, H = largest p-value):
'''NUCLEAR_RULE_LETTERS = {
    "neg_below_pos": "A",
    "natural_polarity_split": "B",
    "pos_to_virtual_margin_relevant": "C",
    "derived_neg_le_conditional_neg": "D",
    "derived_neg_below_virtual_negs": "E",
    "virtual_neg_higher": "F",
    "conditional_neg_gt_real_neg_median": "G",
    "random_false_val_lt_conditional_not": "H",
}'''
NUCLEAR_RULE_LETTERS = {
    "derived_neg_le_conditional_neg": "A",
    "derived_neg_below_virtual_negs": "B",
    "natural_polarity_split": "C",
    "conditional_neg_gt_real_neg_median": "D",
    "pos_to_virtual_margin_relevant": "E",
    "neg_below_pos": "F",
    "virtual_neg_higher": "G",
    "random_false_val_lt_conditional_not": "H",
}

LETTER_TO_NUCLEAR_COL = {v: k for k, v in NUCLEAR_RULE_LETTERS.items()}

# Optional cosmetic display names keyed strictly by mined formula (used ONLY for plot aesthetics;
# unnamed mined formulas automatically fall back to their raw formula string).
'''COMPOSITE_DISPLAY_NAMES = {
    "B ∧ D ∧ G ∧ H": "Polarity Split with Dominant CD-",
    "B ∧ C ∧ H": "DE- ≤ RF- < CD- and Neg < Pos",
    "C ∧ G ∧ H": "Real- < RF- < CD- < Pos",
    "A ∧ F": "Real- < Virt- < Pos",
    "B ∧ F": "Real- < Virt- < 0.5 < Pos",
}'''

COMPOSITE_DISPLAY_NAMES = {
    "B ∧ C ∧ H": "DE- ≤ RF- < CD- and Neg < Pos",
    "C ∧ G ∧ H": "Real- < RF- < CD- < Pos",
    "F ∧ G": "Real- < Virt- < Pos",
    "C ∧ G": "Real- < Virt- < 0.5 < Pos",
}

ONTOLOGY_SPEARMAN_COLORS = {
    "MF": SOFT_LABEL_COLORS["phylo"],        # "#250C6F" Deep Ultramarine Navy
    "BP": SOFT_LABEL_COLORS["curated"],      # "#2D5CCB" Bright Royal Blue
    "CC": SOFT_LABEL_COLORS["curated_not"],  # "#ff5d00" Bright Tangerine-Orange
}

BOXPLOT_RULE_PALETTE = {
    "True": SOFT_LABEL_COLORS["curated"],       # "#2D5CCB" Bright Royal Blue
    "False": SOFT_LABEL_COLORS["curated_not"],  # "#ff5d00" Bright Tangerine-Orange
}


def parse_label_name(name):
    """Map raw column names to readable display names."""
    alt_names = {
        "phylo": "Phylogenetic+ (PHY+)",
        "curated": "Curated+ (CT+)",
        "conditional_not": "Conditional- (CD-)",
        "Random False Val": "Random- (RF-)",
        "curated_not": "Curated- (CT-)",
        "derived_not": "Derived- (DE-)",
        "phylo_not": "Phylogenetic- (PHY-)",
        "pos_to_virtual_margin": "Marg(Virt-,Pos)",
        "virtual_to_real_margin": "Marg(Real-,Virt-)",
        "real_neg_median": "Med(Real-)",
        "neg_below_pos": "Neg < Pos",
        "natural_polarity_split": "Neg < 0.5 < Pos",
        "pos_to_virtual_margin_relevant": "Marg(Virt-,Pos) ≥ 0.13",
        "derived_neg_below_virtual_negs": "DE- ≤ Virt-",
        "derived_neg_le_conditional_neg": "DE- ≤ CD-",
        "conditional_neg_gt_real_neg_median": "Med(Real-) < CD-",
        "virtual_neg_higher": "Real- < Virt-",
        "random_false_val_lt_conditional_not": "RF- < CD-",
    }
    return alt_names.get(name, name)


def format_rule_axis_label(col_name, composite_rank_tags=None):
    """Format boolean rule names for Panel D: [A]-[H] for atomic rules and [R1]-[R4] for mined composite rules."""
    if col_name in NUCLEAR_RULE_LETTERS:
        letter = NUCLEAR_RULE_LETTERS[col_name]
        return f"[{letter}] {parse_label_name(col_name)}"
    r_tag = (composite_rank_tags or {}).get(col_name, "")
    prefix = f"[{r_tag}] " if r_tag else ""
    pretty_name = COMPOSITE_DISPLAY_NAMES.get(col_name)
    if pretty_name:
        return f"{prefix}{pretty_name}\n({col_name})"
    return f"{prefix}{col_name}"


def adjust_pvalues_bh(p_vals):
    """Apply Benjamini-Hochberg FDR multiple-testing correction to an array of p-values."""
    p_arr = np.asarray(p_vals, dtype=float)
    if hasattr(stats, "false_discovery_control"):
        return stats.false_discovery_control(p_arr, method="bh")
    n = len(p_arr)
    order = np.argsort(p_arr)
    ranks = np.empty(n, dtype=float)
    ranks[order] = np.arange(1, n + 1)
    adj = p_arr * n / ranks
    adj_sorted = np.minimum.accumulate(adj[order][::-1])[::-1]
    out = np.empty(n, dtype=float)
    out[order] = np.clip(adj_sorted, 0.0, 1.0)
    return out


def format_pvalue_number(p_val):
    """Return a compact, rounded numeric p-value string (without prefix)."""
    if pd.isna(p_val):
        return "NA"
    if p_val < 1e-3:
        return f"{p_val:.1e}"
    if p_val < 0.01:
        return f"{p_val:.3f}"
    return f"{p_val:.2f}"


# =============================================================================
# 1. DATA LOADING & PREPROCESSING
# =============================================================================
def resolve_paths_and_load_data(arg_path):
    """Load results TSV, filter to MF/CC/BP, and min-max normalize scores per ontology."""
    if ".tsv" in arg_path:
        all_results_path = arg_path
        evi_exp_res_dir = os.path.dirname(all_results_path)
    else:
        evi_exp_res_dir = arg_path
        all_results_path = os.path.join(
            evi_exp_res_dir, "soft_optimization_test", "all_results.tsv"
        )

    df = pd.read_csv(all_results_path, sep="\t")
    df = df[df["Ontology"].isin(ONTOLOGIES)].copy()
    print("Loaded columns:", df.columns.tolist())

    ont_normalized_chunks = []
    for _, ont_rows in df.groupby("Ontology"):
        new_chunk = ont_rows.copy()
        min_val = new_chunk["Sort Score"].min()
        max_val = new_chunk["Sort Score"].max()
        denom = (max_val - min_val) if max_val != min_val else 1.0
        new_chunk["Sort Score Norm"] = (
            (new_chunk["Sort Score"] - min_val) / denom
        ).fillna(0.0)
        ont_normalized_chunks.append(new_chunk)

    df = pd.concat(ont_normalized_chunks, ignore_index=True)
    return df, evi_exp_res_dir


# =============================================================================
# 2. PANEL A & PANEL B HELPER FUNCTIONS
# =============================================================================
def build_long_scatter_df(df, palette=None):
    """Flatten the 7 soft-label columns into a long DataFrame of 2,100 points."""
    if palette is None:
        palette = SOFT_LABEL_COLORS
    rows = []
    for run_idx, row in df.iterrows():
        for label_name, labelc in palette.items():
            rows.append({
                "run_idx": run_idx,
                "raw_label": label_name,
                "legend": parse_label_name(label_name),
                "color": labelc,
                "value": float(row[label_name]),
                "Ontology": row["Ontology"],
                "OWA Score": float(row["OWA Score"]),
                "CWA Score": float(row["CWA Score"]),
                "Sort Score": float(row["Sort Score"]),
                "Sort Score Norm": float(row.get("Sort Score Norm", row["Sort Score"])),
            })
    return pd.DataFrame(rows)


def draw_panel_a_scatter(
    ax,
    df,
    fill_alpha=0.70,
    bg_color="#dcdcdc",
    seed=42,
    title="A. Classification Performance with Random Soft Label Values",
    point_size=300,
    legend_fontsize=11.0,
):
    """Render Panel A: Classification Performance with Random Soft Label Values."""
    df_plot = build_long_scatter_df(df, palette=SOFT_LABEL_COLORS)
    df_shuffled = df_plot.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    sizes = [point_size] * len(df_shuffled)
    face_rgba = [to_rgba(c, alpha=fill_alpha) for c in df_shuffled["color"]]

    ax.set_facecolor(bg_color)
    ax.scatter(
        df_shuffled["value"],
        df_shuffled["Sort Score Norm"] * 100.0,
        s=sizes,
        facecolors=face_rgba,
        edgecolors="none",
        linewidths=0,
        marker="o",
        zorder=3,
    )

    n_elite = int((df["Sort Score Norm"] >= 0.90).sum())
    elite_color = "#1f4e1b"
    ax.axhline(
        90.0,
        color=elite_color,
        linestyle="--",
        linewidth=1.8,
        alpha=0.90,
        zorder=4,
    )
    ax.axhspan(90.0, 100.0, color="#6D863C", alpha=0.14, zorder=1)

    trans_y = ax.get_yaxis_transform()
    x_a = -0.075
    x_b = -0.057
    ax.plot(
        [x_a, x_a],
        [90.0, 100.0],
        transform=trans_y,
        color=elite_color,
        linewidth=2.8,
        solid_capstyle="butt",
        clip_on=False,
        zorder=6,
    )
    ax.plot(
        [x_a, x_b],
        [90.0, 90.0],
        transform=trans_y,
        color=elite_color,
        linewidth=2.2,
        clip_on=False,
        zorder=6,
    )
    ax.plot(
        [x_a, x_b],
        [100.0, 100.0],
        transform=trans_y,
        color=elite_color,
        linewidth=2.2,
        clip_on=False,
        zorder=6,
    )
    ax.text(
        -0.11,
        95.0,
        f"Elite\n({n_elite} tests)",
        transform=trans_y,
        rotation=90,
        ha="center",
        va="center",
        fontsize=9.8,
        fontweight="bold",
        color=elite_color,
        bbox=dict(
            boxstyle="round,pad=0.22",
            fc="#eef4e8",
            ec=elite_color,
            lw=1.1,
            alpha=0.96,
        ),
        clip_on=False,
        zorder=7,
    )

    ax.set_xlabel("Soft Label Value", fontsize=12, fontweight="bold")
    ax.set_ylabel("Normalized\nOverall Score (%)", fontsize=12, fontweight="bold", labelpad=12)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=10)
    ax.set_yticks([0, 20, 40, 60, 80, 90, 100])
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(axis="both", labelsize=9.8)
    ax.grid(True, linestyle="--", alpha=0.35, color="#888888", zorder=0)
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-2.5, 103.0)

    legend_handles = [
        plt.scatter(
            [],
            [],
            s=160,
            facecolors=to_rgba(SOFT_LABEL_COLORS[col_key], alpha=0.80),
            edgecolors="none",
            linewidths=0,
            marker="o",
            label=parse_label_name(col_key),
        )
        for col_key in LEGEND_LABEL_ORDER
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower right",
        bbox_to_anchor=(0.98, 0.02),
        framealpha=0.92,
        facecolor="white",
        fontsize=legend_fontsize,
    )


def plot_soft_label_scatter(df, evi_exp_res_dir):
    """Standalone Panel A export (`soft_optimization_test.png`)."""
    fig, ax = plt.subplots(figsize=(8, 12), facecolor="white")
    draw_panel_a_scatter(
        ax,
        df,
        title="Classification Performance with Random Soft Label Values",
    )
    fig.tight_layout()
    out_path = os.path.join(evi_exp_res_dir, "soft_optimization_test.png")
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved scatter figure to: {out_path}]")
    return out_path


def draw_panel_b_evi_values_scale(ax, df):
    """Render Panel B: Soft Labeling Scheme With Best Performance (extra compact height)."""
    labels = [
        "phylo",
        "curated",
        "conditional_not",
        "curated_not",
        "derived_not",
        "phylo_not",
        "Random False Val",
    ]

    df_lines = []
    for ont in ["MF", "CC", "BP"]:
        df_ont = df[df["Ontology"] == ont].sort_values(by="Sort Score", ascending=False)
        if len(df_ont) == 0:
            continue
        top_row = df_ont.iloc[0]

        params = {}
        if "Parameters" in top_row and pd.notna(top_row["Parameters"]):
            try:
                params = json.loads(top_row["Parameters"])
            except Exception:
                params = {}

        for label in labels:
            val = params.get(label, top_row.get(label, np.nan))
            if pd.isna(val):
                continue
            if not ("False" in label or "_not" in label):
                label2 = label + "_yes"
            else:
                label2 = label
            if label2 == "Random False Val":
                label2 = "random_not"
            df_lines.append({"evi_type": label2, "label_value": float(val), "ontology": ont})

    df_scale = pd.DataFrame(df_lines)

    def format_evi(name):
        parts = name.split("_")
        if len(parts) == 2:
            tp, signal = parts
            tp = (
                tp.replace("phylo", "PHY")
                .replace("curated", "CT")
                .replace("derived", "DE")
                .replace("random", "RF")
                .replace("conditional", "CD")
            )
            signal = signal.replace("not", "-").replace("yes", "+")
            return tp + signal
        return name

    color_map = {
        "phylo_not": SOFT_LABEL_COLORS["phylo_not"],
        "derived_not": SOFT_LABEL_COLORS["derived_not"],
        "curated_not": SOFT_LABEL_COLORS["curated_not"],
        "random_not": SOFT_LABEL_COLORS["Random False Val"],
        "conditional_not": SOFT_LABEL_COLORS["conditional_not"],
        "curated_yes": SOFT_LABEL_COLORS["curated"],
        "phylo_yes": SOFT_LABEL_COLORS["phylo"],
    }

    avg_x = df_scale.groupby("evi_type")["label_value"].mean().sort_values()

    for y in [0, 1, 2]:
        ax.hlines(y, xmin=-0.05, xmax=1.05, color="#b0b0b0", linewidth=4.2, zorder=1)

    label_xs = {}
    current_x = -0.02
    for evi, x_val in avg_x.items():
        if x_val < 0.5:
            target_x = max(x_val, current_x)
            label_xs[evi] = target_x
            current_x = target_x + 0.125
        else:
            label_xs[evi] = x_val

    current_x = 1.03
    for evi in reversed(list(avg_x.index)):
        x_val = avg_x[evi]
        if x_val >= 0.5:
            target_x = min(x_val, current_x)
            label_xs[evi] = target_x
            current_x = target_x - 0.125

    y_label = -0.70
    Path = mpath.Path

    for evi, _ in avg_x.items():
        c = color_map[evi]
        edge_c = "#d4a800" if evi == "random_not" else c
        target_x = label_xs[evi]
        display_name = format_evi(evi)

        x_cc = df_scale[(df_scale["evi_type"] == evi) & (df_scale["ontology"] == "CC")]["label_value"].values[0]
        x_bp = df_scale[(df_scale["evi_type"] == evi) & (df_scale["ontology"] == "BP")]["label_value"].values[0]
        x_mf = df_scale[(df_scale["evi_type"] == evi) & (df_scale["ontology"] == "MF")]["label_value"].values[0]

        ax.plot([x_cc, x_bp, x_mf], [0, 1, 2], color=edge_c, linewidth=2.2, zorder=2)
        ax.scatter(
            [x_cc, x_bp, x_mf],
            [0, 1, 2],
            color=c,
            s=175,
            zorder=3,
            edgecolors="white" if evi != "random_not" else "#b58e00",
            linewidth=1.6,
        )

        if abs(target_x - x_cc) < 0.005:
            ax.plot([x_cc, x_cc], [0, y_label + 0.18], color=edge_c, linewidth=1.7, zorder=2)
        else:
            pp1 = (x_cc, 0)
            pp2 = (x_cc, -0.28)
            pp3 = (target_x, -0.28)
            pp4 = (target_x, y_label + 0.18)
            verts = [pp1, pp2, pp3, pp4]
            codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]
            path = Path(verts, codes)
            patch = mpatches.PathPatch(path, facecolor="none", lw=1.7, edgecolor=edge_c, zorder=2)
            ax.add_patch(patch)

        ax.text(
            target_x,
            y_label,
            display_name,
            ha="center",
            va="center",
            fontsize=10,
            color="black",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=edge_c, lw=1.1, alpha=1.0),
            zorder=4,
        )

    ax.text(-0.08, 2, "MF", fontsize=9.8, fontweight="bold", ha="right", va="center", color="black")
    ax.text(-0.08, 1, "BP", fontsize=9.8, fontweight="bold", ha="right", va="center", color="black")
    ax.text(-0.08, 0, "CC", fontsize=9.8, fontweight="bold", ha="right", va="center", color="black")

    ruler_y = 2.40
    ax.plot([0, 1], [ruler_y, ruler_y], color="#555555", linewidth=1.7, zorder=1)
    ticks = [0.0, 0.25, 0.5, 0.75, 1.0]
    for t in ticks:
        ax.plot([t, t], [ruler_y, ruler_y + 0.08], color="#555555", linewidth=1.7, zorder=1)
        ax.text(
            t,
            ruler_y + 0.12,
            f"{t:.2f}",
            ha="center",
            va="bottom",
            fontsize=9.3,
            color="#333333",
            fontweight="bold",
        )
        ax.plot([t, t], [0, ruler_y], color="#cccccc", linestyle="--", linewidth=1.0, zorder=0, alpha=0.6)

    ax.axis("off")
    ax.set_xlim(-0.15, 1.15)
    ax.set_ylim(-0.95, 2.72)
    ax.set_title(
        "B. Soft Labeling Scheme With Best Performance",
        fontsize=14,
        fontweight="bold",
        y=1.00,
    )


# =============================================================================
# 3. FEATURE ENGINEERING (SIMPLIFIED QUALITY TIERS, NUCLEAR & COMPOSITE RULES)
# =============================================================================
def engineer_features(df):
    """Engineer ELITE flag, the 3 continuous margin/median features, and atomic rules [A]-[H]."""
    target_score_col = "Sort Score Norm" if "Sort Score Norm" in df.columns else "Sort Score"
    df["ELITE"] = df[target_score_col] >= ELITE_THRESHOLD

    all_neg_max = df[NEG_LABELS].max(axis=1)
    pos_min = df[POS_LABELS].min(axis=1)
    virt_min = df[VIRT_NEG_COLS].min(axis=1)
    virt_max = df[VIRT_NEG_COLS].max(axis=1)
    real_max = df[REAL_NEG_COLS].max(axis=1)

    df["pos_to_virtual_margin"] = pos_min - virt_max
    df["virtual_to_real_margin"] = virt_min - real_max
    df["real_neg_median"] = df[REAL_NEG_COLS].median(axis=1)

    # Atomic (nuclear) rules [A]-[H] ordered by ascending BH-adjusted p-value
    df["neg_below_pos"] = all_neg_max < pos_min                                             # [A]
    df["natural_polarity_split"] = (all_neg_max < 0.50) & (pos_min > 0.50)                  # [B]
    df["pos_to_virtual_margin_relevant"] = df["pos_to_virtual_margin"] >= 0.126             # [C]
    df["derived_neg_le_conditional_neg"] = df["derived_not"] <= df["conditional_not"]       # [D]
    df["derived_neg_below_virtual_negs"] = df["derived_not"] <= virt_min                    # [E]
    df["virtual_neg_higher"] = real_max < virt_min                                          # [F]
    df["conditional_neg_gt_real_neg_median"] = df["conditional_not"] > df["real_neg_median"]  # [G]
    df["random_false_val_lt_conditional_not"] = df["Random False Val"] <= df["conditional_not"]  # [H]

    nuclear_cols = list(NUCLEAR_RULE_LETTERS.keys())
    cont_engineered_cols = [
        "pos_to_virtual_margin",
        "virtual_to_real_margin",
        "real_neg_median",
    ]

    for col in nuclear_cols:
        df[col] = df[col].astype(bool)

    return df, nuclear_cols, cont_engineered_cols, target_score_col


# =============================================================================
# 4. ALGORITHMIC COMPOSITE RULE MINING FROM NUCLEAR RULES [A]-[H] ONLY
# =============================================================================
def evaluate_mined_formula(df, formula_str):
    """Evaluate a mined conjunction formula (e.g. 'A ∧ E ∧ H') on df using NUCLEAR_RULE_LETTERS."""
    atoms = [tok.strip() for tok in formula_str.split("∧")]
    mask = pd.Series(True, index=df.index)
    for atom in atoms:
        col = LETTER_TO_NUCLEAR_COL[atom]
        mask &= df[col].astype(bool)
    return mask.astype(bool)


def mine_composite_rules_from_nuclear(
    df,
    evi_exp_res_dir,
    min_support=0.07,
    min_confidence=0.74,
    top_k=4,
):
    """
    Purely data-driven composite rule mining strictly from atomic rules [A]-[H] (length 2..4)
    targeting ELITE runs (Norm >= 0.90).
    Returns (mined_rules_df, top_composite_formulas) where top_composite_formulas are the
    top `top_k` mined rules for Subset == 'All_Runs'.
    """
    atom_df = pd.DataFrame(index=df.index)
    for col, letter in NUCLEAR_RULE_LETTERS.items():
        atom_df[letter] = df[col].astype(bool)
    cand_atoms = ["A", "B", "C", "D", "E", "F", "G", "H"]

    subsets = [("All_Runs", df.index)] + [
        (ont, df[df["Ontology"] == ont].index) for ont in ONTOLOGIES
    ]

    all_mined_rows = []
    for subset_name, sub_idx in subsets:
        sub_atoms = atom_df.loc[sub_idx]
        sub_df = df.loc[sub_idx]
        n_tot = len(sub_df)

        t_vec = sub_df["ELITE"].to_numpy(dtype=bool)
        n_target = int(t_vec.sum())
        if n_target == 0:
            continue
        base_rate = n_target / n_tot

        trans = sub_atoms[cand_atoms].copy()
        trans["ELITE"] = t_vec
        if HAS_MLXTEND:
            freq = apriori(trans, min_support=min_support, use_colnames=True, max_len=5)
            raw_ar = association_rules(freq, metric="confidence", min_threshold=min_confidence)
            raw_ar = raw_ar[
                raw_ar["consequents"].apply(lambda s: s == frozenset(["ELITE"]))
            ]
            candidate_sets = [
                tuple(sorted(ants, key=lambda x: cand_atoms.index(x)))
                for ants in raw_ar["antecedents"]
                if 2 <= len(ants) <= 4
            ]
        else:
            candidate_sets = [
                comb
                for k in range(2, 5)
                for comb in combinations(cand_atoms, k)
            ]

        cand_records = []
        for comb in candidate_sets:
            mask = sub_atoms[list(comb)].all(axis=1).to_numpy(dtype=bool)
            n_ant = int(mask.sum())
            if n_ant == 0:
                continue
            tp = int((mask & t_vec).sum())
            if tp / n_tot < min_support:
                continue
            conf = tp / n_ant
            if conf < min_confidence:
                continue

            # Strict minimality: exclude if any proper subset yields the exact same matched rows
            is_minimal = True
            for sub_k in range(1, len(comb)):
                for sub_c in combinations(comb, sub_k):
                    if int(sub_atoms[list(sub_c)].all(axis=1).sum()) == n_ant:
                        is_minimal = False
                        break
                if not is_minimal:
                    break
            if not is_minimal:
                continue

            rec = tp / n_target
            lift = conf / base_rate
            f1 = 2.0 * conf * rec / (conf + rec) if (conf + rec) > 0 else 0.0
            b = n_ant - tp
            c = n_target - tp
            d = n_tot - tp - b - c
            _, p_val = stats.fisher_exact([[tp, b], [c, d]], alternative="greater")

            cand_records.append({
                "Subset": subset_name,
                "Mined_Formula": " ∧ ".join(comb),
                "_Rule_Length": len(comb),
                "_Atoms": comb,
                "_Mask": tuple(mask.tolist()),
                "N_Match": tp,
                "N_Rule_True": n_ant,
                "Support": round(tp / n_tot, 4),
                "Confidence": round(conf, 4),
                "Recall": round(rec, 4),
                "Lift": round(lift, 4),
                "F1_Score": round(f1, 4),
                "_Fisher_p_raw": float(p_val),
            })

        if not cand_records:
            continue

        c_df = pd.DataFrame(cand_records)
        # Deduplicate identical masks unbiasedly by shortest length, then canonical formula
        c_df = (
            c_df.sort_values(["_Rule_Length", "Mined_Formula"])
            .drop_duplicates(subset=["_Mask"], keep="first")
        )

        # Non-redundancy filter: keep only rules that strictly improve confidence over every proper subset
        kept_idx = []
        for idx, r in c_df.iterrows():
            comb = r["_Atoms"]
            conf = r["Confidence"]
            dominated = False
            for sub_k in range(1, len(comb)):
                for sub_c in combinations(comb, sub_k):
                    sub_m = sub_atoms[list(sub_c)].all(axis=1).to_numpy(dtype=bool)
                    sub_n = int(sub_m.sum())
                    if sub_n > 0:
                        sub_conf = int((sub_m & t_vec).sum()) / sub_n
                        if sub_conf >= conf - 1e-9:
                            dominated = True
                            break
                if dominated:
                    break
            if not dominated:
                kept_idx.append(idx)

        c_df = c_df.loc[kept_idx].copy()
        if not c_df.empty:
            c_df = c_df.sort_values(
                by=["Confidence", "F1_Score", "Lift"],
                ascending=[False, False, False],
            ).drop(columns=["_Rule_Length", "_Atoms", "_Mask"])
            all_mined_rows.append(c_df)

    mined_rules_df = pd.concat(all_mined_rows, ignore_index=True) if all_mined_rows else pd.DataFrame()

    # Select top `top_k` composite rules directly from All_Runs (ELITE)
    elite_all = mined_rules_df[mined_rules_df["Subset"] == "All_Runs"]
    top_composite_formulas = elite_all["Mined_Formula"].head(top_k).tolist()
    for formula in top_composite_formulas:
        df[formula] = evaluate_mined_formula(df, formula)

    return mined_rules_df, top_composite_formulas


# =============================================================================
# 5. STATISTICAL HYPOTHESIS TESTS ON BOOLEAN PATTERNS (ALL & PER ONTOLOGY)
# =============================================================================
def analyze_boolean_patterns(
    df,
    nuclear_cols,
    mined_composite_cols,
    mined_rules_df,
    target_score_col,
    evi_exp_res_dir,
):
    """
    Evaluate all Boolean rules (atomic + top mined composite) via one-sided Fisher's exact test,
    and apply a SINGLE unified Benjamini-Hochberg FDR adjustment per subset across ALL atomic
    and ALL mined composite rules simultaneously so p-values match identically across all tables.
    """
    bool_pattern_cols = list(nuclear_cols) + list(mined_composite_cols)
    mined_set = set(mined_composite_cols)
    subsets = [("All_Runs", df)] + [
        (ont, df[df["Ontology"] == ont]) for ont in ONTOLOGIES
    ]

    mined_rules_df = mined_rules_df.copy()
    if not mined_rules_df.empty:
        mined_rules_df["Fisher_p_adj_BH"] = np.nan

    pattern_stats_rows = []
    for subset_name, sub_df in subsets:
        score_col = target_score_col if subset_name == "All_Runs" else "Sort Score"
        t_vec = sub_df["ELITE"].to_numpy(dtype=bool)
        n_tot = len(sub_df)
        tot_elite = int(t_vec.sum())
        base_rate = tot_elite / max(n_tot, 1)

        subset_rows = []
        # Map unique rule key -> raw Fisher p-value across ALL rules in this subset (atomic + all mined)
        raw_p_by_key = {}

        for pat in bool_pattern_cols:
            mask = sub_df[pat].to_numpy(dtype=bool)
            grp_true = sub_df.loc[mask, score_col]
            grp_false = sub_df.loc[~mask, score_col]
            if len(grp_true) == 0 or len(grp_false) == 0:
                continue

            tp = int((mask & t_vec).sum())
            fp = int((mask & ~t_vec).sum())
            fn = int((~mask & t_vec).sum())
            tn = int((~mask & ~t_vec).sum())
            _, p_val = stats.fisher_exact([[tp, fp], [fn, tn]], alternative="greater")

            elite_prec = tp / max(len(grp_true), 1)
            elite_recall = tp / max(tot_elite, 1)
            elite_lift = elite_prec / base_rate if base_rate > 0 else 0.0
            rule_cat = "Mined Composite Rule" if pat in mined_set else "Nuclear Rule"

            raw_p_by_key[pat] = float(p_val)
            subset_rows.append({
                "Subset": subset_name,
                "Rule_Label": format_rule_axis_label(pat).replace("\n", " "),
                "Rule_Category": rule_cat,
                "N_True": len(grp_true),
                "N_False": len(grp_false),
                "Median_Score_True": round(float(grp_true.median()), 4),
                "Median_Score_False": round(float(grp_false.median()), 4),
                "ELITE_in_True": tp,
                "ELITE_Precision": round(float(elite_prec), 4),
                "ELITE_Recall": round(float(elite_recall), 4),
                "ELITE_Lift": round(float(elite_lift), 4),
                "Fisher_p_adj_BH": np.nan,
                "Pattern": pat,
            })

        # Add all additional mined composite rules in this subset into the SAME BH family
        if not mined_rules_df.empty:
            sub_mined = mined_rules_df[mined_rules_df["Subset"] == subset_name]
            for _, mrow in sub_mined.iterrows():
                formula = mrow["Mined_Formula"]
                if formula not in raw_p_by_key:
                    raw_p_by_key[formula] = float(mrow["_Fisher_p_raw"])

        # Perform ONE unified BH-FDR adjustment across all unique rules in this subset
        if raw_p_by_key:
            keys = list(raw_p_by_key.keys())
            adj_vals = adjust_pvalues_bh([raw_p_by_key[k] for k in keys])
            adj_by_key = dict(zip(keys, [float(v) for v in adj_vals]))

            for r in subset_rows:
                r["Fisher_p_adj_BH"] = adj_by_key[r["Pattern"]]
            pattern_stats_rows.extend(subset_rows)

            if not mined_rules_df.empty:
                sub_mask = mined_rules_df["Subset"] == subset_name
                mined_rules_df.loc[sub_mask, "Fisher_p_adj_BH"] = (
                    mined_rules_df.loc[sub_mask, "Mined_Formula"].map(adj_by_key)
                )

    if not mined_rules_df.empty and "_Fisher_p_raw" in mined_rules_df.columns:
        mined_rules_df = mined_rules_df.drop(columns=["_Fisher_p_raw"])

    mined_out_path = os.path.join(evi_exp_res_dir, "soft_label_association_rules.tsv")
    mined_rules_df.to_csv(mined_out_path, sep="\t", index=False)

    pattern_stats_df = pd.DataFrame(pattern_stats_rows)
    pattern_stats_path = os.path.join(evi_exp_res_dir, "soft_label_pattern_stats.tsv")
    pattern_stats_df.drop(columns=["Pattern"]).to_csv(pattern_stats_path, sep="\t", index=False)
    return pattern_stats_df, mined_rules_df


# =============================================================================
# 6. CONTINUOUS FEATURE CORRELATION ANALYSIS (SPEARMAN + BH-FDR)
# =============================================================================
def analyze_continuous_features(df, cont_engineered_cols, target_score_col, evi_exp_res_dir):
    """Evaluate continuous soft labels and engineered margins via Spearman rank correlation + BH-FDR."""
    float_cols = list(SOFT_LABEL_COLORS.keys()) + cont_engineered_cols

    subsets = [("All_Runs", df)] + [
        (ont, df[df["Ontology"] == ont]) for ont in ONTOLOGIES
    ]

    float_rows = []
    for subset_name, sub_df in subsets:
        score_col = target_score_col if subset_name == "All_Runs" else "Sort Score"
        y_score = sub_df[score_col]

        subset_rows = []
        raw_sp_p = []
        for col in float_cols:
            sp_r, sp_p = stats.spearmanr(sub_df[col], y_score)
            raw_sp_p.append(float(sp_p))
            subset_rows.append({
                "Subset": subset_name,
                "Display_Name": parse_label_name(col),
                "Feature_Group": "Engineered Margin" if col in cont_engineered_cols else "Raw Soft Label",
                "Spearman_r": round(float(sp_r), 4),
                "Spearman_p_adj_BH": np.nan,
                "Soft_Label": col,
            })

        sp_adj = adjust_pvalues_bh(raw_sp_p)
        for r, s_a in zip(subset_rows, sp_adj):
            r["Spearman_p_adj_BH"] = float(s_a)
        float_rows.extend(subset_rows)

    float_stats_df = pd.DataFrame(float_rows)
    float_stats_path = os.path.join(evi_exp_res_dir, "soft_label_float_correlations.tsv")
    float_stats_df.drop(columns=["Soft_Label"]).to_csv(float_stats_path, sep="\t", index=False)
    return float_stats_df


# =============================================================================
# 7. PUBLICATION-READY MULTI-SHEET EXCEL EXPORT
# =============================================================================
def export_publication_excel(df, float_stats_df, pattern_stats_df, mined_rules_df, out_excel_path):
    """Build the streamlined multi-sheet Excel workbook without internal keys or redundant columns."""
    float_export = float_stats_df.drop(columns=["Soft_Label"], errors="ignore")
    pattern_export = pattern_stats_df.drop(columns=["Pattern"], errors="ignore")
    df_export = df.drop(columns=["Algorithm", "Parameters"], errors="ignore")

    with pd.ExcelWriter(out_excel_path, engine="openpyxl") as writer:
        float_export.to_excel(writer, sheet_name="1_Continuous_Features", index=False)
        pattern_export.to_excel(writer, sheet_name="2_Boolean_Rules", index=False)
        df_export.to_excel(writer, sheet_name="3_All_300_Tests", index=False)
        mined_rules_df.to_excel(writer, sheet_name="4_Mined_Composite_Rules", index=False)


# =============================================================================
# 8. UNIFIED 4-PANEL PUBLICATION FIGURE (PANELS A, B, C, D + NOTATION LEGEND)
# =============================================================================
def draw_notation_legend_box(ax_leg):
    """
    Draw a clean publication-grade notation & terminology legend directly below Panel B,
    explaining Real-, Virt-, Neg, Pos, Med(·), Marg(·,·), and logical operators.
    """
    ax_leg.axis("off")
    ax_leg.set_xlim(0.0, 1.0)
    ax_leg.set_ylim(0.0, 1.0)

    # Outer card matching matplotlib's legend aesthetic
    card = mpatches.FancyBboxPatch(
        (0.015, 0.015),
        0.97,
        0.97,
        boxstyle="round,pad=0.015,rounding_size=0.025",
        facecolor="#fafafa",
        edgecolor="#bdbdbd",
        linewidth=1.15,
        zorder=1,
    )
    ax_leg.add_patch(card)

    # Header bar
    ax_leg.text(
        0.50,
        0.975,
        "Notation & Group Legend",
        ha="center",
        va="top",
        fontsize=10,
        fontweight="bold",
        color="#1a1a1a",
        zorder=2,
    )
    ax_leg.plot([0.05, 0.95], [0.89, 0.89], color="#d0d0d0", linewidth=1.0, zorder=2)

    entries = [
        ("Soft Label Groups", None, True),
        ("Pos", "{PHY+, CT+}  (Positives)", False),
        ("Neg", "{PHY-, CT-, DE-, RF-, CD-}", False),
        ("Real-", "{PHY-, CT-, DE-}  (Real negatives)", False),
        ("Virt-", "{RF-, CD-}  (Virtual negatives)", False),
        ("Functions & Metrics", None, True),
        ("Med(X)", "Median value of set X", False),
        ("Marg(X,Y)", "min(Y) - max(X)", False),
        ("Logic & Thresholds", None, True),
        ("∧  /  &", "Logical AND (both hold)", False),
        ("∨  /  or", "Logical OR (either holds)", False),
        ("0.5", "Natural polarity midpoint", False),
    ]

    y_cur = 0.835
    for key, desc, is_header in entries:
        if is_header:
            y_cur -= 0.024
            ax_leg.text(
                0.055,
                y_cur,
                key,
                ha="left",
                va="center",
                fontsize=9,
                fontweight="bold",
                color="#250C6F",
                zorder=2,
            )
            y_cur -= 0.060
        else:
            ax_leg.text(
                0.055,
                y_cur,
                f"{key}:",
                ha="left",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color="#222222",
                zorder=2,
            )
            ax_leg.text(
                0.285,
                y_cur,
                desc,
                ha="left",
                va="center",
                fontsize=8,
                color="#333333",
                zorder=2,
            )
            y_cur -= 0.068


def plot_relationships(
    df,
    float_stats_df,
    pattern_stats_df,
    nuclear_cols,
    mined_composite_cols,
    evi_exp_res_dir,
):
    """Create the unified 4-panel vertical portrait-page figure (`soft_optimization_relationships.png`)."""
    # Portrait page aspect ratio (~1 : 1.38) sized for crisp readability on an MDPI A4 PDF page
    fig = plt.figure(figsize=(14.4, 18), facecolor="white")

    # 3 vertical rows:
    #   Row 1: Panel A (left, >=60% width) + Panel B & Notation Legend stacked on the right
    #   Row 2: Panel C (full width)
    #   Row 3: Panel D (full width)
    outer_gs = gridspec.GridSpec(
        3, 1, figure=fig, height_ratios=[1, 0.90, 1.3], hspace=0.285
    )

    gs_row1 = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer_gs[0], width_ratios=[0.63, 0.37], wspace=0.12
    )
    ax_a = fig.add_subplot(gs_row1[0, 0])

    gs_b_col = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=gs_row1[0, 1], height_ratios=[0.42, 0.58], hspace=0.07
    )
    ax_b = fig.add_subplot(gs_b_col[0, 0])
    ax_b_leg = fig.add_subplot(gs_b_col[1, 0])

    ax_c = fig.add_subplot(outer_gs[1])

    gs_d = gridspec.GridSpecFromSubplotSpec(
        1, 3, subplot_spec=outer_gs[2], wspace=0.04
    )
    ax_d_list = [fig.add_subplot(gs_d[0, i]) for i in range(3)]

    # -------------------------------------------------------------------------
    # ROW 1: PANEL A (Left) & PANEL B + NOTATION LEGEND (Right)
    # -------------------------------------------------------------------------
    draw_panel_a_scatter(
        ax_a,
        df,
        title="A. Classification Performance with Random Soft Label Values",
        point_size=175,
        legend_fontsize=9.5,
    )
    draw_panel_b_evi_values_scale(ax_b, df)
    draw_notation_legend_box(ax_b_leg)

    # -------------------------------------------------------------------------
    # ROW 2: PANEL C (Full Width) — Diverging Continuous Soft Labels & Margins
    # -------------------------------------------------------------------------
    all_runs_flt = float_stats_df[float_stats_df["Subset"] == "All_Runs"].copy()
    all_runs_flt["_abs_r"] = all_runs_flt["Spearman_r"].abs()
    all_float_order = (
        all_runs_flt.sort_values(by="_abs_r", ascending=True)["Soft_Label"].tolist()
    )

    y_pos = np.arange(len(all_float_order))
    bar_h = 0.25
    offsets = {"MF": -1.0 * bar_h, "BP": 0.0, "CC": +1.0 * bar_h}
    flt_lookup = float_stats_df.set_index(["Subset", "Soft_Label"])

    text_colors_c = {
        "MF": "#250C6F",
        "BP": "#1f4599",
        "CC": "#c44500",
    }

    ax_c.axvline(0.0, color="#222222", linestyle="-", linewidth=1.3, zorder=3)

    for ont in ONTOLOGIES:
        sp_signed_vals = [flt_lookup.loc[(ont, col), "Spearman_r"] for col in all_float_order]
        ax_c.barh(
            y_pos + offsets[ont],
            sp_signed_vals,
            height=bar_h,
            label=f"Spearman R ({ont})",
            color=ONTOLOGY_SPEARMAN_COLORS[ont],
            alpha=0.90,
            edgecolor="white",
            linewidth=0.5,
            zorder=2,
        )
        for i, col in enumerate(all_float_order):
            r_val = flt_lookup.loc[(ont, col), "Spearman_r"]
            p_adj = flt_lookup.loc[(ont, col), "Spearman_p_adj_BH"]
            p_num = format_pvalue_number(p_adj)
            if r_val >= 0:
                x_txt = r_val + 0.015
                ha_align = "left"
            else:
                x_txt = r_val - 0.015
                ha_align = "right"
            ax_c.text(
                x_txt,
                i + offsets[ont],
                f"R={r_val:+.2f}, P-value={p_num}",
                va="center",
                ha=ha_align,
                fontsize=8.4,
                color=text_colors_c[ont],
                fontweight="bold",
            )

    for idx in range(len(all_float_order) - 1):
        ax_c.axhline(idx + 0.5, color="#e0e0e0", linestyle="-", linewidth=0.8)

    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels([parse_label_name(col) for col in all_float_order], fontsize=10.5, fontweight="bold")
    ax_c.tick_params(axis="x", labelsize=10.0)
    ax_c.set_xlim(-1.26, 1.16)
    ax_c.set_xlabel(
        "Spearman Rank Correlation (Negative Left, Positive Right)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax_c.set_title(
        "C. Correlation Between Soft Label Characteristics and Classification Performance",
        fontsize=13.5,
        fontweight="bold",
        pad=10,
    )
    ax_c.legend(title="Ontology", loc="lower right", framealpha=0.95, fontsize=10.0, title_fontsize=11.0)
    ax_c.grid(True, axis="x", linestyle="--", alpha=0.4)

    # -------------------------------------------------------------------------
    # ROW 3: PANEL D (Full Width) — Patterns Associated With 'Elite' Performance
    # -------------------------------------------------------------------------
    pat_p_lookup = pattern_stats_df.set_index(["Subset", "Pattern"])
    nuclear_cols.sort()
    nuclear_cols_sorted = sorted(
        nuclear_cols,
        key=lambda c: float(pat_p_lookup.loc[("All_Runs", c), "Fisher_p_adj_BH"]),
        reverse=True,
    )
    # Sort the dynamically mined top composite rules by descending p-value (largest at top, lowest at bottom)
    composite_cols_sorted = sorted(
        mined_composite_cols,
        key=lambda c: float(pat_p_lookup.loc[("All_Runs", c), "Fisher_p_adj_BH"]),
        reverse=True,
    )
    # Assign [R1]..[Rk] dynamically in ascending p-value order (R1 = lowest p-value at bottom, matching A-H)
    composite_asc = list(reversed(composite_cols_sorted))
    composite_rank_tags = {c: f"R{i + 1}" for i, c in enumerate(composite_asc)}

    plot_bool_cols = nuclear_cols_sorted + composite_cols_sorted
    ordered_labels = [format_rule_axis_label(c, composite_rank_tags) for c in plot_bool_cols]

    pat_long_df = df.melt(
        id_vars=["Ontology", "Sort Score"],
        value_vars=plot_bool_cols,
        var_name="Pattern",
        value_name="State_Bool",
    )
    pat_long_df["State"] = np.where(pat_long_df["State_Bool"], "True", "False")
    pat_long_df["Overall Score (%)"] = pat_long_df["Sort Score"] * 100.0
    pat_long_df["Pattern_Label"] = pat_long_df["Pattern"].apply(
        lambda c: format_rule_axis_label(c, composite_rank_tags)
    )

    for idx_ont, (ont, ax_d) in enumerate(zip(ONTOLOGIES, ax_d_list)):
        ont_sub = pat_long_df[pat_long_df["Ontology"] == ont]
        sns.boxplot(
            data=ont_sub,
            x="Overall Score (%)",
            y="Pattern_Label",
            order=ordered_labels,
            hue="State",
            hue_order=["True", "False"],
            palette=BOXPLOT_RULE_PALETTE,
            width=0.72,
            fliersize=4.5,
            linewidth=1.55,
            ax=ax_d,
            boxprops=dict(alpha=0.88, linewidth=1.55),
            whiskerprops=dict(linewidth=1.55),
            capprops=dict(linewidth=1.55),
            medianprops=dict(linewidth=1.8, color="#1a1a1a"),
            flierprops=dict(
                marker="o",
                markersize=4.5,
                markeredgewidth=1.25,
                markeredgecolor="#333333",
                markerfacecolor="none",
                alpha=0.85,
            ),
        )

        if len(nuclear_cols) > 0:
            ax_d.axhline(
                len(nuclear_cols) - 0.5,
                color="#555555",
                linestyle="--",
                linewidth=1.4,
                alpha=0.80,
            )

        for r_i in range(len(plot_bool_cols) - 1):
            if r_i != len(nuclear_cols) - 1:
                ax_d.axhline(r_i + 0.5, color="#e6e6e6", linestyle="-", linewidth=0.7)

        ont_scores = df.loc[df["Ontology"] == ont, "Sort Score"] * 100.0
        s_min, s_max = float(ont_scores.min()), float(ont_scores.max())
        pad = (s_max - s_min) * 0.05
        ax_d.set_xlim(s_min - pad, s_max + pad)
        ax_d.set_title(ONTOLOGY_TITLES[ont], fontsize=12.0, fontweight="bold", pad=3)
        ax_d.tick_params(axis="x", labelsize=9.8)
        ax_d.grid(True, axis="x", linestyle="--", alpha=0.45)

        if idx_ont == 0:
            ax_d.set_ylabel("")
            ax_d.tick_params(axis="y", labelsize=9.2)
            for lbl in ax_d.get_yticklabels():
                lbl.set_fontweight("bold")
            ax_d.spines["right"].set_visible(False)
            ax_d.legend(
                title="Rule State",
                loc="lower left",
                framealpha=0.95,
                fontsize=8.8,
                title_fontsize=9.3,
            )
        else:
            ax_d.set_ylabel("")
            ax_d.set_yticklabels([])
            ax_d.tick_params(axis="y", left=False)
            ax_d.spines["left"].set_visible(False)
            if idx_ont < len(ONTOLOGIES) - 1:
                ax_d.spines["right"].set_visible(False)
            if ax_d.get_legend() is not None:
                ax_d.get_legend().remove()

        if idx_ont == 1:
            ax_d.set_xlabel("Overall Score (%)", fontsize=11.5, fontweight="bold", labelpad=6)
        else:
            ax_d.set_xlabel("")

        if idx_ont == len(ONTOLOGIES) - 1:
            for r_i, pat_col in enumerate(plot_bool_cols):
                p_all = pat_p_lookup.loc[("All_Runs", pat_col), "Fisher_p_adj_BH"]
                p_num = format_pvalue_number(p_all)
                ax_d.text(
                    1.022,
                    r_i,
                    f"P-Value={p_num}",
                    transform=ax_d.get_yaxis_transform(),
                    ha="left",
                    va="center",
                    fontsize=9.0,
                    fontweight="bold",
                    color="#1f4599" if p_all < 0.001 else "#333333",
                    clip_on=False,
                )

    ax_d_list[1].text(
        0.5,
        1.038,
        "D. Patterns Associated With 'Elite' Performance (>= 90%)",
        transform=ax_d_list[1].transAxes,
        ha="center",
        va="bottom",
        fontsize=13.5,
        fontweight="bold",
    )

    # Align outer edges across all 3 rows so labels + plots span the full portrait page cleanly
    fig.subplots_adjust(left=0.095, right=0.975, top=0.962, bottom=0.042)

    # Row 1 horizontal tuning: Panel A >= 60% of row width, Panel B + Legend cleanly on the right
    pos_a0 = ax_a.get_position()
    pos_b0 = ax_b.get_position()
    pos_bl0 = ax_b_leg.get_position()

    row1_left = 0.095
    row1_right = 0.985
    row1_total = row1_right - row1_left
    a_w = row1_total * 0.615
    gap_ab = 0.055  # space for A -> B arrow + Panel B y-ticks (MF, BP, CC)
    b_x0 = row1_left + a_w + gap_ab
    b_w = row1_right - b_x0

    ax_a.set_position([row1_left, pos_a0.y0, a_w, pos_a0.height])
    ax_b.set_position([b_x0, pos_b0.y0, b_w, pos_b0.height])
    # Slightly wider Notation Legend box beneath B so it aligns with B's labels on left and right
    ax_b_leg.set_position([b_x0 - 0.028, pos_bl0.y0, b_w + 0.028, pos_bl0.height])

    # Row 2 horizontal tuning: Panel C full width (leaving room for y-labels on left)
    pos_c0 = ax_c.get_position()
    c_left = 0.165
    c_right = 0.985
    ax_c.set_position([c_left, pos_c0.y0, c_right - c_left, pos_c0.height])

    # Row 3 horizontal tuning: Panel D full width (room for rule labels on left & P-Values on right)
    d_left = 0.255
    d_right = 0.902
    d_gap = 0.012
    d_sub_w = (d_right - d_left - 2 * d_gap) / 3.0
    pos_d0 = ax_d_list[0].get_position()
    for i, ax_d in enumerate(ax_d_list):
        ax_d.set_position([d_left + i * (d_sub_w + d_gap), pos_d0.y0, d_sub_w, pos_d0.height])

    fig.canvas.draw()

    # -------------------------------------------------------------------------
    # FLOW ARROWS CONNECTING A -> B, A -> C, and C -> D
    # -------------------------------------------------------------------------
    pos_a = ax_a.get_position()
    pos_b = ax_b.get_position()
    pos_c = ax_c.get_position()
    pos_d_mid = ax_d_list[1].get_position()

    arrow_style = "Simple,tail_width=3.2,head_width=11.5,head_length=10.5"
    arrow_color = "#2c3e50"

    # Arrow 1: A -> B (horizontal, from right edge of Panel A to left of Panel B)
    x_a_right = pos_a.x1 + 0.008
    x_b_left = pos_b.x0 - 0.026
    y_ab = pos_b.y0 + 0.50 * pos_b.height
    arr_ab = FancyArrowPatch(
        (x_a_right, y_ab),
        (x_b_left, y_ab),
        transform=fig.transFigure,
        arrowstyle=arrow_style,
        color=arrow_color,
        alpha=0.88,
        zorder=20,
    )
    fig.add_artist(arr_ab)

    # Arrow 2: A -> C (vertical, from bottom center of Panel A down to top of Panel C)
    x_ac = pos_a.x0 + 0.50 * pos_a.width
    y_a_bot = pos_a.y0 - 0.028
    y_c_top = pos_c.y1 + 0.022
    arr_ac = FancyArrowPatch(
        (x_ac, y_a_bot),
        (x_ac, y_c_top),
        transform=fig.transFigure,
        arrowstyle=arrow_style,
        color=arrow_color,
        alpha=0.88,
        zorder=20,
    )
    fig.add_artist(arr_ac)

    # Arrow 3: C -> D (vertical, from bottom center of Panel C down to top of Panel D)
    x_cd = pos_d_mid.x0 + 0.50 * pos_d_mid.width
    y_c_bot = pos_c.y0 - 0.026
    y_d_top = pos_d_mid.y1 + 0.026
    arr_cd = FancyArrowPatch(
        (x_cd, y_c_bot),
        (x_cd, y_d_top),
        transform=fig.transFigure,
        arrowstyle=arrow_style,
        color=arrow_color,
        alpha=0.88,
        zorder=20,
    )
    fig.add_artist(arr_cd)

    rel_fig_path = os.path.join(evi_exp_res_dir, "soft_optimization_relationships.png")
    rel_fig_path2 = os.path.join(evi_exp_res_dir, "soft_optimization_relationships_small.png")
    fig.savefig(rel_fig_path, dpi=400, bbox_inches="tight")
    fig.savefig(rel_fig_path2, dpi=100, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[Saved unified 4-panel figure to: {rel_fig_path}]")


# =============================================================================
# 9. MAIN ORCHESTRATOR
# =============================================================================
def main():
    if len(sys.argv) < 2:
        raise ValueError("Usage: python evidence_exploration-6-plot_soft_labels.py <path_to_results_dir_or_tsv>")

    df, evi_exp_res_dir = resolve_paths_and_load_data(sys.argv[1])
    df, nuclear_cols, cont_engineered_cols, target_score_col = engineer_features(df)

    plot_soft_label_scatter(df, evi_exp_res_dir)

    mined_rules_df, mined_composite_cols = mine_composite_rules_from_nuclear(
        df, evi_exp_res_dir, top_k=4
    )
    print("Top 4 mined composite rules (All_Runs -> ELITE):", mined_composite_cols)
    df.to_csv(os.path.join(evi_exp_res_dir, "df_engineered.csv"), index=False)

    pattern_stats_df, mined_rules_df = analyze_boolean_patterns(
        df, nuclear_cols, mined_composite_cols, mined_rules_df, target_score_col, evi_exp_res_dir
    )
    float_stats_df = analyze_continuous_features(
        df, cont_engineered_cols, target_score_col, evi_exp_res_dir
    )
    excel_out_path = os.path.join(evi_exp_res_dir, "soft_label_supplementary_tables.xlsx")
    export_publication_excel(
        df, float_stats_df, pattern_stats_df, mined_rules_df, excel_out_path
    )

    plot_relationships(
        df,
        float_stats_df,
        pattern_stats_df,
        nuclear_cols,
        mined_composite_cols,
        evi_exp_res_dir,
    )


if __name__ == "__main__":
    main()