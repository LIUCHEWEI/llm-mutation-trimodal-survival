"""
Pathway coverage analysis (greedy set cover).

Question: how many C5 pathways are needed to cover X% of the genes that carry
at least one persistent mutation in TCGA-LIHC?

A gene is "covered" by a set of pathways if it is a member of >=1 of them.
Finding the *minimum* number of pathways is the classic Set Cover problem
(NP-hard); we use the standard greedy approximation (repeatedly pick the
pathway covering the most still-uncovered genes), which is within a ln(n)
factor of optimal and, for the small counts that hit 25-50% here, effectively
exact.

Outputs:
  - prints coverage milestones + the first pathways picked
  - figures/pathway_coverage_curve.{pdf,png}   cumulative coverage curve
  - figures/pathway_coverage_topsets.{pdf,png}  first greedy pathways (bar)
  - pathway_coverage_table.csv                  per-step table
"""
import os, sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

import os as _os  # portable paths (added for public release)
REPO_ROOT = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))
DATA_ROOT = _os.environ.get("DATA_ROOT", "external_data")  # raw TCGA / intermediate files not shipped in this repo

ROOT = REPO_ROOT
GMT  = os.path.join(ROOT, "pathway_db/msigdb/c5.all.v2026.1.Hs.symbols.gmt")
OUTDIR = os.path.join(ROOT, "LIHC/results/pathway_coverage_analysis")
os.makedirs(os.path.join(OUTDIR, "figures"), exist_ok=True)


# ----------------------------------------------------------------------
# 1. Build the universe: genes with >=1 persistent mutation in LIHC
# ----------------------------------------------------------------------
mut = pd.read_csv(f"{DATA_ROOT}/mutations_classified.csv")
mut.columns = mut.columns.str.strip('"')
for c in ["standard_id", "Hugo_Symbol"]:
    mut[c] = mut[c].astype(str).str.strip('"')
clin = pd.read_csv(os.path.join(ROOT, "LIHC/data/LIHC_mutation_clinical_intersection.csv"))
pts = set(clin["Patient ID"].unique())
m = mut[mut["standard_id"].isin(pts)]
pers = m[m["is_persistent"] == True].drop_duplicates(["standard_id", "Hugo_Symbol"])
persistent_genes = set(pers["Hugo_Symbol"].unique())
N = len(persistent_genes)
print(f"LIHC patients: {len(pts)} | genes with >=1 persistent mutation: {N}")


# ----------------------------------------------------------------------
# 2. Load C5 pathways
# ----------------------------------------------------------------------
pw = {}
with open(GMT) as fh:
    for line in fh:
        p = line.strip().split("\t")
        if len(p) >= 3:
            pw[p[0]] = set(p[2:])
print(f"C5 total pathways: {len(pw)}")

# restrict each pathway to the universe; drop pathways with no overlap
sets = {k: (v & persistent_genes) for k, v in pw.items()}
sets = {k: v for k, v in sets.items() if v}
coverable = set().union(*sets.values())
print(f"genes coverable by >=1 C5 pathway: {len(coverable)} ({100*len(coverable)/N:.1f}%)")


# ----------------------------------------------------------------------
# 3. Greedy set cover (record full curve)
# ----------------------------------------------------------------------
covered = set()
remaining = dict(sets)
rows = []          # step, pathway, full_size, new_genes, cum_covered, cum_frac
while remaining:
    best = max(remaining, key=lambda k: len(remaining[k] - covered))
    gain = len(remaining[best] - covered)
    if gain == 0:
        break
    covered |= remaining[best]
    rows.append({
        "step": len(rows) + 1,
        "pathway": best,
        "full_size": len(pw[best]),
        "new_genes": gain,
        "cum_covered": len(covered),
        "cum_frac": len(covered) / N,
    })
    del remaining[best]

curve = pd.DataFrame(rows)
curve.to_csv(os.path.join(OUTDIR, "pathway_coverage_table.csv"), index=False)

# milestones
print("\n--- milestones ---")
for t in (0.25, 0.50, 0.80, 0.90):
    hit = curve[curve["cum_frac"] >= t]
    if len(hit):
        r = hit.iloc[0]
        print(f"  {int(t*100)}% ({int(t*N)} genes): {int(r['step'])} pathways "
              f"(covers {int(r['cum_covered'])})")

print("\n--- first 6 pathways picked ---")
for _, r in curve.head(6).iterrows():
    print(f"  {int(r['step'])}. {r['pathway']:<42s} full={int(r['full_size']):4d}  "
          f"+{int(r['new_genes']):3d}  cum={int(r['cum_covered'])} ({100*r['cum_frac']:.1f}%)")


# ----------------------------------------------------------------------
# 4. Figure 1 — cumulative coverage curve
# ----------------------------------------------------------------------
plt.rcParams.update({"font.size": 11, "font.family": "DejaVu Sans",
                     "axes.spines.top": False, "axes.spines.right": False})

fig, ax = plt.subplots(figsize=(6.2, 4.4))
x = curve["step"].values
y = curve["cum_frac"].values * 100
ax.plot(x, y, color="#2b6cb0", lw=2)
ax.fill_between(x, 0, y, color="#2b6cb0", alpha=0.10)

for t, c in [(50, "#c0392b"), (80, "#e08e0b"), (90, "#7f8c8d")]:
    hit = curve[curve["cum_frac"] * 100 >= t]
    if len(hit):
        k = int(hit.iloc[0]["step"])
        ax.plot([k, k], [0, t], ls="--", lw=1, color=c)
        ax.plot([0, k], [t, t], ls="--", lw=1, color=c)
        ax.scatter([k], [t], color=c, zorder=5, s=28)
        ax.annotate(f"{t}% of genes\n→ {k} pathways",
                    xy=(k, t), xytext=(k + max(x)*0.04, t - 9),
                    fontsize=9, color=c)

ax.set_xscale("log")
ax.set_xlabel("Number of pathways (greedy set cover, log scale)")
ax.set_ylabel("Persistent-mutation genes covered")
ax.yaxis.set_major_formatter(PercentFormatter())
ax.set_ylim(0, 100)
ax.set_title(f"Pathway coverage of LIHC persistent-mutation genes\n"
             f"(C5, N={N} genes; max attainable {100*len(coverable)/N:.0f}%)",
             fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, "figures/pathway_coverage_curve.pdf"))
fig.savefig(os.path.join(OUTDIR, "figures/pathway_coverage_curve.png"), dpi=300)
plt.close(fig)


# ----------------------------------------------------------------------
# 5. Figure 2 — first greedy pathways (newly covered genes)
# ----------------------------------------------------------------------
top = curve.head(10).iloc[::-1]
fig, ax = plt.subplots(figsize=(7.4, 4.6))
labels = [p.replace("_", " ").title() for p in top["pathway"]]
bars = ax.barh(range(len(top)), top["new_genes"], color="#2b6cb0", alpha=0.85)
ax.set_yticks(range(len(top)))
ax.set_yticklabels(labels, fontsize=8.5)
for i, (_, r) in enumerate(top.iterrows()):
    ax.text(r["new_genes"] + 2, i,
            f"+{int(r['new_genes'])}  (set size {int(r['full_size'])})",
            va="center", fontsize=8, color="#444")
ax.set_xlabel("Newly covered persistent-mutation genes")
ax.set_title("First 10 pathways chosen by greedy set cover\n"
             "(note: top picks are very large, non-specific GO umbrella terms)",
             fontsize=10.5)
fig.tight_layout()
fig.savefig(os.path.join(OUTDIR, "figures/pathway_coverage_topsets.pdf"))
fig.savefig(os.path.join(OUTDIR, "figures/pathway_coverage_topsets.png"), dpi=300)
plt.close(fig)

print(f"\nSaved figures + table to {OUTDIR}")
