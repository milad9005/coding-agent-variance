"""Paper figures, drawn only from results/*.json. Usage: figures.py <results_dir> <out_dir>

fig_overview.pdf  (a) pass@k for k = 1..5 on three datasets; (b) share of the pass@1 to pass@5 gap each policy recovers
fig_restarts.pdf  (a) restart curves at 3x budget; (b) continue vs a fresh run at the cut
fig_diversity.pdf observed coverage gain from mixing agents vs the additive model
Palette: validated categorical slots (blue, orange, aqua) with direct labels and distinct markers as secondary encoding.
"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, OUT = sys.argv[1:3]
os.makedirs(OUT, exist_ok=True)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
C = {"py": "#257de0", "ml": "#f47230", "tb": "#00b894"}
MK = {"py": "o", "ml": "s", "tb": "^"}
NAME = {"py": "SWE-rebench Python", "ml": "SWE-rebench multilingual", "tb": "Terminal-Bench 2"}
DIR = {"py": "python_spring2026", "ml": "multilingual_2026_07", "tb": "terminal_bench2"}
plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
                     "pdf.fonttype": 42})


def J(ds, f):
    p = os.path.join(R, DIR[ds], f)
    return json.load(open(p)) if os.path.exists(p) else None


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ---------------------------------------------------------------- overview
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1, 1.55]})
for ds in ("py", "ml", "tb"):
    pk = J(ds, "06_core_stats.json")["C1"]["pass_at_k"]
    ks = sorted(int(k) for k in pk); ys = [pk[str(k)] for k in ks]
    a.plot(ks, ys, color=C[ds], lw=2, marker=MK[ds], ms=5, mec="white", mew=1)
    a.annotate(f"+{J(ds, '06_core_stats.json')['C1']['gap_pp']:.1f}", (5, ys[-1]), xytext=(4, 0), textcoords="offset points", va="center",
               color=INK2, fontsize=7.5)
a.set_xticks([1, 2, 3, 4, 5]); a.set_xlabel("runs of the same agent (k)"); a.set_ylabel("pass@k (%)")
a.set_xlim(0.8, 5.7); style(a)
a.set_title("(a) Run-to-run variance leaves a gap", loc="left", fontsize=9, color=INK)
a.legend([plt.Line2D([], [], color=C[d], marker=MK[d], lw=2, mec="white") for d in ("py", "ml", "tb")],
         ["Python", "Multilingual", "Terminal-Bench 2"], loc="lower right", fontsize=7.5)

rows = []  # (label, {ds: (share, lo, hi) or share})
def sel(ds, k):
    d = J(ds, "08_selectors_v2.json")[k]; return (100 * d["share"], 100 * d["share_ci"][0], 100 * d["share_ci"][1])
def rst(ds):
    d = J(ds, "01b_restarts_v2.json")["pooled"]; g = J(ds, "06_core_stats.json")["C1"]["gap_pp"]
    best = max(d["B=3.0x L-B1f"]["delta_pp"], d["B=3.0x F-B1f"]["delta_pp"])
    return (100 * best / g, None, None)
def lrn(ds):
    d = J(ds, "05_learned_selector.json")
    m = max(("logistic", "boosted_stumps", "conditional_logit_flaky"), key=lambda k: d[k]["recovered_share"])
    return (100 * d[m]["recovered_share"], 100 * d[m]["recovered_share_ci"][0], 100 * d[m]["recovered_share_ci"][1])
def jdg(ds, name):
    d = J(ds, "12_judges.json")
    if not d or name not in d["judges"]:
        return None
    x = d["judges"][name]; return (100 * x["share"], 100 * x["share_ci"][0], 100 * x["share_ci"][1])
rows.append(("Medoid (consensus)", {ds: sel(ds, "medoid") for ds in ("py", "ml")}))
rows.append(("Largest patch", {ds: sel(ds, "largest") for ds in ("py", "ml")}))
rows.append(("Best learned selector", {ds: lrn(ds) for ds in ("py", "ml")}))
for name, lab in (("opus45", "LLM judge: Opus 4.5 (pre-2026)"), ("gpt62", "LLM judge: GPT-6.2"), ("sonnet55", "LLM judge: Sonnet 5.5")):
    v = {ds: jdg(ds, name) for ds in ("py", "ml")}
    if all(v.values()):
        rows.append((lab, v))
for yi, (lab, v) in enumerate(rows):
    for off, ds in ((-0.16, "py"), (0.16, "ml")):
        s, lo, hi = v[ds]
        y = yi + off
        if lo is not None:
            b.plot([lo, hi], [y, y], color=C[ds], lw=1.2, alpha=0.6, solid_capstyle="round")
        b.plot([s], [y], marker=MK[ds], color=C[ds], ms=5.5, mec="white", mew=1, ls="none")
b.set_yticks(range(len(rows))); b.set_yticklabels([r[0] for r in rows], fontsize=8, color=INK)
b.axvline(0, color=AXIS, lw=0.8); b.axvline(100, color=AXIS, lw=0.8, ls=":")
b.text(99, len(rows) - 0.55, "oracle\n(hidden tests)", ha="right", va="top", fontsize=7, color=INK2)
b.set_xlim(-10, 105); b.set_xlabel("share of the pass@1 to pass@5 gap recovered (%)")
b.grid(axis="x", color=GRID, lw=0.5); b.set_axisbelow(True)
for s in ("top", "right", "left"):
    b.spines[s].set_visible(False)
b.tick_params(axis="y", length=0)
b.set_title("(b) What a harness recovers, agent model fixed", loc="left", fontsize=9, color=INK)
b.legend([plt.Line2D([], [], color=C[d], marker=MK[d], ls="none", mec="white") for d in ("py", "ml")],
         ["Python", "Multilingual"], loc="lower right", fontsize=7.5)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_overview.pdf")); plt.close(fig)

# ---------------------------------------------------------------- restarts
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.5))
for ds in ("py", "ml", "tb"):
    p = J(ds, "01b_restarts_v2.json")["pooled"]
    for kind, ls in (("F", "-"), ("L", "--")):
        pts = sorted((float(k.split("@")[1].split("-")[0]), v["delta_pp"]) for k, v in p.items() if k.startswith(f"B=3.0x {kind}@"))
        a.plot([x for x, _ in pts], [y for _, y in pts], color=C[ds], lw=1.6 if kind == "F" else 1.2, ls=ls,
               marker=MK[ds] if kind == "F" else None, ms=3.5, mec="white", mew=0.6)
a.axhline(0, color=INK2, lw=0.8)
a.text(2.95, 1.0, "never restart", ha="right", va="bottom", fontsize=7, color=INK2); a.set_ylim(top=6)
a.set_xlabel("cutoff or Luby unit (multiples of the median run)"); a.set_ylabel("success vs letting runs finish (points)")
style(a); a.set_title("(a) Restart schedules at 3$\\times$ median budget", loc="left", fontsize=9, color=INK)
a.legend([plt.Line2D([], [], color=INK2, lw=1.6), plt.Line2D([], [], color=INK2, lw=1.2, ls="--")] +
         [plt.Line2D([], [], color=C[d], marker=MK[d], lw=1.6, mec="white") for d in ("py", "ml", "tb")],
         ["fixed cutoff", "Luby", "Python", "Multilingual", "Terminal-Bench 2"], loc="lower right", fontsize=7)
cuts = ["0.5", "1.0", "1.5"]
w = 0.26
for j, ds in enumerate(("py", "ml", "tb")):
    d = J(ds, "13_continue_vs_fresh.json")
    for i, c in enumerate(cuts):
        x = d[f"B=3x cut={c}x"]
        xc = i + (j - 1) * w
        b.bar(xc, x["diff_pp"], width=w - 0.03, color=C[ds], edgecolor="white", lw=0.5)
        b.plot([xc, xc], x["ci"], color=INK2, lw=0.8)
b.set_xticks(range(len(cuts))); b.set_xticklabels([f"{float(c):g}$\\times$" for c in cuts])
b.set_xlabel("cut point (multiples of the median run)")
b.set_ylabel("continue minus fresh run (points)"); style(b)
b.set_title("(b) A running attempt beats a fresh one", loc="left", fontsize=9, color=INK)
b.legend([plt.Rectangle((0, 0), 1, 1, color=C[d]) for d in ("py", "ml", "tb")], ["Python", "Multilingual", "Terminal-Bench 2"],
         loc="upper left", fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_restarts.pdf")); plt.close(fig)

# ---------------------------------------------------------------- diversity
sets = [("py", "Python", "python_spring2026"), ("ml", "Multilingual", "multilingual_2026_07"),
        ("ml", "Multilingual,\nnon-Python", "multilingual_nonpy"), ("tb", "Terminal-Bench 2", "terminal_bench2"),
        ("tb", "Terminal-Bench 2,\nsingle job", "terminal_bench2_single")]
fig, ax = plt.subplots(figsize=(7.0, 2.7))
for i, (ds, lab, d) in enumerate(sets):
    L = json.load(open(os.path.join(R, d, "07_c7_null.json")))["levels"]
    vals = [(L["same_observed"], True), (L["same_additive"], False), (L["mixed_observed"], True), (L["mixed_additive"], False)]
    for j, (v, solid) in enumerate(vals):
        x = i + (j - 1.5) * 0.19 + (0.04 if j >= 2 else -0.04)
        if solid:
            ax.bar(x, v, width=0.17, color=C[ds], edgecolor="white", lw=0.5)
        else:
            ax.bar(x, v, width=0.17, color="white", edgecolor=C[ds], lw=1.1, hatch="////")
        ax.text(x, v + 0.6, f"{v:.0f}", ha="center", fontsize=6.5, color=INK2)
    ax.text(i - 0.23, -0.03, "same", ha="center", va="top", fontsize=6.3, color=INK2, transform=ax.get_xaxis_transform())
    ax.text(i + 0.23, -0.03, "mixed", ha="center", va="top", fontsize=6.3, color=INK2, transform=ax.get_xaxis_transform())
ax.set_xticks(range(len(sets))); ax.set_xticklabels([s[1] for s in sets], fontsize=7.5)
ax.tick_params(axis="x", pad=13, length=0)
ax.set_ylabel("coverage, pass@5 (%)"); style(ax); ax.set_ylim(50, 100)
ax.legend([plt.Rectangle((0, 0), 1, 1, color=INK2), plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=INK2, hatch="////")],
          ["observed", "additive model (strength + difficulty), independent runs"],
          title=None,
          loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=7, ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_diversity.pdf")); plt.close(fig)
print("figures written to", OUT)
