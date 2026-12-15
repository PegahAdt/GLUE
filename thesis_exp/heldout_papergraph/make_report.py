"""Write docs/thesis_exp/heldout_papergraph_report.md, figures and the committed results/ copies."""
import glob
import json
import pathlib
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from build_graph import HERE, PG_OUT, common  # noqa: E402

A = PG_OUT / "analysis"
RES = HERE / "results"
DOC = HERE.parent.parent / "docs" / "thesis_exp"
FIG = DOC / "heldout_papergraph_figures"
ST = ["overall", "bin [0,2kb)", "bin [2,10kb)", "bin [10,50kb)", "bin [50,150kb)", "within-gene"]
SC = ["S_heldout", "S_insample", "distance", "metacell_corr", "random"]
SERIES = [("S_heldout", "#257de0", "o"), ("S_insample", "#f47230", "s"), ("distance", "#00b894", "^"),
          ("metacell_corr", "#f2a600", "D")]
ci = lambda r, k="auroc": f"{r[k]:.3f} [{r[k+'_lo']:.3f}, {r[k+'_hi']:.3f}]"  # noqa: E731
dc = lambda r: f"{r['diff']:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]"  # noqa: E731


def md(h, rows):
    return "\n".join(["| " + " | ".join(map(str, h)) + " |", "|" + "---|" * len(h)]
                     + ["| " + " | ".join("" if x is None else str(x) for x in r) + " |" for r in rows]) + "\n"


def auroc_table(m, strata=ST, scores=SC):
    rows = []
    for s in strata:
        q = m[m.stratum == s]
        if not len(q) or q["auroc"].isna().all():
            continue
        q = q.set_index("score")
        a = q.iloc[0]
        rows.append([s, int(a.n), "" if pd.isna(a.pos) else int(a.pos)] + [ci(q.loc[c]) for c in scores])
    return md(["stratum", "n", "pos"] + scores, rows)


def diff_table(d, comps, strata=ST):
    q = d[d.metric == "auroc"].set_index(["stratum", "comparison"])
    rows = []
    for s in strata:
        r = [s]
        ok = False
        for c in comps:
            if (s, c) in q.index:
                r.append(dc(q.loc[(s, c)]))
                ok = True
            else:
                r.append("")
        if ok:
            rows.append(r)
    return md(["stratum"] + comps, rows)


def ci_plot(tab, title, path, strata=ST):
    strata = [s for s in strata if s in set(tab["stratum"]) and tab.loc[tab.stratum == s, "auroc"].notna().any()]
    series = [s for s in SERIES if s[0] in set(tab["score"])]
    fig, ax = plt.subplots(figsize=(1.35 * len(strata) + 2, 3.6), dpi=150)
    for (name, color, marker), o in zip(series, np.linspace(-0.27, 0.27, len(series))):
        r = tab[tab.score == name].set_index("stratum").reindex(strata)
        ax.errorbar(np.arange(len(strata)) + o, r["auroc"],
                    yerr=[r["auroc"] - r["auroc_lo"], r["auroc_hi"] - r["auroc"]], fmt=marker, color=color,
                    ms=6, lw=1.5, capsize=0, label=name, markeredgecolor="white", markeredgewidth=1)
    ax.axhline(0.5, color="#999999", lw=1, ls="--", zorder=0)
    ax.text(-0.45, 0.503, "chance", color="#666666", fontsize=8, ha="left", va="bottom")
    ax.set_xticks(range(len(strata)))
    ax.set_xticklabels([s.replace("bin ", "") for s in strata], fontsize=8, color="#191919")
    ax.set_ylabel("AUROC (95% CI, bootstrap over genes)", fontsize=8, color="#191919")
    ax.set_title(title, fontsize=10, color="#191919", loc="left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#bbbbbb")
    ax.tick_params(colors="#666666", labelsize=8)
    ax.grid(axis="y", color="#eeeeee", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, ncol=len(series), loc="upper left", bbox_to_anchor=(0, -0.12))
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def echo_plot(e, path):
    fig, ax = plt.subplots(figsize=(7, 3.4), dpi=150)
    strata = ["overall", "[0,2kb)", "[2,10kb)", "[10,50kb)", "[50,150kb)", "within-gene"]
    for (name, color, marker) in SERIES:
        r = e[e.score == name].set_index("stratum").reindex(strata)
        if r["spearman_with_weight"].isna().all():
            continue
        ax.errorbar(np.arange(len(strata)), r["spearman_with_weight"],
                    yerr=[r["spearman_with_weight"] - r["lo"], r["hi"] - r["spearman_with_weight"]],
                    fmt=marker, color=color, ms=6, lw=1.5, capsize=0, label=name,
                    markeredgecolor="white", markeredgewidth=1)
    ax.axhline(0, color="#999999", lw=1, ls="--", zorder=0)
    ax.set_xticks(range(len(strata)))
    ax.set_xticklabels(strata, fontsize=8)
    ax.set_ylabel("Spearman with edge weight", fontsize=8)
    ax.set_title("Prior echo: how much each score reproduces the graph's distance-decay weight", fontsize=10, loc="left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color="#eeeeee", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left", bbox_to_anchor=(0, -0.12))
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def integration():
    rows = []
    for f in sorted(glob.glob(str(PG_OUT / "runs" / "*" / "receipt.json"))):
        r = json.load(open(f))
        n = pathlib.Path(f).parent.name
        rows.append(dict(run=n, graph="decoy" if n.startswith("pgD") else "distance",
                         model="full" if "full" in n else "fold", seed=r["seed"], wall_min=r["wall_seconds"] / 60,
                         pretrain_epochs=r["epochs_run"]["pretrain"], finetune_epochs=r["epochs_run"]["finetune"],
                         edges_removed=r["directed_edges_removed"], **r["validation_metrics"]))
    return pd.DataFrame(rows)


def main():
    RES.mkdir(exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    for f in ["metrics", "diffs", "per_seed", "prior_echo", "regulatory_inference",
              "decoy_metrics", "decoy_diffs", "decoy_per_seed"]:
        shutil.copy(A / f"{f}.csv", RES / f"{f}.csv")
    m, d = pd.read_csv(A / "metrics.csv"), pd.read_csv(A / "diffs.csv")
    ps, e = pd.read_csv(A / "per_seed.csv"), pd.read_csv(A / "prior_echo.csv")
    ri = pd.read_csv(A / "regulatory_inference.csv")
    dm, dd, dps = (pd.read_csv(A / f"decoy_{x}.csv") for x in ("metrics", "diffs", "per_seed"))
    gs = json.loads((RES / "graph_summary.json").read_text())
    ks = json.loads((RES / "decoy_summary.json").read_text())
    cc = json.loads((HERE / "config_check.json").read_text())
    I = integration()
    I.to_csv(RES / "integration_per_run.csv", index=False)
    M = ["mean_average_precision", "normalized_mutual_info", "avg_silhouette_width", "graph_connectivity",
         "seurat_alignment_score", "avg_silhouette_width_batch", "neighbor_conservation", "foscttm"]
    prim = lambda t, lab: t[(t.gene_set == "primary") & (t.label == lab)]  # noqa: E731
    for lab, nm in (("eqtl", "GTEx whole-blood eQTL"), ("pchic", "pcHi-C (>= 10 kb)")):
        ci_plot(prim(m, lab), f"{nm}: scores vs external truth (paper distance graph)", FIG / f"pg_{lab}_auroc.png")
    ci_plot(dm[dm.subset == "all"], "Original vs permuted decoy relationships (paper distance graph)",
            FIG / "pg_decoy_auroc.png")
    echo_plot(e, FIG / "pg_prior_echo.png")

    CM = ["S_heldout - S_insample", "S_heldout - distance", "S_insample - distance",
          "S_heldout - metacell_corr", "S_insample - metacell_corr"]
    g = lambda lab, s, c="S_heldout - S_insample": dc(  # noqa: E731
        d[(d.metric == "auroc") & (d.gene_set == "primary") & (d.label == lab) & (d.stratum == s) & (d.comparison == c)].iloc[0])
    ev = lambda lab, s, sc: f"{prim(m, lab).query('stratum == @s and score == @sc')['auroc'].iloc[0]:.3f}"  # noqa: E731
    rr = ri[(ri.gene_set == "primary") & (ri.label == "eqtl") & (ri.stratum == "overall")].iloc[0]
    rn = (int(rr.n_sig), int(rr.n_nonsig))
    ech = lambda sc, s: e.query("score == @sc and stratum == @s")["spearman_with_weight"].iloc[0]  # noqa: E731

    def psq(lab, s, sd=None):
        q = ps[(ps.gene_set == "primary") & (ps.label == lab) & (ps.stratum == s)]
        if sd is None:
            return len(q)
        return f"{q[q.seed == sd]['heldout_minus_insample'].iloc[0]:+.3f}"

    T = f"""# Agent 5, Task B: the GLUE paper's regulatory case study with held-out scoring (`exp/heldout-paper-graph`)

**Side analysis: replication of the GLUE paper's regulatory case study (non-canonical graph by design).**
The guidance graph here is the paper's promoter-anchored 150 kb distance-decay graph, *not* the thesis's canonical
graph. Everything else follows Appendix A. Branch `exp/heldout-paper-graph`, local commits only (Pegah pushes).

## Question

In the paper's graph, edge weights decay with distance and positive-edge sampling is proportional to weight, so the
in-sample regulatory score (the cosine of the gene and peak feature embeddings) could partly reproduce the distance
prior rather than measure co-activity. Three things are therefore measured: how far each score echoes the edge
weight, whether the scores beat distance *within* distance bins, and whether a model that never saw an edge scores
it better than one that did.

## Headline

1. **The in-sample score echoes the prior strongly.** Spearman with the edge weight is **{ech('S_insample','overall'):.3f}**
   overall and **{ech('S_insample','within-gene'):.3f}** within gene, against **{ech('S_heldout','overall'):.3f}** / {ech('S_heldout','within-gene'):.3f}
   for the held-out score and {ech('metacell_corr','overall'):.3f} / {ech('metacell_corr','within-gene'):.3f} for the paired metacell correlation.
2. **Against eQTL, the in-sample score never beats distance.** Distance alone gets {ev('eqtl','overall','distance')} overall;
   in-sample {ev('eqtl','overall','S_insample')}, held-out {ev('eqtl','overall','S_heldout')}. In-sample minus distance is {g('eqtl','overall','S_insample - distance')}
   overall (a tie) and negative in all four bins. The held-out score beats distance in exactly one bin,
   [2, 10 kb) ({g('eqtl','bin [2,10kb)','S_heldout - distance')}), and ties it elsewhere.
3. **Within bins the held-out score beats the in-sample score in three of the four eQTL bins**, and ties in the
   farthest: {g('eqtl','bin [0,2kb)')} in [0, 2 kb), {g('eqtl','bin [2,10kb)')} in [2, 10 kb),
   {g('eqtl','bin [10,50kb)')} in [10, 50 kb), {g('eqtl','bin [50,150kb)')} in [50, 150 kb) (a tie).
   Overall the order reverses ({g('eqtl','overall')}), because the in-sample score inherits the distance prior and
   distance is informative across the whole 150 kb range.
4. **`regulatory_inference` finds almost nothing significant.** At q < 0.05, **{rn[0]:,} of {rn[0] + rn[1]:,}**
   eQTL-eligible pairs are called, all of them promoter-overlapping,
   and in that bin significant pairs are *less* often eQTL-positive than non-significant ones ({dc(ri.query("gene_set=='primary' and label=='eqtl' and stratum=='[0,2kb)'").iloc[0])}).
5. **pcHi-C: all scores are weak** (AUROC 0.52-0.59) and distance is anti-informative, so beating distance there says little.

### The brief's interpretation table

| Outcome | Matches? |
|---|---|
| In-sample and held-out both beat distance | **No** (eQTL). Nominally yes for pcHi-C, but only because distance is anti-informative there |
| In-sample beats distance only overall, not within bins; held-out ~ distance | **Closest match for eQTL**, with one qualification: in-sample does not beat distance even overall ({g('eqtl','overall','S_insample - distance')}); it merely ties it, and within bins it falls below. Held-out ties distance (above it only in [2, 10 kb): {g('eqtl','bin [2,10kb)','S_heldout - distance')}) |
| Held-out > in-sample | **Yes in three of the four eQTL bins** (a tie in [50, 150 kb)), with the same sign in all 4 seeds |
| In-sample > held-out | Only in aggregate (overall and within gene), which the prior echo explains |

**Verdict.** In its own setting the paper's score does not survive distance control: within distance bins it is at or
below distance alone, and a model that never saw the edge does better in the three nearer bins (a tie in the farthest). The graph's pull on feature embeddings mostly
reproduces the distance prior rather than adding regulatory signal. The paired metacell correlation remains the
strongest non-distance score for pcHi-C, and ties the held-out score for eQTL.

## Graph

| Property | Paper distance graph | Canonical graph |
|---|---|---|
| Recipe | promoter (TSS + 2 kb upstream) to peaks within 150 kb | gene body + 2 kb promoter, `extend_range = 0` |
| Vertices | {gs['vertices']:,} | 15,205 |
| Modelled genes / peaks | {gs['modelled_genes']:,} / {gs['modelled_peaks']:,} | 2,000 / 13,205 |
| Unique gene-peak pairs | {gs['unique_pairs']:,} | 13,493 |
| Edges per gene (min/median/max) | {gs['edges_per_gene_min_q1_median_q3_max'][0]:.0f} / {gs['edges_per_gene_min_q1_median_q3_max'][2]:.0f} / {gs['edges_per_gene_min_q1_median_q3_max'][4]:.0f} | 0 / 4 / 85 |
| Edge weight (min/median/max) | {gs['weight_min_q1_median_q3_max'][0]:.3f} / {gs['weight_min_q1_median_q3_max'][2]:.3f} / {gs['weight_min_q1_median_q3_max'][4]:.3f} | all 1 |
| Signs | all +1 | all +1 |

Weights reproduce (d_kb + 1)^-0.75 to {cc['graph']['weight_formula_max_abs_error']:.1e}. {gs['genes_without_edges']} of the 2,000 genes have no peak within
150 kb. **No pcHi-C or eQTL edges** were added, which would leak the ground truth. Graph SHA-256 `{gs['graph_sha256'][:16]}...`.

Pairs per distance bin: """ + ", ".join(f"{k} {v:,}" for k, v in sorted(gs["pairs_per_bin"].items())) + f""".

## Design

* **Cells, split, counts, preprocessing, training:** canonical (Appendix A); see `config_check.json` (`"compliant": {str(cc['compliant']).lower()}`,
  with the graph listed as the intentional deviation). The modelled peak set follows the graph, as Appendix A requires.
* **Folds:** 5 folds of gene-peak edges, stratified by gene and distance bin; every gene occupies min(n, 5) folds
  ({gs['fold_spread']['genes_with_max_spread']:,}/{gs['fold_spread']['genes']:,} genes). Fold sizes {gs['fold_sizes']}.
* **Fits:** 24 main (5 folds + full, seeds 0-3) + 18 decoy (seeds 0-2) = 42.
* **Scores:** in-sample cosine (full model), held-out cosine (the fold model that excluded the pair, averaged over
  seeds), distance, paired metacell correlation (**paired baseline**), random. All {gs['unique_pairs']:,} pairs within 150 kb are scored.
* **Evaluation:** pcHi-C and GTEx v8 whole-blood eQTL with the upstream label definitions (`thesis_exp/heldout/labels.py`),
  overall and within TSS-distance bins, plus within-gene AUROC; 1,000 bootstrap resamples over genes; pairs under
  10 kb excluded for pcHi-C.
* **Gene sets:** primary = all {gs['modelled_genes']:,} canonical HVGs. Secondary = genes with both pcHi-C and eQTL coverage,
  standing in for the paper's `d_highly_variable`; reported below, conclusions unchanged.

## Integration (validation cells)

Training on this graph integrates as well as on the canonical one, so the score comparisons are not confounded by a
broken embedding.

""" + md(["graph", "model", "runs", "MAP", "NMI", "ASW ct", "GC", "SAS", "ASW omics", "NC", "FOSCTTM(lower better)"],
         [[gr, mo, len(x)] + [f"{x[k].mean():.3f}" for k in M]
          for (gr, mo), x in I.groupby(["graph", "model"])]) + f"""
Canonical-graph reference (Task A, same cells and split): MAP 0.889, GC 0.984, FOSCTTM 0.038. Fold models match their
full-graph models within +/-0.02 on every metric. An early 5-epoch smoke run looked much worse (FOSCTTM 0.11); that was
the truncation, not the graph.

## Prior echo

Spearman correlation of each score with the edge weight (95% CI, bootstrap over genes).

""" + md(["score", "stratum", "n", "Spearman with weight"],
         [[r.score, r.stratum, f"{int(r.n):,}", f"{r.spearman_with_weight:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]"]
          for _, r in e.iterrows()]) + f"""
Figure: `heldout_papergraph_figures/pg_prior_echo.png`. The in-sample score tracks the weight about 6x as strongly as
the held-out score does, and more strongly than the paired metacell correlation does. Within [0, 2 kb) the echo is
weakest ({ech('S_insample','[0,2kb)'):.3f}), which is also the bin where the held-out score's advantage is largest.

## External truth, primary gene set

Figures: `pg_eqtl_auroc.png`, `pg_pchic_auroc.png`.

**GTEx whole-blood eQTL**

""" + auroc_table(prim(m, "eqtl")) + """
**pcHi-C (>= 10 kb)**

""" + auroc_table(prim(m, "pchic")) + """
### Paired AUROC differences [95% CI]

**eQTL**

""" + diff_table(d[(d.gene_set == "primary") & (d.label == "eqtl")], CM) + """
**pcHi-C**

""" + diff_table(d[(d.gene_set == "primary") & (d.label == "pchic")], CM) + """
### Per seed: held-out minus in-sample AUROC

""" + md(["label", "stratum"] + [f"seed {s}" for s in sorted(ps.seed.unique())],
         [[lab, s] + [psq(lab, s, sd) for sd in sorted(ps.seed.unique())]
          for lab in ("eqtl", "pchic") for s in ST if psq(lab, s)]) + """
## `scglue.genomics.regulatory_inference`

Run on the 4 full-graph models as the paper does: the score is the mean cosine over models and the null comes from
permuting the feature embeddings (`alternative="greater"`, FDR-corrected). The pipeline asserts that this score equals
the in-sample score it computes independently, and it does.

""" + md(["gene set", "label", "stratum", "n significant (q<0.05)", "frac", "positive rate sig", "positive rate non-sig", "difference [95% CI]"],
         [[r.gene_set, r.label, r.stratum, int(r.n_sig), f"{r.frac_sig:.3f}",
           "" if pd.isna(r.pos_rate_sig) else f"{r.pos_rate_sig:.3f}", f"{r.pos_rate_nonsig:.3f}",
           "" if pd.isna(r['diff']) else dc(r)] for _, r in ri.iterrows()]) + """
Almost nothing passes FDR: the permutation null is built from all 32,618 feature embeddings, and the real cosines of
distant pairs sit inside it. Every called pair overlaps the promoter, and among those, called pairs are *less* often
eQTL-positive. On this graph the paper's significance filter therefore adds nothing over the raw cosine, and in the
one bin where it fires it is anti-informative.

## Decoy test

The brief's strict decoy cannot exist here: every peak within 150 kb of a modelled promoter is already linked to that
gene. Instead 25% of relationships ({ks['inserted']:,}) have their peaks permuted between genes within the same chromosome and
distance bin, each decoy keeping the distance and weight of the relationship it replaced. Weight, assigned distance and
every peak's degree are therefore uninformative about decoy status; only co-activity can separate the classes. That the
distance score sits at 0.50 in every bin below confirms the design worked. 3 seeds.

""" + auroc_table(dm[dm.subset == "all"]) + """
Held-out minus in-sample, by decoy subset (degree = number of genes linked to the peak):

""" + md(["subset", "stratum", "held-out - in-sample"],
         [[s, st, dc(dd.query("subset==@s and stratum==@st and metric=='auroc' and comparison=='S_heldout - S_insample'").iloc[0])]
          for s in ("all", "degree 1", "degree >=2") for st in ST
          if len(dd.query("subset==@s and stratum==@st and metric=='auroc' and comparison=='S_heldout - S_insample'"))]) + """
Both scores detect permuted peaks well above chance, so both carry real co-activity information. The held-out score
wins clearly in [0, 2 kb) (+0.12) and the in-sample score wins slightly in the two far bins (-0.02 to -0.03); the
pattern holds within both degree classes, so peak degree does not explain it here (unlike Task A's decoy subset).

## Secondary gene set (pcHi-C and eQTL coverage; the paper's `d_highly_variable` stand-in)

""" + auroc_table(m[(m.gene_set == "paper-like genes") & (m.label == "eqtl")]) + """
""" + auroc_table(m[(m.gene_set == "paper-like genes") & (m.label == "pchic")]) + """
Conclusions are unchanged: within every eQTL bin the held-out score still beats the in-sample score, and neither beats
distance.

## Decisions log

""" + md(["Date", "Item", "Options", "Choice", "Reason", "Evidence"], [
        ["2026-12-14", "Graph recipe", "read upstream `s01_preprocessing.py`; follow Pegah's written recipe",
         "Pegah's recipe (identical to `d_prior`)", "Given in the task; the weight formula was verified against "
         "`dist_power_decay` to 2e-16", "`build_graph.py`, `config_check.json`"],
        ["2026-12-14", "Gene set", "canonical HVGs; the paper's 6,000-HVG truth-covered subset",
         "canonical HVGs primary, covered subset secondary", "Task; keeps ground-truth coverage out of the primary "
         "analysis", "`metrics.csv` `gene_set` column"],
        ["2026-12-14", "Peaks linked to non-modelled genes", "keep every reachable vertex; keep only HVG-linked edges",
         "`reachable_vertices` from the modelled genes, then subgraph",
         "The task's recipe; it also keeps the self-loop-only peaks that make held-out scoring meaningful",
         "`build_graph.py`"],
        ["2026-12-14", "Decoy design", "brief: unlinked peak at a similar distance",
         "**deviation**: permute peaks between genes within (chromosome, distance bin), decoy keeps the replaced "
         "pair's distance and weight", "The brief's decoy cannot exist: every peak within 150 kb is already linked. "
         "The permutation keeps weight, distance and degree uninformative; distance AUROC 0.50 confirms it",
         "`build_decoy.py`, `decoy_summary.json`"],
        ["2026-12-14", "Seeds", "4 (paper) for main, 3 for decoy", "as specified",
         "42 fits, 10.4 GPU-h of the 40-h budget, so nothing had to be dropped", "`sacct`, `integration_per_run.csv`"],
        ["2026-12-15", "Evaluation job failures", "-", "three defects in my own scripts, fixed; no GPU time lost",
         "(1) sourced the login-node venv; (2) overwrote `PYTHONPATH`, which carries the module's numpy; "
         "(3) bin labels not matched to bin edges. Jobs 10776537/8, 10888580/1, 10889483/4 failed in under 80 s each; "
         "10890848/9 succeeded", "`logs/heldoutpg_post_*`"],
        ["2026-12-15", "`regulatory_inference` near-zero significance", "report; drop as uninformative",
         "report it as a finding, with the null's construction explained", "It is a property of the method on this "
         "graph, and it bears directly on the paper's pipeline", "`regulatory_inference.csv`"],
    ]) + f"""
## Deviations from the brief

* **Decoy construction** (above): the strict design is impossible in this graph.
* **Distance bins** stop at 150 kb, since the graph does; the canonical experiment's `>= 150 kb` bin does not exist here.
* **Universe** = all {gs['unique_pairs']:,} pairs within 150 kb, which is what the task asks and what upstream scores.
* **`fit(edge_weight=, edge_sign=)`** omitted: scglue 0.4.1 has no such keywords and reads the attributes by name.
* The secondary gene set approximates the paper's `d_highly_variable` by truth coverage only (no Cicero coverage,
  which is not available here).

## Open issues

* One decoy draw shared by the 3 decoy seeds; variation between draws is not measured.
* pcHi-C labels remain weakly separable for every score, as in Task A.
* `regulatory_inference` was run only on the full-graph models (the paper's setting); a held-out p-value would need a
  per-fold null and was not attempted.
* PBMC only.

## Reproduce

`thesis_exp/heldout_papergraph/`: `build_graph.py` -> `build_decoy.py` -> `make_configs.py` ->
`PER_TASK=2 sbatch --array=0-11%8 ../heldout/run_one.sh configs/main.txt` ->
`PER_TASK=2 sbatch --array=0-8%8 ../heldout/run_one.sh configs/decoy.txt` ->
`sbatch run_post.sh main "0 1 2 3" 1000` -> `sbatch run_post.sh decoy "0 1 2" 1000` -> `config_check.py` -> `make_report.py`.
Outputs: `/scratch/paa40/glue_thesis_exp/heldout_papergraph/`. Every run writes `receipt.json`, `resolved_config.json`,
`pip_freeze.txt` and `module_list.txt`.

## Per-run integration metrics

""" + md(["run", "seed", "wall min", "pre ep", "ft ep", "edges removed"] + ["MAP", "NMI", "ASW ct", "GC", "SAS", "ASW omics", "NC", "FOSCTTM"],
         [[r.run, r.seed, f"{r.wall_min:.1f}", r.pretrain_epochs, r.finetune_epochs, r.edges_removed]
          + [f"{r[k]:.3f}" for k in M] for _, r in I.sort_values("run").iterrows()])
    (DOC / "heldout_papergraph_report.md").write_text(T)
    print("wrote", DOC / "heldout_papergraph_report.md", len(T), "chars")


if __name__ == "__main__":
    main()
