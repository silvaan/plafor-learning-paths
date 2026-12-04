"""Analysis of the blind curator evaluation and of the PlaforEdu itinerary structure.

Reads the filled workbooks in results/human_eval/filled/, the blind key
results/human_eval/chave_NAO_ENVIAR.csv and results/competency_itineraries.csv, and
writes papers/ieee-access/paper/tables/macros_human.tex (commands prefixed \\Hu) and
tab_human.tex.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_v2 import DIMS, STEM, TABDIR, RESULTS, fnum, fpr, kripp_alpha_ordinal, load  # noqa: E402
from make_human_eval import DIM_PT, OUT, RATERS  # noqa: E402

# Competency in the catalog that is not part of the PlaforEdu competency framework;
# curators cannot judge a path for it against institutional criteria.
EXCLUDE = ["Gestão para resultados"]
HSYS = ["Retr", "Multi", "Hybrid", "KevFive", "SingleHigh"]
LABEL = {"Retr": "Retrieval, $k{=}5$", "Multi": "Multi-agent (4o-mini)", "Hybrid": "Hybrid (4o-mini)",
         "KevFive": "Kev-4B, top-5", "SingleHigh": "Single (5.4, high)"}
TAG = {"raymundo": "A", "fabiane": "B"}  # anonymous curator labels in the paper


def read_ratings() -> pd.DataFrame:
    key = pd.read_csv(OUT / "chave_NAO_ENVIAR.csv")
    hs = []
    for f in sorted((OUT / "filled").glob("*.xlsx")):
        for tag in RATERS:
            h = pd.read_excel(f, sheet_name=f"aval_{tag}")
            h = h.rename(columns={"Item": "item", **{v: k for k, v in DIM_PT.items()}})[["item", *DIMS]].dropna()
            h["rater"] = tag
            hs.append(h)
    h = pd.concat(hs).drop_duplicates(["item", "rater"], keep="last").merge(key, on="item")
    h["stem"] = [STEM[(s, g)] for s, g in zip(h.system, h.gen_model)]
    return h


def main():
    M = {}
    itin = pd.read_csv(RESULTS / "competency_itineraries.csv")
    itin["group"] = np.select([itin.n_itineraries == 1, itin.n_itineraries > 1], ["single", "multi"], "none")
    h = read_ratings().merge(itin[["competency_id", "competency", "group"]], on="competency_id")
    M["nItemsAll"] = str(h["item"].nunique())
    excl = h[h.competency.isin(EXCLUDE)]
    M["nExcl"] = str(excl["item"].nunique())
    M["exclAllOneB"] = "yes" if (excl[excl.rater == "fabiane"][DIMS] == 1).all().all() else "no"
    h = h[~h.competency.isin(EXCLUDE)]
    M["nItems"] = str(h["item"].nunique())
    M["nCompH"] = str(h.competency_id.nunique())

    df = load()
    c = df[["system", "gen_model", "competency_id", "run", *[f"{d}_C" for d in DIMS]]]
    w = h.pivot_table(index=["item", "stem", "system", "gen_model", "competency_id", "run", "group"],
                      columns="rater", values=DIMS).reset_index()
    w.columns = ["_".join(x).strip("_") if isinstance(x, tuple) else x for x in w.columns]
    w = w.merge(c, on=["system", "gen_model", "competency_id", "run"], how="left")
    assert w.overall_C.notna().all()
    for d in DIMS:
        w[f"{d}_H"] = w[[f"{d}_raymundo", f"{d}_fabiane"]].mean(axis=1)

    # ---- agreement ----
    a, b = "raymundo", "fabiane"
    agree = []
    for d in DIMS:
        row = {"dim": d,
               "AB": kripp_alpha_ordinal(w[f"{d}_{a}"], w[f"{d}_{b}"]),
               "AC": kripp_alpha_ordinal(w[f"{d}_{a}"], w[f"{d}_C"]),
               "BC": kripp_alpha_ordinal(w[f"{d}_{b}"], w[f"{d}_C"])}
        agree.append(row)
        for k in ("AB", "AC", "BC"):
            M[f"alpha{k}{d.capitalize()}"] = fnum(row[k])
    agree = pd.DataFrame(agree).set_index("dim")
    print(agree.round(2))
    for r, t in TAG.items():
        M[f"mean{t}"] = fnum(w[f"overall_{r}"].mean())
        M[f"exact{t}C"] = str(round(100 * (w[f"overall_{r}"] == w.overall_C).mean()))
    M["meanC"] = fnum(w.overall_C.mean())
    M["exactAB"] = str(round(100 * (w[f"overall_{a}"] == w[f"overall_{b}"]).mean()))

    # ---- system level ----
    sysm = w.groupby("stem")[[f"overall_{a}", f"overall_{b}", "overall_H", "overall_C"]].mean().loc[HSYS]
    print(sysm.round(2))
    rho = lambda x, y: stats.spearmanr(sysm[x], sysm[y])[0]
    M["rhoSysAC"] = fnum(rho(f"overall_{a}", "overall_C"))
    M["rhoSysBC"] = fnum(rho(f"overall_{b}", "overall_C"))
    M["rhoSysAB"] = fnum(rho(f"overall_{a}", f"overall_{b}"))
    M["rhoSysHC"] = fnum(rho("overall_H", "overall_C"))
    for s in HSYS:
        for col, t in [(f"overall_{a}", "A"), (f"overall_{b}", "B"), ("overall_H", "H"), ("overall_C", "C")]:
            M[f"ov{s}{t}"] = fnum(sysm.loc[s, col])

    # ---- paired tests: best judged system vs the others, by competency ----
    tests = []
    for s in [x for x in HSYS if x != "SingleHigh"]:
        p = w[w.stem.isin([s, "SingleHigh"])].pivot_table(index="competency_id", columns="stem",
                                                          values=["overall_H", "overall_C", f"overall_{a}", f"overall_{b}"]).dropna()
        for col, t in [("overall_H", "H"), ("overall_C", "C"), (f"overall_{a}", "A"), (f"overall_{b}", "B")]:
            dlt = p[(col, "SingleHigh")] - p[(col, s)]
            pv = stats.wilcoxon(dlt, zero_method="pratt").pvalue if (dlt != 0).any() else 1.0
            M[f"d{s}{t}"] = fnum(dlt.mean())
            M[f"p{s}{t}"] = fpr(pv)
            tests.append((s, t, dlt.mean(), pv))
    print(pd.DataFrame(tests, columns=["vs", "rater", "delta", "p"]).round(3))

    # ---- length ----
    w = w.merge(df[["system", "gen_model", "competency_id", "run", "n_selected"]],
                on=["system", "gen_model", "competency_id", "run"], how="left")
    for col, t in [(f"overall_{a}", "A"), (f"overall_{b}", "B"), ("overall_C", "C")]:
        M[f"rhoLen{t}"] = fnum(stats.spearmanr(w.n_selected, w[col])[0])

    # ---- itineraries ----
    g = itin.group.value_counts()
    M["nItinSingle"], M["nItinMulti"], M["nItinNone"] = (str(int(g.get(k, 0))) for k in ("single", "multi", "none"))
    M["nItinTotal"] = str(len(itin))
    for grp, t in [("single", "Single"), ("multi", "Multi")]:
        x = w[w.group == grp]
        M[f"nItemsItin{t}"] = str(len(x))
        for col, r in [(f"overall_{a}", "A"), (f"overall_{b}", "B"), ("overall_C", "C")]:
            M[f"ovItin{t}{r}"] = fnum(x[col].mean())
    for col, r in [(f"overall_{a}", "A"), (f"overall_{b}", "B"), ("overall_C", "C")]:
        M[f"pItin{r}"] = fpr(stats.mannwhitneyu(w[w.group == "single"][col], w[w.group == "multi"][col]).pvalue)
    # primary judge on the full study, competency means over all configurations
    full = df.merge(itin[["competency_id", "group"]], on="competency_id")
    cm = full.groupby(["competency_id", "group"]).overall_C.mean().reset_index()
    for grp, t in [("single", "Single"), ("multi", "Multi"), ("none", "None")]:
        M[f"ovFullItin{t}"] = fnum(cm[cm.group == grp].overall_C.mean())
    M["pFullItin"] = fpr(stats.mannwhitneyu(cm[cm.group == "single"].overall_C,
                                           cm[cm.group == "multi"].overall_C).pvalue)
    print({k: v for k, v in M.items() if "Itin" in k})

    # ---- table ----
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Blind curator evaluation on " + M["nItems"] + r" paths (" + M["nCompH"]
             + r" competencies $\times$ 5 systems). Mean overall score per system for curators A and B, "
             r"their mean (H) and the primary judge (C) on the same paths; bottom: Krippendorff's ordinal "
             r"$\alpha$ between raters per dimension.}",
             r"\label{tab:human}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{lcccc}", r"\toprule", r"System & A & B & H & C \\", r"\midrule"]
    for s in HSYS:
        lines.append(f"{LABEL[s]} & " + " & ".join(fnum(sysm.loc[s, x]) for x in
                     [f"overall_{a}", f"overall_{b}", "overall_H", "overall_C"]) + r" \\")
    lines.append(r"All & " + " & ".join(fnum(w[x].mean()) for x in
                 [f"overall_{a}", f"overall_{b}", "overall_H", "overall_C"]) + r" \\")
    lines += [r"\midrule", r"$\alpha$ & A--B & A--C & B--C & \\", r"\midrule"]
    names = {"relevance": "Relevance", "coverage": "Coverage", "ordering": "Ordering",
             "concision": "Concision", "overall": "Overall"}
    for d in DIMS:
        lines.append(f"{names[d]} & " + " & ".join(fnum(agree.loc[d, k]) for k in ("AB", "AC", "BC")) + r" & \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (TABDIR / "tab_human.tex").write_text("\n".join(lines) + "\n")
    with open(TABDIR / "macros_human.tex", "w") as f:
        f.write("% Auto-generated by src/analyze_human.py -- do not edit.\n")
        for k, v in sorted(M.items()):
            f.write(f"\\newcommand{{\\Hu{k}}}{{{v}}}\n")
    print(f"{len(M)} macros -> {TABDIR / 'macros_human.tex'}")


if __name__ == "__main__":
    main()
