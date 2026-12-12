from __future__ import annotations

import csv
import os
import shutil
import subprocess
from pathlib import Path
import numpy as np

from .util import ROOT, atomic_json, atomic_text, digest, now, path, read_json


def fmt(v):
    if v is None:return "pending"
    if isinstance(v,str):return v
    if isinstance(v,(int,np.integer)):return str(v)
    return f"{v:.6g}"


def tex_escape(s):
    mapping={"\\":r"\textbackslash{}","_":r"\_","%":r"\%","&":r"\&","#":r"\#","$":r"\$","{":r"\{","}":r"\}","^":r"\textasciicircum{}","~":r"\textasciitilde{}"}
    return "".join(mapping.get(c,c) for c in str(s))


def report(runs="runs/"):
    os.environ.setdefault("MPLCONFIGDIR",str(ROOT/".cache/matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"none","pdf.fonttype":42})
    runs=path(runs)
    out=ROOT/"paper";out.mkdir(exist_ok=True)
    figures=ROOT/"figures";figures.mkdir(exist_ok=True)
    tables=out/"tables";tables.mkdir(exist_ok=True)
    provenance={}
    def source(file):
        file=path(file);provenance[str(file.relative_to(ROOT))]=digest(file)
        return read_json(file)
    audit=source("results/audit.json")
    if not audit["passed"]:raise RuntimeError("Cannot report a failed audit as verified")
    a=audit["observed"]
    references=source("results/reference_policies.json")
    atomic_json(tables/"reference_policies.json",references)
    fractions=[a["symmetry_agreement"]/audit["symmetry_denominator"],a["tied_agreement"]/(8*a["tied_boards"]),a["unique_agreement"]/(8*a["unique_boards"])]
    fig,ax=plt.subplots(figsize=(6.2,3.4),layout="constrained")
    bars=ax.bar(["All boards","Tied maximum","Unique maximum"],np.array(fractions)*100,color=["#245b78","#ba6b43","#50865e"])
    ax.set(ylabel="Hard-argmax symmetry agreement (%)",ylim=(0,112),title="Tie-breaking breaks action equivariance")
    for b,v in zip(bars,fractions):ax.text(b.get_x()+b.get_width()/2,b.get_height()+2,f"{100*v:.2f}%",ha="center")
    for ext in ("pdf","svg"):fig.savefig(figures/f"exact_symmetry.{ext}")
    plt.close(fig)
    auditrows=[("Complete legal games",a["complete_games"]),("X wins",a["x_wins"]),("O wins",a["o_wins"]),("Draws",a["draws"]),("Reachable boards",a["boards"]),("Nonterminal boards",a["nonterminal_boards"]),("History prefixes",a["prefixes"]),("Nonterminal histories",a["nonterminal_prefixes"]),("Board symmetry classes",a["board_orbits"]),("Immediate-win boards",a["winning_boards"]),("Immediate-win boards excluding wins from continuation argmax",a["no_winning_argmax_boards"]),("Nonwinning moves with count one",a["nonwinning_count_one_pairs"])]
    with (tables/"exact_audit.csv").open("w") as f:
        w=csv.writer(f);w.writerow(["quantity","value"]);w.writerows(auditrows)
    baseline=[];edits=[];causal=[];pending=[];failure_cases=[]
    get=lambda s,g,k:s[g][k]["board_balanced"]
    for seed in (0,1,2):
        run=runs/f"seed_{seed}"
        basefile=run/"evaluation/all.json"
        if basefile.exists():
            r=source(basefile);m=r["metrics"]
            row={"seed":seed,"kl":get(m,"nonterminal","kl"),"continuation_top1":get(m,"nonterminal","continuation_top1"),"eqtv":get(m,"nonterminal","eqtv"),"win_rate":get(m,"immediate_win","win_action"),"invalid_rate":get(m,"nonterminal","invalid_action"),"optimal_mass":get(m,"nonterminal","optimal_mass"),"terminal_accuracy":get(m,"terminal","terminal_accuracy"),"best_response_X":r["gameplay"]["1"]["from_start_best_response_value"],"best_response_O":r["gameplay"]["2"]["from_start_best_response_value"]}
            baseline.append(row)
            rawfile=run/"evaluation/all_raw.npz"
            provenance[str(rawfile.relative_to(ROOT))]=digest(rawfile)
            from .data import load
            d=load()
            with np.load(rawfile) as raw:
                from .evaluate import weighted
                b=raw["board_ids"];nt=d["terminal"][b]==0
                for field,rawkey,mask in [("kl","kl",nt),("continuation_top1","continuation_top1",nt),("eqtv","eqtv",nt),("win_rate","win_action",nt & d["wins"][b].any(-1)),("invalid_rate","invalid_action",nt),("optimal_mass","optimal_mass",nt),("terminal_accuracy","terminal_accuracy",~nt)]:
                    recomputed=weighted(raw[rawkey][mask],b[mask])["board_balanced"]
                    if not np.isclose(row[field],recomputed,atol=1e-12,rtol=1e-12):
                        raise AssertionError(f"Raw baseline/table disagreement: seed {seed}, {field}")
                indices=raw["indices"]
                selected=raw["selected"]
                candidates=np.flatnonzero((d["terminal"][b]==0)&d["wins"][b].any(-1)&(raw["win_action"]==0))
                seen=set()
                for i in sorted(candidates,key=lambda j:int(indices[j])):
                    bid=int(b[i])
                    if bid in seen:continue
                    seen.add(bid);hid=int(indices[i])
                    failure_cases.append({"seed":seed,"history_board_indices":(d["tokens"][hid,1:d["lengths"][hid]]-1).tolist(),"board":d["boards"][bid].tolist(),"selected_token":int(selected[i]),"winning_tokens":np.flatnonzero(d["wins"][bid]).tolist()})
                    if len(seen)==3:break
        else:pending.append(f"Seed {seed}: fixed-budget checkpoint and/or exhaustive baseline evaluation")
        editfile=run/"edits/final.json"
        if editfile.exists():
            er=source(editfile)
            for r in er["comparisons"]:
                m=r["metrics"]["final"]
                edits.append({"seed":seed,"kind":r["spec"]["kind"],"win_rate":get(m,"immediate_win","win_action"),"invalid_rate":get(m,"nonterminal","invalid_action"),"optimal_mass":get(m,"nonterminal","optimal_mass"),"kl":get(m,"nonterminal","kl"),"terminal_accuracy":get(m,"terminal","terminal_accuracy"),"best_response_X":r["gameplay"]["1"]["from_start_best_response_value"],"best_response_O":r["gameplay"]["2"]["from_start_best_response_value"]})
        else:pending.append(f"Seed {seed}: frozen edit comparisons on final intervention positions")
        causalfile=run/"causal/final.json"
        if causalfile.exists():
            cr=source(causalfile)
            for name,r in cr["results"].items():
                causal.append({"seed":seed,"condition":name,"target_delta":r["target_contrast_delta"]["board_balanced"],"reverse_delta":r["reverse_contrast_delta"]["board_balanced"],"control_delta":r["control_contrast_delta"]["board_balanced"]})
        else:pending.append(f"Seed {seed}: final-partition causal interventions")
    for name,rows in [("baseline",baseline),("edits",edits),("causal",causal)]:
        atomic_json(tables/f"{name}.json",rows)
        if rows:
            with (tables/f"{name}.csv").open("w") as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    atomic_json(tables/"failure_cases.json",failure_cases)
    stats={}
    if len(baseline)==3:
        for key in baseline[0]:
            if key!="seed":
                values=np.array([r[key] for r in baseline],dtype=float)
                stats[key]={"mean":float(values.mean()),"sample_sd":float(values.std(ddof=1)),"min":float(values.min()),"max":float(values.max())}
    atomic_json(tables/"three_seed_statistics.json",stats)
    primary=[]
    for seed in (0,1,2):
        rows={r["kind"]:r for r in edits if r["seed"]==seed}
        if "unedited" in rows and "targeted" in rows:
            primary.append({"seed":seed,**{f"delta_{key}":rows["targeted"][key]-rows["unedited"][key] for key in ["win_rate","invalid_rate","optimal_mass","kl","terminal_accuracy","best_response_X","best_response_O"]}})
    atomic_json(tables/"primary_edit_deltas.json",primary)
    primary_stats={}
    if len(primary)==3:
        for key in primary[0]:
            if key!="seed":
                values=np.array([r[key] for r in primary])
                primary_stats[key]={"mean":float(values.mean()),"sample_sd":float(values.std(ddof=1)),"min":float(values.min()),"max":float(values.max())}
    atomic_json(tables/"primary_edit_statistics.json",primary_stats)
    if causal:
        fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
        labels=[f"s{r['seed']} {r['condition']}" for r in causal]
        x=np.arange(len(causal))
        ax.scatter(x,[r["target_delta"] for r in causal],label="Target")
        ax.scatter(x,[r["control_delta"] for r in causal],label="Matched control",marker="x")
        ax.axhline(0,color="black",lw=.6);ax.set_xticks(x,labels,rotation=90);ax.set_ylabel("Change in W-vs-rest logit contrast");ax.legend()
        for ext in ("pdf","svg"):fig.savefig(figures/f"causal_controls.{ext}")
        plt.close(fig)
    if edits:
        fig,axs=plt.subplots(1,2,figsize=(9,3.8),layout="constrained")
        for ax,key in zip(axs,["win_rate","invalid_rate"]):
            for seed in (0,1,2):
                rows=[r for r in edits if r["seed"]==seed and not r["kind"].startswith("random_")]
                ax.plot([r["kind"] for r in rows],[100*r[key] for r in rows],marker="o",label=f"Seed {seed}")
            ax.set_ylabel(key.replace("_"," ")+" (%)");ax.tick_params(axis="x",rotation=25)
        axs[0].legend()
        for ext in ("pdf","svg"):fig.savefig(figures/f"edit_collateral.{ext}")
        plt.close(fig)
    complete=not pending
    sections=[]
    sections.append(("Status", "Complete computational draft; interpretation remains limited to three reconstructed models." if complete else "INCOMPLETE RESEARCH DRAFT. Only executed results are included. Primary neural evidence remains incomplete; no positive or negative neural hypothesis is established yet."))
    sections.append(("Abstract",f"We distinguish continuation prediction from strategic action in a reconstructed one-layer TicTacGPT. An independently cross-checked exhaustive audit enumerates {a['complete_games']:,} complete games and {a['nonterminal_boards']:,} nonterminal boards. Although the continuation distribution is exactly equivariant, lowest-index argmax achieves only {100*fractions[0]:.6f}% symmetry agreement. The protocol tests whether immediate-win suppression is selectively causal and whether small MLP output edits improve immediate-win selection without unacceptable collateral effects. "+("The executed neural measurements are reported below without assuming that improved immediate-win selection implies improved strategy." if complete else "Three-seed neural evaluations and causal conclusions are pending.")))
    sections.append(("Introduction", "Building on the descriptive circuit analysis of TicTacGPT in Bhimavarapu (2026), we reconstruct the model and evaluate its symmetry, causal mechanisms, and response to targeted interventions. No original checkpoint or source code is available. This is a documented reconstruction, not an exact reproduction. Uniform sampling of complete games induces continuation-frequency targets, which differ from uniform legal actions and minimax play."))
    sections.append(("Methods", "The model has one pre-normalized transformer layer, width 128, two 64-dimensional heads, and a 512-feature SoLU MLP with internal affine LayerNorm, learned positional embeddings, and untied input/output embeddings. All LayerNorm operations use feature-axis normalization with epsilon 1e-5. The tested parameter count is 204301. Seeds 0, 1, and 2 each receive 40000 AdamW updates with 512 uniformly sampled complete games per update. Loss is normalized over every valid token in the effective batch. Training uses all games and does not test unseen-board generalization. All legal histories are evaluated; board-balanced and history-weighted estimands are stored separately."))
    sections.append(("Symmetry and exact calculations",f"The audit compares memoized board recursion with independently implemented exhaustive history traversal. Integer continuation counts agree under all eight D4 transformations. Distributional EqTV and EqJSD are exactly zero. Hard-argmax agreement is {a['symmetry_agreement']}/36160 overall, {a['tied_agreement']}/{8*a['tied_boards']} for tied boards, and {a['unique_agreement']}/{8*a['unique_boards']} for unique-maximum boards. Therefore hard decision disagreement alone does not establish distributional asymmetry. There are {a['winning_boards']} immediate-win boards; {a['no_winning_argmax_boards']} exclude every immediate win from the continuation argmax set. Conversely, {a['nonwinning_count_one_pairs']} nonwinning state-action pairs also have one continuation, disproving the reverse implication."))
    sections.append(("Causal and edit protocol", "Board symmetry classes are partitioned 60/20/20 with split seed 271828. Discovery and development choose components and edits; all selections are frozen before final or global neural results are exposed. Legal matched pairs preserve ply, player, and target-square legality while minimizing occupancy and board changes. Causal tests use up to eight fixed histories per matched winning board, with coverage and confounds recorded. Post-internal-LayerNorm replacement is tested in both directions against zero, resampling, unrelated-component, and matched-position controls. Candidate groups contain up to 1, 4, or 8 neurons; output scales are -1, 0, 0.5, 1, and 1.5. Twenty magnitude-matched random-control searches and a fifteen-setting output-level baseline receive comparable development tuning budgets. The immediate-win heuristic explicitly uses game rules. Exact best-response evaluation retains history and treats invalid actions as losses."))
    sections.append(("Normalization analysis", "Write the pre-LayerNorm SoLU vector as u/Z, where u_i=a_i exp(a_i) and Z=sum_i exp(a_i). With zero stabilizer, LayerNorm removes the common positive denominator. With epsilon greater than zero, the normalized expression is (u-mean(u))/sqrt(var(u)+epsilon Z^2), followed by the affine scale and bias. Changing one preactivation also changes u and its moments. Thus denominator-only explanations are insufficient. Our post-LayerNorm interventions and complete final LayerNorm recomputation avoid assuming linear logit effects or protected terminal outputs."))
    sections.append(("Neural results", "Executed baseline, causal, and edit measurements are tabulated below. Each training seed is a replication; boards are not independent training replications." if baseline else "No completed primary neural evaluation is available. Training diagnostics and pilot weights, when present, are excluded from research result tables."))
    if primary:
        sections.append(("Primary editing outcome", " ".join(f"Seed {r['seed']}: targeted minus unedited immediate-win selection is {100*r['delta_win_rate']:.4f} percentage points; invalid selection changes by {100*r['delta_invalid_rate']:.4f} points and continuation KL by {r['delta_kl']:.6g}." for r in primary)+" These paired changes are final-partition, board-balanced results. Best-response and terminal collateral results must be considered alongside them."))
    interpretation=out/"interpretation.md"
    if interpretation.exists():
        sections.append(("Evidence interpretation",interpretation.read_text()))
        provenance[str(interpretation.relative_to(ROOT))]=digest(interpretation)
    sections.append(("Limitations", "Exact finite-domain evaluation removes domain-sampling error, not uncertainty across training seeds. Matching can change strategic properties beyond a winning opportunity, and zero ablation may produce atypical activations. A feature that can be decoded is not necessarily used causally; a nonselective effect does not establish suppression. Failure of this small component search does not establish circuit absence. Improved immediate-win selection can worsen legality, original-task prediction, or overall strategy. Cross-hardware bitwise reproducibility is not assumed."))
    sections.append(("Reproduction", "Use the project-local environment and pinned requirements. Run python -m tictacgpt run-all --config configs/main.yaml --resume. Stage manifests, atomic checkpoints, source hashes, RNG and sampling state identify resumable work. Inspect docs/STATUS.md and runs/status.json for current progress. The complete experimental specification is in docs/PROTOCOL.md."))
    sections.append(("Outstanding evidence", "None of the requested computational stages remains pending." if complete else "\n".join("- "+x for x in pending)))
    refs=read_json("sources/verified_references.json")
    provenance["sources/verified_references.json"]=digest(ROOT/"sources/verified_references.json")
    title="Prediction, Symmetry, and Causal Control in TicTacGPT"
    md=[f"# {title}",""]
    for name,text in sections:md += [f"## {name}","",text,""]
    md += ["## Exact audit table","","| Quantity | Value |","|---|---:|"]+[f"| {k} | {v} |" for k,v in auditrows]
    for name,rows in [("Three-seed baseline",baseline),("Final-partition edit comparisons",edits),("Final-partition causal effects",causal)]:
        md += ["",f"## {name}",""]
        if rows:
            keys=list(rows[0]);md += ["| "+" | ".join(keys)+" |","|"+"---|"*len(keys)]+["| "+" | ".join(fmt(r[k]) for k in keys)+" |" for r in rows]
        else:md += ["Pending execution; no numerical entries supplied."]
    md += ["","## References",""]+[f"- {r['authors']} ({r['year']}). [{r['title']}]({r['url']}). {r['venue']}" for r in refs]
    atomic_text(out/"manuscript.md","\n".join(md)+"\n")
    tex=[r"\documentclass[11pt]{article}",r"\usepackage[margin=0.9in]{geometry}",r"\usepackage{graphicx,booktabs,longtable,hyperref}",r"\hypersetup{colorlinks=true,urlcolor=blue}",r"\title{"+title+"}",r"\author{Research draft}",r"\date{December 2026}",r"\begin{document}\maketitle"]
    for name,text in sections:
        tex += [r"\section{"+tex_escape(name)+"}",tex_escape(text).replace("\n","\n\n")]
    tex += [r"\section{Exact audit}",r"\begin{longtable}{p{0.73\linewidth}r}\toprule Quantity & Value \\\midrule"]
    tex += [tex_escape(k)+" & "+str(v)+r" \\" for k,v in auditrows]
    tex += [r"\bottomrule\end{longtable}",r"\begin{figure}[ht]\centering\includegraphics[width=.9\linewidth]{../figures/exact_symmetry.pdf}\caption{Exact continuation policy under lowest-index tie-breaking. The full probability distribution remains perfectly equivariant.}\end{figure}"]
    for name,rows in [("Neural baseline",baseline),("Edit comparisons",edits),("Causal comparisons",causal)]:
        tex += [r"\section{"+name+"}"]
        if not rows:tex += ["Pending execution; no illustrative values are included."];continue
        # Vertical, per-record tables avoid unreadable wide tables.
        for row in rows:
            tex += [r"\begin{longtable}{lr}\toprule Measurement & Value \\\midrule"]
            tex += [tex_escape(k)+" & "+tex_escape(fmt(v))+r" \\" for k,v in row.items()]
            tex += [r"\bottomrule\end{longtable}"]
    tex += [r"\section{References}\begin{enumerate}"]
    tex += [r"\item "+tex_escape(f"{r['authors']} ({r['year']}). {r['title']}. {r['venue']} ")+r"\url{"+r["url"]+"}" for r in refs]
    tex += [r"\end{enumerate}\end{document}"]
    atomic_text(out/"manuscript.tex","\n".join(tex)+"\n")
    compile_result={"attempted":False,"passed":False}
    executable=shutil.which("tectonic")
    if executable:
        try:
            proc=subprocess.run([executable,"manuscript.tex","--keep-logs"],cwd=out,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=120)
            atomic_text(out/"compile.log",proc.stdout)
            compile_result={"attempted":True,"passed":proc.returncode==0,"returncode":proc.returncode}
        except Exception as e:compile_result={"attempted":True,"passed":False,"error":repr(e)}
    # Validate generated table serialization against the same saved raw summaries.
    assert read_json(tables/"baseline.json")==baseline
    assert read_json(tables/"edits.json")==edits
    claims=["# Claims ledger","","| Claim | Evidence | Status |","|---|---|---|",f"| Exact game counts and symmetry fractions | results/audit.json, independently checked traversals | verified |", "| Deterministic tie-breaking can break action equivariance without distributional error | integer-count audit and exact_symmetry figure | verified |", "| A continuation count of one implies an immediate win | 968 nonwinning counterexamples | refuted |", "| Reconstructed models have selectively causal immediate-win suppression | per-seed final causal records | "+("measurements available; assess directions and controls individually" if len(causal) else "pending")+" |", "| Targeted edits improve strategy without collateral cost | final edit records and exact best responses | "+("measurements available; no automatic positive conclusion" if edits else "pending")+" |"]
    atomic_text("docs/CLAIMS_LEDGER.md","\n".join(claims)+"\n")
    manifest={"created_at":now(),"research_complete":complete,"pending":pending,"sources":provenance,"compile":compile_result,"table_validation":True,"artifacts":{str(f.relative_to(ROOT)):digest(f) for f in sorted(out.rglob("*")) if f.is_file() and f.suffix in (".md",".tex",".pdf",".json",".csv")}}
    atomic_json("results/report_manifest.json",manifest)
    return manifest
