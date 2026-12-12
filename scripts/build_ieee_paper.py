#!/usr/bin/env python3
"""Build the separate IEEE manuscript from frozen, completed research artifacts.

Run with the project .venv. --preview produces a conspicuously incomplete layout
proof without reading final neural evidence. It can never produce fair_copy.pdf.
The normal build verifies completion, selection hashes, and published raw metrics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper/ieee_6page"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "tmp/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROVENANCE = {}
CHECKS = []


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def track(p):
    p = ROOT / p
    PROVENANCE[str(p.relative_to(ROOT))] = sha(p)
    return p


def read(p):
    return json.loads(track(p).read_text())


def write(p, s):
    p = OUT / p
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(s)


def json_write(p, obj):
    def finite(value):
        if isinstance(value, dict):
            return {k: finite(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [finite(v) for v in value]
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            return "Infinity" if value > 0 else "-Infinity" if value < 0 else "NaN"
        return value
    write(p, json.dumps(finite(obj), indent=2, allow_nan=False) + "\n")


def mean_board(values, boards):
    _, inv = np.unique(boards, return_inverse=True)
    return float(np.mean(np.bincount(inv, weights=values) / np.bincount(inv)))


def number(x, digits=3):
    x = float(x)
    return r"$\infty$" if np.isinf(x) else f"{x:.{digits}f}"


def series(values, digits=3, percent=False):
    return ", ".join(number(float(v) * (100 if percent else 1), digits) for v in values)


def mean_sd(values, digits=3, percent=False):
    a = np.asarray(values, dtype=float) * (100 if percent else 1)
    if np.all(np.isposinf(a)):
        return r"$\infty$"
    return r"\mbox{" + f"{a.mean():.{digits}f}" + r" $\pm$ " + f"{a.std(ddof=1):.{digits}f}" + "}"


FIELDS = {
    "kl": ("nonterminal", "kl"),
    "top1": ("nonterminal", "continuation_top1"),
    "eqtv": ("nonterminal", "eqtv"),
    "win": ("immediate_win", "win_action"),
    "invalid": ("nonterminal", "invalid_action"),
    "optimal_mass": ("nonterminal", "optimal_mass"),
    "optimal_action": ("nonterminal", "optimal_action"),
    "terminal": ("terminal", "terminal_accuracy"),
    "occupied": ("nonterminal", "occupied_mass"),
    "special": ("nonterminal", "special_mass"),
    "masked_win": ("immediate_win", "legal_mask_win_action"),
    "hard_symmetry": ("nonterminal", "hard_symmetry_agreement"),
}


def checked_metrics(summary, raw_path, d):
    """Recompute every reported metric from saved per-history vectors."""
    result = {}
    with np.load(track(raw_path)) as raw:
        bids = raw["board_ids"]
        assert np.array_equal(bids, d["board_ids"][raw["indices"]])
        assert len(np.unique(raw["indices"])) == len(bids)
        if "_final_raw" in str(raw_path):
            assert np.all(d["partition"][bids] == 2)
        elif str(raw_path).endswith("all_raw.npz"):
            assert len(bids) == len(d["board_ids"])
        nt = d["terminal"][bids] == 0
        masks = {"nonterminal": nt, "terminal": ~nt,
                 "immediate_win": nt & d["wins"][bids].any(-1)}
        result["counts"] = {}
        for group, mask in masks.items():
            count = len(np.unique(bids[mask]))
            assert count == summary[group]["kl"]["boards"]
            result["counts"][group] = count
        for name, (group, key) in FIELDS.items():
            if key not in raw:
                continue
            mask = masks[group]
            values = raw[key][mask]
            calculated = {"board_balanced": mean_board(values, bids[mask]),
                          "history_weighted": float(np.mean(values))}
            for weighting, value in calculated.items():
                saved = float(summary[group][key][weighting])
                assert np.isclose(value, saved, rtol=1e-11, atol=1e-11), (raw_path, key, weighting)
            result[name] = calculated["board_balanced"]
            result[name + "_history"] = calculated["history_weighted"]
        CHECKS.append({"file": str(raw_path), "verified_fields": list(result)})
    return result


def gate():
    manifest = read("runs/stages.json")
    required = ["doctor", "exact_audit", "dataset", "correctness_tests", "benchmark", "pilot",
                "protocol_freeze", "final_tests", "selection_freeze"]
    for seed in range(3):
        required += [f"{s}_seed_{seed}" for s in
                     ("train", "development", "discovery", "selection", "evaluate_final", "evaluate_all", "causal_final", "edit_final")]
    missing = [s for s in required if manifest["stages"].get(s, {}).get("status") != "complete"]
    if missing:
        raise SystemExit("Completed-study build blocked by unfinished stages: " + ", ".join(missing))
    for s in required:
        item = manifest["stages"][s]
        assert sha(track(item["artifact"])) == item["artifact_sha256"], s
    test_gate = read("results/final_test_gate.json")
    assert test_gate["passed"] and test_gate["source_hash"] == manifest["source_hash"]
    frozen = read("results/selection_freeze.json")
    for run, files in frozen["runs"].items():
        for name, expected in files.items():
            assert sha(track(Path(run) / name)) == expected, (run, name)
    for seed in range(3):
        completion = read(f"runs/seed_{seed}/completion.json")
        assert completion["updates"] == 40000, completion
        assert completion["checkpoint_sha256"] == frozen["runs"][f"runs/seed_{seed}"]["final.pt"]


def evidence():
    gate()
    with np.load(track("data/domain.npz")) as archive:
        d = {k: archive[k] for k in ("board_ids", "terminal", "wins", "boards", "tokens", "lengths", "partition", "keys", "legal", "ply")}
    baselines, edits, causals, failures = [], [], [], []
    for seed in range(3):
        run = Path(f"runs/seed_{seed}")
        b = read(run / "evaluation/all.json")
        assert b["checkpoint_sha256"] == sha(ROOT / run / "final.pt")
        row = checked_metrics(b["metrics"], run / "evaluation/all_raw.npz", d)
        row.update(seed=seed, gameplay=b["gameplay"], history_dependence=b["metrics"]["history_dependence"])
        baselines.append(row)
        e = read(run / "edits/final.json")
        records = {}
        for item in e["comparisons"]:
            kind = item["spec"]["kind"]
            checked = checked_metrics(item["metrics"]["final"], run / f"edits/{kind}_final_raw.npz", d)
            checked.update(spec=item["spec"], gameplay=item["gameplay"])
            records[kind] = checked
        assert set(records) == {"unedited", "targeted", "output", "rule_informed"} | {f"random_{i}" for i in range(20)}
        assert records["unedited"]["gameplay"] == b["gameplay"]
        from tictacgpt.evaluate import game_tree
        for kind in ("unedited", "targeted"):
            raw_path = run / f"edits/{kind}_global_raw.npz"
            with np.load(track(raw_path)) as raw:
                assert np.array_equal(raw["indices"], np.arange(len(d["keys"])))
                recomputed = game_tree(d, policy=raw["selected"])
            assert recomputed == records[kind]["gameplay"], (seed, kind, "gameplay")
            CHECKS.append({"file": str(raw_path), "verified_fields": ["exact_best_response", "exact_random_opponent_wdl", "arbitrary_position_values"]})
        edits.append(records)
        selection = read(run / "edits/selection.json")
        assert records["targeted"]["spec"] == selection["targeted"]
        assert records["output"]["spec"] == selection["output"]
        c = read(run / "causal/final.json")
        gi = c["candidates"]["groups"].index(selection["targeted"]["components"])
        with np.load(track(run / "causal/final_pairs.npz")) as pairfile:
            bids = pairfile["pairs"][:, 3]
        cr = {"seed": seed, "components": selection["targeted"]["components"],
              "scale": selection["targeted"]["scale"], "matching": c["matching"], "group_index": gi}
        for method in ("replacement", "zero", "resample", "unrelated"):
            with np.load(track(run / f"causal/final_group{gi}_{method}.npz")) as raw:
                values = {}
                for key in raw.files:
                    if raw[key].ndim != 1:
                        continue
                    value = mean_board(raw[key], bids)
                    saved = c["results"][f"group{gi}_{method}"][key]["board_balanced"]
                    assert np.isclose(value, saved, rtol=1e-11, atol=1e-11)
                    values[key] = value
                    values[key + "_absolute"] = mean_board(np.abs(raw[key]), bids)
                cr[method] = values
        causals.append(cr)
        with np.load(track(run / "edits/targeted_final_raw.npz")) as raw:
            eligible = (d["terminal"][raw["board_ids"]] == 0) & d["wins"][raw["board_ids"]].any(-1)
            bad = np.flatnonzero(eligible & (raw["win_action"] == 0))
            if len(bad):
                i = int(bad[np.argmin(raw["indices"][bad])])
                hid, bid = int(raw["indices"][i]), int(raw["board_ids"][i])
                failures.append({"seed": seed, "history_tokens": d["tokens"][hid, 1:d["lengths"][hid]].tolist(),
                                 "board": d["boards"][bid].tolist(), "selected_token": int(raw["selected"][i]),
                                 "winning_tokens": np.flatnonzero(d["wins"][bid]).tolist()})
    return baselines, edits, causals, failures


def table(caption, label, columns, header, rows, wide=False):
    env = "table*" if wide else "table"
    return (f"\\begin{{{env}}}[t]\n\\centering\n\\caption{{{caption}}}\n\\label{{{label}}}\n"
            + r"\begingroup\setlength{\tabcolsep}{3pt}\begin{tabular}{" + columns + "}\n\\toprule\n"
            + " & ".join(header) + r" \\" + "\n\\midrule\n"
            + "\n".join(" & ".join(row) + r" \\" for row in rows)
            + f"\n\\bottomrule\n\\end{{tabular}}\\endgroup\n\\end{{{env}}}\n")


def save_figure(fig, name):
    for ext in ("pdf", "svg"):
        fig.savefig(OUT / "figures" / f"{name}.{ext}")
    plt.close(fig)


def build(preview=False):
    for folder in ("generated", "figures"):
        (OUT / folder).mkdir(exist_ok=True, parents=True)
    a = read("results/audit.json")["observed"]
    ref = read("results/reference_policies.json")["policies"]["continuation"]
    macros = {"OracleAgreement": f"{100*a['symmetry_agreement']/36160:.2f}",
              "WinningBoards": f"{a['winning_boards']:,}",
              "SuppressedPercent": f"{100*a['no_winning_argmax_boards']/a['winning_boards']:.2f}",
              "OracleWinRate": f"{100*ref['win_action']['board_balanced']:.2f}",
              "OracleOptimalRate": f"{100*ref['optimal_action']['board_balanced']:.2f}"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(3.45, 1.7), layout="constrained")
    fractions = [a['symmetry_agreement']/36160, a['tied_agreement']/(8*a['tied_boards']), 1]
    ax.barh(["All nonterminal", "Tied maximum", "Unique maximum"], np.array(fractions)*100, color=["#355f82", "#b16b32", "#50836a"])
    for i, v in enumerate(fractions):
        ax.text(100*v-2, i, f"{100*v:.2f}%", ha="right", va="center", color="white", fontsize=8)
    ax.set_xlim(0, 102); ax.set_xlabel("Argmax symmetry agreement (%)"); ax.invert_yaxis()
    save_figure(fig, "symmetry")
    audit_rows = [[label, f"{a[key]:,}"] for label, key in [
        ("Complete legal games", "complete_games"), ("X / O wins", "x_wins"),
        ("Draws", "draws"), ("Reachable / nonterminal boards", "boards"),
        ("All / nonterminal histories", "prefixes"), ("Board / nonterminal orbits", "board_orbits")]]
    audit_rows[1][1] += f" / {a['o_wins']:,}"
    audit_rows[3][1] += f" / {a['nonterminal_boards']:,}"
    audit_rows[4][1] += f" / {a['nonterminal_prefixes']:,}"
    audit_rows[5][1] += f" / {a['nonterminal_orbits']:,}"
    write("generated/audit_table.tex", table("Independent exact enumeration.", "tab:audit", "lr", ["Quantity", "Count"], audit_rows))
    if preview:
        for key in ("AbstractEvidence", "BaselineEvidence", "HistoryEvidence", "CausalEvidence", "CausalInterpretation", "EditEvidence", "FailureEvidence", "GameplayEvidence", "ComponentEvidence", "ConclusionEvidence"):
            macros[key] = r"\textbf{Layout proof: completed neural evidence pending.}"
        write("generated/baseline_table.tex", table("Layout proof; no neural results supplied.", "tab:baseline", "lcccc", ["Seed", "KL", "EqTV", "Win", "Invalid"], [[str(i)]+["Pending"]*4 for i in range(3)]))
        write("generated/edit_table.tex", table("Layout proof; no edit results supplied.", "tab:edits", "lccc", ["Policy", "Win", "Invalid", "KL"], [[s]+["Pending"]*3 for s in ("Unedited", "Targeted", "Random", "Output", "Rule")]))
        write("generated/gameplay_table.tex", table("Layout proof; gameplay evidence pending.", "tab:gameplay", "lc", ["Seed", "Outcome"], [[str(i), "Pending"] for i in range(3)]))
        for name in ("causal", "edit"):
            fig, ax = plt.subplots(figsize=(3.45, 2.1), layout="constrained")
            ax.text(.5, .5, "Layout proof\nNeural results pending", ha="center", va="center", transform=ax.transAxes)
            ax.set_xticks([]); ax.set_yticks([]); save_figure(fig, name)
    else:
        b, edits, causal, failures = evidence()
        json_write("generated/evidence.json", {"baseline": b, "edits": edits, "causal": causal, "failure_cases": failures})
        bv = lambda key: [row[key] for row in b]
        delta = lambda kind, key: [e[kind][key]-e["unedited"][key] for e in edits]
        targeted = delta("targeted", "win")
        directional = sum(c["replacement"]["target_contrast_delta"] > 0 and c["replacement"]["reverse_contrast_delta"] < 0 for c in causal)
        separated = sum(c["replacement"]["target_contrast_delta"] > max(c["replacement"]["control_contrast_delta_absolute"], c["unrelated"]["target_contrast_delta_absolute"]) for c in causal)
        eight_reversed = all(len(c["components"]) == 8 and c["scale"] == -1 for c in causal)
        all_lose = all(e["targeted"]["gameplay"][str(role)]["from_start_best_response_value"] == -1 for e in edits for role in (1, 2))
        edit_description = "Reversing eight selected output vectors per model" if eight_reversed else "The selected small intervention"
        edit_verb = " improves " if all(v > 0 for v in targeted) else " changes "
        direction_text = "all three" if directional == 3 else f"{directional} of three"
        separation_text = "all three" if separated == 3 else str(separated)
        macros["AbstractEvidence"] = (f"Bidirectional patches follow the predicted directions in {direction_text} seeds. "
            + edit_description + edit_verb + "final-partition immediate-win selection by " + mean_sd(targeted, 2, True)
            + r" percentage points (mean $\pm$ sample standard deviation). "
            + ("Average gameplay improves, but predictive Kullback--Leibler divergence increases in every seed, " if all(v > 0 for v in delta("targeted", "kl")) else "Predictive changes vary by seed, ")
            + ("and exact best-response play still defeats every edited model in both roles." if all_lose else "with best-response outcomes reported separately."))
        baseline_keys = ["kl", "top1", "eqtv", "win", "invalid", "optimal_mass", "terminal"]
        percent_keys = {"top1", "win", "invalid", "optimal_mass", "terminal"}
        precision = lambda k: 2 if k in percent_keys else 5 if k == "kl" else 3
        rows = [[str(r["seed"])]+[number(r[k]*(100 if k in percent_keys else 1), precision(k)) for k in baseline_keys] for r in b]
        rows += [[r"Mean $\pm$ SD"]+[mean_sd(bv(k), precision(k), k in percent_keys) for k in baseline_keys]]
        write("generated/baseline_table.tex", table(
            "Exhaustive baseline behavior after 40,000 updates per seed. Board-balanced metrics over all legal histories; Win uses immediate-win boards, Term. uses terminal boards, and other metrics use nonterminal boards. Percentages are marked (\\%). SD is across three models.",
            "tab:baseline", "lrrrrrrr", ["Seed", "KL (nats)", "Top-1 (\\%)", "EqTV", "Win (\\%)", "Invalid (\\%)", "Opt. mass (\\%)", "Term. (\\%)"], rows, True))
        macros["BaselineEvidence"] = (r"Table~\ref{tab:baseline} reports all three independently trained models. Board-balanced continuation KL is "
            + mean_sd(bv("kl"), 5) + "; tie-aware top-1 accuracy is " + mean_sd(bv("top1"), 2, True) + r"\%. Distributional EqTV is "
            + mean_sd(bv("eqtv")) + ", while hard action symmetry agreement is " + mean_sd(bv("hard_symmetry"), 2, True) + r"\%. These measure distinct deviations from the exact reference. Raw occupied-square and premature-special probability masses are "
            + mean_sd(bv("occupied"), 4, True) + r"\% and " + mean_sd(bv("special"), 4, True) + r"\%, respectively. "
            + ("No raw selected actions are invalid; legal masking leaves immediate-win choices unchanged." if all(v == 0 for v in bv("invalid")) else "Legal masking yields immediate-win selection of " + mean_sd(bv("masked_win"), 2, True) + r"\%; it is a separate deployment rule."))
        tv = [r["history_dependence"]["tv_to_board_mean"]["board_balanced"] for r in b]
        dis = [r["history_dependence"]["board_balanced_action_disagreement"] for r in b]
        macros["HistoryEvidence"] = ("Weighting changes the apparent task: history-weighted immediate-win selection is "
            + mean_sd(bv("win_history"), 2, True) + r"\%, compared with " + mean_sd(bv("win"), 2, True) + r"\% under board balancing. History-weighted KL is "
            + mean_sd(bv("kl_history"), 5) + ". Mean within-board TV from the board's average distribution is " + mean_sd(tv)
            + "; the fraction of histories differing from each board's modal action is " + mean_sd(dis, 2, True)
            + r"\%, averaged equally over nonterminal boards. Thus equal boards need not induce identical learned predictions.")
        cover = causal[0]["matching"]
        cseries = lambda method, field, digits=3: series([r[method][field] for r in causal], digits)
        macros["CausalEvidence"] = (f"Rule-only matching covers {cover['matched_boards']} of {cover['eligible_boards']} final-partition winning boards, with {cover['pair_count']:,} history pairs. "
            + "The development-selected group sizes are " + ", ".join(str(len(c["components"])) for c in causal) + " for seeds 0, 1, and 2. "
            + "Forward replacement changes the winning-set contrast by " + cseries("replacement", "target_contrast_delta") + " nats; reverse changes are "
            + cseries("replacement", "reverse_contrast_delta") + r" (Fig.~\ref{fig:causal}). Mean absolute matched-position effects are "
            + cseries("replacement", "control_contrast_delta_absolute") + "; mean absolute disjoint-component effects are "
            + cseries("unrelated", "target_contrast_delta_absolute") + ". Absolute effects avoid treating cancellation in signed controls as selectivity. "
            + "Zero ablation changes the target contrast by " + cseries("zero", "target_contrast_delta") + ", and same-ply resampling by "
            + cseries("resample", "target_contrast_delta") + ". Forward replacement changes winning-set probability mass by "
            + cseries("replacement", "target_winning_mass_delta") + "; summed absolute probability changes on other tokens are "
            + cseries("replacement", "unrelated_probability_l1")
            + ". Directional averages alone do not establish selective suppression; the controls and remaining matching confounds constrain that interpretation.")
        macros["CausalInterpretation"] = (f"The predicted bidirectional signs occur in {direction_text} seeds; the mean target effect exceeds both absolute control summaries in {separation_text} seeds. "
            + ("This supports selective causal influence on immediate-win suppression under the tested matching and intervention protocol. It does not establish a uniquely necessary or complete circuit, nor a counterfactual changing only one strategic property." if directional == separated == 3 else "The cross-seed pattern does not uniformly satisfy these descriptive directional and control comparisons, limiting support for selective suppression."))
        fig, ax = plt.subplots(figsize=(3.45, 2.15), layout="constrained")
        for seed, row in enumerate(causal):
            vals = [row["replacement"][k] for k in ("target_contrast_delta", "reverse_contrast_delta", "control_contrast_delta")]+[row["unrelated"]["target_contrast_delta"]]
            ax.plot(np.arange(4)+(seed-1)*.08, vals, "o", ms=4, label=f"Seed {seed}")
        ax.axhline(0, color="gray", lw=.6); ax.set_xticks(range(4), ["Target", "Reverse", "Position", "Disjoint"])
        ax.set_ylabel("Mean contrast change (nats)"); ax.legend(fontsize=7, ncol=3, loc="best")
        save_figure(fig, "causal")
        random_mean = [{k: np.mean([e[f"random_{i}"][k] for i in range(20)]) for k in ("win", "invalid", "kl", "terminal", "optimal_mass")} for e in edits]
        erows = []
        for kind, label in (("unedited", "Unedited"), ("targeted", "Targeted"), ("random", "Matched random"), ("output", "Output scaling"), ("rule_informed", "Rule-informed")):
            rr = random_mean if kind == "random" else [e[kind] for e in edits]
            erows.append([label]+[mean_sd([r[k] for r in rr], 2 if k != "kl" else 4, k != "kl") for k in ("win", "invalid", "kl")])
        write("generated/edit_table.tex", table(
            "Final-partition edit outcomes, board-balanced, mean $\\pm$ sample SD across seeds. "
            + f"The partition contains {edits[0]['unedited']['counts']['nonterminal']} nonterminal boards, including {edits[0]['unedited']['counts']['immediate_win']} with an immediate win. "
            + "Random entries first average 20 tuned controls within each seed. Win and invalid are percentages; KL is in nats.",
            "tab:edits", r"@{}lrr@{\hspace{8pt}}r@{}", ["Policy", "Win (\\%)", "Invalid (\\%)", "KL"], erows))
        progression = []
        for seed in range(3):
            search_path = track(f"runs/seed_{seed}/edits/search.jsonl")
            records = [json.loads(line) for line in search_path.read_text().splitlines()]
            selected = []
            for size in (1, 4, 8):
                options = [r for r in records if r["kind"] == "targeted" and len(r["components"]) == size]
                assert len(options) == 5
                best = min(options, key=lambda r: (-r["metrics"]["win_rate"], r["metrics"]["invalid_rate"],
                    r["metrics"]["kl"], len(r["components"]), abs(r["scale"]-1), r["scale"], r["components"]))
                assert best["scale"] == -1.0
                selected.append(best)
            progression.append({"seed": seed, "groups": selected})
        json_write("generated/group_size_progression.json", {"partition": "development", "records": progression,
                   "scope": "Frozen development search; descriptive within-size optima, not new final tests."})
        prows = [[str(k)] + [number(100*p["groups"][j]["metrics"]["win_rate"], 2) for p in progression]
                 for j, k in enumerate((1, 4, 8))]
        write("generated/progression_table.tex", table(
            r"Development immediate-win selection (\%) by group size. Each size selects among five scales; all nine optima use $\alpha=-1$. These tuning results are not final-partition estimates.",
            "tab:progression", "rrrr", [r"$k$", "Seed 0", "Seed 1", "Seed 2"], prows))
        beat = [sum(e["targeted"]["win"] > e[f"random_{i}"]["win"] for i in range(20)) for e in edits]
        scales = [e["targeted"]["spec"]["scale"] for e in edits]
        macros["EditEvidence"] = (r"Table~\ref{tab:edits} evaluates frozen choices on the final intervention partition. Selected scales are "
            + "$" + series(scales, 1) + "$. Targeted immediate-win changes are " + series(targeted, 2, True)
            + " percentage points for seeds 0, 1, and 2, exceeding " + ", ".join(str(x) for x in beat)
            + " of the 20 matched-random controls, respectively. These counts are descriptive, not independent hypothesis tests. Output-level changes are "
            + series(delta("output", "win"), 2, True) + " points. Targeted changes in invalid selection, optimal-action probability mass, and terminal accuracy average "
            + mean_sd(delta("targeted", "invalid"), 2, True) + ", " + mean_sd(delta("targeted", "optimal_mass"), 2, True)
            + ", and " + mean_sd(delta("targeted", "terminal"), 2, True) + " points. Continuation KL changes by "
            + mean_sd(delta("targeted", "kl")) + r" nats. Figure~\ref{fig:edit} shows the within-seed control variation.")
        macros["EditEvidence"] += (" The output baseline selects scales " + series([e["output"]["spec"]["scale"] for e in edits], 1)
            + ", with final invalid-action rates of " + series([e["output"]["invalid"] for e in edits], 2, True)
            + r"\%. The selection objective prioritizes immediate-win choice; legality only breaks ties. Its poor third-seed transfer illustrates that limitation.")
        fig, ax = plt.subplots(figsize=(3.45, 2.15), layout="constrained")
        for seed, e in enumerate(edits):
            rd = [100*(e[f"random_{i}"]["win"]-e["unedited"]["win"]) for i in range(20)]
            ax.scatter(seed+np.linspace(-.17, .17, 20), rd, s=12, color="#8294a4", alpha=.8, label="Matched random" if seed == 0 else None)
            ax.scatter(seed-.05, 100*targeted[seed], marker="D", s=36, color="#b46022", label="Targeted" if seed == 0 else None, zorder=3)
            ax.scatter(seed+.05, 100*delta("output", "win")[seed], marker="x", s=40, color="#185f45", label="Output" if seed == 0 else None, zorder=3)
        ax.axhline(0, color="gray", lw=.6); ax.set_xticks(range(3), ["Seed 0", "Seed 1", "Seed 2"])
        ax.set_ylabel("Immediate-win change (pp)"); ax.legend(fontsize=7, loc="best")
        save_figure(fig, "edit")
        br = lambda kind, role: [e[kind]["gameplay"][str(role)]["from_start_best_response_value"] for e in edits]
        macros["FailureEvidence"] = ("From-start best-response values for the unedited policy are " + series(br("unedited", 1), 0)
            + " as X and " + series(br("unedited", 2), 0) + " as O. After targeted editing they are "
            + series(br("targeted", 1), 0) + " and " + series(br("targeted", 2), 0) + ", respectively. " )
        if failures:
            f = failures[0]
            macros["FailureEvidence"] += (f"For a concrete residual failure in seed {f['seed']}, row-major square tokens "
                + "--".join(map(str, f["history_tokens"])) + f" lead the edited policy to choose token {f['selected_token']} although the winning set is "
                + r"$\{" + ",".join(map(str, f["winning_tokens"])) + r"\}$. "
                + "The example is the lowest-index failing final history, not a hand-picked favorable case.")
        grows = []
        for seed, e in enumerate(edits):
            for kind, label in (("unedited", "Unedited"), ("targeted", "Targeted")):
                gp = e[kind]["gameplay"]
                grows.append([str(seed), label] + [" / ".join(number(100*v, 2) for v in gp[str(role)]["from_start_random_opponent_wdl"]) for role in (1, 2)]
                             + [number(gp[str(role)]["arbitrary_position_best_response_value"]["board_balanced"]) for role in (1, 2)])
        write("generated/gameplay_table.tex", table(
            "Exact global gameplay. W/D/L are percentages from the empty board against a uniformly random legal opponent. The last columns average exact best-response values over all nonterminal histories, balancing boards equally; values are from the model's role. From-start best-response values are $-1$ in both roles for every row.",
            "tab:gameplay", "llrrrr", ["Seed", "Policy", "As X: W / D / L (\\%)", "As O: W / D / L (\\%)", r"Mean $V_X^{\rm BR}$", r"Mean $V_O^{\rm BR}$"], grows, True))
        gp_values = lambda kind, role, index: [e[kind]["gameplay"][str(role)]["from_start_random_opponent_wdl"][index] for e in edits]
        v_values = lambda kind, role: [e[kind]["gameplay"][str(role)]["arbitrary_position_best_response_value"]["board_balanced"] for e in edits]
        macros["GameplayEvidence"] = (r"The adversarial guarantee does not summarize every strategic outcome. Table~\ref{tab:gameplay} separates exact random-opponent play from board-balanced arbitrary-position values. "
            + "As X, targeted win probability against a random opponent changes from " + mean_sd(gp_values("unedited", 1, 0), 2, True)
            + r"\% to " + mean_sd(gp_values("targeted", 1, 0), 2, True) + r"\%; as O it changes from "
            + mean_sd(gp_values("unedited", 2, 0), 2, True) + r"\% to " + mean_sd(gp_values("targeted", 2, 0), 2, True)
            + r"\%. These probabilities integrate all opponent branches and have no Monte Carlo error. "
            + "Mean arbitrary-position best-response value changes from " + mean_sd(v_values("unedited", 1)) + " to " + mean_sd(v_values("targeted", 1))
            + " as X, and from " + mean_sd(v_values("unedited", 2)) + " to " + mean_sd(v_values("targeted", 2)) + " as O. "
            + "These averages include histories on either player's turn and are not guarantees for an individual board. "
            + "The win/draw/loss decomposition also matters: seed 0's O-role loss probability rises from "
            + number(100*gp_values("unedited", 2, 2)[0], 2) + r"\% to " + number(100*gp_values("targeted", 2, 2)[0], 2)
            + r"\%, even as its win probability rises. Draws become less frequent. The edit therefore changes the entire policy, rather than merely applying the rule-informed immediate-win heuristic. Better average outcomes and continued worst-case vulnerability can coexist.")
        macros["ComponentEvidence"] = ("For checkpoint-level reproduction, the selected zero-based component indices are "
            + "; ".join(f"seed {c['seed']}: " + ", ".join(map(str, c["components"])) for c in causal)
            + ". Each list belongs to its own trained model; these indices are not shared semantic labels across seeds.")
        macros["ConclusionEvidence"] = (f"Controlled replacement follows the predicted bidirectional signs in {direction_text} models. "
            + edit_description + edit_verb + "immediate-win selection by " + mean_sd(targeted, 2, True)
            + " percentage points on final-partition boards. "
            + ("The gain comes with higher continuation KL and no improvement in the from-start best-response guarantee. " if all_lose and all(v > 0 for v in delta("targeted", "kl")) else "Prediction and adversarial outcomes qualify the immediate-win result. ")
            + "Random-opponent wins and average arbitrary-position values nevertheless improve, so unchanged worst-case losses should not be read as an absence of strategic benefit. "
            + "Selective influence in these controlled tests does not establish a complete strategic circuit. ")
    write("generated/numbers.tex", "\n".join("\\newcommand{\\" + k + "}{" + v + "}" for k, v in macros.items()) + "\n")
    body = (OUT / "paper_body.tex").read_text()
    for path in ("scripts/build_ieee_paper.py", "paper/ieee_6page/paper_body.tex",
                 "paper/ieee_6page/references.bib", "paper/ieee_6page/IEEEtran.cls", "paper/ieee_6page/IEEEtran.bst"):
        track(path)
    if preview:
        body = body.replace(r"\title{", r"\title{INCOMPLETE LAYOUT PROOF: ")
    name = "layout_preview" if preview else "fair_copy"
    write(name + ".tex", body)
    json_write("generated/" + name + "_validation.json", {"preview": preview, "inputs": PROVENANCE, "raw_checks": CHECKS})
    return name


def compile_paper(name, check_pages):
    p = subprocess.run(["tectonic", name + ".tex", "--keep-logs"], cwd=OUT, capture_output=True, text=True)
    write(name + "_build.log", p.stdout + p.stderr)
    if p.returncode:
        raise SystemExit(p.stdout + p.stderr)
    info = subprocess.check_output(["pdfinfo", str(OUT / (name + ".pdf"))], text=True)
    pages = int(re.search(r"Pages:\s+(\d+)", info)[1])
    print(json.dumps({"pdf": str(OUT / (name + ".pdf")), "pages": pages}))
    if check_pages and pages != 6:
        raise SystemExit(f"Expected six IEEE pages, got {pages}; revise content, not font size or margins.")
    if name == "fair_copy":
        text_tool = shutil.which("pdftotext") or str(Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/native/poppler/poppler/bin/pdftotext")
        subprocess.run([text_tool, "-nopgbrk", str(OUT / "fair_copy.pdf"), str(OUT / "fair_copy.txt")], check=True)
        plain = (OUT / "fair_copy.txt").read_text()
        for ligature, letters in (("ﬁ", "fi"), ("ﬂ", "fl"), ("ﬀ", "ff"), ("ﬃ", "ffi"), ("ﬄ", "ffl")):
            plain = plain.replace(ligature, letters)
        write("fair_copy.txt", plain)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--allow-page-adjustment", action="store_true", help="Only for internal layout refinement; delivery still requires exactly six pages.")
    args = parser.parse_args()
    name = build(args.preview)
    if not args.no_compile:
        compile_paper(name, not args.preview and not args.allow_page_adjustment)
