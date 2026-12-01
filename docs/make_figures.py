"""Build the figures and summary table for docs/findings.md from the run CSVs.

  .venv/bin/pip install pandas matplotlib
  .venv/bin/python docs/make_figures.py

Reads:
  results/<run>/<prompt>/cache128/nn/runs.csv          study timing runs (one per prompt)
  results/final_gpu6_nn_c128_t64_profiled_v1/profile_runs.csv   study profiled run (memory)
  results/final_gpu8pin_top8_nn_c128_t64_profiled_v1/<prompt>/...   prediction accuracy (first 20 prompts)
  ../baseline-moe-system/results/vs_study_c128_t64/profile_runs.csv   LRU baseline
Writes docs/figures/*.png and docs/figures/summary.csv.

All numbers are means over the first 100 prompts of robust_eval_200_v1.jsonl.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
MANIFEST = ROOT / "data/prompts/robust_eval_200_v1.jsonl"
EXPERT_BYTES = 12 * 2**20  # one OLMoE expert in bf16
ACCESSES = 16 * 8          # expert lookups per token: 16 layers x top-8

# No-offload reference (all 1,024 experts on the GPU, HF native generate, first 10 prompts).
# Measured once during the study; there is no run directory for it. See docs/optimization_log.md.
NO_OFFLOAD_S = 0.65

# (key, label, run dir or "baseline")
RUNS = [
    ("baseline", "Baseline (Activity 2)\nper-layer LRU", "baseline"),
    ("#1", "#1 As first built\n6 of 8 experts on GPU", "final_gpu6_nn_c128_t64_v1"),
    ("#2", "#2 Batched per expert", "final_gpu6grp_nn_c128_t64_v1"),
    ("#3", "#3 All experts on GPU", "final_gpu8_nn_c128_t64_v1"),
    ("#4", "#4 Python overhead fixes", "final_gpu8opt_top1_nn_c128_t64_v1"),
    ("#6", "#6 Pinned memory", "final_gpu8pin_top8_nn_c128_t64_v1"),
    ("#8a", "#8a Hidden wait removed", "final_gpu8idx_nn_c128_t64_v2"),
    ("#8b", "#8b CPU handles misses\n(final)", "final_misscpu_s0.34_nn_c128_t64_v2"),
]

BASE_C, STUDY_C, FINAL_C, REF_C, GRID_C, TEXT_C = "#f47230", "#7fb0ea", "#257de0", "#9aa3ad", "#e6e9ed", "#1b1f24"
plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c3c9d0",
    "axes.labelcolor": TEXT_C, "xtick.color": "#5b6470", "ytick.color": TEXT_C, "axes.titleweight": "bold",
    "axes.titlesize": 11.5, "axes.titlelocation": "left", "figure.dpi": 150, "savefig.bbox": "tight",
})


def prompt_ids(n):
    return [json.loads(l)["id"] for l in MANIFEST.read_text().splitlines() if l.strip()][:n]


def load_study(run, ids):
    frames = []
    for pid in ids:
        f = RESULTS / run / pid / "cache128" / "nn" / "runs.csv"
        if f.exists():
            frames.append(pd.read_csv(f).assign(prompt_id=pid))
    df = pd.concat(frames)
    assert df.prompt_id.nunique() == len(ids), f"{run}: {df.prompt_id.nunique()}/{len(ids)} prompts"
    return df


def load_all(baseline_csv, ids):
    base = pd.read_csv(baseline_csv)
    base = base[base.prompt_id.isin(ids)].assign(prefetch="off", prefetch_loads=0, cpu_exec=0)
    assert base.prompt_id.nunique() == len(ids)
    rows = []
    for key, label, run in RUNS:
        df = base if run == "baseline" else load_study(run, ids)
        for pf, g in df.groupby("prefetch"):
            loads = g.demand_loads + g.prefetch_loads
            rows.append({
                "key": key, "label": label, "prefetch": pf, "prompts": g.prompt_id.nunique(),
                "total_s": g.elapsed_s.mean(), "ttft_s": g.ttft_ms.mean() / 1000,
                "decode_tok_s": g.decode_tokens_per_s.mean(),
                # same denominator for every system: all expert uses (64 tokens incl. prefill tokens)
                "expert_uses": (g.hits + g.misses + g.cpu_exec).mean(),
                "hits": g.hits.mean(), "cache_lookups": (g.hits + g.misses).mean(),
                "cpu_expert_runs": g.cpu_exec.mean(), "expert_copies": loads.mean(),
                "gb_copied": (loads * EXPERT_BYTES).mean() / 1e9,
            })
    s = pd.DataFrame(rows)
    # Hit rate = hits / expert lookups that wanted the expert on the GPU. In misscpu (#8b) the
    # CPU-run misses never touch the cache, so they are added back as misses. In gpu6 (#1, #2)
    # ranks 6-7 always run on the CPU by design and are not lookups.
    misscpu = s.key == "#8b"
    s["hit_rate"] = s.hits / s.cache_lookups
    s.loc[misscpu, "hit_rate"] = s.hits / s.expert_uses
    base_t = s.query("key == 'baseline'").total_s.iloc[0]
    s["speed_vs_baseline"] = base_t / s.total_s
    return s


def hbar(ax, labels, values, colors, fmt, xmax):
    y = range(len(labels))[::-1]
    ax.barh(list(y), values, color=colors, height=0.62, zorder=2)
    ax.set_yticks(list(y), labels, fontsize=9)
    ax.set_xlim(0, xmax)
    ax.grid(axis="x", color=GRID_C, zorder=0)
    ax.tick_params(axis="y", length=0)
    for yi, v in zip(y, values):
        ax.text(v + xmax * 0.01, yi, fmt(v), va="center", fontsize=8.5, color=TEXT_C, zorder=4,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})


def color_for(key):
    return BASE_C if key == "baseline" else FINAL_C if key == "#8b" else STUDY_C


def fig_speed(s, out):
    off = s[s.prefetch == "off"]
    labels = list(off.label) + ["No offloading\n(all experts on GPU)"]
    values = list(off.total_s) + [NO_OFFLOAD_S]
    colors = [color_for(k) for k in off.key] + [REF_C]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    hbar(ax, labels, values, colors, lambda v: f"{v:.2f} s", 15)
    base = off.query("key == 'baseline'").total_s.iloc[0]
    ax.axvline(base, color=BASE_C, ls="--", lw=1.2, zorder=1)
    ax.text(base + 0.15, len(labels) - 0.45, "baseline", color=BASE_C, fontsize=8.5)
    ax.set_xlabel("seconds per prompt (lower is better)")
    ax.set_title("Inference speed: time per prompt, prefetch off")
    fig.savefig(out / "speed.png")
    plt.close(fig)


def fig_prefetch(s, out):
    keys = ["#1", "#2", "#3", "#4", "#6", "#8a", "#8b"]
    w = s[s.key.isin(keys)].pivot(index="key", columns="prefetch", values="total_s").loc[keys]
    labels = [s.query("key == @k").label.iloc[0].split("\n")[0] for k in keys]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    y = list(range(len(keys)))[::-1]
    ax.hlines(y, w.off, w.on, color="#c3c9d0", lw=2, zorder=1)
    ax.scatter(w.off, y, color=FINAL_C, s=36, zorder=2, label="prefetch off")
    ax.scatter(w.on, y, color="#5b6470", s=36, zorder=2, label="prefetch on")
    for yi, (a, b) in zip(y, zip(w.off, w.on)):
        ax.text(max(a, b) + 0.2, yi, f"+{(b / a - 1) * 100:.0f}%", va="center", fontsize=8.5)
    ax.set_yticks(y, labels, fontsize=9)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 16)
    ax.grid(axis="x", color=GRID_C, zorder=0)
    ax.set_xlabel("seconds per prompt")
    ax.set_title("Prefetching made every version slower (top-1 prefetch; #6 shown with top-8)")
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.savefig(out / "prefetch.png")
    plt.close(fig)


def fig_hits(s, out):
    off = s[(s.prefetch == "off") & s.key.isin(["baseline", "#1", "#3", "#8b"])]
    names = {"baseline": "Baseline (Activity 2)\nLRU, 8 per layer", "#1": "#1 As first built\n6 of 8 experts via cache",
             "#3": "#3 – #8a\nall 8 experts via cache", "#8b": "#8b Final\nCPU-run experts = misses"}
    fig, ax = plt.subplots(figsize=(7.5, 2.9))
    hbar(ax, [names[k] for k in off.key], list(off.hit_rate * 100), [color_for(k) for k in off.key],
         lambda v: f"{v:.1f}%", 60)
    ax.set_xlabel("expert lookups already on the GPU, % (higher is better)")
    ax.set_title("Cache hit rate")
    fig.savefig(out / "hit_rate.png")
    plt.close(fig)


def fig_io(s, out):
    off = s[(s.prefetch == "off") & s.key.isin(["baseline", "#1", "#3", "#8b"])]
    names = {"baseline": "Baseline (Activity 2)", "#1": "#1 As first built\n2 of 8 experts on CPU",
             "#3": "#3 – #8a\nall experts on GPU", "#8b": "#8b Final\nmost misses on CPU"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 2.9), sharey=True, gridspec_kw={"wspace": 0.08})
    hbar(ax1, [names[k] for k in off.key], list(off.gb_copied), [color_for(k) for k in off.key],
         lambda v: f"{v:.0f} GB", 100)
    ax1.set_xlabel("GB copied to the GPU per prompt")
    ax1.set_title("I/O overhead")
    hbar(ax2, [names[k] for k in off.key], list(off.cpu_expert_runs), [color_for(k) for k in off.key],
         lambda v: f"{v:,.0f}", 3500)
    ax2.set_xlabel("experts computed on the CPU per prompt")
    ax2.set_title("Work moved to the CPU instead")
    fig.savefig(out / "io.png")
    plt.close(fig)


def fig_memory(baseline_csv, ids, out):
    base = pd.read_csv(baseline_csv)
    prof = pd.read_csv(RESULTS / "final_gpu6_nn_c128_t64_profiled_v1/profile_runs.csv")
    base, prof = base[base.prompt_id.isin(ids)], prof[prof.prompt_id.isin(ids) & (prof.prefetch == "off")]
    gib = 2**30
    rows = pd.DataFrame({
        "system": ["Baseline (Activity 2)", "#1 As first built"],
        "expert_cache_gib": [128 * EXPERT_BYTES / gib] * 2,
        "gpu_peak_allocated_gib": [base.gpu_peak_allocated_bytes.mean() / gib, prof.gpu_peak_allocated_bytes.mean() / gib],
        "cpu_rss_peak_gib": [base.cpu_rss_peak_sampled_bytes.mean() / gib, prof.cpu_rss_peak_sampled_bytes.mean() / gib],
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 2.2), sharey=True, gridspec_kw={"wspace": 0.08})
    colors = [BASE_C, STUDY_C]
    hbar(ax1, list(rows.system), list(rows.gpu_peak_allocated_gib), colors, lambda v: f"{v:.2f} GiB", 3.5)
    ax1.axvline(rows.expert_cache_gib[0], color="#5b6470", ls=":", lw=1.2)
    ax1.text(rows.expert_cache_gib[0] - 0.05, 0.5, "128-expert\ncache, 1.5 GiB", fontsize=8, color="#5b6470",
             ha="right", va="center", zorder=4)
    ax1.set_xlabel("peak GPU memory allocated, GiB")
    ax1.set_title("Memory usage (profiled runs)")
    hbar(ax2, list(rows.system), list(rows.cpu_rss_peak_gib), colors, lambda v: f"{v:.1f} GiB", 20)
    ax2.set_xlabel("peak CPU memory (RSS), GiB")
    fig.savefig(out / "memory.png")
    plt.close(fig)
    return rows


PREFETCH_PROFILED = "final_gpu8pin_top8_nn_c128_t64_profiled_v1"  # 20 prompts, top-8 prefetch, profiled


def prefetch_stats(ids):
    """Prediction accuracy (profiled run) and what prefetching did to copies (timing runs)."""
    prof = load_study(PREFETCH_PROFILED, ids[:20])
    on = prof[prof.prefetch == "on"]
    tot = on[["predictions_scored", "accepted_predictions", "top1_correct", "accepted_correct",
              "predicted_experts_scored", "predicted_in_routed", "accepted_predicted_experts",
              "accepted_in_routed"]].sum()
    acc = {
        "prompts": on.prompt_id.nunique(),
        "predictions_per_prompt": tot.predictions_scored / len(on),
        "confident_share": tot.accepted_predictions / tot.predictions_scored,
        "top1_exact_all": tot.top1_correct / tot.predictions_scored,
        "top1_exact_confident": tot.accepted_correct / tot.accepted_predictions,
        "top8_used_all": tot.predicted_in_routed / tot.predicted_experts_scored,
        "top8_used_confident": tot.accepted_in_routed / tot.accepted_predicted_experts,
        "chance_top1": 1 / 64, "chance_top8": 8 / 64,
        "lookup_ms_per_prompt": on.prediction_lookup_ms.mean(),
        "prefetch_copy_ms_per_prompt": on.prefetch_weight_copy_ms.mean(),
    }
    rows = []
    for name, run in (("top-1", "final_gpu8idx_nn_c128_t64_v2"), ("top-8", "final_gpu8pin_top8_nn_c128_t64_v1")):
        df = load_study(run, ids)
        off, pon = df[df.prefetch == "off"], df[df.prefetch == "on"]
        rows.append({
            "prefetch": name, "time_off_s": off.elapsed_s.mean(), "time_on_s": pon.elapsed_s.mean(),
            "prefetch_copies": pon.prefetch_loads.mean(),
            "prefetched_and_used": pon.useful_prefetches.mean(),
            "demand_copies_saved": off.demand_loads.mean() - pon.demand_loads.mean(),
            "net_extra_copies": (pon.demand_loads + pon.prefetch_loads).mean() - off.demand_loads.mean(),
        })
    return acc, pd.DataFrame(rows)


def fig_prefetch_accuracy(acc, copies, out):
    labels = ["Predictor confident\nenough to act",
              "Predicted top expert\n= actual top expert",
              "Predicted 8 experts\nthat the token used",
              "Prefetched expert used\nbefore eviction (top-8)"]
    t8 = copies.query("prefetch == 'top-8'").iloc[0]
    vals = [acc["confident_share"], acc["top1_exact_confident"], acc["top8_used_confident"],
            t8.prefetched_and_used / t8.prefetch_copies]
    chance = [None, acc["chance_top1"], acc["chance_top8"], None]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    hbar(ax, labels, [v * 100 for v in vals], [REF_C, FINAL_C, FINAL_C, FINAL_C], lambda v: f"{v:.0f}%", 110)
    y = list(range(len(labels)))[::-1]
    for yi, c in zip(y, chance):
        if c is not None:
            ax.plot([c * 100] * 2, [yi - 0.36, yi + 0.36], color=BASE_C, lw=2.5, zorder=3)
            ax.text(c * 100 + 1, yi + 0.42, f"random guess {c:.1%}", color=BASE_C, fontsize=7.5, va="bottom", zorder=4)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("% of predictions (middle two bars: only the confident ones)")
    ax.set_title(f"Expert-map predictions are accurate (gpu8, first {acc['prompts']} prompts)")
    fig.savefig(out / "prefetch_accuracy.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    x = list(range(len(copies)))
    w = 0.36
    ax.bar([i - w / 2 for i in x], copies.prefetch_copies, w, color="#5b6470", label="extra copies made by prefetching", zorder=2)
    ax.bar([i + w / 2 for i in x], copies.demand_copies_saved, w, color=FINAL_C, label="on-demand copies avoided", zorder=2)
    for i, r in copies.iterrows():
        ax.text(i - w / 2, r.prefetch_copies + 10, f"{r.prefetch_copies:.0f}", ha="center", fontsize=8.5)
        ax.text(i + w / 2, r.demand_copies_saved + 10, f"{r.demand_copies_saved:.0f}", ha="center", fontsize=8.5)
    ax.set_xticks(x, [f"{r.prefetch} prefetch\ntime {r.time_off_s:.2f} s → {r.time_on_s:.2f} s"
                      for r in copies.itertuples()])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 700)
    ax.grid(axis="y", color=GRID_C, zorder=0)
    ax.set_ylabel("expert copies per prompt")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)
    ax.set_title("...but prefetching doesn't save copies or time (100 prompts)")
    fig.savefig(out / "prefetch_copies.png")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--baseline-csv", default=str(ROOT.parent / "baseline-moe-system/results/vs_study_c128_t64/profile_runs.csv"))
    p.add_argument("--prompts", type=int, default=100)
    p.add_argument("--out", default=str(ROOT / "docs/figures"))
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = prompt_ids(a.prompts)

    s = load_all(a.baseline_csv, ids)
    fig_speed(s, out)
    fig_prefetch(s, out)
    fig_hits(s, out)
    fig_io(s, out)
    mem = fig_memory(a.baseline_csv, ids, out)
    acc, copies = prefetch_stats(ids)
    fig_prefetch_accuracy(acc, copies, out)
    pd.DataFrame([acc]).round(4).to_csv(out / "prefetch_accuracy.csv", index=False)
    copies.round(3).to_csv(out / "prefetch_copies.csv", index=False)

    cols = ["key", "prefetch", "prompts", "total_s", "ttft_s", "decode_tok_s", "speed_vs_baseline", "hit_rate",
            "hits", "cache_lookups", "expert_uses", "expert_copies", "gb_copied", "cpu_expert_runs"]
    s[cols].round(4).to_csv(out / "summary.csv", index=False)
    mem.round(3).to_csv(out / "memory.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(s[cols].round(3).to_string(index=False))
        print(mem.round(3).to_string(index=False))
        print(pd.Series(acc).round(4).to_string())
        print(copies.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
