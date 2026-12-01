"""从普通基准 JSONL 和 Nsight 派生 CSV 生成可重建的 SVG。"""

import argparse
from collections import defaultdict
import csv
from io import StringIO
import json
from pathlib import Path
import re
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


ENGINES = {"vllm": ("vLLM", "#1755a1"), "sglang": ("SGLang", "#087e6f")}
CATEGORIES = {
    "Marlin FP8 GEMM": "#365f9c", "Other GEMM": "#8097b5", "Full Attention": "#27a5a1",
    "Gated DeltaNet / Linear Attention": "#8362ab", "GDN State Update": "#a991c4",
    "Custom All-Reduce": "#bd5635", "NCCL": "#d5963f", "RMSNorm / LayerNorm": "#3f9172",
    "RoPE": "#54814c", "Sampling / Logits": "#d1bf67", "Memory Copy / Layout": "#9a7869",
    "Other / Unknown": "#b6babd",
}
PHASES = {
    "Verify": "#365f9c", "Draft": "#27a5a1", "Draft Extend": "#3f9172", "Accept": "#d5963f",
    "GDN State": "#8362ab", "KV State": "#a991c4", "Metadata": "#8097b5",
    "Verify dispatch": "#b6babd", "Proposal dispatch": "#9a7869", "Unattributed": "#dadde1",
}
PURE_PROFILES = re.compile(r"tp\d+(?:-mtp\d+)?$")


def rows_jsonl(paths):
    for path in paths:
        with path.open() as source:
            yield from (json.loads(line) for line in source if line.strip())


def read_csv(folder, filename):
    if folder is None or not (path := folder / f"{filename}.csv").is_file():
        return []
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def ordinary(rows):
    selected = defaultdict(dict)
    for row in rows:
        if (row.get("pass") and row.get("cache") == "cold"
                and PURE_PROFILES.fullmatch(row["profile"]) and len(row["requests"]) == 1):
            request = row["requests"][0]
            key = (row["backend"], row["tp"], row["draft"], request["input"], request["output"])
            sample = (row["seed"], row["input_token_sha256"])
            selected[key].setdefault(sample, (row, request))
    paired = {}
    for key, measurements in selected.items():
        engine, _, depth, _, _ = key
        if depth in {0, 3}:
            other = "sglang" if engine == "vllm" else "vllm"
            matched = measurements.keys() & selected.get((other, *key[1:]), {}).keys()
        else:
            # Optional depth ablations may be supported by only one engine.
            matched = measurements.keys()
        if matched:
            paired[key] = [measurements[sample] for sample in sorted(matched)]
    return paired

def add_series(ax, points, label, color, marker="o", line="-"):
    if points:
        points = sorted(points)
        xs, ys = zip(*points)
        ax.plot(xs, ys, color=color, marker=marker, linestyle=line, label=label)


def add_latency_samples(ax, groups, metric, name, color, linestyle="-", marker="o"):
    if groups:
        groups = sorted(groups)
        xs = [point[0] for point in groups]
        samples = [[sample[1][metric] for sample in point[1]] for point in groups]
        medians = [median(group) for group in samples]
        low = [mid - min(group) for mid, group in zip(medians, samples)]
        high = [max(group) - mid for mid, group in zip(medians, samples)]
        ax.errorbar(xs, medians, yerr=[low, high], color=color, linestyle=linestyle, marker=marker,
                    capsize=3, label=name)


def save_svg(figure, path, **options):
    with StringIO() as buffer:
        figure.savefig(buffer, format="svg", metadata={"Date": None}, **options)
        lines = buffer.getvalue().splitlines()
    path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")


def save(ax, out, filename, title, source, xlabel, ylabel, legend=True):
    fig = ax.figure
    ax.set_title(title, loc="left", weight="bold", pad=14)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e1e5ea", linewidth=.65, zorder=0)
    ax.set_axisbelow(True)
    if legend:
        ax.legend(frameon=False)
    fig.text(.08, .025, source, fontsize=8, color="#435167")
    fig.tight_layout(rect=[.015, .065, .995, .99])
    save_svg(fig, out / f"{filename}.svg")
    plt.close(fig)


def decode_plots(out, samples):
    _, speed = plt.subplots(figsize=(7.3, 4.4))
    _, efficiency = plt.subplots(figsize=(7.3, 4.4))
    for engine, (name, color) in ENGINES.items():
        series = [(tp, group) for (item, tp, depth, length, output), group in samples.items()
                  if item == engine and depth == 0 and (length, output) == (8192, 2048)]
        add_latency_samples(speed, series, "decode_tokens_s", name, color)
        reference = samples.get((engine, 1, 0, 8192, 2048))
        if reference:
            base = median(request["decode_tokens_s"] for _, request in reference)
            add_series(efficiency, [(tp, 100 * median(request["decode_tokens_s"] for _, request in group)
                                     / (base * tp)) for tp, group in series], name, color)
    for ax in (speed, efficiency):
        ax.set_xticks([1, 2, 4])
    if speed.has_data():
        save(speed, out, "decode-throughput", "Single-request decode throughput",
             "Ordinary benchmark · 8K input / 2K actual output · paired median and min–max · CUDA Graph, MTP off",
             "Tensor-parallel GPU count", "Output tokens/s")
    if efficiency.has_data():
        save(efficiency, out, "decode-scaling-efficiency", "Tensor-parallel scaling efficiency",
             "Ordinary benchmark · 8K / 2K · paired median throughput ÷ (TP × own TP1 median)",
             "Tensor-parallel GPU count", "Efficiency (%)")


def native_acceptance(row, request):
    native = row.get("speculative")
    if native and native["drafts"]:
        return native["acceptance_rate"], native["mean_acceptance_length"]
    native = request.get("sglang_speculative")
    if native and native["spec_verify_ct"]:
        proposed, correct = native["spec_num_proposed_drafts"], native["spec_num_correct_drafts"]
        if proposed:
            return correct / proposed, 1 + correct / native["spec_verify_ct"]
    return None


def mtp_curves(out, samples):
    _, latency = plt.subplots(figsize=(7.3, 4.4))
    _, ratio = plt.subplots(figsize=(7.3, 4.4))
    _, acceptance = plt.subplots(figsize=(7.3, 4.4))
    _, advance = plt.subplots(figsize=(7.3, 4.4))
    for engine, (name, color) in ENGINES.items():
        baseline = {}
        for depth, line in ((0, "--"), (3, "-")):
            series = [(length / 1024, group) for (item, tp, draft, length, output), group in samples.items()
                      if item == engine and tp == 4 and draft == depth and output == 4096]
            add_latency_samples(latency, series, "tpot_ms", f"{name} MTP{depth}", color, line)
            values = {length: median(request["tpot_ms"] for _, request in group) for length, group in series}
            if depth == 0:
                baseline = values
                continue
            add_series(ratio, [(length, baseline[length]/value) for length, value in values.items()
                               if length in baseline], name, color)
            pairs = [(length, [pair for row, request in group if (pair := native_acceptance(row, request))])
                     for length, group in series]
            add_series(acceptance, [(length, 100 * median(rate for rate, _ in pair))
                                    for length, pair in pairs if pair], name, color)
            add_series(advance, [(length, median(advance for _, advance in pair))
                                 for length, pair in pairs if pair], name, color)
    for ax in (latency, ratio, acceptance, advance):
        ax.set_xticks([8, 32, 128])
    if ratio.has_data():
        ratio.axhline(1, color="#979da6", linewidth=.8)
    for ax, file, title, label, method in (
        (latency, "mtp-tpot", "Decode time with and without MTP", "Client TPOT (ms/token)", "median and min–max"),
        (ratio, "mtp-speedup", "MTP3 speedup by input length", "MTP0 / MTP3 TPOT", "ratio of TPOT medians"),
        (acceptance, "mtp-acceptance", "MTP3 draft acceptance", "Accepted / proposed drafts (%)", "engine counters"),
        (advance, "mtp-advance", "MTP3 output advance", "Accepted drafts + 1 per verify (tokens)", "engine counters"),
    ):
        if ax.has_data():
            save(ax, out, file, title, f"Paired ordinary benchmark · TP4 · 4096 actual output tokens · {method}",
                 "Input tokens (Ki)", label)
    depth_budgets = defaultdict(set)
    for _, tp, depth, length, output in samples:
        if tp == 4 and depth in {1, 3, 5} and length in {8192, 131072}:
            depth_budgets[output].add(depth)
    comparable = [budget for budget, depths in depth_budgets.items() if len(depths) > 1]
    if comparable:
        budget = max(comparable, key=lambda item: (len(depth_budgets[item]), item))
        _, depth_plot = plt.subplots(figsize=(7.3, 4.4))
        for engine, (name, color) in ENGINES.items():
            for length, style in ((8192, "-"), (131072, "--")):
                series = [(depth, group) for (item, tp, depth, target, output), group in samples.items()
                          if item == engine and tp == 4 and depth in {1, 3, 5}
                          and target == length and output == budget]
                add_latency_samples(depth_plot, series, "tpot_ms", f"{name} {length // 1024}K", color, style)
        depth_plot.set_xticks([1, 3, 5])
        save(depth_plot, out, "mtp-depth", "Effect of speculative draft depth",
             f"Ordinary benchmark · TP4 · {budget} actual output tokens · median and min–max",
             "Requested draft tokens per verification", "Client TPOT (ms/token)")


def trace_groups(rows, key, plan, phases=False):
    ranks = defaultdict(lambda: defaultdict(dict))
    source = defaultdict(set)
    label_field = "execution_phase" if phases else "kernel_category"
    for row in rows:
        included = plan(row)
        if included is None or not row["sample_rounds"] or row["sample_rounds"] == "0":
            continue
        group, order = included
        if row[key]:
            rank = (row["run_id"], row["rank"])
            source[(group, order)].add(rank)
            labeled = ranks[(group, order)][row[label_field]]
            labeled[rank] = float(row[key])
    return {k: {label: median(amounts.get(rank, 0) for rank in source[k]) for label, amounts in ranks[k].items()}
            for k in ranks}


def trace_plot(out, data, palette, filename, title, source, ylabel):
    if not data:
        return
    _, ax = plt.subplots(figsize=(9.8, 4.8))
    groups = sorted(data, key=lambda key: (int(re.search(r"\d+", key[1])[0]), key[0]))
    names = [f"{ENGINES[engine][0]}\n{label}" for engine, label in groups]
    bottoms = [0.0] * len(groups)
    for label, color in palette.items():
        values = [data[group].get(label, 0) for group in groups]
        if any(values):
            ax.bar(names, values, color=color, bottom=bottoms, label=label, width=.68)
            bottoms = [bottom + value for bottom, value in zip(bottoms, values)]
    ax.legend(frameon=False, bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    save(ax, out, filename, title, source, "", ylabel, legend=False)


def decode_trace_key(row):
    if row["input_tokens"] == "8192" and row["profile"] == f"tp{row['tp']}":
        return row["engine"], f"TP{row['tp']}"


def mtp_trace_key(row):
    if row["profile"] == "tp4-mtp3":
        return row["engine"], f"{int(row['input_tokens']) // 1024}K"


def trace_plots(out, summaries):
    categories = read_csv(summaries, "kernel-categories")
    data = trace_groups(categories, "gpu_sum_ms_per_round", decode_trace_key)
    trace_plot(out, data, CATEGORIES, "decode-kernels", "GPU kernel time by category",
               "Nsight Systems · 8K pure Decode · sum of kernel durations, median across Rank samples",
               "Summed GPU kernel ms / round")
    communication = {group: {label: value for label, value in row.items() if label in {"Custom All-Reduce", "NCCL"}}
                     for group, row in data.items()}
    if any(communication.values()):
        trace_plot(out, communication, CATEGORIES, "decode-communication", "Tensor-parallel communication kernels",
                   "Nsight Systems · 8K pure Decode · median across Rank samples · named collective kernels",
                   "Summed GPU kernel ms / round")
    phases = read_csv(summaries, "mtp-stage-breakdown")
    stage_data = trace_groups(phases, "gpu_sum_ms_per_round", mtp_trace_key, phases=True)
    trace_plot(out, stage_data, PHASES, "mtp-stages", "GPU time by speculative execution phase",
               "Nsight Systems · TP4 MTP3 · summed kernel durations by launch phase · overlap possible",
               "Summed GPU kernel ms / cycle")
    _, attention = plt.subplots(figsize=(7.3, 4.4))
    for engine, (name, color) in ENGINES.items():
        for depth, phase, label, line in ((0, "Decode", "MTP0", "--"), (3, "Verify", "MTP3 Verify", "-"),
                                          (3, "Draft", "MTP3 Draft", ":"), (3, "Draft Extend", "MTP3 Extend", "-.")):
            costs = defaultdict(list)
            for row in categories:
                profile = "tp4" if depth == 0 else "tp4-mtp3"
                if (row["engine"], row["profile"], row["kernel_category"], row["execution_phase"]) == (
                        engine, profile, "Full Attention", phase) and row["gpu_sum_ms_per_round"]:
                    costs[int(row["input_tokens"]) // 1024].append(float(row["gpu_sum_ms_per_round"]))
            add_series(attention, [(length, median(values)) for length, values in costs.items()],
                       f"{name} {label}", color, line=line)
    if attention.has_data():
        attention.set_xticks([8, 32, 128])
        save(attention, out, "mtp-attention", "Full Attention kernel duration",
             "Nsight Systems · TP4 · observed execution time, without DRAM byte counters",
             "Input tokens (Ki)", "Summed GPU kernel ms / round")


def ablation_plot(out, rows, filename, title, context, alternatives):
    measurements = defaultdict(dict)
    for row in rows:
        engine = row.get("backend")
        if engine not in alternatives or not row.get("pass") or row.get("cache") != "cold":
            continue
        if row["profile"] not in alternatives[engine] or len(row["requests"]) != 1:
            continue
        request = row["requests"][0]
        if (request["input"], request["output"]) == (context, 512):
            measurements[(engine, row["profile"])].setdefault(
                (row["seed"], row["input_token_sha256"]), request["tpot_ms"])
    entries = []
    for engine, profiles in alternatives.items():
        first, second = profiles
        matched = measurements[(engine, first)].keys() & measurements[(engine, second)].keys()
        if matched:
            for profile, label in profiles.items():
                entries.append((f"{ENGINES[engine][0]}\n{label}",
                                [measurements[(engine, profile)][key] for key in sorted(matched)],
                                ENGINES[engine][1]))
    if entries:
        _, ax = plt.subplots(figsize=(7.3, 4.4))
        for label, group, color in entries:
            mid = median(group)
            ax.bar(label, mid, yerr=[[mid-min(group)], [max(group)-mid]], color=color, capsize=3, width=.58)
        save(ax, out, filename, title,
             f"Ordinary bench · TP4 · {context // 1024}K input / 512 actual output · paired median and min–max",
             "", "Client TPOT (ms/token)", legend=False)


def timeline(out, rows, mtp):
    desired = 131072 if mtp else 8192
    options = [row for row in rows if int(row["mtp_depth"]) == (3 if mtp else 0) and
               int(row["tp"]) == 4 and int(row["input_tokens"]) == desired and row["round"] == "2"]
    if not options:
        return
    fig, axes = plt.subplots(2, 1, figsize=(9.8, 5.8), sharex=True)
    palette = PHASES if mtp else CATEGORIES
    field = "execution_phase" if mtp else "kernel_category"
    used = set()
    for ax, (engine, (name, _)) in zip(axes, ENGINES.items()):
        selected = [row for row in options if row["engine"] == engine]
        ax.set_title(name, loc="left", weight="bold")
        if not selected:
            ax.text(.5, .5, "No captured round", ha="center")
            continue
        capture = selected[0]["run_id"]
        selected = [row for row in selected if row["run_id"] == capture]
        origin = min(int(row["start_ns"]) for row in selected)
        lanes = sorted({(int(row["rank"]), int(row["stream"])) for row in selected})
        for y, (rank, stream) in enumerate(lanes):
            per_lane = defaultdict(list)
            for row in selected:
                if row["rank"] == str(rank) and row["stream"] == str(stream):
                    start = (int(row["start_ns"]) - origin) / 1e6
                    width = (int(row["end_ns"]) - int(row["start_ns"])) / 1e6
                    per_lane[row[field]].append((start, width))
            for label, intervals in per_lane.items():
                ax.broken_barh(intervals, (y - .35, .7), facecolors=palette.get(label, "#b6babd"), rasterized=True)
                used.add(label)
        ax.set_yticks(range(len(lanes)), [f"R{rank}/S{stream}" for rank, stream in lanes], fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xlabel("Wall time from earliest GPU activity in this cycle (ms)")
    fig.suptitle(f"{'Speculative cycle' if mtp else 'Pure Decode iteration'} · TP4 · {desired // 1024}K input",
                 weight="bold")
    fig.legend([Patch(color=palette[label]) for label in palette if label in used],
               [label for label in palette if label in used], loc="lower center", bbox_to_anchor=(.5, .035),
               ncols=3, frameon=False, fontsize=8)
    fig.text(.08, .015, "Nsight Systems · one Rank-aligned cycle per engine · CUDA streams labeled on the left",
             fontsize=8, color="#435167")
    fig.tight_layout(rect=[0, .18, 1, .95])
    save_svg(fig, out / f"{'mtp' if mtp else 'decode'}-timeline.svg", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, action="append", default=[])
    parser.add_argument("--trace-csv", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Keep SVG text selectable and output deterministic across reruns.
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "llm-infer-qwen-profiling"})
    benchmark = list(rows_jsonl(args.benchmark))
    samples = ordinary(benchmark)
    if samples:
        decode_plots(args.out_dir, samples)
        mtp_curves(args.out_dir, samples)
    ablation_plot(args.out_dir, benchmark, "decode-communication-ablation", "Collective backend ablation", 8192,
                  {"vllm": {"tp4": "Custom", "tp4-nccl": "NCCL"},
                   "sglang": {"tp4": "NCCL", "tp4-custom": "Custom"}})
    ablation_plot(args.out_dir, benchmark, "mtp-attention-ablation", "Attention backend ablation", 131072,
                  {"vllm": {"tp4-mtp3": "FlashAttention 2", "tp4-mtp3-triton": "Triton"},
                   "sglang": {"tp4-mtp3": "FlashInfer", "tp4-mtp3-triton": "Triton"}})
    if args.trace_csv:
        trace_plots(args.out_dir, args.trace_csv)
        rows = read_csv(args.trace_csv, "timeline")
        timeline(args.out_dir, rows, mtp=False)
        timeline(args.out_dir, rows, mtp=True)


if __name__ == "__main__":
    main()
