"""从稳态 Nsight Systems SQLite 导出逐 Rank、逐轮和原始内核名统计。"""

import argparse
from collections import defaultdict
from contextlib import closing
import csv
from dataclasses import dataclass
from functools import cache
from itertools import pairwise
import json
from pathlib import Path
import re
import sqlite3
from statistics import mean, median


NS_PER_MS = 1_000_000
TID_MASK = (1 << 24) - 1
COMMUNICATION = {"Custom All-Reduce", "NCCL"}
CLASSIFICATION = [
    ("Marlin FP8 GEMM", r"marlin"),
    ("NCCL", r"nccl"),
    ("Custom All-Reduce", r"all.?reduce|cross_device_reduce|reduce_scatter"),
    ("GDN State Update", r"mamba.*state|gdn.*state|mamba_align|postprocess_mamba|aligned_state_indices|fused_replay_state_indices"),
    ("Gated DeltaNet / Linear Attention", r"gated.?delta|causal_conv1d|fused_recurrent|chunk_delta|gdn_decode_post_conv|gating_delta_rule"),
    ("RMSNorm / LayerNorm", r"rms_?norm|layer_?norm"),
    ("RoPE", r"rotary|(?:^|_)rope(?:_|$)"),
    ("Full Attention", r"flash_fwd|attention_fwd|paged_attention|(?:batch|single).*(?:paged|ragged).*kv|"
                       r"persistentvariablelengthmergestateskernel|unified_attention|^reduce_segments$|"
                       r"^_fwd_(?:grouped_)?kernel_stage[12]$|^_fwd_kernel(?:_unified)?$"),
    ("Sampling / Logits", r"sampling|sample_token|softmax|argmax|topk|logits|gumbel|num_(?:sampled|accepted)"),
    ("Other GEMM", r"gemm|gemv|splitkreduce|cutlass.*matmul"),
    ("Memory Copy / Layout", r"memcpy|memset|reshape_and_cache|store_kvcache|copy_kernel|transpose|indexselect|"
                              r"index_select|concat|flashinfer_kv_indices"),
]
PHASES = {"qwen.mtp.draft": "Draft", "qwen.mtp.verify": "Verify", "qwen.mtp.accept": "Accept",
          "qwen.mtp.kv": "KV State", "qwen.mtp.gdn_state": "GDN State", "qwen.mtp.extend": "Draft Extend",
          "qwen.mtp.metadata": "Metadata", "qwen.mtp.verify_graph": "Verify",
          "qwen.mtp.draft_graph": "Draft", "qwen.mtp.gdn_prepare": "GDN State",
          "qwen.mtp.target_dispatch": "Verify dispatch", "qwen.mtp.propose": "Proposal dispatch"}
RANGE_ROUND = "qwen.mtp.round"
STEP_DETAIL = re.compile(r"generation_1\(sq(\d+)sk(\d+)")


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    name: str
    tid: int

    @property
    def duration(self) -> int:
        return self.end - self.start


@dataclass(frozen=True, slots=True)
class Activity:
    start: int
    end: int
    correlation: int
    process: int
    device: int
    stream: int
    name: str
    short: str
    mangled: str
    grid: str
    block: str
    graph_node: int
    graph_id: int
    copy_bytes: int | None = None
    registers_per_thread: int | None = None
    static_shared_memory_bytes: int | None = None
    dynamic_shared_memory_bytes: int | None = None

    @property
    def interval(self) -> tuple[int, int]:
        return (self.start, self.end)

    @property
    def duration(self) -> int:
        return self.end - self.start


@cache
def classify(name: str) -> tuple[str, str | None]:
    # Use the symbol, since arguments often contain types named after other operators.
    symbol = re.split(r"[<(]", name, maxsplit=1)[0]
    for category, rule in CLASSIFICATION:
        if re.search(rule, symbol, re.I):
            return category, rule
    return "Other / Unknown", None


def category(activity: Activity) -> tuple[str, str | None]:
    return classify(activity.short or activity.name)


def rows(conn, table: str, columns: str, where: str = ""):
    """Optionally absent CUPTI tables/columns are represented by NULL, per export version."""
    present = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    if not present:
        return
    select = ", ".join(field if field in present else "NULL" for field in columns.split())
    yield from conn.execute(f"SELECT {select} FROM {table} {where}")


def read_trace(path: Path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        names = dict(rows(conn, "StringIds", "id value"))
        memops = dict(rows(conn, "ENUM_CUDA_MEMCPY_OPER", "id label"))
        launches = {}
        for table in ("CUPTI_ACTIVITY_KIND_DRIVER", "CUPTI_ACTIVITY_KIND_RUNTIME"):
            for start, end, tid, cid, nameid in rows(conn, table, "start end globalTid correlationId nameId"):
                if tid is not None and cid is not None:
                    # Prefer Runtime when it wraps the corresponding Driver call.
                    launches[(tid & ~TID_MASK, cid)] = Span(start, end, names.get(nameid, ""), tid)
        ranges = defaultdict(list)
        markers = []
        for start, end, tid, literal, nameid in rows(conn, "NVTX_EVENTS", "start end globalTid text textId"):
            name = literal or names.get(nameid, "")
            if tid is not None and "|" in name and name.startswith("qwen.mtp."):
                label, *fields = name.split("|")
                markers.append(dict(name=label, time_ns=start, tid=tid, **dict(field.split("=", 1) for field in fields)))
            elif tid is not None and end and (name.startswith("qwen.") or STEP_DETAIL.search(name)):
                ranges[tid].append(Span(start, end, name, tid))
        kernels = []
        for row in rows(conn, "CUPTI_ACTIVITY_KIND_KERNEL",
                        "start end correlationId globalPid deviceId streamId demangledName shortName mangledName "
                        "gridX gridY gridZ blockX blockY blockZ graphNodeId graphId "
                        "registersPerThread staticSharedMemory dynamicSharedMemory", "ORDER BY start"):
            start, end, cid, pid, device, stream, full, short, mangled, *dimensions, node, graph, regs, smem, dmem = row
            name = names.get(full) or names.get(short) or names.get(mangled) or f"StringId:{full}"
            kernels.append(Activity(start, end, cid, pid, device, stream, name, names.get(short, ""),
                                    names.get(mangled, ""), "x".join(map(str, dimensions[:3])),
                                    "x".join(map(str, dimensions[3:])), node or 0, graph or 0,
                                    registers_per_thread=regs, static_shared_memory_bytes=smem,
                                    dynamic_shared_memory_bytes=dmem))
        for table, kind in (("MEMCPY", "memcpy"), ("MEMSET", "memset")):
            for row in rows(conn, f"CUPTI_ACTIVITY_KIND_{table}",
                            "start end correlationId globalPid deviceId streamId copyKind bytes graphNodeId graphId"):
                start, end, cid, pid, device, stream, copy_kind, size, node, graph = row
                name = f"CUDA {kind} " + memops.get(copy_kind, "") if copy_kind is not None else f"CUDA {kind}"
                kernels.append(Activity(start, end, cid, pid, device, stream, name, name, "", "", "",
                                        node or 0, graph or 0, size))
    return sorted(kernels, key=lambda event: event.start), launches, ranges, markers


def union(intervals):
    result = []
    for start, end in sorted(intervals):
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        elif end > start:
            result.append((start, end))
    return result


def span_duration(intervals) -> int:
    return sum(end - start for start, end in intervals)


def intersection_duration(a, b) -> int:
    left, right = iter(a), iter(b)
    first, second = next(left, None), next(right, None)
    duration = 0
    while first and second:
        duration += max(0, min(first[1], second[1]) - max(first[0], second[0]))
        if first[1] < second[1]:
            first = next(left, None)
        else:
            second = next(right, None)
    return duration


def percentile(values, q):
    if not values:
        return None
    data = sorted(values)
    index = (len(data) - 1) * q
    lower = int(index)
    return data[lower] + (data[min(lower+1, len(data)-1)] - data[lower]) * (index-lower)


def ms(ns: int | float | None):
    return round(ns / NS_PER_MS, 8) if ns is not None else None


def assign_rank(activity: Activity, ranks: list[dict]):
    pid = (activity.process >> 24) & TID_MASK if activity.process is not None else None
    return next((entry["rank"] for entry in ranks
                 if entry["device_id"] == activity.device and entry["pid"] == pid), None)


def inner_range(spans: list[Span], launch: Span | None, labels):
    if launch is None:
        return None
    members = [span for span in spans if labels(span.name)
               and span.start <= launch.start <= launch.end <= span.end]
    return min(members, key=lambda span: span.duration, default=None)


def step_detail(spans):
    for span in spans:
        if match := STEP_DETAIL.search(span.name):
            return dict(query_tokens=int(match[1]), reported_kv_length=int(match[2]),
                        shape_source="vLLM execute_model NVTX sq/sk")
    return {}


def marker_details(markers: list[dict]) -> dict:
    """Only inline markers belong to a measured round; preserve deferred results separately."""
    details = {}
    for marker in markers:
        if marker["name"] == "qwen.mtp.query":
            details.update(query_tokens=int(marker["raw"]), draft_tokens=int(marker["drafts"]),
                           query_source="NVTX query marker")
            if marker.get("context") not in (None, "None"):
                details.update(context_tokens=int(marker["context"]), context_source="SGLang seq_lens_cpu")
        elif marker["name"] == "qwen.mtp.context":
            if marker.get("upper") not in (None, "None"):
                details["context_upper_bound_tokens"] = int(marker["upper"])
        elif marker["name"] == "qwen.mtp.shape":
            stage = marker["stage"]
            for key in ("graph", "padded", "width", "batch"):
                value = marker.get(key)
                if value not in (None, "None"):
                    details[f"{stage}_{key}"] = value if key == "graph" else int(value)
    return details


def vllm_round_result(result_markers: list[dict], phases: dict, gpu_end: int) -> dict:
    """The Core reads rejection output while the worker still extends/proposes the next draft."""
    accept = phases.get("Accept")
    if not accept:
        return {}
    accept_done = max(event.end for event in accept)
    candidates = [index for index, mark in enumerate(result_markers)
                  if accept_done <= mark["time_ns"] <= gpu_end]
    if len(candidates) != 1:
        return {}
    index = candidates[0]
    chosen = result_markers[index]
    sampled = int(chosen["sampled"])
    details = dict(accepted_draft_tokens=int(chosen["accepted"]), sampled_tokens=sampled,
                   result_marker_ns=chosen["time_ns"],
                   result_source="vLLM scheduler mark during completed acceptance and remaining GPU work")
    if chosen.get("committed_context") in (None, "None"):
        return details
    context = int(chosen["committed_context"])
    details.update(committed_context_tokens=context)
    if index + 1 < len(result_markers):
        next_context = result_markers[index + 1].get("committed_context")
        if next_context not in (None, "None") and int(next_context)-context == sampled:
            details["emitted_tokens"] = sampled
            details["emit_source"] = "consecutive vLLM scheduler committed-context difference"
    return details


def sglang_round_results(spans: list[Span], markers: list[dict]) -> dict:
    """The overlap scheduler processes the preceding result after launching the next batch."""
    rounds = [span for span in spans if span.name == RANGE_ROUND]
    results = {}
    for index, (current, following) in enumerate(pairwise(rounds)):
        if current.tid != following.tid:
            continue
        queries = [next((mark for mark in markers if mark["name"] == "qwen.mtp.query"
                        and mark["tid"] == span.tid and span.start <= mark["time_ns"] < span.end), {})
                   for span in (current, following)]
        contexts = [query.get("context") for query in queries]
        if any(value in (None, "None") for value in contexts):
            continue
        stop = rounds[index+2].start if index+2 < len(rounds) else float("inf")
        candidate = [mark for mark in markers if mark["name"] == "qwen.mtp.result" and mark["tid"] == current.tid
                     and following.end <= mark["time_ns"] < stop]
        if len(candidate) != 1:
            continue
        mark = candidate[0]
        emitted = int(contexts[1]) - int(contexts[0])
        if emitted == int(mark["emitted"]) and emitted > 0:
            details = dict(accepted_draft_tokens=int(mark["accepted"]), sampled_tokens=int(mark["sampled"]),
                           emitted_tokens=emitted, result_marker_ns=mark["time_ns"],
                           result_source="SGLang overlap scheduler resolves preceding batch",
                           emit_source="SGLang result marker and consecutive seq_lens_cpu difference")
            kv = [span.duration for span in spans if span.name == "qwen.mtp.kv" and span.tid == current.tid
                  and following.end <= span.start <= span.end <= mark["time_ns"]]
            if len(kv) == 1:
                details["deferred_kv_cpu_ms"] = ms(kv[0])
            results[current] = details
    return results


def match_output(events, emitted_events: set[Activity], verified_rounds: int, tokens: int) -> dict:
    if not tokens:
        return {}
    duration = sum(event.duration for event in events if event in emitted_events)
    return dict(verified_output_rounds=verified_rounds, verified_output_tokens=tokens,
                verified_gpu_sum_ms=ms(duration), verified_gpu_sum_ms_per_output_token=ms(duration/tokens))


def rank_rounds(events: list[Activity], launches, by_tid, sample_rounds: int, mtp: bool, discard_edge_rounds: bool):
    """Use labeled CPU launch boundaries; projected device intervals remain separately measured."""
    def belongs(event):
        return launches.get((event.process, event.correlation))

    rank_launches = sorted({launch for event in events if (launch := belongs(event))},
                           key=lambda launch: launch.start)
    tids = {launch.tid for launch in rank_launches}
    ranges = sorted((span for tid in tids for span in by_tid[tid]), key=lambda span: span.start)
    if mtp:
        parents = [span for span in ranges if span.name == RANGE_ROUND]
        mode = "nvtx-round"
        if not parents:
            label = "qwen.mtp.target_dispatch"
            parents = [span for span in ranges if span.name == label]
            if not parents:
                parents = [span for span in ranges if span.name == "qwen.mtp.verify"]
            # Standalone workers may place proposal after the current verification.
            parents = [Span(a.start, b.start, a.name, a.tid) for a, b in pairwise(parents)]
            mode = "verify-to-verify"
    else:
        parents = [span for span in ranges if span.name == "qwen.decode.round"]
        mode = "nvtx-round"
        if not parents:
            # The graph-to-graph interval includes postprocessing until the next replay.
            parents = [span for span in rank_launches if "graphlaunch" in span.name.lower()]
            parents = [Span(a.start, b.start, a.name, a.tid) for a, b in pairwise(parents)]
            mode = "graph-launch-to-launch"

    if discard_edge_rounds and len(parents) > sample_rounds:
        parents = parents[1:]
    parents = parents[:sample_rounds]
    grouped = defaultdict(list)
    phase_by_event = {}
    boundaries = {}
    # All graph nodes from one replay have the same CPU launch association.
    for launch in rank_launches:
        group = inner_range(parents, launch, lambda _: True)
        if group is not None:
            phase = inner_range(by_tid[launch.tid], launch, PHASES.__contains__) if mtp else None
            boundaries[launch] = (group, PHASES[phase.name] if phase else ("Unattributed" if mtp else "Decode"))
    for event in events:
        if match := boundaries.get(belongs(event)):
            group, label = match
            grouped[group].append(event)
            phase_by_event[event] = label
    iterable = [(group, grouped[group]) for group in parents if grouped[group]]
    if len(iterable) >= 3 and discard_edge_rounds:
        # A CPU range may survive cudaProfilerStop with a partially recorded replay.
        # Keep variable middle rounds and use graph-node completeness to crop the edges.
        graph_counts = [sum(bool(event.graph_node) for event in group) for _, group in iterable]
        half_typical = median(graph_counts) / 2
        first = int(graph_counts[0] < half_typical)
        last = len(iterable) - int(graph_counts[-1] < half_typical)
        iterable = iterable[first:last]
    return iterable, phase_by_event, ranges, mode


def timings(events, phases=None):
    intervals = [event.interval for event in events]
    active = union(intervals)
    comm_events = [event for event in events if category(event)[0] in COMMUNICATION]
    communication = union(event.interval for event in comm_events)
    compute = union(event.interval for event in events if category(event)[0] not in COMMUNICATION)
    wall = active[-1][1] - active[0][0]
    values = dict(gpu_kernel_sum_ms=ms(span_duration(intervals)), gpu_active_ms=ms(span_duration(active)),
                  gpu_wall_ms=ms(wall), gpu_idle_within_wall_ms=ms(wall-span_duration(active)),
                  communication_kernel_calls=len(comm_events),
                  communication_kernel_sum_ms=ms(sum(event.duration for event in comm_events)),
                  communication_active_ms=ms(span_duration(communication)),
                  communication_compute_overlap_ms=ms(intersection_duration(communication, compute)),
                  max_gpu_idle_gap_ms=ms(max((b[0]-a[1] for a, b in pairwise(active)), default=0)))
    if phases:
        for phase, phase_events in phases.items():
            values[f"{phase}_gpu_union_ms"] = ms(span_duration(union(event.interval for event in phase_events)))
    return values


def summarize(events, rounds: int, tokens: int | None) -> dict:
    durations = [event.duration for event in events]
    total = sum(durations)
    copies = [event.copy_bytes for event in events if event.copy_bytes is not None]
    if not durations:
        return dict(call_count=0)
    return dict(call_count=len(events), graph_node_calls=sum(bool(event.graph_node) for event in events),
                gpu_sum_ms=ms(total), gpu_union_ms=ms(span_duration(union(event.interval for event in events))),
                mean_call_ms=ms(mean(durations)), p50_call_ms=ms(median(durations)),
                p95_call_ms=ms(percentile(durations, .95)), gpu_sum_ms_per_round=ms(total / rounds) if rounds else None,
                gpu_sum_ms_per_output_token=ms(total / tokens) if tokens else None,
                cuda_copy_bytes=sum(copies) if copies else None)


def active_span(events):
    return min(event.start for event in events), max(event.end for event in events)


def link_counters(data: dict | None, shared: dict):
    # Device-level counter differences are host-bracketed and include other link traffic.
    if not data or not data.get("before") or not data.get("after"):
        return
    before, after = data["before"], data["after"]
    for gpu, first in before.get("device_link_payload_cumulative", {}).items():
        last = after.get("device_link_payload_cumulative", {}).get(gpu)
        if last is None:
            continue
        delta = {f"delta_{key}": last[key]-first[key] if last[key] >= first[key] else None
                 for key in ("tx_kib", "rx_kib")}
        yield shared | dict(gpu_id=gpu, counter_scope=data["scope"],
                            host_bracket_start_delta_s=round(after["started_s"]-before["started_s"], 6),
                            counter_read_before_ms=before["elapsed_ms"], counter_read_after_ms=after["elapsed_ms"],
                            sse_chunks_before=before["sse_chunks"], sse_chunks_after=after["sse_chunks"]) | delta


def overlapping_rounds(entries: list[list[dict]]):
    """Accept only unique one-to-one overlaps covering a majority of the shorter cycle."""
    used_rounds = [set() for _ in entries[1:]]
    for lead in entries[0]:
        left, right = lead["gpu_begin_ns"], lead["gpu_end_ns"]
        matches = [lead]
        for rows, used in zip(entries[1:], used_rounds):
            candidates = []
            for row in rows:
                if row["round"] in used:
                    continue
                start, end = row["gpu_begin_ns"], row["gpu_end_ns"]
                overlap = min(right, end) - max(left, start)
                if 2 * overlap > min(right-left, end-start):
                    candidates.append(row)
            if len(candidates) != 1:
                break
            matches.append(candidates[0])
        else:
            for row, used in zip(matches[1:], used_rounds):
                used.add(row["round"])
            yield matches


def align_rounds(rank_round_rows: dict, shared: dict):
    """Cross-check chronological Rank indices against timestamps and matching Q/K labels."""
    expected = shared["tp"]
    if len(rank_round_rows) != expected:
        return
    entries = [rank_round_rows[rank] for rank in sorted(rank_round_rows)]
    exact_key = next((key for key in ("reported_kv_length", "context_tokens")
                      if all(rows and all(row.get(key) is not None for row in rows) and
                             len({row[key] for row in rows}) == len(rows) for rows in entries)), None)
    if exact_key:
        by_key = [{row[exact_key]: row for row in rows} for rows in entries]
        keys = sorted(set.intersection(*(set(rows) for rows in by_key)))
        samples = ([rows[key] for rows in by_key] for key in keys)
    else:
        samples = overlapping_rounds(entries)
    for index, sample in enumerate(samples, 1):
        begins = [row["gpu_begin_ns"] for row in sample]
        ends = [row["gpu_end_ns"] for row in sample]
        nonoverlap = min(ends) <= max(begins)
        labels = {key: {row.get(key) for row in sample if row.get(key) is not None}
                  for key in ("reported_kv_length", "query_tokens", "context_tokens")}
        conflicts = any(len(values) > 1 for values in labels.values())
        matching_shape = any(label and all(row.get(key) in label for row in sample)
                             for key, label in labels.items() if key != "query_tokens")
        validation = "Q/K and GPU spans agree" if matching_shape else "GPU spans overlap"
        if conflicts or nonoverlap:
            validation = "rank alignment ambiguous"
        yield shared | dict(round=index, ranks=expected,
            rank_round_indices=",".join(str(row["round"]) for row in sample),
            alignment_key=exact_key or "unique majority GPU interval overlap",
            alignment_validation=validation, rank_gpu_start_skew_ms=ms(max(begins)-min(begins)),
            rank_gpu_end_skew_ms=ms(max(ends)-min(ends)), rank_gpu_envelope_ms=ms(max(ends)-min(begins)),
            rank_gpu_envelope_intersection_ms=ms(max(0, min(ends)-max(begins))),
            **{key: next(iter(values)) for key, values in labels.items() if len(values) == 1})


def graph_launches(events, launches) -> int:
    return len({(e.process, e.correlation) for e in events if (launch := launches.get((e.process, e.correlation)))
                and "graphlaunch" in launch.name.lower()})


def analyze_capture(source: Path, result: dict, tag: str | None):
    meta = json.loads(source.read_text())
    path = source.parent / meta.get("trace_sqlite", "capture.sqlite")
    events, launches, spans, markers = read_trace(path)
    result_markers = sorted((marker for marker in markers if marker["name"] == "qwen.mtp.result"),
                            key=lambda marker: marker["time_ns"])
    mtp = bool(meta["mtp_depth"])
    engine = meta["engine"]
    shared = dict(run_id=meta["run_id"], experiment_id=tag, engine=engine, profile=meta["profile"],
                  tp=meta["tp"], input_tokens=meta["input_tokens"], mtp_depth=meta["mtp_depth"],
                  gpu_ids=",".join(map(str, meta["gpus"])), graph_mode=meta.get("graph_mode"),
                  seed=meta.get("seed"), capture_trigger_content_chunks=meta.get("capture_trigger_content_chunks"),
                  capture_validation_result=meta.get("validation_result"), cached_input_tokens=meta.get("request", {}).get("cached"),
                  input_token_sha256=meta.get("input_sha256") or meta.get("input_token_sha256"))
    ranks = defaultdict(list)
    for event in events:
        if (rank := assign_rank(event, meta["ranks"])) is not None:
            ranks[rank].append(event)
    result["trace-nvlink"].extend(link_counters(meta.get("nvlink"), shared))
    output = meta.get("request", {})
    if mtp:
        rank_map = {entry["pid"]: entry["rank"] for entry in meta["ranks"]}
        for marker in markers:
            process = (marker["tid"] >> 24) & TID_MASK
            result["trace-marks"].append(shared | dict(pid=process, rank=rank_map.get(process)) | marker)
    summaries = []
    rank_round_rows = defaultdict(list)
    timeline_groups = {}
    for rank, rank_events in sorted(ranks.items()):
        groups, phase_by_event, cpu_ranges, mode = rank_rounds(
            rank_events, launches, spans, meta["sample_rounds"], mtp, meta.get("discard_edge_rounds", True))
        if not groups:
            # Keep aggregate evidence of the triggered window, without unsupported per-round numbers.
            groups = [(None, rank_events)]
            mode = "triggered-window-only"
        complete = mode != "triggered-window-only"
        selected = [event for _, group in groups for event in group]
        start, end = active_span(selected)
        # Preserve activities not projected from a launch when wholly inside the measured device span.
        selected_set = set(selected)
        if complete:
            selected.extend(event for event in rank_events if event not in selected_set
                            and start <= event.start <= event.end <= end
                            and (event.process, event.correlation) not in launches)
        else:
            # Preserve recognizable phases even when a clipping/round denominator is unavailable.
            for event in selected:
                launch = launches.get((event.process, event.correlation))
                phase = inner_range(spans[launch.tid], launch, PHASES.__contains__) if launch else None
                if phase:
                    phase_by_event[event] = PHASES[phase.name]
        rounds = len(groups) if complete else 0
        tokens = rounds if not mtp and complete and meta.get("decode_query_tokens", 1) == 1 else None
        base = shared | dict(rank=rank, rank_device_id=selected[0].device,
                             profile_scope=mode, sample_rounds=rounds, sample_output_tokens=tokens,
                             sample_output_tokens_source="one decoded token per single-request non-MTP replay"
                             if tokens else None, request_output_tokens=output.get("output"),
                             discarded_gpu_events=len(rank_events)-len(selected))
        runs = []
        emitted_events = set()
        verified_rounds = verified_tokens = 0
        deferred_kv_ranges = []
        sglang_results = sglang_round_results(cpu_ranges, markers) if mtp and engine == "sglang" else {}
        for index, (span, group) in enumerate(groups, 1):
            if not complete:
                break
            left, right = active_span(group)
            phases = defaultdict(list)
            for event in group:
                phases[phase_by_event.get(event, "Unattributed")].append(event)
            dimension_details = step_detail(note for note in cpu_ranges
                                            if span.start <= note.start < span.end or
                                            (note.start <= span.start < note.end))
            first_joined = min(group, key=lambda event: event.start)
            first_launch = launches.get((first_joined.process, first_joined.correlation))
            clock = {}
            if runs:
                previous_left, previous_right = runs[-1]
                clock.update(gpu_step_start_interval_ms=ms(left-previous_left),
                             inter_round_gpu_idle_ms=ms(max(0, left-previous_right)),
                             inter_round_gpu_overlap_ms=ms(max(0, previous_right-left)))
            markers_inside = [mark for mark in markers if mark["tid"] == span.tid
                              and span.start <= mark["time_ns"] < span.end]
            # vLLM puts its query mark immediately before entering target_dispatch.
            # It belongs to the nearest following dispatch, not the preceding cycle.
            if mode == "verify-to-verify":
                prior = [mark for mark in markers if mark["tid"] == span.tid and mark["name"] == "qwen.mtp.query"
                         and 0 <= span.start-mark["time_ns"] < 100_000]
                markers_inside = [mark for mark in markers_inside if mark["name"] != "qwen.mtp.query"]
                if prior:
                    markers_inside.append(max(prior, key=lambda mark: mark["time_ns"]))
            shape = marker_details(markers_inside)
            result_details = (vllm_round_result(result_markers, phases, right) if mtp and engine == "vllm"
                              else sglang_results.get(span, {}))
            if emitted := result_details.get("emitted_tokens"):
                verified_rounds += 1
                verified_tokens += emitted
                emitted_events.update(group)
            if (kv_time := result_details.get("deferred_kv_cpu_ms")) is not None:
                deferred_kv_ranges.append(kv_time)
            row = base | dict(round=index, gpu_begin_ns=left, gpu_end_ns=right, cpu_begin_ns=span.start,
                              cpu_end_ns=span.end, gpu_activity_count=len(group),
                              graph_node_count=sum(bool(event.graph_node) for event in group),
                              graph_launch_calls=graph_launches(group, launches),
                              launch_to_first_gpu_start_ms=ms(left-first_launch.start)
                              if first_launch else None) | dimension_details | shape | result_details | clock | timings(group, phases)
            result["trace-rounds"].append(row)
            rank_round_rows[rank].append(row)
            if mtp:
                result["mtp-round-details"].append(row)
            runs.append((left, right))
        kernel_buckets = defaultdict(list)
        category_buckets = defaultdict(list)
        phase_buckets = defaultdict(list)
        for event in selected:
            klass, rule = category(event)
            phase = phase_by_event.get(event, "Unattributed" if mtp else "Decode")
            kernel_buckets[(phase, klass, rule, event.name, event.mangled, event.grid, event.block,
                            event.registers_per_thread, event.static_shared_memory_bytes,
                            event.dynamic_shared_memory_bytes)].append(event)
            category_buckets[(phase, klass)].append(event)
            phase_buckets[phase].append(event)
        for (phase, klass, rule, name, mangled, grid, block, regs, shared_static, shared_dynamic), group in kernel_buckets.items():
            dest = "mtp-kernels" if mtp else "decode-kernels"
            result[dest].append(base | dict(execution_phase=phase, kernel_category=klass, classification_rule=rule,
                                           kernel_name=name, mangled_kernel_name=mangled, grid=grid, block=block,
                                           registers_per_thread=regs, static_shared_memory_bytes=shared_static,
                                           dynamic_shared_memory_bytes=shared_dynamic) | summarize(group, rounds, tokens) |
                                match_output(group, emitted_events, verified_rounds, verified_tokens))
        for (phase, klass), group in category_buckets.items():
            result["kernel-categories"].append(base | dict(execution_phase=phase, kernel_category=klass) |
                                               summarize(group, rounds, tokens) |
                                               match_output(group, emitted_events, verified_rounds, verified_tokens))
        marked_phases = {PHASES[s.name] for s in cpu_ranges if s.name in PHASES}
        for phase in sorted(phase_buckets.keys() | marked_phases):
            group = phase_buckets[phase]
            if mtp:
                matching = [s for s in cpu_ranges if PHASES.get(s.name) == phase
                            and any(window.start <= s.start < window.end for window, _ in groups if window)]
                cpu_ns = span_duration(union((s.start, s.end) for s in matching))
                deferred = deferred_kv_ranges if phase == "KV State" else []
                deferred_stats = dict(deferred_cpu_ms=round(sum(deferred), 8), deferred_cpu_samples=len(deferred),
                                      deferred_cpu_ms_per_sample=round(mean(deferred), 8)) if deferred else {}
                result["mtp-stage-breakdown"].append(base | dict(execution_phase=phase,
                    graph_launch_calls=graph_launches(group, launches),
                    cpu_range_union_ms=ms(cpu_ns) if matching else None,
                    cpu_range_union_ms_per_round=ms(cpu_ns/rounds) if matching and rounds else None) | deferred_stats |
                    summarize(group, rounds, tokens) |
                    match_output(group, emitted_events, verified_rounds, verified_tokens))
        for classname in sorted(COMMUNICATION):
            group = [event for event in selected if category(event)[0] == classname]
            if group:
                summary = summarize(group, rounds, tokens)
                result["decode-communication"].append(base | dict(kernel_category=classname,
                    call_count_per_round=len(group)/rounds if rounds else None, observed_collective_bytes=None,
                    observed_nvlink_bytes=None) | summary)
        stats = base | dict(gpu_begin_ns=start, gpu_end_ns=end, selected_gpu_events=len(selected),
            selected_graph_node_calls=sum(bool(event.graph_node) for event in selected),
            graph_launch_calls=graph_launches(selected, launches)) | timings(selected)
        result["trace-ranks"].append(stats)
        summaries.append(stats)
        if complete:
            timeline_groups[rank] = (groups, phase_by_event)

    alignment = list(align_rounds(rank_round_rows, shared))
    result["trace-round-alignment"].extend(alignment)
    confirmed = [row for row in alignment if row["alignment_validation"] != "rank alignment ambiguous"]
    if len(confirmed) >= 2 and (meta["profile"], meta["input_tokens"]) in {("tp4", 8192), ("tp4-mtp3", 131072)}:
        logical = confirmed[1]
        indices = map(int, logical["rank_round_indices"].split(","))
        for rank, index in zip(sorted(timeline_groups), indices):
            groups, phases = timeline_groups[rank]
            _, example = groups[index-1]
            brief = {key: shared[key] for key in ("run_id", "engine", "profile", "tp", "input_tokens", "mtp_depth")}
            for event in example:
                result["timeline"].append(brief | dict(rank=rank, round=2, rank_round_index=index,
                    start_ns=event.start, end_ns=event.end, stream=event.stream, graph_node=event.graph_node,
                    kernel_category=category(event)[0], execution_phase=phases.get(event, "Unattributed"),
                    kernel_name=event.short or event.name))

    # Independent ranks are never added together to estimate the request elapsed time.
    if summaries:
        rank_medians = {f"rank_median_{key}": median(s[key] for s in summaries) for key in
                        ("gpu_wall_ms", "gpu_active_ms", "gpu_kernel_sum_ms", "gpu_idle_within_wall_ms")}
        widest = max(s["gpu_end_ns"] for s in summaries) - min(s["gpu_begin_ns"] for s in summaries)
        summary = shared | dict(expected_ranks=meta["tp"], observed_ranks=len(summaries), window_wall_ms=ms(widest),
                                rank_max_gpu_wall_ms=max(s["gpu_wall_ms"] for s in summaries),
                                min_complete_rounds=min(s["sample_rounds"] for s in summaries)) | rank_medians
        if confirmed:
            summary.update(
                aligned_rounds=len(confirmed),
                aligned_cycle_envelope_p50_ms=median(row["rank_gpu_envelope_ms"] for row in confirmed),
                rank_first_round_start_skew_ms=confirmed[0]["rank_gpu_start_skew_ms"],
                rank_last_round_end_skew_ms=confirmed[-1]["rank_gpu_end_skew_ms"],
            )
        result["trace-summary"].append(summary)


def export(sources: list[Path], destination: Path, tag: str | None):
    result = defaultdict(list)
    for source in sources:
        analyze_capture(source, result, tag)
    destination.mkdir(parents=True, exist_ok=True)
    for name, data in result.items():
        if not data:
            continue
        if name in {"mtp-round-details", "trace-marks"}:
            path = destination / f"{name}.jsonl"
            path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in data))
            print(f"{path.name}: {len(data)}")
            continue
        fields = list(dict.fromkeys(field for row in data for field in row))
        with (destination / f"{name}.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
        print(f"{name}.csv: {len(data)}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path, nargs="+", help="profile_qwen_trace.py 输出的 capture.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tag", help="统一标识本次提取")
    args = parser.parse_args()
    export(args.captures, args.out_dir, args.tag)


if __name__ == "__main__":
    main()
