# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""Rank-local pipeline intervals and overlap breakdown."""

from collections import defaultdict
import json

from . import protocol as p
from .parse_timer_csv import core_info, validate_event_lane
from .trace_parser import event_family, merge_intervals


def compact_events(raw, rank):
    """Read written slots and the coordinates of routed input waits directly from the raw timer."""
    if len(raw) != p.TOTAL_BUFFER_SIZE:
        raise ValueError(f"rank={rank}: timer size differs from the installed protocol")
    events = []
    for core in range(p.N_CORE_COUNT):
        group, core_type, sub = core_info(core)
        names = [(name, index) for index, name in enumerate(p.FIXED_NAMES)]
        for family, name in enumerate(p.DYNAMIC_NAMES):
            count = int(raw[p.N_TIMING_COUNTER + core * p.DYNAMIC_ITER_PER_CORE + family])
            if not 0 <= count <= p.MAX_DYNAMIC_ITER:
                raise ValueError(f"rank={rank} core={core} {name}: invalid timer count={count}")
            names.extend(
                (f"{name}_{slot}", len(p.FIXED_NAMES) + family * p.MAX_DYNAMIC_ITER + slot) for slot in range(count)
            )
        for name, slot in names:
            offset = core * p.COUNTERS_PER_CORE + slot * 2
            start, end = int(raw[offset]), int(raw[offset + 1])
            validate_event_lane(name, core, core_type, start, end)
            # Keep the explicit routed GMM1 input wait for dependency attribution.
            is_input_wait = name.startswith("AIC_GMM1_WAIT_")
            if end > start > 0 and name != "KERNEL_TIMING" and ("WAIT" not in name or is_input_wait):
                events.append(
                    dict(
                        name=name,
                        group_id=group,
                        core_type=core_type,
                        sub_id=sub,
                        rank=rank,
                        start_cycle=start,
                        end_cycle=end,
                        task=p.task_metadata(raw, core, slot) if is_input_wait else {},
                    )
                )
    return events


def rank_breakdown(events, rank):
    """A visible trace envelope is not profiler E2E, nor pure Cube execution time."""
    result = dict(rank=rank, status="unavailable")
    families = defaultdict(list)
    for event in events:
        families[event_family(event["name"])].append(event)
    active = [e for e in events if "WAIT" not in e["name"] and event_family(e["name"]) != "KERNEL_TIMING"]
    required = ("AIV_DISPATCH", "AIC_GMM1", "AIC_GMM2", "AIV_UNPERMUTE")
    missing = [name for name in required if not families[name]]
    if missing:
        return dict(result, reason="missing " + ", ".join(missing))
    origin = min(e["start_cycle"] for e in active)
    dispatch = min(e["start_cycle"] for e in families["AIV_DISPATCH"])
    gmm = families["AIC_GMM1"] + families["AIC_GMM2"]
    first = min(e["start_cycle"] for e in gmm)
    last = max(e["end_cycle"] for e in gmm)
    end = max(e["end_cycle"] for e in active)
    if not origin <= dispatch <= first <= last <= end:
        return dict(result, reason="non-sequential boundaries (e.g. shared-expert pipeline)")
    # 仅分解末完成 AIC，不能把并行核的区间累计当成 rank 端到端。
    final = max(gmm, key=lambda e: (e["end_cycle"], -e["group_id"], -e["sub_id"]))
    lane = (final["group_id"], final["sub_id"])
    spans, lane_intervals = {}, []
    for family in ("AIC_GMM1", "AIC_GMM2"):
        intervals = merge_intervals(
            (e["start_cycle"], e["end_cycle"]) for e in families[family] if (e["group_id"], e["sub_id"]) == lane
        )
        spans[family] = sum(b - a for a, b in intervals)
        lane_intervals.extend(intervals)
    total = sum(spans.values())
    if sum(b - a for a, b in merge_intervals(lane_intervals)) != total:
        raise ValueError(f"rank={rank} AIC={lane}: overlapping GMM1/GMM2 intervals")

    def us(cycles):
        return cycles / p.CYCLE_TO_US

    # Both lanes use the same device clock. Intersect their measured time on
    # the final AIC's group without charging another group's parallel work.
    def group_intervals(family, sub_id):
        return [
            (e["start_cycle"], e["end_cycle"])
            for e in families[family]
            if e["group_id"] == lane[0] and e["sub_id"] == sub_id
        ]

    def duration(intervals):
        return sum(end - begin for begin, end in intervals)

    dispatch_wait = merge_intervals(group_intervals("AIC_GMM1_WAIT", 0))
    prologue = merge_intervals(group_intervals("AIV_GMM1_PROLOGUE", 0))
    wait_cycles, prologue_cycles = duration(dispatch_wait), duration(prologue)
    both_cycles = wait_cycles + prologue_cycles - duration(merge_intervals(dispatch_wait + prologue))
    dispatch_spans = sorted(group_intervals("AIV_DISPATCH", 1))
    gaps = [begin - prev_end for (_, prev_end), (begin, _) in zip(dispatch_spans, dispatch_spans[1:])]
    if any(gap < 0 for gap in gaps):
        raise ValueError(f"rank={rank} group={lane[0]}: overlapping AIV1 dispatch spans")

    # Each AIC can wait on the same input rows. Keep the longest individual
    # wait and its lane; summing these consumers would exaggerate latency.
    by_rows = defaultdict(list)
    missing_coords = 0
    for wait in families["AIC_GMM1_WAIT"]:
        task = wait.get("task", {})
        if not all(k in task for k in ("expert_id", "row_start", "row_count")):
            missing_coords += 1
            continue
        by_rows[task["expert_id"], task["row_start"], task["row_count"]].append(wait)
    row_waits = []
    for (expert, row, count), waits in sorted(by_rows.items()):
        longest = max(waits, key=lambda e: e["end_cycle"] - e["start_cycle"])
        row_waits.append(
            dict(
                expert_id=expert,
                row_start=row,
                row_count=count,
                samples=len(waits),
                max_wait_us=us(longest["end_cycle"] - longest["start_cycle"]),
                max_wait_aic_group=longest["group_id"],
                first_ready_observed_after_dispatch_us=us(min(e["end_cycle"] for e in waits) - dispatch),
            )
        )
    sync = families["AIV_INPUT_CROSS_RANK_SYNC"]
    return dict(
        result,
        status="ok",
        final_aic_group=lane[0],
        head_us=us(dispatch - origin),
        launch_us=us(first - dispatch),
        gmm_window_us=us(last - first),
        tail_us=us(end - last),
        visible_span_us=us(end - origin),
        gmm1_spans_us=us(spans["AIC_GMM1"]),
        gmm2_spans_us=us(spans["AIC_GMM2"]),
        gmm_uncovered_us=us(last - first - total),
        dispatch_to_gmm1_wait_us=us(wait_cycles) if dispatch_wait else None,
        aiv0_gmm1_prologue_us=us(prologue_cycles) if prologue else None,
        wait_prologue_overlap_us=us(both_cycles) if dispatch_wait and prologue else None,
        dispatch_span_mean_us=us(duration(dispatch_spans) / len(dispatch_spans)) if dispatch_spans else None,
        dispatch_gap_mean_us=us(sum(gaps) / len(gaps)) if gaps else None,
        dispatch_input_wait_by_rows=row_waits or None,
        input_wait_missing_coords=missing_coords,
        input_sync_max_us=max((us(e["end_cycle"] - e["start_cycle"]) for e in sync), default=None),
        dispatch_at_us=us(dispatch - origin),
        first_gmm_at_us=us(first - origin),
        last_gmm_at_us=us(last - origin),
        visible_end_at_us=us(end - origin),
    )


def write_breakdown(records, output_dir, case_label):
    records = sorted(records, key=lambda r: r["rank"])
    notes = (
        "rank-local raw time; phase boundaries exclude WAIT; input-sync NOT compressed; not profiler E2E",
        "head=[0,dispatch); launch=[dispatch,first_gmm); GMM=[first_gmm,last_gmm); tail=[last_gmm,end)",
        "GMM1/GMM2 spans use final_aic_group only; uncovered includes its start skew and unrecorded gaps",
        "spans may contain internal waits; uncovered is NOT proven hardware idle",
        "final AIC group: dispatch_to_gmm1_wait_us measures the wait for routed input rows from Dispatch",
        "its W4A8 AIV0 GMM1 prologue includes weight unpacking, L1 B slot handoff and pipeline drain",
        "wait_prologue_overlap_us measures concurrent intervals; L1 B slot wait has no independent timer",
        "missing dependency spans are reported as N/A",
        "dispatch_span_mean_us and dispatch_gap_mean_us use successive Dispatch spans on the final group's AIV1",
        "dispatch_input_wait_by_rows groups AIC input waits by expert and row range across all groups",
        "first_ready_observed_after_dispatch_us uses the earliest AIC wait end relative to the first Dispatch",
        "Dispatch end is a slice boundary; exact publication time of its last input row is unavailable",
    )
    rows = (
        "head_us",
        "launch_us",
        "gmm_window_us",
        "tail_us",
        "visible_span_us",
        "input_sync_max_us",
        "final_aic_group",
        "gmm1_spans_us",
        "gmm2_spans_us",
        "gmm_uncovered_us",
        "dispatch_to_gmm1_wait_us",
        "aiv0_gmm1_prologue_us",
        "wait_prologue_overlap_us",
        "dispatch_span_mean_us",
        "dispatch_gap_mean_us",
        "dispatch_at_us",
        "first_gmm_at_us",
        "last_gmm_at_us",
        "visible_end_at_us",
    )
    lines = [f"[TIMER-BREAKDOWN] case={case_label}", *(f"[TIMER-BREAKDOWN] {note}" for note in notes)]
    for offset in range(0, len(records), 8):
        batch = records[offset : offset + 8]
        lines.append(f"{'metric / us':<26}" + "".join(f"{'rank' + str(r['rank']):>13}" for r in batch))
        for name in rows:
            values = []
            for record in batch:
                value = record.get(name)
                values.append("N/A" if value is None else str(value) if name == "final_aic_group" else f"{value:.3f}")
            lines.append(f"{name:<26}" + "".join(f"{value:>13}" for value in values))
    lines.extend(
        f"[TIMER-BREAKDOWN] rank={r['rank']} unavailable: {r['reason']}" for r in records if r["status"] != "ok"
    )
    text = "\n".join(lines) + "\n"
    (output_dir / "timer_breakdown.txt").write_text(text, encoding="utf-8")
    (output_dir / "timer_breakdown.json").write_text(
        json.dumps(
            dict(schema="megamoe_breakdown_v1", case=case_label, notes=notes, ranks=records),
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(text, end="", flush=True)
