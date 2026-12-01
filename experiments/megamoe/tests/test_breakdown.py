# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

import json

import numpy as np
import pytest

from deep_ep_experimental.megamoe.timer import protocol as p
from deep_ep_experimental.megamoe.timer.breakdown import compact_events, rank_breakdown, write_breakdown
from deep_ep_experimental.megamoe.timer.parse_timer_csv import decode
from deep_ep_experimental.megamoe.timer.trace_parser import raw_events_for_rank


def event(name, begin, end, group=0):
    sub_id = 1 if name.startswith("AIV_") and "PROLOGUE" not in name else 0
    return dict(name=name, rank=0, group_id=group, sub_id=sub_id, start_cycle=begin * 1000, end_cycle=end * 1000)


def fixture_events(offset=0):
    events = [
        event("AIV_INPUT_BUFFER_INIT", 1, 11),
        event("AIV_INPUT_CROSS_RANK_SYNC", 11, 5011),
        event("AIV_DISPATCH_0", 5011, 5041),
        dict(event("AIC_GMM1_WAIT_0", 5020, 5041), task=dict(expert_id=2, row_start=256, row_count=96)),
        event("AIV_GMM1_PROLOGUE_0", 5030, 5060),
        event("AIC_GMM1_0", 5041, 5081),
        event("AIC_GMM2_0", 5091, 5121),
        event("AIC_GMM1_0", 5041, 5081, 1),
        event("AIV_UNPERMUTE", 5121, 5131),
        event("AIC_GMM2_WAIT_0", 5071, 5091),
    ]
    return [dict(e, start_cycle=e["start_cycle"] + offset, end_cycle=e["end_cycle"] + offset) for e in events]


def test_breakdown_keeps_5ms_sync_and_uses_one_critical_lane(tmp_path):
    result = rank_breakdown(fixture_events(), 0)
    assert result["status"] == "ok"
    assert [result[k] for k in ("head_us", "launch_us", "gmm_window_us", "tail_us")] == [5010, 30, 80, 10]
    assert result["visible_span_us"] == 5130
    assert result["gmm1_spans_us"] == 40  # two parallel lanes, not 80
    assert result["gmm_uncovered_us"] == 10
    assert result["input_sync_max_us"] == 5000
    assert result["dispatch_to_gmm1_wait_us"] == 21
    assert result["aiv0_gmm1_prologue_us"] == 30
    assert result["wait_prologue_overlap_us"] == 11
    assert result["dispatch_span_mean_us"] == 30
    assert result["dispatch_gap_mean_us"] is None
    assert rank_breakdown(fixture_events(123456789), 0) == result
    write_breakdown([result], tmp_path, "BS=96")
    report = json.loads((tmp_path / "timer_breakdown.json").read_text())
    assert report["ranks"] == [result]
    assert "input-sync NOT compressed" in (tmp_path / "timer_breakdown.txt").read_text()


def test_waits_group_by_input_rows_while_dispatch_gaps_are_lane_local():
    events = fixture_events() + [
        dict(event("AIC_GMM1_WAIT_0", 5013, 5040, 1), task=dict(expert_id=2, row_start=256, row_count=96)),
        event("AIC_GMM1_WAIT_1", 5100, 5107, 1),  # older trace without row coordinates
        event("AIV_DISPATCH_1", 5050, 5070),
        event("AIV_DISPATCH_0", 5030, 5045, 1),
    ]
    result = rank_breakdown(events, 0)
    assert result["dispatch_input_wait_by_rows"] == [
        dict(expert_id=2, row_start=256, row_count=96, samples=2, max_wait_us=27, max_wait_aic_group=1,
             first_ready_observed_after_dispatch_us=29)
    ]
    assert result["input_wait_missing_coords"] == 1
    assert result["dispatch_span_mean_us"] == 25
    assert result["dispatch_gap_mean_us"] == 9
    old = rank_breakdown([e for e in events if "GMM1_WAIT" not in e["name"]], 0)
    assert old["dispatch_input_wait_by_rows"] is None
    assert old["dispatch_to_gmm1_wait_us"] is None
    assert old["wait_prologue_overlap_us"] is None


def test_missing_stages_not_zero_and_overlap_rejected():
    report = rank_breakdown([event("AIV_DISPATCH", 1, 2)], 0)
    assert report["status"] == "unavailable" and "head_us" not in report
    with pytest.raises(ValueError, match="overlapping"):
        rank_breakdown(fixture_events() + [event("AIC_GMM2_1", 5071, 5121)], 0)


def test_raw_fast_path_matches_csv_breakdown(tmp_path):
    path = tmp_path / "timer.bin"
    # 稀疏 mmap，使用真实协议偏移，避免为单测分配整个打点区。
    raw = np.memmap(path, dtype="<i8", mode="w+", shape=(p.TOTAL_BUFFER_SIZE,))
    for item in fixture_events():
        family = item["name"].removesuffix("_0")
        core = item["group_id"] * 3 + (0 if family.startswith("AIC") else 1 + item["sub_id"])
        if family in p.FIXED_NAMES:
            slot = p.FIXED_NAMES.index(family)
        else:
            kind = p.DYNAMIC_NAMES.index(family)
            slot = len(p.FIXED_NAMES) + kind * p.MAX_DYNAMIC_ITER
            raw[p.N_TIMING_COUNTER + core * p.DYNAMIC_ITER_PER_CORE + kind] = 1
            if family == "AIC_GMM1_WAIT":
                offset = p.TASK_METADATA_OFFSET + (core * len(p.DYNAMIC_NAMES) + kind) * p.MAX_DYNAMIC_ITER * 2
                raw[offset : offset + 2] = (3 << 32) | 256, (2 << 32) | 96
        offset = core * p.COUNTERS_PER_CORE + slot * 2
        raw[offset : offset + 2] = item["start_cycle"], item["end_cycle"]
    raw.flush()
    direct = rank_breakdown(compact_events(raw, 0), 0)
    parsed = tmp_path / "parsed.csv"
    decode(path, parsed)
    assert direct == rank_breakdown(raw_events_for_rank(parsed, 0), 0)
    raw[p.N_TIMING_COUNTER] = p.MAX_DYNAMIC_ITER + 1
    with pytest.raises(ValueError, match="count"):
        compact_events(raw, 0)
    raw._mmap.close()
