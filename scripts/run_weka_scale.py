#!/usr/bin/env python3
"""公开 Weka 镜像扩大样本评测：串行拼接 vs 按相对时间交错（同起点假设）。

样本：Range 头部字节文件（默认 /tmp/opencode/weka_head60.jsonl，前 63MB，
可解析完整轨迹子集），只取前 N 条完整轨迹做子集评测并在结果里写明；
交错排序把每条轨迹的相对时间 t_s 当同一时钟原点合并，模拟多会话
同时启动的并发压力，不是真实墙钟对齐，解读时禁止当真实并发轨迹。
结果写 results/weka_scale.json，交错后旁路元数据写 results/weka_scale_meta.jsonl。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kv_cache_simulator import ALL_STRATEGIES, KVCacheSimulator  # noqa: E402
from weka_adapter import (  # noqa: E402
    convert_weka_trace,
    interleave_by_relative_time,
    parse_weka_jsonl,
    shared_hashes,
    write_sidecar_meta,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample",
        default="/tmp/opencode/weka_head60.jsonl",
        help="Range 头部样本路径（仓外，不进 git）",
    )
    parser.add_argument("--max-traces", type=int, default=12)
    parser.add_argument(
        "--capacities", default="1024,8192",
        help="逗号分隔的容量档（块数）",
    )
    args = parser.parse_args()

    sample = Path(args.sample)
    if not sample.exists():
        print(f"样本不存在: {sample}；取样见 README/data/weka_sample_meta.json", file=sys.stderr)
        return 2
    records, stats = parse_weka_jsonl(sample)
    used = records[: args.max_traces]
    capacities = [int(x) for x in args.capacities.split(",") if x.strip()]

    # 逐轨迹转换：真实镜像存在异质请求（如 hash_ids=None），转换失败的轨迹
    # 逐条登记跳过原因，不静默吞掉；shared 集合计算失败时降级为空集并记录。
    shared_note = ""
    try:
        shared = shared_hashes(used)
    except (TypeError, ValueError) as error:
        shared = set()
        shared_note = f"shared_hashes 计算失败已降级为空集: {error}"
    serial_requests: list = []
    serial_meta: list = []
    skipped_traces = []
    for record in used:
        try:
            reqs, meta = convert_weka_trace(record, shared=shared)
        except (TypeError, ValueError) as error:
            skipped_traces.append(
                {"id": record.get("id"), "reason": str(error)[:200]}
            )
            continue
        serial_requests.extend(reqs)
        serial_meta.extend(meta)
    interleaved_requests, interleaved_meta = interleave_by_relative_time(
        serial_requests, serial_meta
    )
    write_sidecar_meta(interleaved_meta, Path("results/weka_scale_meta.jsonl"))

    orders = {
        "serial_file_order": serial_requests,
        "interleaved_relative_t": interleaved_requests,
    }
    results = []
    for order_name, trace in orders.items():
        for capacity in capacities:
            for strategy in ALL_STRATEGIES:
                started = time.perf_counter()
                result = KVCacheSimulator(
                    capacity_blocks=capacity, strategy=strategy
                ).run(trace)
                elapsed = time.perf_counter() - started
                row = {
                    "order": order_name,
                    "capacity_blocks": capacity,
                    "strategy": strategy,
                    "hit_rate": result.hit_rate,
                    "hit_blocks": result.hit_blocks,
                    "miss_blocks": result.miss_blocks,
                    "evictions": result.evictions,
                    "total_blocks": result.total_blocks,
                    "elapsed_s": round(elapsed, 3),
                }
                results.append(row)
                print(
                    f"{order_name} cap={capacity} {strategy} "
                    f"hit={result.hit_rate:.4f} evict={result.evictions} "
                    f"({elapsed:.1f}s)",
                    flush=True,
                )

    payload = {
        "label": "Range 头部扩大子集（前 N 条完整轨迹），非全量 739 traces",
        "scope_note": (
            "interleaved_relative_t 按各轨迹相对 t_s 合并（同起点假设），"
            "模拟并发启动压力，不是真实墙钟对齐；serial 为文件顺序拼接。"
            "公开镜像能否算赛事正式输入仍待 Mentor 确认。"
        ),
        "sample_stats": stats,
        "used_traces": len(used),
        "used_trace_ids": [r.get("id") for r in used],
        "skipped_traces": skipped_traces,
        "shared_note": shared_note,
        "converted_requests": len(serial_requests),
        "requests_with_missing_hash_ids": sum(
            1 for m in serial_meta if m.get("hash_ids_missing")
        ),
        "capacities": capacities,
        "results": results,
    }
    out = Path("results/weka_scale.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
