#!/usr/bin/env python3
"""公开 Weka 镜像全量文件序流式评测（739 traces 量级，内存恒定）。

两遍文件扫描：
1) 首遍只收每条轨迹首请求的 hash 集合，算跨轨迹 shared 集合（与适配层同口径）；
2) 每策略一遍：逐行解析→逐轨迹转换（失败轨迹登记跳过）→生成器喂仿真器。
全程不把全部轨迹载入内存；顺序为文件顺序（串行），不做跨轨迹时间交错
（交错在 77 轨迹头部子集上另行评测）。结果写 results/weka_full.json
（全量文件由仓外样本路径给定，不进 git）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kv_cache_simulator import ALL_STRATEGIES, KVCacheSimulator  # noqa: E402
from weka_adapter import convert_weka_trace  # noqa: E402


def _iter_records(path: Path, counters: dict):
    """逐行产出完整 JSON 记录；坏行计数跳过（全量文件末行应完整，坏行须曝光）。"""
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                counters["bad_lines"] = counters.get("bad_lines", 0) + 1
                continue
            if isinstance(record, dict):
                counters["parsed_records"] = counters.get("parsed_records", 0) + 1
                yield record


def _first_hashes(record: dict) -> set[int]:
    requests = record.get("requests") or []
    if not requests:
        return set()
    raw = requests[0].get("hash_ids") or []
    return {h for h in raw if isinstance(h, int) and not isinstance(h, bool)}


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample", default="/tmp/opencode/weka_full/traces.jsonl",
        help="全量 traces.jsonl 路径（仓外，不进 git）",
    )
    parser.add_argument("--capacity", type=int, default=8192)
    parser.add_argument("--stride", type=int, default=1,
                        help="确定性抽样步长：每 stride 条轨迹取 1 条（1=全量）")
    parser.add_argument("--strategies", default="",
                        help="逗号分隔策略子集，缺省全部四策略")
    args = parser.parse_args()

    sample = Path(args.sample)
    if not sample.exists():
        print(f"样本不存在: {sample}", file=sys.stderr)
        return 2

    started_all = time.perf_counter()
    file_sha = _sha256_of(sample)
    file_bytes = sample.stat().st_size

    # 首遍：shared 集合（首请求同现口径，与 weka_adapter.shared_hashes 一致）
    counters: dict = {}
    seen_in: dict[int, set[str]] = {}
    for idx, record in enumerate(_iter_records(sample, counters)):
        if idx % args.stride != 0:
            continue
        traj_id = record.get("id")
        if not isinstance(traj_id, str) or not traj_id:
            continue
        for h in _first_hashes(record):
            seen_in.setdefault(h, set()).add(traj_id)
    shared = {h for h, ids in seen_in.items() if len(ids) >= 2}
    first_pass_stats = dict(counters)

    strategies = (
        [s.strip() for s in args.strategies.split(",") if s.strip()]
        if args.strategies
        else list(ALL_STRATEGIES)
    )
    results = []
    for strategy in strategies:
        counters = {}
        traces_skipped: list[dict] = []
        counters_state = {"converted_requests": 0, "missing_hash_requests": 0}

        def request_stream():
            for idx, record in enumerate(_iter_records(sample, counters)):
                if idx % args.stride != 0:
                    continue
                try:
                    reqs, meta = convert_weka_trace(record, shared=shared)
                except (TypeError, ValueError) as error:
                    traces_skipped.append(
                        {"id": record.get("id"), "reason": str(error)[:200]}
                    )
                    continue
                counters_state["converted_requests"] += len(reqs)
                counters_state["missing_hash_requests"] += sum(
                    1 for m in meta if m.get("hash_ids_missing")
                )
                yield from reqs

        started = time.perf_counter()
        result = KVCacheSimulator(
            capacity_blocks=args.capacity, strategy=strategy
        ).run(request_stream())
        elapsed = time.perf_counter() - started
        row = {
            "strategy": strategy,
            "capacity_blocks": args.capacity,
            "hit_rate": result.hit_rate,
            "hit_blocks": result.hit_blocks,
            "miss_blocks": result.miss_blocks,
            "evictions": result.evictions,
            "total_blocks": result.total_blocks,
            "elapsed_s": round(elapsed, 3),
            "converted_requests": counters_state["converted_requests"],
            "missing_hash_requests": counters_state["missing_hash_requests"],
            "parsed_records": counters.get("parsed_records", 0),
            "bad_lines": counters.get("bad_lines", 0),
            "skipped_traces": traces_skipped,
        }
        results.append(row)
        print(
            f"{strategy} cap={args.capacity} hit={result.hit_rate:.4f} "
            f"evict={result.evictions} req={counters_state['converted_requests']} "
            f"skipped={len(traces_skipped)} ({elapsed:.1f}s)",
            flush=True,
        )

    payload = {
        "label": "公开镜像全量文件序流式评测（非赛事正式输入，待 Mentor 确认口径）",
        "scope_note": (
            "串行文件顺序、无跨轨迹时间交错；逐行流式解析内存恒定；"
            "shared 由首请求同现判定；hash_ids=None 按空块请求并计数（语义假设见适配层）。"
        ),
        "source": {
            "path": str(sample),
            "file_bytes": file_bytes,
            "sha256": file_sha,
            "first_pass_stats": first_pass_stats,
            "shared_hashes_count": len(shared),
        },
        "capacity_blocks": args.capacity,
        "stride": args.stride,
        "strategies_run": strategies,
        "subsample_note": (
            "stride>1 时为确定性抽样子集（每 stride 条取 1 条，序号从 0 起），"
            "非全量；全量四策略串行预估数小时，故抽样评测并放大到全文件口径。"
            if args.stride > 1 else "全量。"
        ),
        "results": results,
        "total_elapsed_s": round(time.perf_counter() - started_all, 3),
    }
    out = Path("results/weka_full.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
