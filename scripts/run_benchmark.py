"""跑合成轨迹基准：三种容量下对比四种逐出策略的命中率，结果打到终端并存盘。

用法（在仓库根目录执行）：
    python3 scripts/run_benchmark.py
    python3 scripts/run_benchmark.py --sessions 40 --turns 10 --seed 7

说明：这里的轨迹是本仓生成的合成轨迹，不是赛事的真实 AgentX Weka 轨迹。
真实轨迹接入方式见 RESEARCH.md，接入后把 --trace 指向轨迹文件即可，
生成器那一段不会再被调用。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from kv_cache_simulator import (  # noqa: E402
    ALL_STRATEGIES,
    KVCacheSimulator,
    generate_synthetic_trace,
    load_trace,
    save_trace,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Agentic KV 缓存仿真基准")
    parser.add_argument("--sessions", type=int, default=20, help="合成会话数（默认 20）")
    parser.add_argument("--turns", type=int, default=8, help="每会话轮数（默认 8）")
    parser.add_argument("--seed", type=int, default=2027, help="合成轨迹随机种子（默认 2027）")
    parser.add_argument(
        "--capacities",
        type=int,
        nargs="+",
        default=[128, 256, 512],
        help="要测的缓存容量（块数），默认 128 256 512",
    )
    parser.add_argument(
        "--trace",
        type=Path,
        default=None,
        help="给定时回放这份 JSONL 轨迹文件，不再生成合成轨迹",
    )
    parser.add_argument(
        "--no-interleave",
        action="store_true",
        help="合成轨迹改用串行排列（默认交错排列）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.trace is not None:
        trace = load_trace(args.trace)
        trace_source = f"文件 {args.trace}（{len(trace)} 轮）"
    else:
        trace = generate_synthetic_trace(
            session_count=args.sessions,
            turns_per_session=args.turns,
            seed=args.seed,
            interleave=not args.no_interleave,
        )
        trace_source = (
            f"合成轨迹 sessions={args.sessions} turns={args.turns} "
            f"seed={args.seed} interleave={not args.no_interleave}（{len(trace)} 轮）"
        )

    total_unique_blocks = sum(len(set(req.prompt_blocks)) for req in trace)
    print(f"轨迹来源: {trace_source}")
    print(f"总 prompt 块数(每轮去重后): {total_unique_blocks}")
    print()
    header = f"{'capacity':>8}  {'strategy':<15} {'hit_rate':>9} {'hits':>8} {'misses':>8} {'evictions':>10}"
    print(header)
    print("-" * len(header))

    all_results = []
    for capacity in args.capacities:
        for strategy in ALL_STRATEGIES:
            simulator = KVCacheSimulator(capacity_blocks=capacity, strategy=strategy)
            result = simulator.run(trace)
            print(
                f"{result.capacity_blocks:>8}  {result.strategy:<15} "
                f"{result.hit_rate:>9.4f} {result.hit_blocks:>8} "
                f"{result.miss_blocks:>8} {result.evictions:>10}"
            )
            all_results.append(
                {
                    "capacity_blocks": capacity,
                    "strategy": strategy,
                    "hit_rate": round(result.hit_rate, 6),
                    "hit_blocks": result.hit_blocks,
                    "miss_blocks": result.miss_blocks,
                    "evictions": result.evictions,
                    "total_blocks": result.total_blocks,
                }
            )

    # 结果存盘：这次跑的全部数字，保证别人能复跑出同一张表
    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    output_path = results_dir / "benchmark.json"
    output_path.write_text(
        json.dumps(
            {"trace_source": trace_source, "results": all_results},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\n结果已存到 {output_path}")

    # 合成轨迹顺手存一份在 data/ 下，方便以后拿同一份轨迹反复回放
    if args.trace is None:
        trace_path = REPO_ROOT / "data" / "synthetic_trace.jsonl"
        trace_path.parent.mkdir(exist_ok=True)
        save_trace(trace, trace_path)
        print(f"合成轨迹已存到 {trace_path}")


if __name__ == "__main__":
    main()
