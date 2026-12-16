"""公开 Weka 镜像头部子集 demo：转换 + 四策略命中率，结果存 results/weka_demo.json。

用法（在仓库根目录执行）：
    python3 scripts/run_weka_demo.py
    python3 scripts/run_weka_demo.py --sample /tmp/opencode/weka_head.jsonl --capacities 512 1024

取样方式（不在本脚本内自动下载，样本文件不进仓）：
    先查 https://huggingface.co/api/datasets/semianalysisai/cc-traces-weka-042026/tree/main
    确认 traces.jsonl，再 Range 只取头部：
    curl -r 0-4000000 -L -o /tmp/opencode/weka_head.jsonl \\
      https://huggingface.co/datasets/semianalysisai/cc-traces-weka-042026/resolve/main/traces.jsonl

本脚本默认读 /tmp/opencode/weka_head.jsonl，把来源 URL / 字节范围 / 解析条数
写到 data/weka_sample_meta.json（不写大 jsonl），把转换后旁路元数据写到
results/weka_demo_meta.jsonl，把命中率写到 results/weka_demo.json。

明确标注：这是头部子集（Range 头部字节），不是全量 739 traces。
公开镜像能否算赛事正式输入，仍待 Mentor 确认（见 RESEARCH.md）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from kv_cache_simulator import ALL_STRATEGIES, KVCacheSimulator  # noqa: E402
from weka_adapter import convert_weka_traces, parse_weka_jsonl, write_sidecar_meta  # noqa: E402

DEFAULT_SAMPLE = Path("/tmp/opencode/weka_head.jsonl")
DEFAULT_SOURCE_URL = (
    "https://huggingface.co/datasets/semianalysisai/cc-traces-weka-042026/resolve/main/traces.jsonl"
)
DEFAULT_TREE_API_URL = (
    "https://huggingface.co/api/datasets/semianalysisai/cc-traces-weka-042026/tree/main"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="公开 Weka 镜像头部子集四策略 demo")
    parser.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE,
                        help=f"Weka 头部样本 JSONL 路径（默认 {DEFAULT_SAMPLE}，文件不进仓）")
    parser.add_argument("--capacities", type=int, nargs="+", default=[512, 1024],
                        help="缓存容量档（块数），默认 512 1024")
    parser.add_argument("--source-url", default=DEFAULT_SOURCE_URL, help="样本来源 resolve URL（写进元数据）")
    parser.add_argument("--byte-range", default="0-4000000", help="Range 请求字节范围（写进元数据，如 0-4000000）")
    parser.add_argument("--meta-out", type=Path, default=REPO_ROOT / "data" / "weka_sample_meta.json",
                        help="样本来源元数据输出路径（默认 data/weka_sample_meta.json）")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "weka_demo.json",
                        help="demo 结果输出路径（默认 results/weka_demo.json）")
    parser.add_argument("--sidecar-out", type=Path, default=REPO_ROOT / "results" / "weka_demo_meta.jsonl",
                        help="旁路元数据 JSONL 输出路径（默认 results/weka_demo_meta.jsonl）")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.sample.exists():
        print(
            f"样本文件不存在: {args.sample}\n"
            "先按脚本头部注释用 curl Range 取头部样本（约 2-4MB）到该路径，再重跑；"
            "或用 --sample 指定已取样文件。适配器行为可先用单元测试 fixture 覆盖:\n"
            "    python3 -m unittest discover -s tests -v",
            file=sys.stderr,
        )
        raise SystemExit(2)

    records, stats = parse_weka_jsonl(args.sample)
    requests, meta_rows = convert_weka_traces(records)

    sample_meta = {
        "source_url": args.source_url,
        "tree_api_url": DEFAULT_TREE_API_URL,
        "byte_range": args.byte_range,
        "fetched_at": "2026-12-16",
        "sample_path": str(args.sample),
        "sample_file_bytes": stats["file_bytes"],
        "nonempty_lines": stats["nonempty_lines"],
        "parsed_traces": stats["parsed_records"],
        "truncated_lines_discarded": stats["truncated_lines_discarded"],
        "total_requests_raw": stats["total_requests"],
        "converted_requests": len(requests),
        "note": (
            "Range 头部子集样本，放在仓外 (/tmp)，不提交大 jsonl 进仓；"
            "末行截断残片已丢弃并计数，见 truncated_lines_discarded。"
        ),
    }
    args.meta_out.parent.mkdir(parents=True, exist_ok=True)
    args.meta_out.write_text(json.dumps(sample_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    write_sidecar_meta(meta_rows, args.sidecar_out)

    total_blocks = sum(len(set(req.prompt_blocks)) for req in requests)
    print(f"样本: {args.sample} ({stats['file_bytes']} 字节, Range {args.byte_range})")
    print(f"解析完整轨迹: {stats['parsed_records']} 条, 截断丢弃: {stats['truncated_lines_discarded']} 行, "
          f"转换请求: {len(requests)} 轮, 每轮去重后总块数: {total_blocks}")
    print("注意: 头部子集，非全量 739 traces。公开镜像是否算正式输入仍待 Mentor 确认。")
    print()

    results = []
    header = f"{'capacity':>8}  {'strategy':<15} {'hit_rate':>9} {'hits':>8} {'misses':>8} {'evictions':>10}"
    print(header)
    print("-" * len(header))
    for capacity in args.capacities:
        for strategy in ALL_STRATEGIES:
            result = KVCacheSimulator(capacity_blocks=capacity, strategy=strategy).run(requests)
            print(
                f"{result.capacity_blocks:>8}  {result.strategy:<15} "
                f"{result.hit_rate:>9.4f} {result.hit_blocks:>8} "
                f"{result.miss_blocks:>8} {result.evictions:>10}"
            )
            results.append(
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

    payload = {
        "label": "头部子集，非全量 739 traces",
        "scope_note": (
            "Range 头部样本 (0-4000000 字节) 解析出的完整轨迹子集，不是全量 739 traces；"
            "轨迹顺序为文件顺序，未做全量统计。公开镜像能否算赛事正式输入仍待 Mentor 确认。"
        ),
        "sample_meta": sample_meta,
        "converted_requests": len(requests),
        "total_blocks_dedup_per_turn": total_blocks,
        "trace_ids": [r.get("id") for r in records],
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n来源元数据已存到 {args.meta_out}")
    print(f"旁路元数据已存到 {args.sidecar_out}")
    print(f"结果已存到 {args.out}")


if __name__ == "__main__":
    main()
