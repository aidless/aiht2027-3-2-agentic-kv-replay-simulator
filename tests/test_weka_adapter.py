"""公开 Weka 适配层（src/weka_adapter.py）的单元测试，只用标准库 unittest。

跑法（在仓库根目录）：
    python3 -m unittest discover -s tests -v

fixture 按公开镜像真实字段子集构造（id / block_size / hash_id_scope /
requests[]{t,type,in,out,hash_ids,input_types,stop}，字段名均取自 2026-12-16
头部样本实测，不额外编造）。subagent 在 042026 头部样本中未出现，
其 fixture 只用档案/task 规定的 type="subagent" 标记与可选 agent_id。
真实样本冒烟：默认找 /tmp/opencode/weka_head.jsonl（可用环境变量
WEKA_SAMPLE_PATH 覆盖），不存在则 skip 并写明取样命令。
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kv_cache_simulator import KVCacheSimulator, block_owner  # noqa: E402
from weka_adapter import (  # noqa: E402
    convert_weka_traces,
    parse_weka_jsonl,
    shared_hashes,
    write_sidecar_meta,
)

if os.environ.get("WEKA_SAMPLE_PATH"):
    SAMPLE_CANDIDATES = [Path(os.environ["WEKA_SAMPLE_PATH"])]
else:
    SAMPLE_CANDIDATES = [
        Path("/tmp/opencode/weka_head.jsonl"),
        Path(__file__).resolve().parent.parent / "data" / "weka_head.jsonl",
        Path(__file__).resolve().parent / "fixtures" / "weka_smoke_trace.jsonl",
    ]


def make_record(traj_id: str, requests: list[dict]) -> dict:
    return {
        "id": traj_id,
        "models": ["claude-opus-4-5-20251101"],
        "block_size": 64,
        "hash_id_scope": "local",
        "tool_tokens": 100,
        "system_tokens": 50,
        "requests": requests,
    }


def make_req(t, hash_ids, type_="n", stop=None, input_types=None, **extra):
    req = {
        "t": float(t),
        "type": type_,
        "model": "claude-opus-4-5-20251101",
        "in": len(hash_ids) * 64,
        "out": 10,
        "hash_ids": list(hash_ids),
        "input_types": list(input_types or ["text"]),
        "stop": stop,
    }
    req.update(extra)
    return req


class TestNamespaceIsolation(unittest.TestCase):
    """hash_id_scope=local：不同轨迹同号 hash 不得串扰成同一块。"""

    def test_same_hash_different_trajectories_namespaced_apart(self) -> None:
        # 999 只在后续轮出现（不在任一首请求），两轨迹同号必须各归各的命名空间
        records = [
            make_record("traceA", [make_req(0, [1, 2]), make_req(5, [1, 2, 999])]),
            make_record("traceB", [make_req(0, [3, 4]), make_req(5, [3, 4, 999])]),
        ]
        requests, _ = convert_weka_traces(records)
        self.assertIn("traceA:h999", requests[1].prompt_blocks)
        self.assertIn("traceB:h999", requests[3].prompt_blocks)
        self.assertEqual(block_owner("traceA:h999"), "traceA")
        self.assertEqual(block_owner("traceB:h999"), "traceB")

    def test_namespaced_blocks_do_not_hit_across_trajectories(self) -> None:
        # 大容量下若命名空间没加，B 的 999 会误命中 A 的缓存；加了则全程 0 命中。
        # 用「后续轮同号」构造（999 不在首请求），避免与 shared 判定规则冲突
        # （若 999 在两轨迹首请求同现，按 shared 规则合并是预期行为，见 TestSharedOwnership）。
        records = [
            make_record("traceA", [make_req(0, [1]), make_req(1, [999])]),
            make_record("traceB", [make_req(0, [2]), make_req(1, [999])]),
        ]
        requests, _ = convert_weka_traces(records)
        result = KVCacheSimulator(capacity_blocks=64, strategy="lru").run(requests)
        # 每轮 1 块、共 4 轮，会话内无重复块，跨轨迹 999 又被命名空间隔开 -> 0 命中
        self.assertEqual(result.hit_blocks, 0)


class TestSharedOwnership(unittest.TestCase):
    """同一 hash 出现在多个轨迹首请求 -> owner=shared，否则 owner=<traj_id>。"""

    def test_shared_only_when_in_first_requests_of_multiple_traces(self) -> None:
        records = [
            make_record("traceA", [make_req(0, [7, 8]), make_req(1, [7, 8, 42])]),
            make_record("traceB", [make_req(0, [7, 9]), make_req(1, [7, 9, 42])]),
        ]
        self.assertEqual(shared_hashes(records), {7})  # 42 只在后续轮同现，不算 shared
        requests, _ = convert_weka_traces(records)
        # 7 在两轨迹都是 shared（含后续轮，归属按全局 shared 集合统一输出）
        self.assertIn("shared:h7", requests[0].prompt_blocks)
        self.assertIn("shared:h7", requests[2].prompt_blocks)
        # 8/9 只在单轨迹首请求 -> 各自轨迹命名空间
        self.assertIn("traceA:h8", requests[0].prompt_blocks)
        self.assertIn("traceB:h9", requests[2].prompt_blocks)
        # 42 后续轮同号但未进首请求交集 -> 不合并，各归各轨迹
        self.assertIn("traceA:h42", requests[1].prompt_blocks)
        self.assertIn("traceB:h42", requests[3].prompt_blocks)


class TestSubagentBranch(unittest.TestCase):
    """type=subagent 生成独立 branch 会话，根会话与 branch 各自计 turn_index。"""

    def test_subagent_runs_become_independent_branches(self) -> None:
        record = make_record(
            "traceA",
            [
                make_req(0, [1]),
                make_req(2, [5], type_="subagent"),
                make_req(4, [5, 6], type_="subagent"),
                make_req(9, [1, 2]),
                make_req(12, [7], type_="subagent"),
            ],
        )
        requests, meta = convert_weka_traces([record])
        sessions = [(r.session_id, r.turn_index) for r in requests]
        self.assertEqual(
            sessions,
            [
                ("traceA", 0),
                ("traceA::sa:0", 0),
                ("traceA::sa:0", 1),
                ("traceA", 1),  # 根会话 turn 不被 subagent 顶替
                ("traceA::sa:1", 0),  # 根请求插入后的新一段 subagent 是新 branch
            ],
        )
        self.assertIsNone(meta[0]["branch_id"])
        self.assertEqual(meta[1]["branch_id"], "traceA::sa:0")
        self.assertEqual(meta[4]["branch_id"], "traceA::sa:1")
        self.assertEqual(meta[4]["wait_kind"], "subagent_join")

    def test_explicit_agent_id_groups_branch(self) -> None:
        record = make_record(
            "traceA",
            [
                make_req(0, [1]),
                make_req(1, [5], type_="subagent", agent_id="worker-9"),
                make_req(2, [5, 6], type_="subagent", agent_id="worker-9"),
            ],
        )
        requests, meta = convert_weka_traces([record])
        self.assertEqual(requests[1].session_id, "traceA::sa:worker-9")
        self.assertEqual(requests[2].session_id, "traceA::sa:worker-9")
        self.assertEqual((requests[1].turn_index, requests[2].turn_index), (0, 1))


class TestGapAndWaitKind(unittest.TestCase):
    """gap_s = 同会话相邻轮 t_s 之差（首轮 None）；wait_kind 按规则派生。"""

    def test_gap_and_wait_kind(self) -> None:
        record = make_record(
            "traceA",
            [
                make_req(0, [1]),
                make_req(10, [1, 2], stop=None, input_types=["tool_result"]),
                make_req(25, [1, 2, 3], stop="tool_use"),
                make_req(40, [1, 2, 3, 4]),
            ],
        )
        _, meta = convert_weka_traces([record])
        self.assertEqual([m["t_s"] for m in meta], [0.0, 10.0, 25.0, 40.0])
        self.assertEqual([m["gap_s"] for m in meta], [None, 10.0, 15.0, 15.0])
        self.assertEqual(meta[0]["wait_kind"], "none")
        self.assertEqual(meta[1]["wait_kind"], "tool_wait")  # 本轮 input_types 含 tool_result
        self.assertEqual(meta[2]["wait_kind"], "user_gap")  # 上一轮 stop 非 tool_use
        self.assertEqual(meta[3]["wait_kind"], "tool_wait")  # 上一轮 stop == tool_use

    def test_subagent_gap_uses_branch_own_sequence_and_absolute_t(self) -> None:
        record = make_record(
            "traceA",
            [
                make_req(0, [1]),
                make_req(3, [5], type_="subagent"),
                make_req(8, [5, 6], type_="subagent"),
            ],
        )
        _, meta = convert_weka_traces([record])
        self.assertEqual(meta[1]["gap_s"], None)
        self.assertEqual(meta[2]["gap_s"], 5.0)
        # t 已是相对轨迹起点的绝对秒数，subagent 不套用根会话偏移
        self.assertEqual(meta[1]["t_s"], 3.0)


class TestParseTruncatedHead(unittest.TestCase):
    """Range 头部末行截断丢弃并计数；中间行损坏必须报错，不静默吞。"""

    def test_truncated_last_line_discarded_and_counted(self) -> None:
        good = json.dumps(make_record("traceA", [make_req(0, [1])]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "head.jsonl"
            path.write_text(good + "\n" + good.replace("traceA", "traceB") + "\n" + '{"id":"traceC","req', encoding="utf-8")
            records, stats = parse_weka_jsonl(path)
            self.assertEqual(len(records), 2)
            self.assertEqual(stats["truncated_lines_discarded"], 1)
            self.assertEqual(stats["parsed_records"], 2)
            # 旁路元数据同序可落盘
            _, meta = convert_weka_traces(records)
            out = write_sidecar_meta(meta, Path(tmp) / "meta.jsonl")
            lines = out.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[0])["traj_id"], "traceA")

    def test_corrupt_middle_line_raises(self) -> None:
        good = json.dumps(make_record("traceA", [make_req(0, [1])]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            path.write_text(good + "\n" + '{"id": broken' + "\n" + good + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                parse_weka_jsonl(path)

    def test_bad_hash_type_rejected(self) -> None:
        record = make_record("traceA", [make_req(0, [1, "oops"])])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            convert_weka_traces([record])


class TestRealHeadSampleSmoke(unittest.TestCase):
    """真实头部样本冒烟：文件不存在时 skip（取样命令见模块 docstring）。"""

    def test_real_head_sample_smoke(self) -> None:
        sample = next((p for p in SAMPLE_CANDIDATES if p is not None and p.exists()), None)
        if sample is None:
            self.skipTest(
                "真实头部样本不存在（已查 WEKA_SAMPLE_PATH、/tmp/opencode/weka_head.jsonl、"
                "data/weka_head.jsonl），跳过冒烟；取样: curl -r 0-4000000 -L -o "
                "/tmp/opencode/weka_head.jsonl https://huggingface.co/datasets/"
                "semianalysisai/cc-traces-weka-042026/resolve/main/traces.jsonl"
            )
        records, stats = parse_weka_jsonl(sample)
        self.assertGreaterEqual(len(records), 1)
        self.assertGreaterEqual(stats["total_requests"], 1)
        requests, meta = convert_weka_traces(records)
        self.assertEqual(len(requests), len(meta))
        self.assertGreater(len(requests), 0)
        for req in requests:
            for block in req.prompt_blocks[:5]:
                self.assertTrue(block_owner(block))  # 每个块都带合法归属前缀
        result = KVCacheSimulator(capacity_blocks=512, strategy="lru").run(requests)
        self.assertEqual(result.hit_blocks + result.miss_blocks, result.total_blocks)
        self.assertGreater(result.total_blocks, 0)


class TestMissingHashIds(unittest.TestCase):
    """hash_ids=None 按空块请求处理并在元数据标记，不整轨迹丢弃。"""

    def test_none_hash_ids_becomes_empty_request_with_flag(self):
        from weka_adapter import convert_weka_trace

        record = {
            "id": "trace-x",
            "block_size": 64,
            "requests": [
                {"t": 0.0, "type": "n", "hash_ids": [1, 2]},
                {"t": 1.0, "type": "n", "hash_ids": None},
                {"t": 2.0, "type": "n", "hash_ids": [2, 3]},
            ],
        }
        requests, meta = convert_weka_trace(record)
        self.assertEqual(len(requests), 3)
        self.assertEqual(requests[1].prompt_blocks, ())
        self.assertEqual(
            [m["hash_ids_missing"] for m in meta], [False, True, False]
        )
        # 轮次计数仍按请求序推进（空块请求占一个 turn_index）
        self.assertEqual([r.turn_index for r in requests], [0, 1, 2])

    def test_shared_hashes_tolerates_none_first_request(self):
        from weka_adapter import shared_hashes

        records = [
            {"id": "a", "requests": [{"hash_ids": None}, {"hash_ids": [9]}]},
            {"id": "b", "requests": [{"hash_ids": [9]}]},
        ]
        # 首请求同现判定：a 的首请求无块，不应崩溃也不应误判 shared
        self.assertEqual(shared_hashes(records), set())


class TestInterleaveByRelativeTime(unittest.TestCase):
    """多轨迹相对时间交错：同 t 稳定、缺 t 排尾、长度不一致拒绝。"""

    def _make(self, t_values):
        from kv_cache_simulator import Request

        requests = [
            Request(session_id=f"s{i}", turn_index=0, prompt_blocks=(f"s{i}:b0",))
            for i in range(len(t_values))
        ]
        meta = [{"t_s": t} for t in t_values]
        return requests, meta

    def test_orders_by_t_and_missing_last(self):
        from weka_adapter import interleave_by_relative_time

        requests, meta = self._make([5.0, 0.0, None, 3.0])
        ordered_req, ordered_meta = interleave_by_relative_time(requests, meta)
        self.assertEqual(
            [r.session_id for r in ordered_req], ["s1", "s3", "s0", "s2"]
        )
        self.assertEqual(
            [m["t_s"] for m in ordered_meta], [0.0, 3.0, 5.0, None]
        )

    def test_same_t_keeps_original_order(self):
        from weka_adapter import interleave_by_relative_time

        requests, meta = self._make([2.0, 2.0, 1.0])
        ordered_req, _ordered_meta = interleave_by_relative_time(requests, meta)
        self.assertEqual(
            [r.session_id for r in ordered_req], ["s2", "s0", "s1"]
        )

    def test_length_mismatch_raises(self):
        from weka_adapter import interleave_by_relative_time

        requests, meta = self._make([1.0, 2.0])
        with self.assertRaises(ValueError):
            interleave_by_relative_time(requests, meta[:1])


if __name__ == "__main__":
    unittest.main()
