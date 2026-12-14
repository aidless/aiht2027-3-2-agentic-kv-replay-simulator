"""KV 缓存仿真器的单元测试，只用标准库 unittest。

跑法（在仓库根目录）：
    python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kv_cache_simulator import (  # noqa: E402
    ALL_STRATEGIES,
    KVCacheSimulator,
    Request,
    generate_synthetic_trace,
    load_trace,
    save_trace,
)


def make_request(session_id: str, turn_index: int, blocks: list[str]) -> Request:
    """测试里造一条请求的小帮手，块 id 自带归属前缀。"""
    return Request(session_id=session_id, turn_index=turn_index, prompt_blocks=tuple(blocks))


class TestSyntheticTrace(unittest.TestCase):
    """合成轨迹生成器的行为：确定性、前缀增长、轨迹存读往返。"""

    def test_same_seed_generates_same_trace(self) -> None:
        first = generate_synthetic_trace(session_count=3, turns_per_session=4, seed=7)
        second = generate_synthetic_trace(session_count=3, turns_per_session=4, seed=7)
        self.assertEqual(first, second)

    def test_prompt_grows_within_session(self) -> None:
        # 同一会话的 prompt 应随轮次变长（前缀累积，这是复用的来源）
        trace = generate_synthetic_trace(session_count=1, turns_per_session=3, seed=1)
        lengths = [len(req.prompt_blocks) for req in trace]
        self.assertTrue(all(b > a for a, b in zip(lengths, lengths[1:])))

    def test_previous_turn_blocks_are_prefix_of_next_turn(self) -> None:
        # 上一轮的块应原样出现在下一轮 prompt 里（对话历史不被改写）
        trace = generate_synthetic_trace(session_count=1, turns_per_session=2, seed=1)
        previous_blocks = set(trace[0].prompt_blocks)
        self.assertTrue(previous_blocks.issubset(set(trace[1].prompt_blocks)))

    def test_save_and_load_roundtrip(self) -> None:
        import tempfile

        trace = generate_synthetic_trace(session_count=2, turns_per_session=2, seed=3)
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "trace.jsonl"
            save_trace(trace, path)
            loaded = load_trace(path)
        self.assertEqual(trace, loaded)


class TestSimulatorAccounting(unittest.TestCase):
    """仿真器记账：命中+未命中=总数、容量0全未命中、容量足够时前缀全命中。"""

    def test_hits_plus_misses_equals_total(self) -> None:
        trace = generate_synthetic_trace(session_count=5, turns_per_session=4, seed=2)
        for strategy in ALL_STRATEGIES:
            with self.subTest(strategy=strategy):
                result = KVCacheSimulator(capacity_blocks=64, strategy=strategy).run(trace)
                self.assertEqual(result.hit_blocks + result.miss_blocks, result.total_blocks)
                self.assertGreaterEqual(result.hit_rate, 0.0)
                self.assertLessEqual(result.hit_rate, 1.0)
                self.assertLessEqual(result.final_cache_blocks, 64)

    def test_zero_capacity_means_all_miss(self) -> None:
        trace = [
            make_request("session-A", 0, ["shared:sys-0", "session-A:p-0"]),
            make_request("session-A", 1, ["shared:sys-0", "session-A:p-0", "session-A:t-0"]),
        ]
        result = KVCacheSimulator(capacity_blocks=0, strategy="lru").run(trace)
        self.assertEqual(result.hit_blocks, 0)
        self.assertEqual(result.final_cache_blocks, 0)

    def test_same_session_second_turn_all_hit_when_capacity_fits(self) -> None:
        # 容量装得下一整条 prompt 时，同一会话第二轮应全部命中缓存
        trace = [
            make_request("session-A", 0, ["shared:sys-0", "session-A:p-0"]),
            make_request("session-A", 1, ["shared:sys-0", "session-A:p-0"]),
        ]
        result = KVCacheSimulator(capacity_blocks=16, strategy="lru").run(trace)
        self.assertEqual(result.total_blocks, 4)
        self.assertEqual(result.hit_blocks, 2)  # 只有第二轮的 2 块命中

    def test_empty_trace_gives_zero_hit_rate(self) -> None:
        result = KVCacheSimulator(capacity_blocks=16, strategy="lru").run([])
        self.assertEqual(result.total_blocks, 0)
        self.assertEqual(result.hit_rate, 0.0)

    def test_unknown_strategy_rejected(self) -> None:
        with self.assertRaises(ValueError):
            KVCacheSimulator(capacity_blocks=16, strategy="random-choice")


class TestSessionAwareStrategy(unittest.TestCase):
    """session_aware 的核心假设：保护当前会话块，在交错会话下不弱于 LRU。"""

    def test_session_aware_not_worse_than_lru_on_interleaved_trace(self) -> None:
        trace = generate_synthetic_trace(
            session_count=10, turns_per_session=6, seed=2027, interleave=True
        )
        lru_result = KVCacheSimulator(capacity_blocks=128, strategy="lru").run(trace)
        session_result = KVCacheSimulator(capacity_blocks=128, strategy="session_aware").run(trace)
        self.assertGreaterEqual(session_result.hit_rate, lru_result.hit_rate)

    def test_bursty_revisit_scenario_session_aware_protects_current_session(self) -> None:
        # 手工场景：A 先跑一轮，B 插进来跑一轮长请求挤占缓存，A 再回来。
        # A 的长轮次里插入自己的新块时，session_aware 应优先逐出 B 的块，
        # 保住 A 的前缀，所以 A 回来时命中数不少于 LRU。
        trace = [
            make_request("session-A", 0, ["shared:sys-0", "session-A:p-0", "session-A:p-1"]),
            make_request(
                "session-B",
                0,
                ["shared:sys-0", "session-B:p-0", "session-B:p-1", "session-B:p-2"],
            ),
            make_request(
                "session-A",
                1,
                [
                    "shared:sys-0",
                    "session-A:p-0",
                    "session-A:p-1",
                    "session-A:t1-0",
                    "session-A:t1-1",
                    "session-A:t1-2",
                ],
            ),
        ]
        lru_result = KVCacheSimulator(capacity_blocks=6, strategy="lru").run(trace)
        session_result = KVCacheSimulator(capacity_blocks=6, strategy="session_aware").run(trace)
        self.assertGreaterEqual(session_result.hit_rate, lru_result.hit_rate)


if __name__ == "__main__":
    unittest.main()
