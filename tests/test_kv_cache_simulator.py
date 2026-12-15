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

    def test_load_trace_rejects_bad_types_and_generator_rejects_bad_counts(self) -> None:
        # 轨迹文件是外部输入，类型不对要在读入时就报错，不能静默截断或按字符拆块
        import tempfile

        bad_records = {
            "numeric block": '{"session_id":"s","turn_index":0,"prompt_blocks":[123]}',
            "float turn index": '{"session_id":"s","turn_index":1.9,"prompt_blocks":["shared:x"]}',
            "string blocks": '{"session_id":"s","turn_index":0,"prompt_blocks":"shared:x"}',
            "empty owner": '{"session_id":"s","turn_index":0,"prompt_blocks":[":x"]}',
            "empty block name": '{"session_id":"s","turn_index":0,"prompt_blocks":["shared:"]}',
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            for case_name, line in bad_records.items():
                with self.subTest(case=case_name):
                    path = Path(tmp_dir) / "bad.jsonl"
                    path.write_text(line + "\n", encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_trace(path)

        with self.assertRaises(ValueError):
            generate_synthetic_trace(session_count=-1)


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

    def test_fifo_evicts_oldest_inserted_even_if_recently_used(self) -> None:
        # A 最先插入、后来又用过一次：FIFO 仍按插入顺序逐出 A，
        # LRU 则逐出最久没用的 B，所以最后 A 的命中数应比 FIFO 少 1
        trace = [
            make_request("session-A", 0, ["session-A:a"]),
            make_request("session-B", 0, ["session-B:b"]),
            make_request("session-C", 0, ["session-C:c"]),
            make_request("session-A", 1, ["session-A:a"]),
            make_request("session-D", 0, ["session-D:d"]),
            make_request("session-A", 2, ["session-A:a"]),
            make_request("session-B", 1, ["session-B:b"]),
        ]
        fifo_result = KVCacheSimulator(capacity_blocks=3, strategy="fifo").run(trace)
        lru_result = KVCacheSimulator(capacity_blocks=3, strategy="lru").run(trace)
        self.assertEqual(fifo_result.hit_blocks, 1)
        self.assertEqual(lru_result.hit_blocks, 2)

    def test_lfu_protects_frequently_used_block_even_if_old(self) -> None:
        # A 用过 3 次但最久没访问：LFU 保住 A、逐出用得少的 B，
        # LRU 则先逐出 A，所以 A 最后回来时 LFU 应多命中 1 次
        trace = [
            make_request("session-A", 0, ["session-A:a"]),
            make_request("session-A", 1, ["session-A:a"]),
            make_request("session-A", 2, ["session-A:a"]),
            make_request("session-B", 0, ["session-B:b"]),
            make_request("session-C", 0, ["session-C:c"]),
            make_request("session-D", 0, ["session-D:d"]),
            make_request("session-A", 3, ["session-A:a"]),
        ]
        lfu_result = KVCacheSimulator(capacity_blocks=3, strategy="lfu").run(trace)
        lru_result = KVCacheSimulator(capacity_blocks=3, strategy="lru").run(trace)
        self.assertEqual(lfu_result.hit_blocks, 3)
        self.assertEqual(lru_result.hit_blocks, 2)


class TestSessionAwareStrategy(unittest.TestCase):
    """session_aware 的核心假设：保护当前会话块，在交错会话下不弱于 LRU。"""

    def test_session_aware_not_worse_than_lru_on_interleaved_trace(self) -> None:
        trace = generate_synthetic_trace(
            session_count=10, turns_per_session=6, seed=2027, interleave=True
        )
        lru_result = KVCacheSimulator(capacity_blocks=128, strategy="lru").run(trace)
        session_result = KVCacheSimulator(capacity_blocks=128, strategy="session_aware").run(trace)
        self.assertGreaterEqual(session_result.hit_rate, lru_result.hit_rate)

    def test_session_aware_protects_current_session_block_not_in_prompt(self) -> None:
        # 判别场景：A 有一块缓存不在它当前轮 prompt 里（分支/上下文切换时会出现）。
        # B 先把缓存占满并刷新访问时间，A 回来插入新块时：
        # LRU 先逐出最久没用的 A 块，session_aware 则保护当前会话、改逐 B 的块。
        # A 再回来用那块时，session_aware 应比 LRU 多命中 1 次。
        # 这条断言带严格大于号，策略退化成 LRU 时本测试会红。
        trace = [
            make_request("session-A", 0, ["session-A:old"]),
            make_request("session-B", 0, ["session-B:b1"]),
            make_request("session-B", 1, ["session-B:b1", "session-B:b2"]),
            make_request("session-A", 1, ["session-A:new1", "session-A:new2"]),
            make_request("session-A", 2, ["session-A:old"]),
        ]
        lru_result = KVCacheSimulator(capacity_blocks=3, strategy="lru").run(trace)
        session_result = KVCacheSimulator(capacity_blocks=3, strategy="session_aware").run(trace)
        self.assertEqual(lru_result.hit_blocks, 1)
        self.assertEqual(session_result.hit_blocks, 2)
        self.assertGreater(session_result.hit_blocks, lru_result.hit_blocks)


if __name__ == "__main__":
    unittest.main()
