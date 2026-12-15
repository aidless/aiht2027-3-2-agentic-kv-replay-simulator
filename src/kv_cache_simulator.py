"""Agentic 负载 KV 缓存离线仿真器（对应 AIHT2027 课题 3.2 立项原型）。

只用 Python 标准库，不依赖 GPU、不依赖第三方包，目标是在普通笔记本上
先把「多轮 Agent 会话的 KV 块复用值多少、四种逐出策略差多少」量出来。

块粒度抽象（原型阶段的明确假设）：
1. 一次请求由一串 KV 块组成，块序即 prompt 的先后。
2. 块命中缓存 = 这块不用重新计算；未命中 = 要在本次请求里重算。
3. 块 id 的冒号前缀表示归属，形如 "shared:sys-0"（共享前缀）或
   "session-3:turn-2-block-1"（归属该会话）。真实轨迹接入时，适配层
   需要把真实块哈希和「归属会话」一起写入轨迹文件，见 RESEARCH.md。
4. 当前请求正在用的块不参与逐出（请求处理期间它们必须在显存里）。
   当前请求块比缓存容量还大时，装不下的新块直接不入缓存。
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

ALL_STRATEGIES = ("lru", "fifo", "lfu", "session_aware")
SHARED_OWNER = "shared"


@dataclass(frozen=True)
class Request:
    """一次多轮会话中的一轮请求（一条可回放的轨迹记录）。"""

    session_id: str
    turn_index: int
    prompt_blocks: tuple[str, ...]


@dataclass
class SimulationResult:
    """一次仿真跑完的汇总指标。hit_rate = 命中块数 / 全部 prompt 块数。"""

    strategy: str
    capacity_blocks: int
    total_blocks: int
    hit_blocks: int
    miss_blocks: int
    evictions: int
    final_cache_blocks: int

    @property
    def hit_rate(self) -> float:
        """总块数是 0 时（空轨迹）命中率记为 0，不除零。"""
        if self.total_blocks == 0:
            return 0.0
        return self.hit_blocks / self.total_blocks


@dataclass
class BlockMeta:
    """缓存里每一块的记账信息，逐出决策只看这里的东西。"""

    owner_session_id: str
    inserted_at: int
    last_access_at: int
    access_count: int


def block_owner(block_id: str) -> str:
    """从块 id 里取出归属（冒号前缀），格式不对直接抛错。

    合法块 id 必须同时有归属和块名，例如 'shared:sys-0' 或 'session-1:xxx'；
    空归属（':x'）和空块名（'shared:'）都算轨迹格式错误。
    """
    if not isinstance(block_id, str) or ":" not in block_id:
        raise ValueError(
            f"块 id 必须带归属前缀，形如 'shared:sys-0' 或 'session-1:xxx'，实际得到: {block_id!r}"
        )
    owner, block_name = block_id.split(":", 1)
    if not owner or not block_name:
        raise ValueError(f"块 id 的归属和块名都不能为空，实际得到: {block_id!r}")
    return owner


def generate_synthetic_trace(
    session_count: int = 20,
    turns_per_session: int = 8,
    shared_prefix_blocks: int = 16,
    session_prefix_blocks: int = 8,
    new_blocks_per_turn: int = 6,
    seed: int = 2027,
    interleave: bool = True,
) -> list[Request]:
    """生成确定性的合成多轮会话轨迹（没有真实轨迹时的替代品）。

    构造方式贴近真实 Agent 对话的增长形态：
    - 每轮 prompt = 共享系统前缀 + 本会话前缀 + 前面所有轮的新块 + 本轮新块；
    - 所以同一会话越往后，prompt 越长、可复用的前缀块越多；
    - 每轮新块数在基准值上下浮动 2，用种子随机，保证同一种子两次生成完全一致。

    interleave=True 时按轮次轮询各会话（多会话并发的真实形态）；
    False 时一个会话跑完再跑下一个（串行形态），用来对照策略差异。
    """
    if (
        session_count < 0
        or turns_per_session < 0
        or shared_prefix_blocks < 0
        or session_prefix_blocks < 0
        or new_blocks_per_turn < 1
    ):
        raise ValueError(
            "轨迹生成参数不能为负，且每轮新块至少要 1 块，实际得到: "
            f"session_count={session_count}, turns_per_session={turns_per_session}, "
            f"shared_prefix_blocks={shared_prefix_blocks}, "
            f"session_prefix_blocks={session_prefix_blocks}, "
            f"new_blocks_per_turn={new_blocks_per_turn}"
        )

    rng = random.Random(seed)

    per_session_requests: list[list[Request]] = []
    for session_no in range(session_count):
        session_id = f"session-{session_no}"
        shared_blocks = [f"shared:sys-{i}" for i in range(shared_prefix_blocks)]
        session_prefix = [f"{session_id}:prefix-{i}" for i in range(session_prefix_blocks)]

        accumulated_blocks: list[str] = []
        this_session_requests: list[Request] = []
        for turn_index in range(turns_per_session):
            new_block_count = max(1, new_blocks_per_turn + rng.randint(-2, 2))
            new_blocks = [
                f"{session_id}:turn-{turn_index}-block-{j}" for j in range(new_block_count)
            ]
            prompt = shared_blocks + session_prefix + accumulated_blocks + new_blocks
            this_session_requests.append(
                Request(session_id=session_id, turn_index=turn_index, prompt_blocks=tuple(prompt))
            )
            accumulated_blocks.extend(new_blocks)
        per_session_requests.append(this_session_requests)

    if not interleave:
        # 串行形态：会话挨个跑完
        return [req for session_reqs in per_session_requests for req in session_reqs]

    # 交错形态：第 t 轮依次放每个会话的第 t 轮请求
    interleaved: list[Request] = []
    for turn_index in range(turns_per_session):
        for session_reqs in per_session_requests:
            interleaved.append(session_reqs[turn_index])
    return interleaved


def save_trace(trace: list[Request], path: Path) -> None:
    """一行一条请求写成 JSONL，真实轨迹以后按同样格式喂进来即可回放。"""
    with Path(path).open("w", encoding="utf-8") as out:
        for req in trace:
            out.write(
                json.dumps(
                    {
                        "session_id": req.session_id,
                        "turn_index": req.turn_index,
                        "prompt_blocks": list(req.prompt_blocks),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def load_trace(path: Path) -> list[Request]:
    """读回放轨迹文件，逐行校验字段，格式不对时报错里带行号方便定位。"""
    trace: list[Request] = []
    with Path(path).open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"第 {line_no} 行必须是 JSON 对象，实际得到: {record!r}")
            required_fields = ["session_id", "turn_index", "prompt_blocks"]
            missing = [name for name in required_fields if name not in record]
            if missing:
                raise ValueError(f"第 {line_no} 行缺字段 {missing}，需要 {required_fields}")

            session_id = record["session_id"]
            turn_index = record["turn_index"]
            raw_blocks = record["prompt_blocks"]
            if not isinstance(session_id, str) or not session_id:
                raise ValueError(
                    f"第 {line_no} 行 session_id 必须是非空字符串，实际得到: {session_id!r}"
                )
            if type(turn_index) is not int:
                raise ValueError(f"第 {line_no} 行 turn_index 必须是整数，实际得到: {turn_index!r}")
            if not isinstance(raw_blocks, list):
                raise ValueError(
                    f"第 {line_no} 行 prompt_blocks 必须是列表，实际得到: {raw_blocks!r}"
                )

            blocks = tuple(raw_blocks)
            for block_id in blocks:
                try:
                    block_owner(block_id)  # 顺带校验块 id 格式，不合法在这里就抛错
                except ValueError as error:
                    raise ValueError(f"第 {line_no} 行块格式不对: {error}") from error
            trace.append(
                Request(session_id=session_id, turn_index=turn_index, prompt_blocks=blocks)
            )
    return trace


class KVCacheSimulator:
    """按块粒度模拟一个 KV 缓存，逐出策略可选 lru / fifo / lfu / session_aware。

    session_aware 是本课题要验证的假设策略：逐出时优先动「不属于当前会话、
    又不是共享前缀」的块，保护当前会话和共享块。
    """

    def __init__(self, capacity_blocks: int, strategy: str = "lru") -> None:
        if strategy not in ALL_STRATEGIES:
            raise ValueError(f"未知策略 {strategy!r}，可选: {ALL_STRATEGIES}")
        if capacity_blocks < 0:
            raise ValueError(f"容量块数不能为负，实际得到: {capacity_blocks}")
        self.capacity_blocks = capacity_blocks
        self.strategy = strategy
        self.cache: dict[str, BlockMeta] = {}
        self.clock = 0

    def run(self, trace: list[Request]) -> SimulationResult:
        """按轨迹顺序逐轮处理，返回汇总指标。"""
        total_blocks = 0
        hit_blocks = 0
        evictions = 0

        for req in trace:
            # 同一轮里重复出现的块只算一次访问（轨迹生成器保证不重复，
            # 这里去重是给真实轨迹的脏数据留的口子）
            turn_blocks = list(dict.fromkeys(req.prompt_blocks))
            turn_block_set = set(turn_blocks)
            missed_blocks: list[str] = []

            for block_id in turn_blocks:
                total_blocks += 1
                self.clock += 1
                meta = self.cache.get(block_id)
                if meta is None:
                    missed_blocks.append(block_id)
                else:
                    hit_blocks += 1
                    meta.last_access_at = self.clock
                    meta.access_count += 1

            if self.capacity_blocks == 0:
                continue  # 容量为 0 时不入缓存，本轮全部重算

            # 本轮算过的块现在要装回缓存，装不下就逐出（不逐当前轮在用的块）
            for block_id in missed_blocks:
                while len(self.cache) >= self.capacity_blocks:
                    victim = self._pick_victim(
                        current_session_id=req.session_id, turn_block_set=turn_block_set
                    )
                    if victim is None:
                        break  # 缓存里全是本轮在用的块，没有可逐出的，放弃装入
                    del self.cache[victim]
                    evictions += 1
                if len(self.cache) < self.capacity_blocks:
                    self.cache[block_id] = BlockMeta(
                        owner_session_id=block_owner(block_id),
                        inserted_at=self.clock,
                        last_access_at=self.clock,
                        access_count=1,
                    )

        return SimulationResult(
            strategy=self.strategy,
            capacity_blocks=self.capacity_blocks,
            total_blocks=total_blocks,
            hit_blocks=hit_blocks,
            miss_blocks=total_blocks - hit_blocks,
            evictions=evictions,
            final_cache_blocks=len(self.cache),
        )

    def _pick_victim(self, current_session_id: str, turn_block_set: set[str]) -> str | None:
        """按策略挑一块逐出；全是本轮在用的块时返回 None 表示别逐出了。"""
        candidates = [block_id for block_id in self.cache if block_id not in turn_block_set]
        if not candidates:
            return None

        if self.strategy == "lru":
            return min(candidates, key=lambda block_id: self.cache[block_id].last_access_at)
        if self.strategy == "fifo":
            return min(candidates, key=lambda block_id: self.cache[block_id].inserted_at)
        if self.strategy == "lfu":
            return min(
                candidates,
                key=lambda block_id: (
                    self.cache[block_id].access_count,
                    self.cache[block_id].last_access_at,
                ),
            )
        # session_aware：优先逐出别的会话的块（共享块和当前会话块排最后），
        # 同一优先档里逐出最久没访问的
        return min(
            candidates,
            key=lambda block_id: (
                self.cache[block_id].owner_session_id in (current_session_id, SHARED_OWNER),
                self.cache[block_id].last_access_at,
            ),
        )
