"""公开 Weka 镜像（SemiAnalysis cc-traces-weka）到本仓 Request 的适配层。

原生 Weka 记录一行是一条轨迹（trace），含多轮 requests[]；本仓仿真器
只认一行一轮请求的 Request(session_id, turn_index, prompt_blocks)。
本模块只做映射，不改 Request 的三个现有字段，时间/间隔等扩展信息
走旁路元数据（sidecar）列表写成 JSONL，避免破坏现有回放兼容。

映射规则（与 aiht2027-research/dossiers/simulator-cluster.md §2 对齐，
2026-12-16 在公开镜像头部样本上实测字段后定稿）：

1. 块命名空间：Weka ``hash_ids`` 是轨迹内局部整数（``hash_id_scope="local"``），
   跨轨迹同号不承诺同块，所以块名必须加轨迹命名空间：
   非共享块写 ``<traj_id>:h<hash>``，共享块写 ``shared:h<hash>``。
   块 id 冒号前缀即归属语义（见 kv_cache_simulator.block_owner）。
2. 归属判定：同一 hash 出现在多个不同轨迹的首请求（每条轨迹 requests[0]）
   时 owner=shared（系统/工具等跨轨迹共用前缀），否则 owner=<traj_id>。
   判定只看首请求集合的跨轨迹交集计数（>=2 条轨迹），与该块之后出现在
   哪一轮无关——同一 hash 在任一轮都按同一归属输出。
3. subagent：``type=="subagent"`` 的请求生成独立 branch 会话 id
   ``<traj_id>::sa:<branch_key>``。branch_key 优先取请求里的显式标识
   （agent_id / subagent_id / agent / sub_id，任一存在即用它分组）；
   没有显式标识时按「连续一段 subagent 请求」为一个 branch 递增编号，
   中间插入根请求后再次出现的 subagent 是新 branch。
4. 时间统一为绝对时间：公开镜像的 ``t`` 已是相对轨迹起点的秒数，
   根请求与 subagent 请求都直接用 ``t_s = t``，不发明父轮偏移。
   若个别请求自带 ``start_t``（subagent 相对起点版本可能携带的起点偏移），
   则 ``t_s = start_t + t``，在元数据里如实落盘实际用值。
5. turn_index 按（适配后）会话内序号从 0 递增；root 会话和每个 branch
   各自计数，互不干扰。
6. gap_s = 本轮 t_s - 同会话上一轮 t_s，首轮为 None（不填 0 冒充无间隔）。
7. wait_kind 由上一同会话请求派生（规则写死，不凭字段名猜）：
   - 本会话首轮根请求 -> "none"；subagent branch 首轮 -> "subagent_join"
   - 上一轮 stop == "tool_use" 或本轮 input_types 含 "tool_result" -> "tool_wait"
   - 其余 -> "user_gap"

头部样本解析：Range 请求截断的最后一行必然是不完整 JSON，
``parse_weka_jsonl`` 把「最后一个非空行解析失败」计为 truncated 并丢弃，
中间行解析失败则抛错（那不是截断，是数据损坏，不能静默吞）。
"""

from __future__ import annotations

import json
from pathlib import Path

from kv_cache_simulator import Request

SUBAGENT_TYPE = "subagent"
_AGENT_ID_FIELDS = ("agent_id", "subagent_id", "agent", "sub_id")


def _explicit_agent_key(request: dict) -> str | None:
    for field in _AGENT_ID_FIELDS:
        value = request.get(field)
        if value is not None and str(value) != "":
            return str(value)
    return None


def _coerce_hash(value, context: str) -> int:
    # bool 是 int 的子类，轨迹里出现 true/false 当 hash 是数据损坏
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{context}: hash_ids 必须是整数列表，实际得到元素 {value!r}")
    return value


def shared_hashes(records: list[dict]) -> set[int]:
    """出现在 >=2 条不同轨迹首请求的 hash 集合（owner=shared 的判定依据）。"""
    seen_in_traces: dict[int, set[str]] = {}
    for record in records:
        traj_id = record.get("id")
        requests = record.get("requests") or []
        if not traj_id or not requests:
            continue
        first_hashes = {_coerce_hash(h, f"轨迹 {traj_id} 首请求") for h in (requests[0].get("hash_ids") or [])}
        for h in first_hashes:
            seen_in_traces.setdefault(h, set()).add(str(traj_id))
    return {h for h, traj_ids in seen_in_traces.items() if len(traj_ids) >= 2}


def convert_weka_trace(
    record: dict, shared: set[int] | None = None
) -> tuple[list[Request], list[dict]]:
    """把一条 Weka 轨迹记录转成 (Request 列表, 旁路元数据列表)，顺序与原 requests 一致。"""
    traj_id = record.get("id")
    if not isinstance(traj_id, str) or not traj_id:
        raise ValueError(f"Weka 记录必须有非空字符串 id，实际得到: {traj_id!r}")
    if ":" in traj_id:
        raise ValueError(f"轨迹 id 不能含冒号（冒号是块归属分隔符），实际得到: {traj_id!r}")
    requests = record.get("requests")
    if not isinstance(requests, list):
        raise ValueError(f"轨迹 {traj_id}: requests 必须是列表，实际得到: {type(requests).__name__}")

    if shared is None:
        shared = shared_hashes([record])

    converted: list[Request] = []
    meta_rows: list[dict] = []

    turn_counter: dict[str, int] = {}
    last_t_by_session: dict[str, float | None] = {}
    prev_by_session: dict[str, dict] = {}
    branch_seq = 0
    current_branch: str | None = None  # 当前正在延续的无显式 id 的 subagent branch

    for pos, req in enumerate(requests):
        if not isinstance(req, dict):
            raise ValueError(f"轨迹 {traj_id} 第 {pos} 个请求必须是对象，实际得到: {req!r}")
        raw_hashes = req.get("hash_ids")
        # 真实镜像中部分请求 hash_ids=None（前 20 条轨迹里 7 条各含此类请求）。
        # 语义假设：None 按「该请求无 prompt 块记录」处理为空块请求，并在旁路
        # 元数据标 hash_ids_missing=True 供审计；非列表非 None 仍按损坏报错。
        hash_ids_missing = raw_hashes is None
        if hash_ids_missing:
            hashes: list[int] = []
        elif not isinstance(raw_hashes, list):
            raise ValueError(f"轨迹 {traj_id} 第 {pos} 个请求 hash_ids 必须是列表，实际得到: {raw_hashes!r}")
        else:
            hashes = [_coerce_hash(h, f"轨迹 {traj_id} 第 {pos} 个请求") for h in raw_hashes]
        blocks = tuple(
            f"shared:h{h}" if h in shared else f"{traj_id}:h{h}" for h in hashes
        )

        is_subagent = req.get("type") == SUBAGENT_TYPE
        branch_id: str | None = None
        if is_subagent:
            agent_key = _explicit_agent_key(req)
            if agent_key is not None:
                session_id = f"{traj_id}::sa:{agent_key}"
                current_branch = None
            elif current_branch is not None:
                session_id = current_branch
            else:
                session_id = f"{traj_id}::sa:{branch_seq}"
                branch_seq += 1
                current_branch = session_id
            branch_id = session_id
        else:
            session_id = traj_id
            current_branch = None

        raw_t = req.get("t")
        if raw_t is None or isinstance(raw_t, bool) or not isinstance(raw_t, (int, float)):
            t_s = None
        else:
            start_t = req.get("start_t")
            offset = float(start_t) if isinstance(start_t, (int, float)) and not isinstance(start_t, bool) else 0.0
            t_s = offset + float(raw_t)

        turn_index = turn_counter.get(session_id, 0)
        turn_counter[session_id] = turn_index + 1

        prev_t = last_t_by_session.get(session_id)
        gap_s = (t_s - prev_t) if (t_s is not None and prev_t is not None) else None

        prev_req = prev_by_session.get(session_id)
        if prev_req is None:
            wait_kind = "subagent_join" if is_subagent else "none"
        elif prev_req.get("stop") == "tool_use" or "tool_result" in (req.get("input_types") or []):
            wait_kind = "tool_wait"
        else:
            wait_kind = "user_gap"

        converted.append(
            Request(session_id=session_id, turn_index=turn_index, prompt_blocks=blocks)
        )
        meta_rows.append(
            {
                "session_id": session_id,
                "turn_index": turn_index,
                "traj_id": traj_id,
                "t_s": t_s,
                "gap_s": gap_s,
                "wait_kind": wait_kind,
                "branch_id": branch_id,
                "req_type": req.get("type"),
                "input_tokens": req.get("in"),
                "output_tokens": req.get("out"),
                "block_size": record.get("block_size"),
                "hash_ids_missing": hash_ids_missing,
            }
        )
        last_t_by_session[session_id] = t_s
        prev_by_session[session_id] = req

    return converted, meta_rows


def convert_weka_traces(
    records: list[dict],
) -> tuple[list[Request], list[dict]]:
    """多条轨迹一次转换：先算跨轨迹 shared 集合，再逐条转换、按输入顺序拼接。"""
    shared = shared_hashes(records)
    all_requests: list[Request] = []
    all_meta: list[dict] = []
    for record in records:
        reqs, meta = convert_weka_trace(record, shared=shared)
        all_requests.extend(reqs)
        all_meta.extend(meta)
    return all_requests, all_meta


def parse_weka_jsonl(path: str | Path) -> tuple[list[dict], dict]:
    """解析 Weka JSONL 文件，返回 (完整记录列表, 统计)。

    最后一个非空行是 Range 截断的残片时丢弃并计数 truncated_lines；
    中间行解析失败抛 ValueError，不静默吞数据损坏。
    """
    text = Path(path).read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line.strip()]
    records: list[dict] = []
    truncated = 0
    for idx, line in enumerate(lines):
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            if idx == len(lines) - 1:
                truncated += 1
                break
            raise ValueError(f"第 {idx + 1} 行不是合法 JSON（仅末行允许截断丢弃）: {error}") from error
        if not isinstance(record, dict):
            raise ValueError(f"第 {idx + 1} 行必须是 JSON 对象，实际得到: {record!r}")
        records.append(record)
    stats = {
        "source_path": str(path),
        "file_bytes": Path(path).stat().st_size,
        "nonempty_lines": len(lines),
        "parsed_records": len(records),
        "truncated_lines_discarded": truncated,
        "total_requests": sum(len(r.get("requests") or []) for r in records),
    }
    return records, stats


def write_sidecar_meta(meta_rows: list[dict], path: str | Path) -> Path:
    """把旁路元数据写成 JSONL（一行对应转换后的一条 Request，同序）。"""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in meta_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out


def interleave_by_relative_time(
    requests: list[Request], meta_rows: list[dict]
) -> tuple[list[Request], list[dict]]:
    """多轨迹按 t_s 相对时间交错合并（同起点假设），返回 (Requests, meta) 同序新列表。

    语义与限制（必须写明）：
    - 每条轨迹的 t_s 是相对本轨迹起点的秒数，跨轨迹并无共同墙钟原点；
      按 t_s 排序等价于假设所有轨迹同时启动，用来模拟并发会话争抢
      KV 容量的压力，不是真实时间对齐结果，解读时不得当真实并发轨迹。
    - t_s 缺失（None 或非数值）的请求排到末尾并保持原始相对顺序。
    - 同 t_s 时按原始顺序稳定排序，结果确定性可复现。
    """
    if len(requests) != len(meta_rows):
        raise ValueError(
            f"requests 与 meta_rows 长度必须一致，实际得到 {len(requests)} 与 {len(meta_rows)}"
        )

    def sort_key(item: tuple[int, tuple[Request, dict]]) -> tuple[bool, float, int]:
        idx, (_req, meta) = item
        t_value = meta.get("t_s") if isinstance(meta, dict) else None
        t_is_number = isinstance(t_value, (int, float)) and not isinstance(t_value, bool)
        return (not t_is_number, float(t_value) if t_is_number else 0.0, idx)

    paired = sorted(enumerate(zip(requests, meta_rows)), key=sort_key)
    return (
        [req for _idx, (req, _meta) in paired],
        [meta for _idx, (_req, meta) in paired],
    )
