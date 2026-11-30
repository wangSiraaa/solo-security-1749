"""回程间隙量尺：方向历史、升降双表与磨床放行判定。

物理模型（全部为虚构演练，无真实硬件）
--------------------------------------
练习量尺带有回程间隙（backlash / hysteresis）：同一个整数生值 ``x``，沿
**上升段**到达时查升表、沿**下降段**到达时查降表，两表在 ``x`` 上可以给出
不同校值。一条经认证的走尺历史必须能由**同一条实际整数生值序列**解释：

* 从 ``a`` 上升到 ``b``（``b > a``）：到达方向恒为上升（``UP``）；
* 从 ``a`` 下降到 ``b``（``b < a``）：到达方向恒为下降（``DOWN``）；
* 两次读数相等（``b == a``）：方向沿用上一次已知方向，**不得**在原地换向；
* 每次新装、前面没有任何读数时（:class:`Start` 不给定方向）：升、降两种
  方向都可能。

整段记录允许有未读到的整数：两段读数之间用 :class:`Gap` 给出一个闭区间
``[lo, hi]``，表示真实走尺在该区间内由前一读数走到后一读数。能否解释只
取决于这样一条整数游走是否存在（见 :meth:`_gap_exit_states`），而不是把
两次独立极值硬拼成同一历史。

无回程差的量尺（``backlash=False``）只有一张表，方向历史仍然记录但不产生
分流，出单与放行一律照旧（单值）。

所有推理只在**经认证、属于本尺本轮**的记录上进行；:class:`RulerRegistry`
按尺号绑定表与记录，外尺号一律拒收。磨床工单要求两道校值范围、先后顺序与
最大允许跌落，在**所有**相容解释（联合可行校值对）下都满足才放行。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .calibrate import CalibrationCurve, piecewise_linear
from .crypto import mac, verify_mac

# 方向常量。相等读数沿用上一次已知方向，故方向集合只会在整段历史中传递。
UP = "up"
DOWN = "down"
DIRECTIONS = (UP, DOWN)
_DIR_FROM_SIGN = {1: UP, -1: DOWN}


# --------------------------------------------------------------------------
# 经认证的走尺事件（只描述一支尺本轮自己的读数序列）
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Start:
    """新装起点：``pos`` 为安装位置；``direction`` 给定时认证其前序方向。

    新装且没有前一读数时 ``direction=None``，上升/下降两种方向均可能。
    """

    pos: int
    direction: Optional[str] = None


@dataclass(frozen=True)
class Read:
    """一次经认证的整数生值读数；``label`` 可挂磨床工序名以便复核。"""

    raw: int
    label: Optional[str] = None


@dataclass(frozen=True)
class Gap:
    """两次读数之间的闭区间：真实游走经过其中若干未读到的整数。"""

    lo: int
    hi: int

    def __post_init__(self) -> None:
        if not (isinstance(self.lo, int) and isinstance(self.hi, int)):
            raise ValueError("gap endpoints must be integers")
        if self.lo > self.hi:
            raise ValueError(f"empty gap [{self.lo}, {self.hi}]")

    @property
    def width(self) -> int:
        return self.hi - self.lo


class InconsistentHistory(ValueError):
    """记录无法由任何一条实际整数生值序列解释。"""


class UnknownRuler(KeyError):
    """读数/表不属于注册簿里的这支尺（每支尺只认自己本轮的序列）。"""


# --------------------------------------------------------------------------
# 分层状态：每层是 {位置: 可行方向集合}，并保留父指针用于复原历程
# ----------------------------------------------------------------==
_State = Tuple[int, str]  # (raw_position, direction)


@dataclass
class _Layer:
    states: Dict[int, Set[str]]
    parent: Dict[_State, Optional[_State]]
    kind: str  # "start" | "read"
    detail: dict = field(default_factory=dict)

    def flat(self) -> Set[_State]:
        return {(p, d) for p, dirs in self.states.items() for d in dirs}


def _merge(layer: _Layer, new_state: _State, parent: Optional[_State]) -> None:
    pos, direction = new_state
    layer.states.setdefault(pos, set()).add(direction)
    # 同一状态可能有多条来路，保留第一条即可（任一成立历程都足以作证）。
    layer.parent.setdefault(new_state, parent)


def _gap_exit_states(
    a: int, b: int, gap: Gap, entry_dirs: Set[str]
) -> Dict[str, Set[str]]:
    """枚举从 ``a`` 经闭区间 ``gap`` 走到 ``b`` 的可行 (入口方向 -> 出口方向)。

    区间内只能做相邻整数步，且不允许越出闭区间。换向必须先朝入口方向
    真走出一步，因此判据是**入口点在该侧有没有空间**，而不是区间宽度：

    * ``b > a``（出口必为上升）：入口同向可单调上行；入口为下降时，只有
      ``a > lo``（能先下行一步再转身）才可行，``a`` 已贴下边界则被排除；
    * ``b < a``（出口必为下降）：对称，入口为上升时要求 ``a < hi``；
    * ``b == a``：原地等待即合法，方向继承，任何入口方向都保留。
    """
    if not (gap.lo <= a <= gap.hi and gap.lo <= b <= gap.hi):
        raise InconsistentHistory(f"reading outside certified gap {gap.lo}..{gap.hi}")
    exits: Dict[str, Set[str]] = {d: set() for d in DIRECTIONS}
    for d in entry_dirs:
        if b > a:
            if d == UP or a > gap.lo:
                exits[d].add(UP)
        elif b < a:
            if d == DOWN or a < gap.hi:
                exits[d].add(DOWN)
        else:  # a == b：原地等待，方向继承
            exits[d].add(d)
    return exits


def _gap_walk(a: int, b: int, gap: Gap, entry: str, exit_: str) -> List[int]:
    """给出一条具体的整数游走见证（全程落在闭区间内，方向可逐步核验）。"""
    if a == b:
        return [a]
    if (b > a and entry == UP) or (b < a and entry == DOWN):
        # 与入口同向的单调路径，本身就落在区间内。
        step = 1 if b > a else -1
        return list(range(a, b + step, step))
    # 入口与出口反向：先贴到入口侧可走到的端点转身，再单调走到 b。
    if b > a:  # entry == DOWN，且已保证 a > lo
        turn = gap.lo
        return list(range(a, turn - 1, -1)) + list(range(turn + 1, b + 1))
    turn = gap.hi  # entry == UP，且已保证 a < hi
    return list(range(a, turn + 1)) + list(range(turn - 1, b - 1, -1))


@dataclass
class HistoryAnalysis:
    """对一支尺本轮读数序列做分层可达性分析的结果。"""

    ruler_id: str
    events: Tuple[object, ...]
    layers: List[_Layer]
    read_layers: List[int]  # 第 k 次 Read 对应 layers 中的下标
    consistent: bool
    reason: Optional[str] = None

    def states_at_read(self, read_index: int) -> Set[_State]:
        layer = self.layers[self.read_layers[read_index]]
        return layer.flat()

    def directions_at_read(self, read_index: int) -> Set[str]:
        return {d for _p, d in self.states_at_read(read_index)}


def _validate_events(events: Sequence[object]) -> None:
    if not events or not isinstance(events[0], Start):
        raise ValueError("history must start with a Start event")
    if events[0].direction is not None and events[0].direction not in DIRECTIONS:
        raise ValueError(f"unknown start direction {events[0].direction!r}")
    for ev in events[1:]:
        if isinstance(ev, Read):
            if not isinstance(ev.raw, int):
                raise ValueError("readings must be integer raw values")
        elif not isinstance(ev, Gap):
            raise ValueError(f"unsupported history event {ev!r}")


def analyze(events: Sequence[object], ruler_id: str = "?") -> HistoryAnalysis:
    """分层可达性：每层枚举“到此读数时”仍成立的 (位置, 方向)。

    一致性判定不借助任何表，只问：是否存在一条满足全部方向/区间规则的
    实际整数生值序列。
    """
    events = tuple(events)
    _validate_events(events)
    start: Start = events[0]
    dirs = {start.direction} if start.direction is not None else set(DIRECTIONS)
    first = _Layer({start.pos: set(dirs)}, { (start.pos, d): None for d in dirs }, "start")
    layers = [first]
    read_layers: List[int] = []
    pending_gap: Optional[Gap] = None
    consistent = True
    reason: Optional[str] = None

    for ev in events[1:]:
        if isinstance(ev, Gap):
            pending_gap = ev
            continue
        read: Read = ev
        prev = layers[-1]
        nxt = _Layer({}, {}, "read", {"raw": read.raw, "label": read.label})
        for pos, entry_dirs in prev.states.items():
            a, b = pos, read.raw
            if pending_gap is None:
                if b > a:
                    for d in entry_dirs:
                        _merge(nxt, (b, UP), (a, d))
                elif b < a:
                    for d in entry_dirs:
                        _merge(nxt, (b, DOWN), (a, d))
                else:  # 相等：沿用上一次已知方向，原地不换向
                    for d in entry_dirs:
                        _merge(nxt, (b, d), (a, d))
            else:
                try:
                    exits = _gap_exit_states(a, b, pending_gap, set(entry_dirs))
                except InconsistentHistory as exc:
                    consistent, reason = False, str(exc)
                    exits = {d: set() for d in DIRECTIONS}
                for entry, out_dirs in exits.items():
                    for out in out_dirs:
                        _merge(nxt, (b, out), (a, entry))
                nxt.detail["gap"] = {"lo": pending_gap.lo, "hi": pending_gap.hi}
        pending_gap = None
        if not nxt.states:
            consistent = False
            reason = reason or (
                f"no integer walk reaches reading {b} from the certified prior state"
            )
        layers.append(nxt)
        read_layers.append(len(layers) - 1)
        if not consistent:
            break
    return HistoryAnalysis(ruler_id, events, layers, read_layers, consistent, reason)


# --------------------------------------------------------------------------
# 双表（升表/降表）与无回程差单表
# --------------------------------------------------------------------------
PointList = Sequence[Tuple[int, float]]


class DualTable:
    """带回程差量尺的两张分段线性表，只在共同整数定义域上出值。

    共同定义域取两表覆盖跨度的交集：``max(各自最小锚点) .. min(各自最大
    锚点)`` 内的**每个整数**；锚点之间的整数沿用既有的分段线性插值，与
    :mod:`probestation.calibrate` 的旧规则一致。表本身仍逐点列出整数锚点
    与对应校值，供外部核验。
    """

    def __init__(
        self,
        ruler_id: str,
        up_points: PointList,
        down_points: PointList,
        revision: str = "dual-2026-11-30",
    ):
        self.ruler_id = ruler_id
        self.revision = revision
        self._up = sorted(up_points)
        self._down = sorted(down_points)
        lo = max(self._up[0][0], self._down[0][0])
        hi = min(self._up[-1][0], self._down[-1][0])
        if lo > hi:
            raise ValueError("up/down table spans share no integer domain")
        self.domain: Tuple[int, ...] = tuple(range(lo, hi + 1))
        # 锚点集合仍保留，出单时可列出“整数生值 -> 校值”的原始依据。
        self.anchors: Dict[str, Tuple[Tuple[int, float], ...]] = {
            UP: tuple(self._up),
            DOWN: tuple(self._down),
        }

    @property
    def backlash(self) -> bool:
        return True

    def convert(self, raw: int, direction: str) -> float:
        if raw not in self.domain:
            raise KeyError(f"raw {raw} outside common domain {list(self.domain)}")
        pts = self._up if direction == UP else self._down
        return piecewise_linear(pts, raw)

    def values_at(self, raw: int) -> Dict[str, float]:
        return {d: self.convert(raw, d) for d in DIRECTIONS}

    def directions_for_value(self, raw: int, value: float) -> Set[str]:
        """校值 ``value`` 在生值 ``raw`` 处要求哪些到达方向。"""
        return {d for d in DIRECTIONS if self.convert(raw, d) == value}

    def as_dict(self) -> dict:
        return {
            "ruler_id": self.ruler_id,
            "revision": self.revision,
            "backlash": True,
            "common_domain": list(self.domain),
            "up_points": [list(p) for p in self._up],
            "down_points": [list(p) for p in self._down],
            "anchors": {d: [list(p) for p in pts] for d, pts in self.anchors.items()},
        }


class SimpleTable:
    """无回程差量尺的旧款单表包装，接口与 :class:`DualTable` 对齐。"""

    def __init__(self, ruler_id: str, curve: CalibrationCurve):
        self.ruler_id = ruler_id
        self.curve = curve
        self.revision = curve.revision
        self.domain: Tuple[int, ...] = tuple(sorted(x for x, _y in curve.points))

    @property
    def backlash(self) -> bool:
        return False

    def convert(self, raw: int, direction: Optional[str] = None) -> float:
        return self.curve.convert(raw)

    def values_at(self, raw: int) -> Dict[str, float]:
        # 单表：方向不分流，两个键给同一值，便于复用同一套核验代码。
        return {d: self.curve.convert(raw) for d in DIRECTIONS}

    def directions_for_value(self, raw: int, value: float) -> Set[str]:
        return set(DIRECTIONS) if self.curve.convert(raw) == value else set()

    def as_dict(self) -> dict:
        d = self.curve.as_dict()
        d["backlash"] = False
        return d


# --------------------------------------------------------------------------
# 一支尺的本轮记录 + 具名（带方向历史的）报告
# --------------------------------------------------------------------------
@dataclass
class ReportRow:
    read_index: Optional[int]  # Start 行为 None
    raw: int
    directions: Tuple[str, ...]
    calibrated: Dict[str, float]  # 方向 -> 校值（单表两键同值）
    label: Optional[str] = None
    gap: Optional[dict] = None
    basis: str = "read+certified"

    def as_dict(self) -> dict:
        return {
            "read_index": self.read_index,
            "raw": self.raw,
            "directions": list(self.directions),
            "calibrated": dict(self.calibrated),
            "label": self.label,
            "gap": self.gap,
            "basis": self.basis,
        }


@dataclass
class RulerReport:
    ruler_id: str
    backlash: bool
    table_revision: str
    rows: List[ReportRow]
    consistent: bool
    reason: Optional[str] = None

    def as_dict(self) -> dict:
        return {
            "lead": "校准室 · 带方向历史的量尺读数单",
            "ruler_id": self.ruler_id,
            "backlash": self.backlash,
            "table_revision": self.table_revision,
            "consistent": self.consistent,
            "reason": self.reason,
            "rows": [r.as_dict() for r in self.rows],
        }


class RulerRecord:
    """一支尺本轮经认证的读数序列，绑定它自己的表。"""

    def __init__(self, ruler_id: str, table, events: Sequence[object]):
        if table.ruler_id != ruler_id:
            raise UnknownRuler(
                f"table {table.ruler_id!r} cannot serve ruler {ruler_id!r}"
            )
        self.ruler_id = ruler_id
        self.table = table
        self.events = tuple(events)
        self.analysis = analyze(self.events, ruler_id)
        if not self.analysis.consistent:
            raise InconsistentHistory(
                f"certified sequence for {ruler_id} has no explaining integer walk: "
                f"{self.analysis.reason}"
            )
        # 双表只在共同整数定义域上出值：越界读数无法出单。
        if table.backlash:
            for ev in self.events:
                if isinstance(ev, Read) and ev.raw not in table.domain:
                    raise InconsistentHistory(
                        f"reading {ev.raw} outside table common domain {list(table.domain)}"
                    )

    # -- 基本可达性 --------------------------------------------------------
    @property
    def consistent(self) -> bool:
        return self.analysis.consistent

    def possible_directions(self, read_index: int) -> Set[str]:
        return self.analysis.directions_at_read(read_index)

    def possible_values(self, read_index: int) -> Set[float]:
        raw = self._read(read_index).raw
        return {self.table.convert(raw, d) for d in self.possible_directions(read_index)}

    def _read(self, read_index: int) -> Read:
        reads = [e for e in self.events if isinstance(e, Read)]
        return reads[read_index]

    # -- 联合可行校值对（关键：不把两次独立极值硬拼） ----------------------
    def feasible_pairs(self, i: int, j: int) -> Set[Tuple[float, float]]:
        """两次读数在**同一条历史**下可联合出现的校值对。"""
        if not (0 <= i < j <= len(self.analysis.read_layers) - 1):
            raise IndexError("need two ordered read indices i < j")
        pairs: Set[Tuple[float, float]] = set()
        raw_i, raw_j = self._read(i).raw, self._read(j).raw
        for di in self.possible_directions(i):
            for dj in self.possible_directions(j):
                if self._constrained_solve({i: {di}, j: {dj}})[0]:
                    pairs.add((self.table.convert(raw_i, di), self.table.convert(raw_j, dj)))
        return pairs

    def explain_pair(
        self, i: int, j: int, value_i: float, value_j: float
    ) -> dict:
        """外部核验入口：该对校值能否出自同一条原始走尺历史。

        成立则复原一条完整的整数游走见证；不成立则按经认证的事件段给出
        排除依据（哪一段、哪条方向规则排除了它）。
        """
        raw_i, raw_j = self._read(i).raw, self._read(j).raw
        need_i = self.table.directions_for_value(raw_i, value_i)
        need_j = self.table.directions_for_value(raw_j, value_j)
        if not need_i:
            return self._excluded(i, j, (value_i, value_j),
                                  f"no table direction yields {value_i} at raw {raw_i}")
        if not need_j:
            return self._excluded(i, j, (value_i, value_j),
                                  f"no table direction yields {value_j} at raw {raw_j}")
        ok, chain = self._constrained_solve({i: need_i, j: need_j})
        if not ok:
            return self._excluded(
                i, j, (value_i, value_j),
                self._first_blocking_reason({i: need_i, j: need_j}),
            )
        return {
            "feasible": True,
            "ruler_id": self.ruler_id,
            "read_indices": [i, j],
            "pair": [value_i, value_j],
            "required_directions": {str(i): sorted(need_i), str(j): sorted(need_j)},
            "witness_history": self._witness_walk(chain),
        }

    # -- 受约束分层求解：指定若干次读数的允许方向，问是否仍有历程 ----------
    def _constrained_solve(
        self, requirements: Dict[int, Set[str]]
    ) -> Tuple[bool, Optional[List[_State]]]:
        events = self.events
        start: Start = events[0]
        dirs = {start.direction} if start.direction is not None else set(DIRECTIONS)
        layer = _Layer({start.pos: set(dirs)}, {(start.pos, d): None for d in dirs}, "start")
        layers = [layer]
        pending_gap: Optional[Gap] = None
        read_count = -1
        for ev in events[1:]:
            if isinstance(ev, Gap):
                pending_gap = ev
                continue
            read_count += 1
            nxt = _Layer({}, {}, "read", {"raw": ev.raw})
            allowed = requirements.get(read_count)
            for pos, entry_dirs in layer.states.items():
                a, b = pos, ev.raw
                if pending_gap is None:
                    candidates = (
                        [((b, UP), (a, d)) for d in entry_dirs] if b > a
                        else [((b, DOWN), (a, d)) for d in entry_dirs] if b < a
                        else [((b, d), (a, d)) for d in entry_dirs]
                    )
                else:
                    exits = _gap_exit_states(a, b, pending_gap, set(entry_dirs))
                    candidates = [
                        ((b, out), (a, entry))
                        for entry, outs in exits.items() for out in outs
                    ]
                    nxt.detail["gap"] = {"lo": pending_gap.lo, "hi": pending_gap.hi}
                for state, parent in candidates:
                    if allowed is not None and state[1] not in allowed:
                        continue
                    _merge(nxt, state, parent)
            pending_gap = None
            layers.append(nxt)
            layer = nxt
            if not layer.states:
                return False, None
        end_state = next(iter(layer.flat()))
        chain: List[_State] = []
        cur: Optional[_State] = end_state
        for lyr in reversed(layers):
            assert cur is not None
            chain.append(cur)
            cur = lyr.parent[cur]
        return True, list(reversed(chain))

    def _first_blocking_reason(self, requirements: Dict[int, Set[str]]) -> str:
        """逐层重跑受约束求解，定位最早被清空的读数段并说明规则。"""
        start: Start = self.events[0]
        dirs = {start.direction} if start.direction is not None else set(DIRECTIONS)
        states: Set[_State] = {(start.pos, d) for d in dirs}
        pending_gap: Optional[Gap] = None
        read_count = -1
        prev_raw = start.pos
        for ev in self.events[1:]:
            if isinstance(ev, Gap):
                pending_gap = ev
                continue
            read_count += 1
            raw = ev.raw
            nxt: Set[_State] = set()
            for a, d in states:
                if pending_gap is None:
                    if raw > a:
                        nxt.add((raw, UP))
                    elif raw < a:
                        nxt.add((raw, DOWN))
                    else:
                        nxt.add((raw, d))
                else:
                    for entry, outs in _gap_exit_states(a, raw, pending_gap, {d}).items():
                        nxt.update((raw, o) for o in outs)
            allowed = requirements.get(read_count)
            filtered = {s for s in nxt if allowed is None or s[1] in allowed}
            if not filtered:
                if raw == prev_raw:
                    rule = "equal readings inherit the last known direction; no direction flip in place"
                elif pending_gap is not None:
                    rule = (
                        f"gap [{pending_gap.lo}, {pending_gap.hi}] has no integer walk "
                        f"from {prev_raw} to {raw} with the required arrival direction"
                    )
                else:
                    forced = UP if raw > prev_raw else DOWN
                    rule = f"a {'rising' if forced == UP else 'falling'} edge forces direction {forced}"
                wanted = sorted(allowed or ())
                return f"blocked at read #{read_count} (raw {raw}, needs {wanted}): {rule}"
            states = filtered
            prev_raw = raw
            pending_gap = None
        return "no single history satisfies the required directions together"

    def _witness_walk(self, chain: List[_State]) -> List[dict]:
        """把状态链展开成可逐步核验的实际整数生值游走（含 Gap 内部步伐）。

        每个 :class:`Read` 状态对应游走的一个独立落点（即使与上一读数相等
        也单独成节点，并带上该事件标签）；区间内的中间步只带方向、不带
        读数标签。起点节点固定标 ``start``，不会被后续事件覆盖。
        """
        walk: List[dict] = [
            {"pos": chain[0][0], "direction": chain[0][1], "event": "start"}
        ]
        pending_gap: Optional[Gap] = None
        state_idx = 1
        read_index = -1  # chain[0] 是 start；之后每个 Read 对应一个链状态
        for ev in self.events[1:]:
            if isinstance(ev, Gap):
                pending_gap = ev
                continue
            pos, direction = chain[state_idx]
            state_idx += 1
            read_index += 1
            prev_pos = walk[-1]["pos"]
            if pending_gap is None:
                step = 1 if pos >= prev_pos else -1
                steps = list(range(prev_pos, pos + step, step)) or [prev_pos]
            else:
                entry = walk[-1]["direction"]
                steps = _gap_walk(prev_pos, pos, pending_gap, entry, direction)
            last_dir = walk[-1]["direction"]
            landed = False
            # 中间步（不含起点）：按相邻差给方向，相等则继承上一方向。
            for k, pnt in enumerate(steps[1:], start=1):
                anchor = steps[k - 1]
                last_dir = (UP if pnt > anchor else DOWN if pnt < anchor else last_dir)
                walk.append({"pos": pnt, "direction": last_dir})
                landed = True
            # 每次 Read 都有自己的落点节点；相等读数没有中间步时在此补一个，
            # 方向继承上一节点（绝不复用/覆盖起点或前一次 Read 的节点）。
            if not landed:
                walk.append({"pos": pos, "direction": last_dir})
            walk[-1]["event"] = f"read#{read_index}"
            if ev.label:
                walk[-1]["label"] = ev.label
            pending_gap = None
        return walk

    def _excluded(self, i: int, j: int, pair: Tuple[float, float], reason: str) -> dict:
        return {
            "feasible": False,
            "ruler_id": self.ruler_id,
            "read_indices": [i, j],
            "pair": list(pair),
            "excluded_by": reason,
            "certified_events": [_event_dict(e) for e in self.events],
        }

    # -- 具名报告 ----------------------------------------------------------
    def report(self) -> RulerReport:
        rows: List[ReportRow] = []
        start: Start = self.events[0]
        start_dirs = sorted(
            self.analysis.layers[0].states.get(start.pos, set())
        )
        rows.append(
            ReportRow(
                None, start.pos, tuple(start_dirs),
                ({d: self.table.convert(start.pos, d) for d in start_dirs}
                 if start.pos in getattr(self.table, "domain", ()) else {}),
                label="start",
            )
        )
        read_count = -1
        for layer_idx, ev_idx in enumerate(self.analysis.read_layers, start=1):
            read_count += 1
            layer = self.analysis.layers[ev_idx]
            ev = self._read(read_count)
            dirs = tuple(sorted(direction for ds in layer.states.values() for direction in ds))
            if self.table.backlash:
                calibrated = {direction: self.table.convert(ev.raw, direction) for direction in dirs}
            else:
                # 无回程差：单表照旧，所有可行方向给同一个校值。
                single = self.table.convert(ev.raw)
                calibrated = {direction: single for direction in dirs}
            rows.append(
                ReportRow(
                    read_count, ev.raw, dirs,
                    calibrated,
                    label=ev.label,
                    gap=layer.detail.get("gap"),
                )
            )
        return RulerReport(
            self.ruler_id, self.table.backlash, self.table.revision,
            rows, self.consistent, self.analysis.reason,
        )


def _event_dict(ev: object) -> dict:
    if isinstance(ev, Start):
        return {"event": "start", "pos": ev.pos, "direction": ev.direction}
    if isinstance(ev, Read):
        return {"event": "read", "raw": ev.raw, "label": ev.label}
    if isinstance(ev, Gap):
        return {"event": "gap", "lo": ev.lo, "hi": ev.hi}
    raise TypeError(ev)


# --------------------------------------------------------------------------
# 量尺注册簿：每支尺只认本轮经认证属于自己的序列
# --------------------------------------------------------------------------
class RulerRegistry:
    def __init__(self):
        self._tables: Dict[str, object] = {}
        self._records: Dict[str, RulerRecord] = {}

    def register_table(self, table) -> None:
        if table.ruler_id in self._tables:
            raise ValueError(f"ruler {table.ruler_id!r} already has a bound table")
        self._tables[table.ruler_id] = table

    def open_record(self, ruler_id: str, events: Sequence[object]) -> RulerRecord:
        if ruler_id not in self._tables:
            raise UnknownRuler(f"no certified table for ruler {ruler_id!r}")
        record = RulerRecord(ruler_id, self._tables[ruler_id], events)
        # 本轮记录一经认证即归档；重开必须显式换新轮次（这里直接覆盖由调用方负责）。
        self._records[ruler_id] = record
        return record

    def record(self, ruler_id: str) -> RulerRecord:
        if ruler_id not in self._records:
            raise UnknownRuler(f"no certified reading sequence for ruler {ruler_id!r}")
        return self._records[ruler_id]

    def table(self, ruler_id: str):
        if ruler_id not in self._tables:
            raise UnknownRuler(ruler_id)
        return self._tables[ruler_id]


# --------------------------------------------------------------------------
# 磨床受理单：两道具名磨序 + 最大允许校值跌落
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class GrinderStep:
    name: str
    low: float
    high: float

    def contains(self, value: float) -> bool:
        return self.low <= value <= self.high

    def as_dict(self) -> dict:
        return {"name": self.name, "range": [self.low, self.high]}


@dataclass(frozen=True)
class GrinderOrder:
    steps: Tuple[GrinderStep, GrinderStep]
    max_drop: float  # 校值跌落 v1 - v2 的上限；0 表示不得下降

    def as_dict(self) -> dict:
        return {
            "steps": [s.as_dict() for s in self.steps],
            "max_drop": self.max_drop,
        }


@dataclass
class ReleaseDecision:
    ruler_id: str
    order: GrinderOrder
    read_indices: Tuple[int, int]
    released: bool
    feasible_pairs: List[Tuple[float, float]]
    violations: List[dict]
    basis: str

    def as_dict(self) -> dict:
        return {
            "ruler_id": self.ruler_id,
            "order": self.order.as_dict(),
            "read_indices": list(self.read_indices),
            "released": self.released,
            "feasible_pairs": [list(p) for p in self.feasible_pairs],
            "violations": self.violations,
            "basis": self.basis,
        }


def evaluate_order(
    record: RulerRecord,
    order: GrinderOrder,
    read_indices: Optional[Tuple[int, int]] = None,
) -> ReleaseDecision:
    """只有全部联合可行校值对都满足两道范围与跌落约束，才放行。

    关键：判定基于 :meth:`RulerRecord.feasible_pairs` 的**联合**集合——
    两次各自的极值若不能同属一条历史，绝不会被拼在一起放行。
    """
    n_reads = len(record.analysis.read_layers)
    if read_indices is None:
        if n_reads < 2:
            raise ValueError("order needs two certified readings")
        read_indices = (n_reads - 2, n_reads - 1)
    i, j = read_indices
    if not record.consistent:
        return ReleaseDecision(
            record.ruler_id, order, (i, j), False, [], [],
            f"rejected: history inconsistent ({record.analysis.reason})",
        )
    pairs = sorted(record.feasible_pairs(i, j))
    violations: List[dict] = []
    for v1, v2 in pairs:
        problems = []
        if not order.steps[0].contains(v1):
            problems.append(f"{order.steps[0].name} value {v1} outside {order.steps[0].low}..{order.steps[0].high}")
        if not order.steps[1].contains(v2):
            problems.append(f"{order.steps[1].name} value {v2} outside {order.steps[1].low}..{order.steps[1].high}")
        drop = v1 - v2
        if drop > order.max_drop:
            problems.append(f"drop {drop} exceeds max {order.max_drop}")
        if problems:
            violations.append({"pair": [v1, v2], "problems": problems})
    released = not violations
    if released:
        basis = (
            f"all {len(pairs)} jointly feasible calibrated pair(s) satisfy both step "
            f"ranges and max_drop={order.max_drop}"
        )
    else:
        basis = "rejected: at least one feasible history violates the order constraints"
    return ReleaseDecision(record.ruler_id, order, (i, j), released, pairs, violations, basis)


# --------------------------------------------------------------------------
# 车间交班册：领走的尺号、磨序与签收依据（HMAC 防篡改，可外班核验）
# --------------------------------------------------------------------------
class ReleaseLedger:
    def __init__(self, ledger_key: bytes):
        self._key = ledger_key
        self.entries: List[dict] = []

    def sign_off(
        self,
        decision: ReleaseDecision,
        receiver: str,
        note: str = "",
    ) -> dict:
        seq = len(self.entries)
        body = {
            "seq": seq,
            "ruler_id": decision.ruler_id,
            "receiver": receiver,
            "order": decision.order.as_dict(),
            "read_indices": list(decision.read_indices),
            "released": decision.released,
            "feasible_pairs": [list(p) for p in decision.feasible_pairs],
            "basis": decision.basis,
            "violations": decision.violations,
            "note": note,
        }
        entry = dict(body)
        entry["tag"] = mac(self._key, body)
        self.entries.append(entry)
        return entry

    def verify_entry(self, entry: dict) -> bool:
        tag = entry.get("tag", "")
        body = {k: v for k, v in entry.items() if k != "tag"}
        return verify_mac(self._key, body, tag)
