"""回程间隙量尺的演练场景与“答案单”（虚构设备，仅标准库）。

对应题面要求的四组情形，全部围绕同一支练习尺的双表：
升表在生值 5 给校值 7，降表在生值 5 给校值 4。

* :func:`backlash_order_uphill_release`
    新尺第一道前已上行到 4，第一道读 5、第二道仍读 5；容许两道均为 7
    且不得下降——应领尺。
* :func:`backlash_order_downhill_block`
    第一道之前改为由 6 下行到 5——同一张工单不得放行（两道只会是 4,4）。
* :func:`backlash_order_tighter_second_step_block`
    仍是上行原记录，但机房把第二道要求改为最多 6——7 越界，不得放行。
* :func:`backlash_equal_reads_ambiguous_pair`
    新尺起点方向未知、两次相等读数：两道可同为 7 也可同为 4，但不可能
    先 7 后 4；以每道 [4,7]、不许跌落的订单开工仍可放行，且核验员能核清
    (7,4) 被哪段规则排除。

无回程差量尺由 :func:`no_backlash_ruler_legacy_flow` 走旧款单表，出单与
放行一律照旧。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from .calibrate import CalibrationCurve
from .hysteresis import (
    DOWN,
    UP,
    DualTable,
    GrinderOrder,
    GrinderStep,
    ReleaseDecision,
    ReleaseLedger,
    RulerRecord,
    RulerRegistry,
    RulerReport,
    SimpleTable,
    Gap,
    Read,
    Start,
    evaluate_order,
)

RULER_ID = "R-练习-07"
PLAIN_ID = "R-无间隙-02"

# 共同整数定义域 3..7。升表 x -> x+2，降表 x -> x-1：
# 生值 5 时，升表给 7、降表给 4（题面锚点）。
_UP_POINTS = [(x, float(x) + 2) for x in range(3, 8)]
_DOWN_POINTS = [(x, float(x) - 1) for x in range(3, 8)]


def exercise_table() -> DualTable:
    return DualTable(RULER_ID, _UP_POINTS, _DOWN_POINTS)


# 工单：两道均要求校值 7（区间 [7,7]），不允许任何跌落。
# 这正对应“容许两道均为 7 且不得下降”——下行只能给出的 4 不在范围内。
def uphill_order() -> GrinderOrder:
    return GrinderOrder(
        (GrinderStep("磨序一", 7.0, 7.0), GrinderStep("磨序二", 7.0, 7.0)),
        max_drop=0.0,
    )


# 每道 [4,7]、不许跌落（用于方向未知的相等读数组）。
def band_order() -> GrinderOrder:
    return GrinderOrder(
        (GrinderStep("磨序一", 4.0, 7.0), GrinderStep("磨序二", 4.0, 7.0)),
        max_drop=0.0,
    )


# --------------------------------------------------------------------------
# 四组经认证记录
# --------------------------------------------------------------------------
def uphill_record(registry: Optional[RulerRegistry] = None) -> RulerRecord:
    """新尺第一道前已上行到 4；两道都读 5（第二次相等，方向沿用 UP）。"""
    events = [Start(4, UP), Read(5, "磨序一"), Read(5, "磨序二")]
    reg = registry or _standalone_registry()
    return reg.open_record(RULER_ID, events)


def downhill_record(registry: Optional[RulerRegistry] = None) -> RulerRecord:
    """第一道之前由 6 下行到 5：经 [5,6] 闭区间的下行游走认证。"""
    events = [Start(6), Gap(5, 6), Read(5, "磨序一"), Read(5, "磨序二")]
    reg = registry or _standalone_registry()
    return reg.open_record(RULER_ID, events)


def uphill_record_tight_order(registry: Optional[RulerRegistry] = None) -> RulerRecord:
    """原上行记录不变，只是工单第二道被机房收紧（见场景三）。"""
    return uphill_record(registry)


def ambiguous_equal_record(registry: Optional[RulerRegistry] = None) -> RulerRecord:
    """起点方向未知（新装），两次相等读 5：UP/DOWN 均可，但同属一条历史。"""
    events = [Start(5), Read(5, "磨序一"), Read(5, "磨序二")]
    reg = registry or _standalone_registry()
    return reg.open_record(RULER_ID, events)


def _standalone_registry() -> RulerRegistry:
    reg = RulerRegistry()
    reg.register_table(exercise_table())
    return reg


# --------------------------------------------------------------------------
# 四组“答案单”
# --------------------------------------------------------------------------
@dataclass
class BacklashCase:
    name: str
    record: RulerRecord
    order: GrinderOrder
    decision: ReleaseDecision
    report: RulerReport


def backlash_order_uphill_release() -> BacklashCase:
    rec = uphill_record()
    order = uphill_order()
    dec = evaluate_order(rec, order)
    return BacklashCase("上行到4后两道均读5", rec, order, dec, rec.report())


def backlash_order_downhill_block() -> BacklashCase:
    rec = downhill_record()
    order = uphill_order()  # 同一张工单
    dec = evaluate_order(rec, order)
    return BacklashCase("由6下行到5", rec, order, dec, rec.report())


def backlash_order_tighter_second_step_block() -> BacklashCase:
    rec = uphill_record_tight_order()
    order = GrinderOrder(
        (GrinderStep("磨序一", 7.0, 7.0), GrinderStep("磨序二", 4.0, 6.0)),
        max_drop=0.0,
    )
    dec = evaluate_order(rec, order)
    return BacklashCase("原记录但第二道最多6", rec, order, dec, rec.report())


def backlash_equal_reads_ambiguous_pair() -> BacklashCase:
    rec = ambiguous_equal_record()
    order = band_order()
    dec = evaluate_order(rec, order)
    return BacklashCase("方向未知的两次相等读数", rec, order, dec, rec.report())


# --------------------------------------------------------------------------
# 无回程差量尺：旧款单表，出单/放行照旧
# --------------------------------------------------------------------------
def no_backlash_ruler_legacy_flow() -> Tuple[RulerRecord, ReleaseDecision]:
    curve = CalibrationCurve(
        PLAIN_ID, [(3, 3.0), (4, 4.0), (5, 5.0), (6, 6.0), (7, 7.0)],
        revision="legacy-single-2026-11-30",
    )
    table = SimpleTable(PLAIN_ID, curve)
    reg = RulerRegistry()
    reg.register_table(table)
    rec = reg.open_record(PLAIN_ID, [Start(4), Read(5, "磨序一"), Read(5, "磨序二")])
    order = GrinderOrder(
        (GrinderStep("磨序一", 5.0, 5.0), GrinderStep("磨序二", 5.0, 5.0)), 0.0
    )
    return rec, evaluate_order(rec, order)


# --------------------------------------------------------------------------
# 交班册演示：把领走的尺号、磨序与签收依据落账并签名
# --------------------------------------------------------------------------
def handoff_ledger_demo(ledger_key: Optional[bytes] = None) -> Tuple[ReleaseLedger, List[dict]]:
    key = ledger_key or b"workshop-handoff-key"
    ledger = ReleaseLedger(key)
    entries: List[dict] = []
    for case in (
        backlash_order_uphill_release(),
        backlash_order_downhill_block(),
        backlash_order_tighter_second_step_block(),
        backlash_equal_reads_ambiguous_pair(),
    ):
        entry = ledger.sign_off(
            case.decision,
            receiver="磨床班-甲",
            note=case.name,
        )
        entries.append(entry)
    return ledger, entries
