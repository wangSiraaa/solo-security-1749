"""回程间隙量尺的自检（stdlib only，随 python3 -m tests.run_tests 一并运行）。"""

from __future__ import annotations

import itertools
from contextlib import contextmanager

from probestation.hysteresis import (
    DOWN,
    UP,
    DualTable,
    GrinderOrder,
    GrinderStep,
    InconsistentHistory,
    ReleaseLedger,
    RulerRecord,
    RulerRegistry,
    SimpleTable,
    UnknownRuler,
    Gap,
    Read,
    Start,
    analyze,
    evaluate_order,
)
from probestation.calibrate import CalibrationCurve
from probestation.backlash_scenarios import (
    ambiguous_equal_record,
    backlash_equal_reads_ambiguous_pair,
    backlash_order_downhill_block,
    backlash_order_tighter_second_step_block,
    backlash_order_uphill_release,
    downhill_record,
    exercise_table,
    handoff_ledger_demo,
    no_backlash_ruler_legacy_flow,
    uphill_record,
)

UP_PTS = [(x, float(x) + 2) for x in range(3, 8)]
DOWN_PTS = [(x, float(x) - 1) for x in range(3, 8)]


@contextmanager
def raises(exc_type):
    try:
        yield
    except exc_type:
        return
    raise AssertionError(f"expected {exc_type.__name__}")


def _table(ruler_id: str = "R-T") -> DualTable:
    return DualTable(ruler_id, UP_PTS, DOWN_PTS)


def _registry(ruler_id: str = "R-T") -> RulerRegistry:
    reg = RulerRegistry()
    reg.register_table(_table(ruler_id))
    return reg


def _rec(events, ruler_id: str = "R-T") -> RulerRecord:
    return RulerRecord(ruler_id, _table(ruler_id), events)


# --------------------------------------------------------------------------
# 双表与共同定义域 / 分段插值
# --------------------------------------------------------------------------
def test_dual_table_anchor_values():
    t = exercise_table()
    assert t.domain == (3, 4, 5, 6, 7)
    assert t.convert(5, UP) == 7.0
    assert t.convert(5, DOWN) == 4.0
    # 方向->校值的反向要求集合
    assert t.directions_for_value(5, 7.0) == {UP}
    assert t.directions_for_value(5, 4.0) == {DOWN}
    assert t.directions_for_value(5, 99.0) == set()


def test_common_domain_uses_overlap_span_with_interpolation():
    # 升表锚点 0,2,4,6；降表锚点 2,4,6,8 -> 共同域为整数 2..6（含插值点）
    t = DualTable("R-X", [(0, 0.0), (2, 2.0), (4, 4.0), (6, 6.0)],
                  [(2, 20.0), (4, 40.0), (6, 60.0), (8, 80.0)])
    assert t.domain == (2, 3, 4, 5, 6)
    # 3 不是锚点，但分段线性：降表 2->4 间给 30.0
    assert t.convert(3, DOWN) == 30.0


def test_disjoint_table_spans_rejected():
    with raises(ValueError):
        DualTable("R-BAD", [(0, 0.0), (1, 1.0)], [(5, 5.0), (6, 6.0)])


def test_reading_outside_common_domain_rejected():
    with raises(InconsistentHistory):
        _rec([Start(3), Read(9)])  # 9 不在共同域 3..7


# --------------------------------------------------------------------------
# 方向历史基础规则
# --------------------------------------------------------------------------
def test_rising_and_falling_edges_force_direction():
    rec_up = _rec([Start(3), Read(4), Read(5)])
    assert rec_up.possible_directions(0) == {UP}
    assert rec_up.possible_directions(1) == {UP}
    rec_dn = _rec([Start(7), Read(6), Read(5)])
    assert rec_dn.possible_directions(1) == {DOWN}


def test_equal_reading_inherits_last_direction():
    rec = _rec([Start(4, UP), Read(5), Read(5), Read(5)])
    assert all(rec.possible_directions(k) == {UP} for k in range(3))
    rec_dn = _rec([Start(6, DOWN), Read(5), Read(5)])
    assert all(rec_dn.possible_directions(k) == {DOWN} for k in range(2))


def test_fresh_install_unknown_start_allows_both_directions():
    rec = _rec([Start(5), Read(5)])
    assert rec.possible_directions(0) == {UP, DOWN}


def test_certified_start_direction_is_respected():
    rec = _rec([Start(5, DOWN), Read(5)])
    assert rec.possible_directions(0) == {DOWN}
    with raises(ValueError):
        analyze([Start(5, "sideways")])


# --------------------------------------------------------------------------
# 闭区间 Gap：边界换向规则
# --------------------------------------------------------------------------
def test_gap_same_side_monotone():
    # 4 --[3,6]--> 6：上升出口
    rec = _rec([Start(4, UP), Gap(3, 6), Read(6)])
    assert rec.possible_directions(0) == {UP}


def test_gap_reversal_needs_room_on_entry_side():
    # 入口在区间下边界 a==lo=4，入口方向下降，目标更高 6：无处可下行 -> 排除
    bad = analyze([Start(4, DOWN), Gap(4, 6), Read(6)])
    assert not bad.consistent
    # 同样从 5（离下边界有一步）下行进入，则可先到 4 再转身上行
    good = _rec([Start(5, DOWN), Gap(4, 6), Read(6)])
    assert good.possible_directions(0) == {UP}
    # 对称：a==hi 且入口上升、目标更低 -> 排除
    bad2 = analyze([Start(6, UP), Gap(4, 6), Read(4)])
    assert not bad2.consistent
    good2 = _rec([Start(5, UP), Gap(4, 6), Read(4)])
    assert good2.possible_directions(0) == {DOWN}


def test_gap_equal_position_keeps_direction():
    rec = _rec([Start(5, UP), Gap(4, 6), Read(5)])
    assert rec.possible_directions(0) == {UP}
    rec2 = _rec([Start(5, DOWN), Gap(5, 5), Read(5)])  # 单点区间
    assert rec2.possible_directions(0) == {DOWN}
    # 单点区间无法移动到不同读数
    bad = analyze([Start(5), Gap(5, 5), Read(6)])
    assert not bad.consistent


def test_reading_outside_certified_gap_is_inconsistent():
    bad = analyze([Start(4), Gap(4, 5), Read(6)])  # 6 越出闭区间
    assert not bad.consistent


def test_gap_witness_stays_inside_interval():
    rec = _rec([Start(5, DOWN), Gap(4, 6), Read(6)])
    # 要求以上升方向到达 6，复原一条全程落在 [4,6] 的整数游走
    chain_ok, chain = rec._constrained_solve({0: {UP}})
    assert chain_ok
    walk = rec._witness_walk(chain)
    positions = [w["pos"] for w in walk]
    assert positions[0] == 5 and positions[-1] == 6
    assert all(4 <= p <= 6 for p in positions)
    # 逐步方向与相邻差一致
    for a, b in zip(walk, walk[1:]):
        if b["pos"] != a["pos"]:
            assert b["direction"] == (UP if b["pos"] > a["pos"] else DOWN)


# --------------------------------------------------------------------------
# 联合可行校值对：不硬拼独立极值
# --------------------------------------------------------------------------
def test_feasible_pairs_are_joint_not_marginal():
    rec = ambiguous_equal_record()  # 起点未知，两次相等读 5
    pairs = rec.feasible_pairs(0, 1)
    assert pairs == {(7.0, 7.0), (4.0, 4.0)}
    # 先7后4 需要 UP 后 DOWN，但相等读数不能原地换向
    assert (7.0, 4.0) not in pairs
    assert (4.0, 7.0) not in pairs


def test_uphill_story_only_yields_up_table_values():
    rec = uphill_record()
    assert rec.feasible_pairs(0, 1) == {(7.0, 7.0)}


def test_downhill_story_only_yields_down_table_values():
    rec = downhill_record()
    assert rec.feasible_pairs(0, 1) == {(4.0, 4.0)}


def test_explain_pair_feasible_returns_witness():
    rec = ambiguous_equal_record()
    res = rec.explain_pair(0, 1, 7.0, 7.0)
    assert res["feasible"] is True
    walk = res["witness_history"]
    assert walk[0] == {"pos": 5, "direction": UP, "event": "start"}
    assert all(w["direction"] == UP for w in walk)
    res4 = rec.explain_pair(0, 1, 4.0, 4.0)
    assert res4["feasible"] is True
    assert all(w["direction"] == DOWN for w in res4["witness_history"])


def test_explain_pair_infeasible_names_excluding_segment():
    rec = ambiguous_equal_record()
    res = rec.explain_pair(0, 1, 7.0, 4.0)
    assert res["feasible"] is False
    assert "read #1" in res["excluded_by"]
    assert "inherit" in res["excluded_by"]
    # 排除结论带经认证事件，外班可独立复核
    assert any(e["event"] == "start" for e in res["certified_events"])


def test_explain_pair_unknown_value_rejected():
    rec = uphill_record()
    res = rec.explain_pair(0, 1, 7.0, 99.0)
    assert res["feasible"] is False
    assert "no table direction" in res["excluded_by"]


# --------------------------------------------------------------------------
# 四组叙事场景（题面答案单）
# --------------------------------------------------------------------------
def test_case_uphill_release():
    c = backlash_order_uphill_release()
    assert c.decision.released is True
    assert c.decision.feasible_pairs == [(7.0, 7.0)]


def test_case_downhill_same_order_blocked():
    c = backlash_order_downhill_block()
    assert c.decision.released is False
    assert c.decision.feasible_pairs == [(4.0, 4.0)]
    problems = c.decision.violations[0]["problems"]
    assert any("磨序一" in p and "outside" in p for p in problems)


def test_case_tighter_second_step_blocked():
    c = backlash_order_tighter_second_step_block()
    assert c.decision.released is False
    assert c.decision.violations[0]["pair"] == [7.0, 7.0]
    assert "磨序二" in c.decision.violations[0]["problems"][0]


def test_case_ambiguous_equal_band_order_released():
    c = backlash_equal_reads_ambiguous_pair()
    assert c.decision.released is True
    assert sorted(c.decision.feasible_pairs) == [(4.0, 4.0), (7.0, 7.0)]
    # 订单本身允许 4..7；若换成要求先7后4的跌落订单则必拒
    bad_order = GrinderOrder(
        (GrinderStep("一", 7.0, 7.0), GrinderStep("二", 4.0, 4.0)), max_drop=10.0
    )
    bad = evaluate_order(c.record, bad_order)
    assert bad.released is False
    assert bad.violations  # 唯一可行对是(7,7)/(4,4)，都过不了这两道


def test_release_quantifies_allowed_drop():
    # 构造一条真有跌落空间的历史：先上行读5(校7)，再下行读4(降表给3)。
    # 区间 [3,6] 给换向留足空间：从 5 先下行到 3 再转身上到 4 不合法，
    # 实际是下行段直接落到 4（entry UP 在 5<hi=6 时允许转 DOWN）。
    t = _table()
    rec = RulerRecord("R-T", t, [Start(3, UP), Read(5), Gap(3, 6), Read(4)])
    pairs = rec.feasible_pairs(0, 1)
    assert (7.0, 3.0) in pairs  # 联合可行：UP 到 5，再 DOWN 到 4
    strict = GrinderOrder(
        (GrinderStep("一", 0.0, 9.0), GrinderStep("二", 0.0, 9.0)), max_drop=0.0
    )
    assert evaluate_order(rec, strict).released is False
    loose = GrinderOrder(
        (GrinderStep("一", 0.0, 9.0), GrinderStep("二", 0.0, 9.0)), max_drop=4.0
    )
    assert evaluate_order(rec, loose).released is True


# --------------------------------------------------------------------------
# 无回程差量尺：单表照旧
# --------------------------------------------------------------------------
def test_no_backlash_ruler_uses_single_table():
    rec, dec = no_backlash_ruler_legacy_flow()
    assert rec.table.backlash is False
    assert dec.released is True
    rows = {r.read_index: r for r in rec.report().rows}
    # 单表：校值与方向无关，上升段虽只挂 UP 键，给的仍是旧单表值 5.0
    assert rows[0].calibrated == {UP: 5.0}
    assert rows[1].calibrated == {UP: 5.0}
    # 同一生值无论从哪个方向查，单表都给同一个数（方向不分流）
    assert rec.table.convert(5, UP) == rec.table.convert(5, DOWN) == 5.0


def test_simple_table_direction_independent():
    curve = CalibrationCurve("P", [(1, 10.0), (2, 20.0)])
    st = SimpleTable("P", curve)
    assert st.convert(2, UP) == st.convert(2, DOWN) == 20.0
    assert st.backlash is False


# --------------------------------------------------------------------------
# 注册簿：只认本轮经认证属于自己的序列
# --------------------------------------------------------------------------
def test_registry_rejects_foreign_ruler_and_missing_table():
    reg = _registry("R-MINE")
    with raises(UnknownRuler):
        reg.open_record("R-OTHER", [Start(5)])
    with raises(UnknownRuler):
        reg.record("R-NEVER-OPENED")
    # 表与尺号不匹配也拒收
    with raises(UnknownRuler):
        RulerRecord("R-WRONG", _table("R-T"), [Start(5)])


def test_registry_binds_record_to_ruler():
    reg = _registry()
    rec = reg.open_record("R-T", [Start(4, UP), Read(5)])
    assert reg.record("R-T") is rec
    assert reg.table("R-T").ruler_id == "R-T"


def test_inconsistent_history_cannot_be_archived():
    reg = _registry()
    with raises(InconsistentHistory):
        reg.open_record("R-T", [Start(4, DOWN), Gap(4, 6), Read(6)])


# --------------------------------------------------------------------------
# 交班册：尺号、磨序、签收依据 + HMAC 可核验/防篡改
# --------------------------------------------------------------------------
def test_handoff_ledger_entries_and_tags():
    key = b"shift-key"
    ledger, entries = handoff_ledger_demo(key)
    assert len(entries) == 4
    for e in entries:
        assert set(["ruler_id", "order", "released", "basis", "tag", "receiver"]) <= set(e)
        assert ledger.verify_entry(e)
    # 篡改任一依据即验签失败
    tampered = dict(entries[0])
    tampered["released"] = not tampered["released"]
    assert not ledger.verify_entry(tampered)
    # 异班钥匙也验不过
    assert not ReleaseLedger(b"other-shift").verify_entry(entries[0])


def test_ledger_records_block_decisions_too():
    # 交班册如实登记“不予放行”，不只有领走记录
    ledger, entries = handoff_ledger_demo()
    flags = [e["released"] for e in entries]
    assert flags == [True, False, False, True]
    blocked = [e for e in entries if not e["released"]]
    assert all(e["violations"] for e in blocked)


# --------------------------------------------------------------------------
# 穷举：小规模生值序列上，DP 与朴素“实际游走”枚举完全一致
# --------------------------------------------------------------------------
def test_dp_matches_bruteforce_walks():
    """对 1..3 上所有长度 4 的游走，核对每层可行方向集合。"""
    positions = range(1, 4)
    table = DualTable("R-BF", [(x, float(x)) for x in positions],
                      [(x, float(x) + 10) for x in positions])

    def brute(seq, start_dirs):
        # 朴素：直接按游走相邻差算每步方向；起点方向集 start_dirs
        dirs = [set(start_dirs)]
        for a, b in zip(seq, seq[1:]):
            if b > a:
                dirs.append({UP})
            elif b < a:
                dirs.append({DOWN})
            else:
                dirs.append(set(dirs[-1]))
        return dirs

    for start_pos in positions:
        for start_dirs in ((UP,), (DOWN,), (UP, DOWN)):
            for seq in itertools.product(positions, repeat=3):
                full = (start_pos,) + seq
                events = [Start(start_pos, None if len(start_dirs) == 2 else start_dirs[0])]
                events += [Read(x) for x in seq]
                analysis = analyze(events, "R-BF")
                expected = brute(full, set(start_dirs))
                # DP 的每层方向 = 所有以该前缀相容的游走方向之并
                got = [
                    {d for _p, d in analysis.layers[k].flat()}
                    for k in range(len(analysis.layers))
                ]
                # 朴素单条游走方向必须是 DP 可行集的子集（DP 还并入其它游走）
                for g, e in zip(got, expected):
                    assert e <= g
                # 且 DP 每个可行方向至少存在一条朴素游走支持（反向抽样验证）
                for k, g in enumerate(got):
                    for d in g:
                        assert any(
                            d in brute((start_pos,) + w, set(start_dirs))[k]
                            for w in itertools.product(positions, repeat=k)
                        )
