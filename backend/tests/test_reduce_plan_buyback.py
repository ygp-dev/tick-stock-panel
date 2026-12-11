"""出售已回购股份计划的识别与窗口 — 「回购」不等于「非减持」。

背景: 东财把「出售已回购股份的预披露公告」归在「股东/实际控制人股份减持」分类下,
同花顺 / Wind 的增减持计划也计入, 但标题既不含 "减持" 又含 "回购", 早先的规则
两道门同时把它拦掉, 导致策略放过了正在被集中竞价抛售的标的 (002111 威海广泰)。
"""
from __future__ import annotations

import random
from datetime import date, timedelta

from app.services.reduce_plan_sync import (
    _add_months,
    _extract,
    classify_title,
    plan_window,
)


def _weekday_calendar(start: date, days: int) -> list[date]:
    out: list[date] = []
    cursor = start
    while len(out) < days:
        if cursor.weekday() < 5:
            out.append(cursor)
        cursor += timedelta(days=1)
    return out


def test_buyback_plan_titles_in_all_three_wording_variants():
    """计划公告有三种写法, 固定子串会漏掉后两种 (实测 002432 / 920639 全漏)。"""
    assert classify_title("威海广泰:以集中竞价方式出售已回购股份的预披露公告") == "plan"
    assert classify_title("华孚时尚:关于以集中竞价方式出售2024年期已回购股份的预披露公告") == "plan"
    # 词序相反: 九安医疗 —— 漏采会让 05-06 的计划消失, 只剩 08-08 的进展被误当计划
    assert classify_title("九安医疗:关于回购股份采取集中竞价方式出售计划的公告") == "plan"
    # 中间插年份 + 提示性: 晨光电缆
    assert classify_title("晨光电缆:关于出售2023年已回购股份的提示性公告") == "plan"


def test_buyback_progress_and_result_are_not_new_plans():
    assert classify_title("威海广泰:关于出售已回购股份的进展公告") is None
    assert classify_title("某公司:关于出售已回购股份计划期限届满暨实施结果的公告") is None
    assert classify_title("晨光电缆:关于首次出售已回购股份的公告") is None
    assert classify_title("九安医疗:关于首次出售已回购股份暨比例达到1%的公告") is None
    assert classify_title("华孚时尚:关于出售2023年期已回购股份比例达1%的公告") is None
    assert classify_title("晨光电缆:关于已回购股份的出售结果公告") is None


def test_extract_reads_stock_code_when_bond_listed_first():
    """公告常同时挂可转债与正股且转债在首位 (123262 / 300563), 只看首项会整条漏采。"""
    records = [
        {
            "title": "神宇股份:关于以集中竞价方式出售已回购股份的预披露公告",
            "columns": [{"column_name": "股东/实际控制人股份减持"}],
            "codes": [{"stock_code": "123262"}, {"stock_code": "300563"}],
            "notice_date": "2026-10-08 00:00:00",
            "art_code": "AN20261008",
        }
    ]
    plans, terms = _extract(records, None)
    assert terms == []
    assert [plan["symbol"] for plan in plans] == ["300563.SZ"]


def test_buyback_termination_closes_window():
    assert classify_title("某公司:关于终止出售已回购股份的公告") == "terminate"


def test_pure_buyback_programme_is_still_ignored():
    """回购方案本身不是减持, 不能被新的分支误收。"""
    assert classify_title("某公司:关于回购公司股份方案的公告") is None
    assert classify_title("某公司:关于以集中竞价交易方式回购股份的回购报告书") is None


def test_plan_window_defaults_to_three_months():
    calendar = _weekday_calendar(date(2026, 9, 1), 90)
    announce = date(2026, 9, 19)
    start, end = plan_window(announce, calendar)
    later = [day for day in calendar if day > announce]
    assert start == later[14]  # 公告后第 15 个交易日
    assert end == _add_months(start, 3)


def test_buyback_window_uses_six_months():
    """指引第 9 号: 出售已回购股份的执行期是 6 个月, 比普通减持的 3 个月长一倍。

    合成日历不含法定节假日, 因此只校验 "6 个月" 这一关系; 真实日期以同步落库为准
    (002111 威海广泰公告 2026-09-19 → 落库 2026-10-19 ~ 2027-04-19, 与披露一致)。
    """
    calendar = _weekday_calendar(date(2026, 9, 1), 90)
    start_six, end_six = plan_window(date(2026, 9, 19), calendar, 6)
    start_three, end_three = plan_window(date(2026, 9, 19), calendar, 3)
    assert start_six == start_three
    assert end_six == _add_months(start_six, 6)
    assert end_six > end_three


def test_short_calendar_falls_back_to_21_days():
    """日历尾部不够 15 个交易日时退化为自然日推算, 不能崩也不能给出离谱区间。"""
    calendar = _weekday_calendar(date(2026, 9, 1), 5)
    start, end = plan_window(date(2026, 9, 19), calendar)
    assert start == date(2026, 9, 19) + timedelta(days=21)
    assert end > start


def test_month_rollover_helpers_are_stable():
    assert _add_months(date(2026, 9, 30), 6) == date(2027, 3, 30)
    assert _add_months(date(2026, 11, 30), 6) == date(2027, 5, 30)
    for _ in range(50):
        day = date(2026, random.randint(1, 12), random.randint(1, 28))
        assert _add_months(_add_months(day, 6), 0) == _add_months(day, 6)
