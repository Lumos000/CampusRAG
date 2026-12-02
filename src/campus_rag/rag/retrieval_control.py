from __future__ import annotations

import json
import re

from campus_rag.tools.temporal import question_periods


CLAUSE = r'第\s*[一二三四五六七八九十百\d\s]+条'
OBJECT = r'[“「"]([^”」"]+)[”」"]'


def compact(text):
    return re.sub(r'\s+', '', text)


def ranking_question(question):
    format_section, marker, body = question.strip().partition('【检索问题】')
    if marker and format_section.startswith('【答复格式】') and body.strip():
        return body.strip()
    return question


def missing_evidence(question, evidence, route, prepared):
    if not evidence:
        return ['没有候选证据']
    missing = []
    titles = re.findall(r'《([^》]+)》', question)
    for title in titles:
        if not any(compact(title) in compact(item.title) for item in evidence):
            missing.append('来源未覆盖：' + title)
    material = prepared or evidence
    text = compact('\n'.join(item.text for item in material))
    for clause in re.findall(CLAUSE, question):
        if compact(clause) not in text:
            missing.append('未找到条款：' + clause)
    for name in re.findall(OBJECT, question):
        if compact(name) not in text:
            missing.append('对象未覆盖：' + name)
    if route == 'prepare_numeric' and not any(item.table_id is not None for item in material):
        units = re.findall(r'(?:多少|几)(元|人|名|个|门|本|学分|学时|小时)', question)
        quantity = r'(?:\d[\d.,]*|[零〇一二两三四五六七八九十百千万]+)'
        count_units = {'个', '名', '人'}
        if count_units.intersection(units):
            units = list(count_units.union(units))
        has_number = (any(re.search(quantity+unit, text) for unit in units) if units else
                      bool(re.search(r'\d|'+quantity+r'(?:元|人|名|个|门|本|学分|学时|小时)', text)))
        if not has_number:
            missing.append('未找到所问数值或适用表格')
    return missing


def rewrite_query(question):
    # Keep both labeled sections while putting the user-selected retrieval
    # question first for models that truncate long inputs.
    format_section, separator, retrieval_section = question.strip().partition('【检索问题】')
    if separator and format_section.startswith('【答复格式】') and retrieval_section.strip():
        return f'【检索问题】{retrieval_section.strip()}\n{format_section.strip()}'
    # Standalone conversational framing is the only text that may be removed.
    framing = (r'^(?:请问[，,：:]?|我想了解一下[，,：:]?|麻烦帮我查一下[，,：:]?|'
               r'我想(?:先)?核实公开资料(?:里的原文)?(?:并确认出处|，再确认引用来源)?[；;。]|'
               r'请先查阅校园公开资料并给出可核对的出处[；;。])\s*')
    rewritten = question.strip()
    for _ in range(2):
        rewritten = re.sub(framing, '', rewritten).strip()
    return rewritten


def control_action(raw, original):
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError):
        return 'invalid', original
    if not isinstance(obj, dict) or set(obj) - {'action', 'query'}:
        return 'invalid', original
    action = obj.get('action')
    if action == 'rewrite':
        rewritten = rewrite_query(original)
        if (obj.get('query') == rewritten and rewritten != original
                and set(question_periods(rewritten)) == set(question_periods(original))):
            return action, rewritten
    if action in ('continue', 'expand', 'clarify') and 'query' not in obj:
        return action, original
    return 'invalid', original
