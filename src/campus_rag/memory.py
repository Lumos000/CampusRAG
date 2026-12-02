from __future__ import annotations

import json
import re
import sqlite3
from uuid import uuid4

from campus_rag.tools.temporal import question_periods


HISTORY_TURNS = 3
HISTORY_TOKENS = 1024
TITLE = r'《([^》]+)》'
FOLLOWUP = re.compile(r'^(?:那么|那|改成|换成|其中|按同一份|同一份|该(?:文件|办法|规定|通知)|这(?:份|个)|上述|上面)')
PERIOD_ONLY = re.compile(r'(?:那么|那|换成|改成)?[\s，,]*(?:20\d{2}(?:年)?(?:[-—至]20\d{2}(?:年|学年)?)?)[\s，,]*(?:呢|的呢)?[？?。]?')
INPUT = re.compile(r'(?:我(?:的)?|本人(?:的)?|假设|设定)(?P<label>[^，。；？！,;?]{1,60}?)'
                   r'(?:为|是|等于)\s*(?P<value>\d+(?:\.\d+)?\s*'
                   r'(?:学分|学时|小时|分钟|万元|元|人|名|个|次|%|％))')


def bounded_history(history, count_tokens):
    selected = []
    for turn in reversed(history[-HISTORY_TURNS:]):
        candidate = [turn, *selected]
        prompt = '\n'.join(f"用户：{item['question']}" for item in candidate)
        if count_tokens(prompt) > HISTORY_TOKENS:
            break
        selected = candidate
    return selected


def resolve_followup(question, history, count_tokens):
    current = question.strip()
    if ((not FOLLOWUP.match(current) and not PERIOD_ONLY.fullmatch(current)) or re.search(TITLE, current)):
        return question, []
    turns = bounded_history(history, count_tokens)
    if not turns:
        return None, []
    prior = turns[-1]
    previous = prior['question']
    periods = question_periods(current)
    old_periods = question_periods(previous)
    if PERIOD_ONLY.fullmatch(current) and len(periods) == len(old_periods) == 1:
        old = old_periods[0]
        anchor = prior
        if PERIOD_ONLY.fullmatch(previous):
            anchor = next((item for item in reversed(turns[:-1]) if not PERIOD_ONLY.fullmatch(item['question'])), None)
            if not anchor or len(question_periods(anchor['question'])) != 1:
                return None, []
            previous = anchor['question']
            old = question_periods(previous)[0]
        if any(old.split('-')[0] in title for title in re.findall(TITLE, previous)):
            return None, []
        ending = r'(?!\d|\s*(?:万元|元|人|名|个|次|学分|学时|%|％))'
        pattern = re.escape(old).replace(r'\-', r'年?[-—至]') + ending
        updated, count = re.subn(pattern, periods[0], previous)
        return (updated, list(dict.fromkeys([anchor['turn'], prior['turn']]))) if count == 1 else (None, [])

    explicit_reference = re.match(r'^(?:那么|那)?[\s，,]*(?:按)?(?:同一份|该(?:文件|办法|规定|通知)|这份(?:文件|办法|规定|通知)?|其中|上述(?:文件|办法|规定|通知)?)', current)
    if not explicit_reference:
        # A new question can use a conversational connector without referring back.
        if re.match(r'^(?:另外|那么|那)[\s，,]*(?:请问|南邮|学校|本科|研究生|如何|怎样)', current):
            return question, []
        return None, []
    source_turn = prior
    titles = list(dict.fromkeys(re.findall(TITLE, previous)))
    if not titles and FOLLOWUP.match(previous):
        for earlier in reversed(turns[:-1]):
            titles = list(dict.fromkeys(re.findall(TITLE, earlier['question'])))
            if titles or not FOLLOWUP.match(earlier['question']):
                source_turn = earlier
                break
    if len(titles) != 1:
        return None, []
    if periods and any(period not in periods for period in question_periods(titles[0])):
        return None, []
    old_periods = old_periods or question_periods(source_turn['question'])
    scope = '' if periods or not old_periods else '、'.join(old_periods) + '，'
    body = current[explicit_reference.end():].lstrip('，, ')
    if not body or body in {'呢', '呢？', '？', '?'}:
        return None, []
    supplied = {}
    if re.search(r'按我(?:之前|刚才)(?:给出|提供)的(?:条件|数据)', body):
        supplied = dict(INPUT.findall(previous))
        if not supplied:
            return None, []
        body = re.sub(r'按我(?:之前|刚才)(?:给出|提供)的(?:条件|数据)[，,]?', '', body)
    overridden = dict(INPUT.findall(body))
    inputs = ''.join(f'我{label}为{value}，' for label, value in supplied.items()
                     if label not in overridden)
    return f'按《{titles[0]}》，{scope}{inputs}{body}', list(dict.fromkeys([source_turn['turn'], prior['turn']]))


class RunStore:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.row_factory = sqlite3.Row
        self.connection.executescript('''
            PRAGMA foreign_keys = ON;
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                last_turn INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS turns (
                session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                turn INTEGER NOT NULL, question TEXT NOT NULL, response TEXT NOT NULL,
                PRIMARY KEY(session_id, turn)
            );
            CREATE TABLE IF NOT EXISTS runs (
                request_id TEXT PRIMARY KEY,
                session_id TEXT REFERENCES sessions(id) ON DELETE CASCADE,
                summary TEXT NOT NULL
            );
        ''')

    def create_session(self):
        session_id = uuid4().hex
        with self.connection:
            self.connection.execute('INSERT INTO sessions(id) VALUES (?)', (session_id,))
        return {'id': session_id}

    def sessions(self):
        return [dict(row) for row in self.connection.execute(
            'SELECT id, created_at FROM sessions ORDER BY rowid DESC')]

    def history(self, session_id):
        if not self.connection.execute('SELECT 1 FROM sessions WHERE id=?', (session_id,)).fetchone():
            raise KeyError(session_id)
        return [{**json.loads(row['response']), 'turn': row['turn'], 'question': row['question']}
                for row in self.connection.execute(
                    'SELECT turn, question, response FROM turns WHERE session_id=? ORDER BY turn',
                    (session_id,))]

    def delete_session(self, session_id):
        with self.connection:
            if not self.connection.execute('DELETE FROM sessions WHERE id=?', (session_id,)).rowcount:
                raise KeyError(session_id)

    def save(self, summary, session_id=None, question=None, response=None):
        with self.connection:
            self.connection.execute('INSERT INTO runs VALUES (?, ?, ?)', (
                summary['request_id'], session_id, json.dumps(summary, ensure_ascii=False)))
            if session_id and response is not None:
                self.connection.execute('UPDATE sessions SET last_turn=last_turn+1 WHERE id=?', (session_id,))
                turn = self.connection.execute('SELECT last_turn FROM sessions WHERE id=?', (session_id,)).fetchone()[0]
                self.connection.execute('INSERT INTO turns VALUES (?, ?, ?, ?)',
                                        (session_id, turn, question, json.dumps(response, ensure_ascii=False)))
                self.connection.execute('DELETE FROM turns WHERE session_id=? AND turn<=?',
                                        (session_id, turn-HISTORY_TURNS))

    def run(self, request_id):
        row = self.connection.execute('SELECT summary FROM runs WHERE request_id=?', (request_id,)).fetchone()
        if row is None:
            raise KeyError(request_id)
        return json.loads(row[0])
