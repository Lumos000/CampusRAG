"""Run the multiround cases against an actual local CampusRAG HTTP server."""
from __future__ import annotations

import argparse
from decimal import Decimal
import json
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

import _bootstrap  # noqa: F401

from campus_rag.config import ROOT
from campus_rag.runs import append_run
from campus_rag.evaluation import normalize_excerpt


def check_reply(case, reply, run):
    calculation = reply['calculation'] or {}
    value = calculation.get('value')
    outputs = {(item.get('per_unit'), Decimal(item['value']), item['unit'])
               for item in calculation.get('outputs', [])}
    sources = case.get('sources', [case['source']] if 'source' in case else [])
    return {
        'status':reply['status']==case.get('status','answered'),
        'history':bool(run['history_turns'])==case.get('history',False),
        'source':all(any(source in ref for ref in reply['references']) for source in sources),
        'value':'value' not in case or (value is not None and Decimal(value)==Decimal(case['value'])),
        'unit':'unit' not in case or calculation.get('unit')==case['unit'],
        'answers':all(normalize_excerpt(item) in normalize_excerpt(reply['answer'])
                      for item in case.get('answer_contains', [])),
        'outputs':all((item['period'],Decimal(item['value']),item['unit']) in outputs
                      for item in case.get('outputs', [])),
        'budget':reply['retrieval_rounds'] <= 2 and reply['model_calls'] <= 3,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--cases', type=Path, default=ROOT/'data/eval/incremental/dialogues.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    base = f'http://127.0.0.1:{args.port}'
    opener = build_opener(ProxyHandler({}))

    def request(path, method='GET', payload=None):
        body = json.dumps(payload).encode() if payload is not None else None
        req = Request(base+path, method=method, data=body, headers={'Content-Type':'application/json'})
        try:
            with opener.open(req, timeout=120) as response:
                return json.load(response) if response.status != 204 else None
        except HTTPError as exc:
            raise RuntimeError(f'{method} {path} returned {exc.code}') from exc

    if request('/health') != {'ready':True,'busy':False}:
        raise RuntimeError('服务未就绪或正在处理另一请求')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text('', encoding='utf-8')
    for dialogue in json.loads(args.cases.read_text(encoding='utf-8'))['dialogues']:
        sessions = [request('/v1/sessions', 'POST')['id']]
        try:
            for turn, case in enumerate(dialogue['turns'],1):
                if case.get('new_session'):
                    sessions.append(request('/v1/sessions', 'POST')['id'])
                start = perf_counter()
                reply = request('/v1/ask', 'POST', {'question':case['question'],'session_id':sessions[-1]})
                wall_seconds = perf_counter() - start
                run = request('/v1/runs/'+reply['request_id'])
                gates = check_reply(case, reply, run)
                row = {'dialogue':dialogue['id'],'turn':turn,'case':case,'reply':reply,
                       'run':run, 'http_wall_seconds':wall_seconds,'checks':gates}
                if case.get('history'):
                    row['without_history'] = request('/v1/ask','POST',{'question':case['question']})
                append_run(args.output, row)
            for session in sessions:
                stored = request('/v1/sessions/'+session)['history']
                assert len(stored) <= 3 and stored
        finally:
            for session in sessions:
                request('/v1/sessions/'+session, 'DELETE')
        print(dialogue['id'], flush=True)


if __name__ == '__main__':
    main()
