"""Exercise the official client against a real local stdio subprocess."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import _bootstrap  # noqa: F401
from mcp import Client, StdioServerParameters

from campus_rag.config import ROOT
from campus_rag.config import load_settings
from campus_rag.runs import json_data
from dataclasses import asdict


FIRST = '按2024年本科学生勤工助学管理办法的最低小时酬金标准，完成12小时工作，最低酬金合计多少元？只作标准乘工时的计算。'
SECOND = '根据2026年本科招生章程，工科类优势学科专业的学费和住宿费预收标准分别是多少？'
OFFLINE_SERVER = """
import runpy
import socket
def guard(connect):
    def checked(sock, address, *args, **kwargs):
        # Windows asyncio implements its internal socket pair over loopback.
        if not isinstance(address, tuple) or address[0] not in ('127.0.0.1', '::1'):
            raise OSError('MCP smoke test forbids external network connections')
        return connect(sock, address, *args, **kwargs)
    return checked
socket.socket.connect = guard(socket.socket.connect)
socket.socket.connect_ex = guard(socket.socket.connect_ex)
def create_connection(address, *args, **kwargs):
    if address[0] not in ('127.0.0.1', '::1'):
        raise OSError('MCP smoke test forbids external network connections')
    return original_create_connection(address, *args, **kwargs)
original_create_connection = socket.create_connection
socket.create_connection = create_connection
runpy.run_module('campus_rag.mcp_server', run_name='__main__')
"""


async def check(config=None, changed_resource=None):
    env = {'PYTHONPATH':str(ROOT / 'src') + os.pathsep + os.environ.get('PYTHONPATH', ''),
           'PYTHONUTF8':'1', 'HF_HUB_OFFLINE':'1', 'TRANSFORMERS_OFFLINE':'1'}
    args = ['-c',OFFLINE_SERVER]
    if config:
        args.extend(['--config', str(config.resolve())])
    params = StdioServerParameters(command=sys.executable, args=args, env=env, cwd=ROOT)
    report = {'seconds':{}, 'external_connections_blocked':True}
    start = perf_counter()
    async with Client(params, mode='legacy', read_timeout_seconds=120) as client:
        report['seconds']['connect'] = perf_counter() - start
        report['protocol'] = client.protocol_version
        report['tools'] = sorted(tool.name for tool in (await client.list_tools()).tools)
        assert report['tools'] == ['calculate','get_evidence','search_knowledge']

        async def call(name, payload, *, fail=False):
            started = perf_counter()
            response = await client.call_tool(name, payload)
            report['seconds'].setdefault(name, []).append(perf_counter()-started)
            assert response.is_error == fail, response.content
            if not fail:
                return (response.structured_content if response.structured_content is not None
                        else json.loads(response.content[0].text))

        first = await call('search_knowledge', {'question':FIRST})
        second = await call('search_knowledge', {'question':SECOND})
        rate = next(fact for fact in first['facts'] if fact['value']=='24' and fact['unit']=='元/小时'
                    and '勤工助学' in fact['subject'])
        context = first['context_id']
        excerpt = await call('get_evidence', {'context_id':context, 'evidence_id':rate['evidence_id']})
        assert '勤工助学' in excerpt['title']
        foreign = next(item for item in second['evidence']
                       if item['evidence_id'] not in {row['evidence_id'] for row in first['evidence']})
        await call('get_evidence', {'context_id':context, 'evidence_id':foreign['evidence_id']}, fail=True)
        plan = {'table_id':None, 'steps':[
            {'id':'rate','op':'lookup','fact_id':rate['fact_id']},
            {'id':'hours','op':'lookup','literal':'12','unit':'小时'},
            {'id':'result','op':'multiply','inputs':['rate','hours']}], 'output':'result'}
        payload = {'context_id':context, 'plan':plan}
        first_result = await call('calculate', payload)
        assert first_result['ok'] and first_result['value'] == '288' and first_result['unit'] == '元'
        assert await call('calculate', payload) == first_result
        await call('calculate', {**payload,'plan':{**plan,'facts':[]}}, fail=True)
        await call('calculate', {**payload,'plan':{
            'steps':[{'id':'x','op':'python'}],'output':'x'}}, fail=True)
        await call('calculate', {**payload,'context_id':'not-a-context'}, fail=True)
        if changed_resource:
            with changed_resource.open('ab') as stream:
                stream.write(b'\n')
            response = await client.call_tool('calculate', payload)
            assert response.is_error and '资源已变化' in response.content[0].text
            report['resource_change_rejected'] = True
        report['answer'] = {key:first_result[key] for key in ('ok','value','unit','expression')}
        report['resource_version'] = first['resource_version']
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--check-resource-change', action='store_true', help='只修改临时副本并验证旧快照失效')
    args = parser.parse_args()
    if args.check_resource_change:
        settings = load_settings(args.config)
        temporary_root = ROOT/'.tmp'
        temporary_root.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=temporary_root) as directory:
            run_dir = Path(directory)
            index_dir = run_dir/'index'
            index_dir.mkdir()
            names = ['records.jsonl','vectors.npy']
            if settings.dense_backend == 'faiss':
                names.extend(['dense.faiss','dense.faiss.json'])
            for name in names:
                shutil.copyfile(settings.index_dir/name,index_dir/name)
            config = run_dir/'settings.json'
            config.write_text(json.dumps({**json_data(asdict(settings)),
                                          'index_dir':str(index_dir)}, ensure_ascii=False), encoding='utf-8')
            result = asyncio.run(check(config, index_dir/'records.jsonl'))
    else:
        result = asyncio.run(check(args.config))
    report = json.dumps(result,ensure_ascii=False,indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report,encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
