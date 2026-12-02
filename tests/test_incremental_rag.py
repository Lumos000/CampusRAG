import asyncio
from decimal import Decimal
from threading import Event
from types import SimpleNamespace
import json

import numpy as np
import pytest

from campus_rag.config import Settings
from campus_rag.database import Repository
from campus_rag.evaluation import retrieval_metrics
from campus_rag.index.hybrid import HybridIndex, build_faiss, load_faiss
from campus_rag.memory import RunStore, bounded_history, resolve_followup
from campus_rag.rag.retrieval_control import control_action
from campus_rag.rag.generator import ContextBudgetError, TransformersGenerator
from campus_rag.rag.numeric import NumericEngine, published_lookup
from campus_rag.rag.service import RAGService
from campus_rag.types import AnswerResult, CalculationResult, Evidence


def test_retrieval_metrics_count_unique_annotated_evidence():
    metrics = retrieval_metrics(['x', 'x', 'a', 'z'], ['a', 'b'])
    assert metrics['Hit@5'] == 1 and metrics['Recall@5'] == .5
    assert metrics['MRR@20'] == .5
    assert retrieval_metrics(list(range(20)) + ['a'], ['a'])['MRR@20'] == 0
    assert retrieval_metrics(['a'], []) is None


def test_faiss_filters_exactly_before_ranking(tmp_path):
    pytest.importorskip('faiss')
    records = [
        dict(id=str(i), text=text, title=title, published_at=date, table_id=table,
             doc_id=i, source_url='https://example.edu')
        for i, (title, date, text, table) in enumerate([
            ('甲办法2024-2025学年','2024-09-01','甲资料',None),
            ('乙办法2024-2025学年','2024-09-01','乙资料',None),
            ('丙办法2023学年','2023-09-01','丙资料',None),
            ('甲办法2024-2025学年','2024-09-01','导航',7),
        ])
    ]
    vectors = np.zeros((len(records), 512), dtype=np.float32)
    vectors[:, :2] = [[.6, .8], [.8, .6], [1, 0], [.9, .4]]
    query_vector = np.zeros((1, 512), dtype=np.float32)
    query_vector[0, 0] = 1
    embedder = SimpleNamespace(encode_queries=lambda _: query_vector)
    (tmp_path / 'records.jsonl').write_text('\n'.join(map(json.dumps, records)), encoding='utf-8')
    np.save(tmp_path / 'vectors.npy', vectors)
    build_faiss(tmp_path)
    numpy_index = HybridIndex(records, vectors, embedder)
    faiss_index = HybridIndex(records, vectors, embedder)
    for index in (numpy_index, faiss_index):
        index.navigation_tables.add(7)
    faiss_index.faiss_index = load_faiss(tmp_path, vectors)
    for query, expected in [
        ('2024年《甲办法》', ['0']),
        ('2024-2025学年《甲办法》《乙办法》', ['1', '0']),
        ('2024年《甲办法》《未收录办法》', ['1', '0']),
        ('2023年', ['2']),
        ('2030年', []),
    ]:
        results = [index.search(query, mode='dense', final_top_k=50) for index in (numpy_index, faiss_index)]
        assert [[item.evidence_id for item in result] for result in results] == [expected, expected]
        assert [item.score for item in results[0]] == pytest.approx([item.score for item in results[1]], abs=1e-5)
    (tmp_path / 'records.jsonl').write_text('{}\n', encoding='utf-8')
    with pytest.raises(ValueError, match='不匹配'):
        load_faiss(tmp_path, vectors)


def test_pure_modes_only_search_the_selected_branch(monkeypatch):
    record = dict(id='e', doc_id=1, text='奖学金', title='办法', source_url='https://example.edu')
    index = HybridIndex([record])
    def unexpected(*_args):
        pytest.fail('unused branch ran')
    monkeypatch.setattr(index, '_dense_search', unexpected)
    assert index.search('奖学金', mode='bm25')[0].evidence_id == 'e'
    monkeypatch.setattr(index, '_dense_search', lambda *_: [(0, 1)])
    monkeypatch.setattr(index.bm25, 'search', unexpected)
    assert index.search('奖学金', mode='dense')[0].evidence_id == 'e'


@pytest.mark.parametrize('first, second, query, rounds, status', [
    ([], ['甲'], '请问《甲》的奖项条件？', 2, 'answered'),
    (['甲'], ['乙'], '《甲》《乙》的奖项条件？', 2, 'answered'),
    (['甲'], [], '《甲》的奖项条件？', 1, 'answered'),
    ([], [], '《没有收录》的奖项条件？', 2, 'refused'),
])
def test_agent_retrieval_budget_and_source_coverage(tmp_path, first, second, query, rounds, status):
    calls = []
    def search(query, *limits, **_):
        calls.append((query, limits))
        titles = first if len(calls) == 1 else second
        return [Evidence(title, f'{title}奖项条件是按时提交。', 1, ord(title), title, 'https://example.edu')
                for title in titles]
    settings = Settings(tmp_path/'kb.db', tmp_path, tmp_path, tmp_path, tmp_path, agentic_retrieval=True)
    generator = SimpleNamespace(generate=lambda *a, **k: '{"sentence_ids":["S1","S2"]}')
    with Repository(settings.database_path) as repository:
        repository.initialize()
        service = RAGService(settings, SimpleNamespace(search=search), generator, repository.connection)
        service.answer(query)
        summary = service.run_summary()
        assert summary['status'] == status
        assert len(calls) == len(summary['retrievals']) == rounds
        assert len(summary['model_calls']) == int(status == 'answered')
        if not first and second:
            assert calls[0][1] == calls[1][1] and calls[1][0] == '《甲》的奖项条件？'
        if first and second:
            assert calls[1][1] == (80,80,40,12) and set(summary['retrieved']) == {'甲','乙'}
        if rounds == 2:
            with pytest.raises(RuntimeError, match='预算'):
                service._search(query, [], (40,40,25,8))


def test_control_rejects_invalid_json_and_constraint_drift():
    original = '请问2024年《甲》内“乙”低于3元且排除丁吗？'
    assert control_action('not JSON', original) == ('invalid', original)
    assert control_action('{"action":"continue"}', original) == ('continue', original)
    for unsafe in ('2025年《甲》内“乙”低于3元且排除丁吗？',
                   '2024年《甲》内“乙”高于3元吗？', '2024年《丙》内“乙”低于3元？'):
        assert control_action(json.dumps({'action':'rewrite','query':unsafe}), original) == ('invalid', original)
    assert control_action(json.dumps({'action':'rewrite','query':original[2:]}), original) == ('rewrite', original[2:])
    labeled = '【答复格式】请列来源，排除2025年。\n【检索问题】2024年《甲》内“乙”须低于3元吗？'
    rewritten = '【检索问题】2024年《甲》内“乙”须低于3元吗？\n【答复格式】请列来源，排除2025年。'
    # Reordering retains all text. The query-period comparison preserves
    # the set of time constraints even when they change order.
    assert control_action(json.dumps({'action':'rewrite','query':rewritten}), labeled) == ('rewrite', rewritten)


def test_model_control_and_numeric_repair_share_three_call_budget(tmp_path):
    calls = []
    responses = iter(['invalid control', 'invalid plan', json.dumps({
        'table_id':None, 'steps':[{'id':'fee','op':'lookup','fact_id':'f1'}], 'output':'fee'})])
    source = Evidence('fee', '甲费用为24元。', 1, 1, '甲', 'https://example.edu')
    def generate(*args, **kwargs):
        calls.append(kwargs['max_new_tokens'])
        return next(responses)
    results = iter([[], [source]])
    settings = Settings(tmp_path/'kb.db', tmp_path, tmp_path, tmp_path, tmp_path,
                        agentic_retrieval=True, agent_model_control=True)
    with Repository(settings.database_path) as repository:
        repository.initialize()
        service = RAGService(settings, SimpleNamespace(search=lambda *args, **kwargs: next(results)),
                             SimpleNamespace(generate=generate), repository.connection)
        answer = service.answer('甲费用是多少元？')
        assert answer.calculation.value == Decimal('24')
        assert calls[0] == 256 and len(calls) == 3
        assert service.run_summary()['repair_count'] == 1


def test_labeled_question_keeps_scope_and_reranks_using_question_section(tmp_path):
    original = '【答复格式】请注明校方的文件出处。\n【检索问题】2024年“校园一卡通”之外怎样入馆？'
    decoy = Evidence('other', '图书馆馆藏公开。', 1, 1, '图书馆', 'https://example.edu', published_at='2024-01-01')
    target = Evidence('entry', '“校园一卡通”入馆或人脸识别入馆。', 1, 2, '入馆须知',
                      'https://example.edu/entry', published_at='2024-01-01')
    calls = []
    def search(query, *limits, time_range):
        calls.append(query)
        assert time_range == ['2024'] and limits == (40,40,25,8)
        return [decoy] if len(calls) == 1 else [target]
    def score(query, snippets):
        assert query == '2024年“校园一卡通”之外怎样入馆？'
        return [float('校园一卡通' in snippet) for snippet in snippets]
    settings = Settings(tmp_path/'kb.db', tmp_path, tmp_path, tmp_path, tmp_path, agentic_retrieval=True)
    with Repository(settings.database_path) as repository:
        repository.initialize()
        index = SimpleNamespace(search=search,reranker=SimpleNamespace(score=score))
        generator = SimpleNamespace(generate=lambda *a,**k: '{"sentence_ids":["S1"]}')
        service = RAGService(settings,index,generator,repository.connection)
        reply = service.answer(original)
        assert '人脸识别' in reply.answer
        assert calls[1].startswith('【检索问题】2024年') and '请注明校方的文件出处' in calls[1]


def test_runs_identify_exception_node(tmp_path):
    settings = Settings(tmp_path/'kb.db', tmp_path, tmp_path, tmp_path, tmp_path)
    def search(*args, **kwargs):
        raise RuntimeError('internal details')
    with Repository(settings.database_path) as repository:
        repository.initialize()
        service = RAGService(settings, SimpleNamespace(search=search), None, repository.connection)
        with pytest.raises(RuntimeError):
            service.answer('问题')
        summary = service.run_summary()
        assert summary['status'] == 'error'
        assert summary['failure_reason'] == 'RuntimeError'
        assert summary['nodes'][0]['name'] == 'retrieve' and summary['nodes'][0]['error'] == 'RuntimeError'
        assert 'internal details' not in json.dumps(summary)


def test_history_switches_year_ignores_assistant_numbers_and_preserves_user_inputs():
    history = [{'turn':1,'question':'2024年按《甲办法》，我提供的基数为3元，比例是多少？',
                'answer':'5000元，错误历史。'}]
    assert resolve_followup('那2025年呢？', history, len) == (
        '2025年按《甲办法》，我提供的基数为3元，比例是多少？', [1])
    resolved, turns = resolve_followup('该办法按我之前提供的条件，合计多少元？', history, len)
    assert '3元' in resolved and '5000' not in resolved and turns == [1]
    resolved, _ = resolve_followup('该办法按我之前提供的条件，我提供的基数为4元，合计多少元？', history, len)
    assert '4元' in resolved and '3元' not in resolved
    assert resolve_followup('另外想问图书馆开放时间。', history, len)[1] == []
    assert resolve_followup('图书馆开放时间是什么？', history, len)[1] == []
    assert resolve_followup('该办法如何办理？', history, lambda _: 1025)[0] is None
    assert len(bounded_history(history * 4, len)) == 3


def test_history_uses_original_question_for_successive_year_switches():
    history = [
        {'turn':1,'question':'2024年《甲办法》的费率？','answer':'无关原文'*1300},
        {'turn':2,'question':'那2025年呢？','answer':'无关原文'*1300},
    ]
    assert resolve_followup('那2026年呢？', history, len) == ('2026年《甲办法》的费率？',[1,2])


def test_token_count_requests_ids_instead_of_encoding_fields():
    def tokenize(messages, **kwargs):
        assert kwargs['return_dict'] is False and kwargs['enable_thinking'] is False
        return [1, 2, 3, 4]
    generator = object.__new__(TransformersGenerator)
    generator.tokenizer = SimpleNamespace(apply_chat_template=tokenize)
    assert generator.count_tokens('文本') == 4


def test_explicit_unquoted_title_respects_the_requested_edition():
    records = [
        dict(id=str(i),doc_id=i,title=title,text='艺术类专业收费标准',
             source_url='https://example.edu')
        for i,title in enumerate(('南京邮电大学2025年普通本科招生章程',
                                 '南京邮电大学2026年普通本科招生章程','2026年收费标准'))]
    index = HybridIndex(records)
    assert [e.doc_id for e in index.search('2026年南京邮电大学普通本科招生章程中，学费标准？',mode='bm25')] == [1]
    assert index.declared_title('2026年招生简章有什么规定？',['2026']) is None


def test_published_lookup_preserves_metric_scope_and_does_not_guess():
    evidence = [Evidence('policy', '硕士生：5名，每学年奖学金标准为7000元/人；'
                         '博士生：6名，每学年奖学金标准为9000元/人。',
                         1,1,'甲奖学金办法','https://example.edu')]
    facts = NumericEngine.text_facts(evidence)
    question = '按《甲奖学金办法》，博士生每人每学年的奖励标准是多少元？'
    plan = published_lookup(question,facts,[],'甲奖学金办法')
    assert facts[plan.steps[0]['fact_id']]['value'] == '9000'
    assert published_lookup(question.replace('奖励','学费'),facts,[],'甲奖学金办法') is None
    assert published_lookup(question.replace('学年','年'),facts,[],'甲奖学金办法') is None
    assert published_lookup(question+'排除博士生。',facts,[],'甲奖学金办法') is None
    assert published_lookup(question.replace('博士生','非博士生'),facts,[],'甲奖学金办法') is None
    assert published_lookup(question.replace('博士生','博士生和硕士生'),facts,[],'甲奖学金办法') is None


def test_published_limits_require_the_same_explicit_subject_in_both_periods():
    evidence = [Evidence('policy', '实验设备使用时间原则上每周不超过8小时，每月不超过40小时。',
                         1,1,'实验室预约办法','https://example.edu')]
    facts = NumericEngine.text_facts(evidence)
    question = '按《实验室预约办法》，实验设备使用时间每周和每月各不得超过多少小时？'
    plan = published_lookup(question,facts,[],'实验室预约办法')
    assert plan.steps[-1]['op'] == 'report'
    assert [facts[s['fact_id']]['value'] for s in plan.steps[:-1]] == ['8','40']
    assert published_lookup(question.replace('实验设备使用时间','教职工培训时间'),facts,[],'实验室预约办法') is None


def test_compact_context_retains_complete_protected_spans_per_source(tmp_path):
    settings = Settings(tmp_path/'kb.db', tmp_path, tmp_path, tmp_path, tmp_path,
                        agentic_retrieval=True,max_context_tokens=600)
    with Repository(settings.database_path) as repository:
        repository.initialize()
        service = RAGService(settings, None, SimpleNamespace(count_tokens=len), repository.connection)
        service.last_diagnostics = {}
        question = '《甲办法》《乙办法》第三条中的“工时”规定是什么？'
        texts = ['第三条 工时上限为8小时，特殊情形不得延长。','无关内容'*140,
                 '第三条 工时按周核验，但特定岗位按月复核。','其他事项'*140]
        spans = [Evidence(str(i),text,1,i//2,'甲办法' if i<2 else '乙办法','https://example.edu')
                 for i,text in enumerate(texts)]
        _, prompt = service._text_prompt(question,spans)
        selected, titles = service._fit_text_context(question,spans,prompt)
        assert titles == ['甲办法','乙办法'] and [e.text for e in selected] == [texts[0],texts[2]]
        assert service.last_diagnostics['context_budget']['used_tokens'] <= 600
        service.generator.max_context_tokens = 260
        with pytest.raises(ContextBudgetError):
            service._fit_text_context(question,spans,prompt)


def test_sqlite_restart_retention_and_isolation(tmp_path):
    path = tmp_path / 'runtime.db'
    store = RunStore(path)
    first, other = store.create_session()['id'], store.create_session()['id']
    for turn in range(5):
        store.save({'request_id':str(turn)}, first, '问题', {'answer':'<script>text</script>'})
    store.connection.close()
    store = RunStore(path)
    assert [item['turn'] for item in store.history(first)] == [3,4,5]
    assert store.history(first)[0]['answer'] == '<script>text</script>'
    assert store.history(other) == []
    store.delete_session(first)
    with pytest.raises(KeyError):
        store.history(first)
    with pytest.raises(KeyError):
        store.run('0')
    store.connection.close()


def test_api_busy_until_cancelled_inference_really_finishes(tmp_path, monkeypatch):
    pytest.importorskip('fastapi')
    httpx = pytest.importorskip('httpx')
    from campus_rag import api
    settings = Settings(tmp_path/'kb.db', tmp_path, tmp_path, tmp_path, tmp_path)
    entered, release = Event(), Event()
    request_id = 'a' * 32

    class FakeService:
        def answer(self, question, *, history):
            entered.set()
            assert release.wait(5)
            return AnswerResult(question, '证据', [], calculation=CalculationResult(True, Decimal('0.10')))

        def run_summary(self):
            return {'request_id':request_id,'status':'answered','seconds':.1,'retrievals':[],'model_calls':[]}

    monkeypatch.setattr(api, 'load_service', lambda _: (FakeService(), SimpleNamespace(close=lambda: None)))
    app = api.create_app(settings, tmp_path/'runtime.db')

    async def verify():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost') as client:
                session_id = (await client.post('/v1/sessions')).json()['id']
                pending = asyncio.create_task(client.post('/v1/ask', json={'question':'问题','session_id':session_id}))
                try:
                    assert await asyncio.to_thread(entered.wait, 2)
                    pending.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await pending
                    assert (await client.get('/health')).json() == {'ready': True, 'busy': True}
                    assert (await client.post('/v1/ask', json={'question':'第二题'})).status_code == 409
                    assert (await client.delete('/v1/sessions/'+session_id)).status_code == 409
                finally:
                    release.set()
                for _ in range(100):
                    if not (await client.get('/health')).json()['busy']:
                        break
                    await asyncio.sleep(.01)
                response = (await client.get('/v1/sessions/'+session_id)).json()
                assert response['history'][0]['calculation']['value'] == '0.10'
                assert (await client.get('/v1/runs/'+request_id)).status_code == 200
                assert (await client.delete('/v1/sessions/'+session_id)).status_code == 204
                assert (await client.get('/v1/sessions/'+session_id)).status_code == 404
    asyncio.run(verify())


def test_mcp_context_isolation_and_eviction(tmp_path):
    pytest.importorskip('mcp')
    from campus_rag.mcp_server import KnowledgeTools
    settings = Settings(tmp_path/'kb.db', tmp_path, tmp_path, tmp_path, tmp_path)
    version = {'sha256':{'db':'first'}}
    evidence = {
        '甲费用是多少元？': Evidence('a', '甲费用为10元。', 1, 1, '甲', 'https://example.edu'),
        '乙费用是多少元？': Evidence('b', '乙费用为20元。', 1, 2, '乙', 'https://example.edu'),
    }
    index = SimpleNamespace(search=lambda question, *args, **kwargs: [evidence[question]])
    with Repository(settings.database_path) as repository:
        repository.initialize()
        tools = KnowledgeTools(RAGService(settings, index, None, repository.connection), version,
                               lambda: {'sha256':dict(version['sha256'])})
        first = tools.search_knowledge('甲费用是多少元？')
        other = tools.search_knowledge('乙费用是多少元？')
        context = first['context_id']
        plan = {'table_id':None, 'steps':[{'id':'fee','op':'lookup','fact_id':first['facts'][0]['fact_id']}],
                'output':'fee'}
        assert tools.calculate(context, plan)['value'] == '10'
        assert tools.calculate(context, plan)['value'] == '10'
        with pytest.raises(ValueError, match='不属于'):
            tools.get_evidence(context, other['evidence'][0]['evidence_id'])
        with pytest.raises(ValueError, match='只接受'):
            tools.calculate(context, {**plan, 'facts':[]})
        with pytest.raises(ValueError):
            tools.calculate(context, {'steps':[{'id':'x','op':'evil'}],'output':'x'})
        for _ in range(15):
            tools.search_knowledge('乙费用是多少元？')
        with pytest.raises(ValueError, match='已移除'):
            tools.calculate(context, plan)
        version['sha256'] = {'db':'changed'}
        # A captured server version must survive replacement of the live version.
        tools.resource_version = {'sha256':{'db':'first'}}
        with pytest.raises(ValueError, match='资源已变化'):
            tools.calculate(other['context_id'], plan)
