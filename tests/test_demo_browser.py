import os
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from campus_rag.config import Settings
from campus_rag.types import AnswerResult, Evidence


def test_demo_renders_untrusted_text_after_session_restore(tmp_path, monkeypatch):
    browser_path = os.environ.get('CAMPUS_BROWSER_EXECUTABLE')
    if not browser_path:
        pytest.skip('set CAMPUS_BROWSER_EXECUTABLE to run the Chromium browser test')
    sync_api = pytest.importorskip('playwright.sync_api')
    pytest.importorskip('fastapi')
    from fastapi.testclient import TestClient
    from campus_rag import api

    payload = '<script>window.payloadRan=1</script>\n<img src=x onerror="window.payloadRan=1">\n<svg onload="window.payloadRan=1"></svg>'
    settings = Settings(tmp_path/'kb.db', tmp_path, tmp_path, tmp_path, tmp_path)

    class FakeService:
        def answer(self, question, *, history):
            self.request_id = uuid4().hex
            return AnswerResult(question, payload, [], [
                Evidence('evil', payload, 1, 1, payload, 'javascript:window.payloadRan=1'),
                Evidence('safe', '第一行\n第二行', 1, 2, '校园原文', 'https://example.edu/notice'),
            ])

        def run_summary(self):
            return {'request_id':self.request_id, 'status':'answered', 'seconds':.1,
                    'retrievals':[{}], 'model_calls':[{}], 'failure_reason':payload}

    monkeypatch.setattr(api, 'load_service', lambda _: (FakeService(), SimpleNamespace(close=lambda: None)))
    runtime_db = tmp_path/'runtime.db'
    with TestClient(api.create_app(settings, runtime_db), base_url='http://localhost') as client:
        session_id = client.post('/v1/sessions').json()['id']
    # Reopen the actual SQLite store and pass browser requests to the real API.
    with TestClient(api.create_app(settings, runtime_db), base_url='http://localhost') as client:
        with sync_api.sync_playwright() as playwright:
            browser = playwright.chromium.launch_persistent_context(
                tmp_path/'profile', executable_path=str(Path(browser_path)), headless=True)
            page = browser.pages[0]
            page.on('dialog', lambda dialog: dialog.accept())

            def route_request(route):
                req = route.request
                response = client.request(req.method, req.url, content=req.post_data,
                                          headers={name: value for name, value in req.headers.items()
                                                   if name in {'content-type','origin'}})
                route.fulfill(status=response.status_code, headers=dict(response.headers), body=response.content)

            page.route('http://localhost/**', route_request)
            page.goto('http://localhost/')
            page.locator('#sessions option').nth(1).wait_for(state='attached')
            page.locator('#sessions').select_option(session_id)
            page.locator('#question').fill(payload)
            page.get_by_role('button', name='提问').click()
            sync_api.expect(page.locator('.answer')).to_have_text(payload)
            page.reload()
            page.locator('#sessions option').nth(1).wait_for(state='attached')
            page.locator('#sessions').select_option(session_id)
            sync_api.expect(page.locator('.question')).to_have_text(payload)
            sync_api.expect(page.locator('.answer')).to_have_text(payload)
            page.get_by_text('引用与原文', exact=True).click()
            link = page.get_by_role('link', name='校园原文')
            sync_api.expect(link).to_have_attribute('href', 'https://example.edu/notice')
            sync_api.expect(link).to_have_attribute('rel', 'noopener noreferrer')
            assert page.locator('article a').count() == 1
            assert page.locator('article img, article svg, article script').count() == 0
            assert page.get_by_text('第一行', exact=False).first.text_content() == '第一行\n第二行'
            assert page.evaluate('window.payloadRan') is None
            page.get_by_text('执行摘要', exact=True).click()
            sync_api.expect(page.locator('article pre')).to_contain_text('window.payloadRan')
            page.get_by_role('button', name='删除').click()
            sync_api.expect(page.locator('article')).to_have_count(0)
            assert client.get('/v1/sessions/'+session_id).status_code == 404
            browser.close()
