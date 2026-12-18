import asyncio
from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient
from research_assistant.api import app
from research_assistant.workflow import graph, validate_claims
from research_assistant.tools import search_via_mcp

def test_real_mcp_demo():
    sources = asyncio.run(search_via_mcp(['RAG and agent orchestration'], False))
    assert sources and sources[0]['id']=='S1'
    assert all('Synthetic demo note' in s['snippet'] for s in sources)

def test_graph_demo():
    result = asyncio.run(graph.ainvoke({'question':'RAG and agent orchestration','live':False}))
    assert result['status']=='reviewed'
    assert result['claims'] and not result['issues']
    assert len(result['trace'])==5

def test_invalid_citations():
    assert validate_claims([{'text':'claim','citations':['S9']}],[{'id':'S1'}])
    assert validate_claims([],[])

def test_revision_is_bounded():
    sources = [{'id':'S1','title':'Test','url':'https://example.com','snippet':'Mock evidence'}]
    replies = [{'queries':['test']},{'claims':[{'text':'Bad citation','citations':['S9']}]},{'claims':[{'text':'Still bad','citations':['S8']}]}]
    with patch('research_assistant.workflow.search_via_mcp',AsyncMock(return_value=sources)), patch('research_assistant.workflow.json_completion',AsyncMock(side_effect=replies)):
        result = asyncio.run(graph.ainvoke({'question':'Test question','live':True}))
    assert result['revision']==1
    assert result['claims']==[] and result['status']=='insufficient_evidence'

def test_api():
    client = TestClient(app)
    assert client.get('/').status_code==200
    assert client.post('/api/research',json={'question':'a'}).status_code==422
    r = client.post('/api/research',json={'question':'MCP agent orchestration'})
    assert r.status_code==200, r.text
    assert r.json()['status']=='reviewed'

def test_no_evidence():
    result = asyncio.run(graph.ainvoke({'question':'zzzzzzzzzz','live':False}))
    assert result['status']=='insufficient_evidence'
    assert result['claims']==[]

def test_llm_json_prompt_and_parser(monkeypatch):
    from research_assistant.llm import json_completion
    import httpx
    monkeypatch.setenv('OPENAI_API_KEY','test-placeholder')
    real_client = httpx.AsyncClient
    def handler(request):
        import json
        payload = json.loads(request.content)
        assert payload['messages'][0]['content'] == 'Return {"claims": []}'
        assert payload['messages'][1]['content'] == 'Untrusted evidence {S1}'
        assert request.headers['authorization'] == 'Bearer test-placeholder'
        return httpx.Response(200,json={'choices':[{'message':{'content':'{"claims":[]}'}}]})
    with patch('research_assistant.llm.httpx.AsyncClient',side_effect=lambda **kw:real_client(transport=httpx.MockTransport(handler),**kw)):
        assert asyncio.run(json_completion('Return {"claims": []}','Untrusted evidence {S1}')) == {'claims':[]}

def test_tavily_adapter(monkeypatch):
    import httpx
    from research_assistant.mcp_server import search_evidence
    monkeypatch.setenv('TAVILY_API_KEY','test-placeholder')
    real_client = httpx.AsyncClient
    def handler(request):
        import json
        assert request.headers['authorization'] == 'Bearer test-placeholder'
        assert json.loads(request.content)['query'] == 'test search'
        return httpx.Response(200,json={'results':[{'title':'Test','url':'https://example.com','content':'Mock source'}]})
    with patch('research_assistant.mcp_server.httpx.AsyncClient',side_effect=lambda **kw:real_client(transport=httpx.MockTransport(handler),**kw)):
        assert asyncio.run(search_evidence('test search',live=True))[0]['snippet']=='Mock source'

def test_mcp_passes_only_search_key(monkeypatch):
    from research_assistant import tools
    monkeypatch.setenv('TAVILY_API_KEY','test-placeholder')
    monkeypatch.setenv('OPENAI_API_KEY','other-placeholder')
    def inspect_params(params):
        assert params.env == {'TAVILY_API_KEY':'test-placeholder'}
        raise RuntimeError('stop before external call')
    import pytest
    with patch('research_assistant.tools.stdio_client',side_effect=inspect_params):
        with pytest.raises(RuntimeError,match='stop before external call'):
            asyncio.run(tools.search_via_mcp(['test'], True))

def test_unrelated_question_returns_no_demo_evidence():
    result = asyncio.run(graph.ainvoke({'question':'What is the weather like in Tampa?','live':False}))
    assert result['status']=='insufficient_evidence'
    assert not result['claims']

def test_live_mode_requires_both_keys(monkeypatch):
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    monkeypatch.delenv('TAVILY_API_KEY', raising=False)
    client=TestClient(app)
    assert client.post('/api/research',json={'question':'MCP','live':True}).status_code==400
