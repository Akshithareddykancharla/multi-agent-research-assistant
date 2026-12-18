import json
import os
import sys
import asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def search_via_mcp(queries: list[str], live: bool) -> list[dict]:
    params = StdioServerParameters(
        command=sys.executable, args=['-m', 'research_assistant.mcp_server'],
        env={'TAVILY_API_KEY': os.environ['TAVILY_API_KEY']}
        if live and os.getenv('TAVILY_API_KEY') else {},
    )
    collected = []
    seen = set()
    async with asyncio.timeout(90):
        async with stdio_client(params) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                await session.initialize()
                for query in queries[:3]:
                    result = await session.call_tool('search_evidence', {'query': query, 'live': live, 'limit': 4})
                    if result.isError:
                        raise RuntimeError('MCP search failed; check provider configuration')
                    structured = result.structuredContent
                    items = structured.get('result', []) if isinstance(structured, dict) else []
                    if not items:
                        for block in result.content:
                            if block.type == 'text':
                                value = json.loads(block.text)
                                items.extend(value if isinstance(value, list) else [value])
                    for item in items:
                        if not isinstance(item, dict) or not item.get('snippet'):
                            continue
                        identity = item.get('url') or item.get('title')
                        if identity in seen:
                            continue
                        seen.add(identity)
                        collected.append({'id': f'S{len(collected)+1}', 'title': str(item.get('title',''))[:200], 'url': str(item.get('url','')), 'snippet': str(item['snippet'])[:1800]})
    return collected[:8]
