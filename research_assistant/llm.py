"""LangChain prompt templates and structured parsers, with a small HTTP provider adapter."""
import os
import httpx
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables import RunnableLambda

async def json_completion(system: str, payload: str) -> dict:
    prompt = ChatPromptTemplate.from_messages([SystemMessage(content=system), ('human', '{payload}')])
    async def provider(value):
        messages = [{'role': 'system' if m.type == 'system' else 'user', 'content': m.content} for m in value.to_messages()]
        async with httpx.AsyncClient(timeout=40) as client:
            result = await client.post('https://api.openai.com/v1/chat/completions', headers={'Authorization': f"Bearer {os.environ['OPENAI_API_KEY']}"}, json={'model': os.getenv('OPENAI_MODEL','gpt-4.1-mini'), 'messages': messages, 'response_format': {'type':'json_object'}, 'temperature': 0.2, 'max_completion_tokens': 1500})
            result.raise_for_status()
        return result.json()['choices'][0]['message']['content']
    chain = prompt | RunnableLambda(provider) | JsonOutputParser()
    result = await chain.ainvoke({'payload': payload})
    if not isinstance(result, dict):
        raise ValueError('Provider did not return a JSON object')
    return result
