import os
import logging
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from .workflow import graph
load_dotenv()
app = FastAPI(title='Multi-Agent Research Assistant', version='0.1.0')
log = logging.getLogger(__name__)

class Request(BaseModel):
    question: str = Field(min_length=3,max_length=500)
    live: bool = False

@app.get('/')
async def index():
    return FileResponse(Path(__file__).parent/'static'/'index.html')

@app.get('/api/config')
async def config():
    return {'live_available': bool(os.getenv('OPENAI_API_KEY') and os.getenv('TAVILY_API_KEY'))}

@app.post('/api/research')
async def research(req: Request):
    question = req.question.strip()
    if len(question)<3:
        raise HTTPException(422,'Enter a research question')
    if req.live and not (await config())['live_available']:
        raise HTTPException(400,'Live mode requires OpenAI and Tavily API keys')
    try:
        return await graph.ainvoke({'question':question,'live':req.live})
    except Exception as exc:
        log.error('Research failed: %s',type(exc).__name__)
        raise HTTPException(502,'Research service failed. Check configuration and try again.') from None
