import argparse, csv, hashlib, json, os, random, sqlite3, sys, time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, build_opener
from urllib.error import HTTPError
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import app
SYSTEM = 'Solve the math problem. Show your working briefly. On a new line write FINAL: followed by only the integer answer.'
URL = os.getenv('QWEN_BASE_URL','https://dashscope.aliyuncs.com/compatible-mode/v1').rstrip('/')+'/chat/completions'
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()

def request(key,q,cap,model):
    body=dict(model=model,enable_thinking=False,stream=False,max_completion_tokens=cap,messages=[
        dict(role='system',content=SYSTEM),dict(role='user',content=q)])
    req=Request(URL,data=json.dumps(body).encode(),headers={
        'Authorization':'Bearer '+key,'Content-Type':'application/json'})
    start=time.monotonic()
    with build_opener(app.NoRedirect()).open(req,timeout=120) as resp:
        d=json.load(resp)
    usage=d['usage']
    choice=d['choices'][0]
    msg=choice['message']
    text=msg.get('content') or ''
    finish=choice['finish_reason']
    tok,inp=usage['completion_tokens'],usage['prompt_tokens']
    if msg.get('reasoning_content') or (usage.get('completion_tokens_details') or {}).get('reasoning_tokens'):
        raise ValueError('Unexpected thinking tokens')
    if not (finish in ('stop','length') and isinstance(text,str) and
            type(tok)==int and 0<tok<=cap and type(inp)==int and inp>0):
        raise ValueError('Check stop reason, output cap and usage')
    return dict(answer=app.extract_answer(text,finish),text=text,finish=finish,cap=cap,
                tokens=tok,inputTokens=inp,ms=round(1000*(time.monotonic()-start)),
                model=d['model'],usage=usage)
