"""Local Bionic llama-server adapter for the verified LFM3 QAD checkpoint."""
import argparse, hashlib, hmac, json, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

parser = argparse.ArgumentParser(allow_abbrev=False)
parser.add_argument('-m','--model',type=Path,required=True)
parser.add_argument('--host',choices=['localhost','127.0.0.1'],default='127.0.0.1')
parser.add_argument('--port',type=int,required=True)
parser.add_argument('-c','--ctx-size',type=int,default=1024,choices=range(1,1025),metavar='SIZE')
parser.add_argument('--api-key')
parser.add_argument('--api-key-file',type=Path)
args, other = parser.parse_known_args()
keys = [args.api_key] if args.api_key else []
if args.api_key_file:
    keys += [k.strip() for k in args.api_key_file.read_text().splitlines() if k.strip()]
    if not keys: raise ValueError('Empty key file')
app=Path(Path(__file__).with_name('portable.txt').read_text(encoding='utf8').strip())
models=app.parent/'Models'
model=models/'lfm3-1.7b'
sys.path.insert(0,str(app/'experiments'))
os.environ.update(PHOENIX_MODEL_DIR=str(models),PHOENIX_NPU_PROGRAMS=str(model/'npu-programs'),
                  NPU_CHAT_X8_MODEL='lfm25-230m',PHOENIX_LFM3_INT8='1')
def verify(path,expected):
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=expected:
            raise ValueError('Unverified LFM3 version. Select Phoenix Auto.')
t=time.perf_counter()
verify(args.model,'43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452')
verify(model/'model.safetensors','668f546f9894c47a9223fb34e7f65b25a1631f2d1d6dca1103ca5d931e9d3298')
core_file=Path(__file__).with_name('core.txt')
if core_file.is_file():
    # Import Core before the portable experiments so the controller finds its own XRT helpers.
    sys.path.remove(str(app/'experiments'))
    sys.path.insert(0,core_file.read_text(encoding='utf8').strip())
    from gateway import serve
    serve('lfm3',args.port,keys=keys,model_path=args.model,context=args.ctx_size)
    raise SystemExit(0)
else:
    import npu_direct as nd
    from lfm3_x8_chat import FusedChat,render_chat
    chat=FusedChat(lambda *a:None)
    chat.model.blocked_token=chat.think_token
lock=threading.Lock()
ctx=args.ctx_size
name=args.model.name
print('LFM3 NPU cache',chat.model.cache_status,'ready',round(time.perf_counter()-t,3),flush=True)

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def send(self,obj,code=200):
        data=json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def event(self,obj):
        self.wfile.write(b'data: '+json.dumps(obj).encode()+b'\n\n')
        self.wfile.flush()
    def allowed(self):
        host=self.headers.get('Host','').split(':')[0]
        auth=self.headers.get('Authorization','')
        return (host in ('127.0.0.1','localhost') and not self.headers.get('Origin')
                and (not keys or any(hmac.compare_digest(auth.encode(),('Bearer '+k).encode()) for k in keys)))
    def do_GET(self):
        path=self.path.split('?')[0]
        if path=='/health': return self.send(dict(status='ok'))
        if not self.allowed(): return self.send({},403)
        if path=='/props':
            return self.send(dict(model_path=str(args.model),total_slots=1,default_generation_settings=dict(n_ctx=ctx,params=dict(temperature=0)),
                                  chat_template=(model/'chat_template.jinja').read_text(encoding='utf8'),
                                  modalities=dict(vision=False,audio=False),cache=chat.model.cache_status))
        if path=='/slots': return self.send([dict(id=0,n_ctx=ctx,is_processing=lock.locked())])
        if path=='/v1/models': return self.send(dict(object='list',data=[dict(id=name,object='model')]))
        self.send({},404)
    def do_POST(self):
        if not self.allowed(): return self.send({},403)
        self.connection.settimeout(60)
        streaming=False
        try:
            size=int(self.headers.get('Content-Length',0))
            if not 0<size<=1048576: raise ValueError('Invalid payload size')
            req=json.loads(self.rfile.read(size))
            path=self.path.split('?')[0]
            if path=='/tokenize':
                return self.send(dict(tokens=chat.tokenizer.encode(req['content'],add_special_tokens=req.get('add_special',False)).ids))
            if path=='/detokenize':
                return self.send(dict(content=chat.tokenizer.decode(req['tokens'],skip_special_tokens=False)))
            if path=='/apply-template': return self.send(dict(prompt=render_chat(req['messages'])))
            is_chat=path in ('/v1/chat/completions','/chat/completions')
            if not is_chat and path not in ('/completion','/completions'): return self.send({},404)
            if any(req.get(k) for k in ('tools','grammar','json_schema','response_format','image_data','logit_bias','n_probs')):
                raise ValueError('Use Phoenix Auto for structured generation or tools.')
            ids=chat.encode(req['messages']) if is_chat else req['prompt']
            if isinstance(ids,str): ids=chat.tokenizer.encode(ids,add_special_tokens=False).ids
            if not isinstance(ids,list) or not 0<len(ids)<ctx or any(type(i)!=int or not 0<=i<128000 for i in ids):
                raise ValueError('Invalid tokens or context too long for LFM3 INT8.')
            limit=int(req.get('n_predict',req.get('max_tokens',-1)))
            limit=min(ctx-len(ids),limit if limit>0 else ctx)
            stops=req.get('stop') or []
            if isinstance(stops,str): stops=[stops]
            if not isinstance(stops,list) or not all(isinstance(s,str) and s for s in stops): raise ValueError('Invalid stop')
            with lock:
                if not req.get('cache_prompt'): chat.consumed=[]
                streaming=bool(req.get('stream'))
                if streaming:
                    self.send_response(200)
                    self.send_header('Content-Type','text/event-stream')
                    self.end_headers()
                def chunk(part):
                    if is_chat:
                        self.event(dict(object='chat.completion.chunk',model=name,choices=[dict(index=0,delta=dict(content=part),finish_reason=None)]))
                    else: self.event(dict(index=0,id_slot=0,content=part,tokens=[],stop=False))
                # Hold output with custom stop strings until safe to emit.
                result=chat.respond_ids(ids,limit,on_text=chunk if streaming and not stops else None)
            text=result['response']
            cut=min([text.find(s) for s in stops if s in text]+[len(text)])
            reason='word' if cut<len(text) else 'eos' if result['stopped_on_eos'] else 'limit'
            text=text[:cut]
            if streaming and stops: chunk(text)
            n=result['generated_tokens']
            p=result['prompt_tokens_processed']
            ms=result['time_to_first_token_s']*1000
            rate=result['decode_tokens_per_s'] or 0
            timings=dict(prompt_n=p,prompt_ms=ms,prompt_per_token_ms=ms/p,prompt_per_second=1000*p/max(ms,1),
                         predicted_n=n,predicted_per_second=rate,predicted_ms=1000*max(n-1,0)/max(rate,1),predicted_per_token_ms=1000/max(rate,1))
            if is_chat:
                choice=dict(index=0,finish_reason='length' if reason=='limit' else 'stop')
                if streaming: choice.update(delta={})
                else: choice.update(message=dict(role='assistant',content=text))
                out=dict(model=name,object='chat.completion.chunk' if streaming else 'chat.completion',choices=[choice],
                         usage=dict(prompt_tokens=len(ids),completion_tokens=n,total_tokens=len(ids)+n))
            else:
                out=dict(index=0,id_slot=0,content='' if streaming else text,stop=True,stop_type=reason,
                         tokens=result['generated_ids'] if reason!='word' else [],tokens_predicted=n,tokens_evaluated=p,
                         tokens_cached=result['cache_read_tokens'],timings=timings,truncated=False)
            if streaming:
                self.event(out)
                if is_chat: self.wfile.write(b'data: [DONE]\n\n')
            else: self.send(out)
        except (ConnectionError,TimeoutError): pass
        except (ValueError,KeyError,TypeError,AttributeError,OverflowError) as ex:
            if not streaming: self.send(dict(error=dict(message=str(ex))),400)

try:
    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()
finally:
    nd.finish()
