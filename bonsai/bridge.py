"""Entrypoint for the side-by-side Bionic text backend."""
import argparse,sys
from pathlib import Path

def main():
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('-m','--model',type=Path,required=True)
    parser.add_argument('--host',choices=['127.0.0.1','localhost'],default='127.0.0.1')
    parser.add_argument('--port',type=int,required=True)
    parser.add_argument('-c','--ctx-size',type=int,default=1024)
    parser.add_argument('--api-key')
    parser.add_argument('--api-key-file',type=Path)
    args,other=parser.parse_known_args()
    if args.ctx_size<2 or any(x.split('=')[0] in ('--mmproj','--lora','--embeddings') for x in other):
        raise ValueError('Bonsai supports text only')
    keys=[args.api_key] if args.api_key else []
    if args.api_key_file:
        keys.extend(s.strip() for s in args.api_key_file.read_text().splitlines() if s.strip())
        if not keys:raise ValueError('Empty key file')
    sys.path.insert(0,Path(__file__).with_name('core.txt').read_text(encoding='utf8').strip())
    import bonsai_core as models
    alias=next((a for a,p in models.PATHS.items() if p.is_file() and args.model.samefile(p)),None)
    if not alias:raise ValueError('Choose a registered Ternary Bonsai PTQ1_0 GGUF')
    from gateway import serve
    serve(alias,args.port,keys=keys,model_path=args.model,context=min(args.ctx_size,models.CAPACITY))

if __name__=='__main__':main()
