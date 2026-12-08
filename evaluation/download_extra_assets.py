"""Complete the upstream frontend assets identified by model loading code."""
import concurrent.futures
import json
from pathlib import Path
import urllib.request
from download_weights import ROOT, fetch

def tokenizer():
    dest = ROOT/'paligemma_tokenizer.model'
    url = 'https://storage.googleapis.com/big_vision/paligemma_tokenizer.model'
    temporary = dest.with_suffix('.incomplete')
    with urllib.request.urlopen(url, timeout=120) as response, temporary.open('wb') as f:
        while data := response.read(1024*1024):
            f.write(data)
    import sentencepiece
    sentencepiece.SentencePieceProcessor(model_file=str(temporary))
    temporary.replace(dest)
    print('COMPLETE paligemma tokenizer',flush=True)

if __name__ == '__main__':
    ling = ROOT/'lingbot-va-base'
    ling.mkdir(exist_ok=True)
    (ling/'download_source.json').write_text(json.dumps(dict(
        repo='robbyant/lingbot-va-base', revision='68b7bc1b35da6ddc67ea94c4ceb58d768fbb3f9c')))
    jobs = [
        ('robbyant/lingbot-va-base','lingbot-va-base',['vae/*','text_encoder/*','tokenizer/*','model_index.json']),
        ('nvidia/Cosmos-Reason2-2B','Cosmos-Reason2-2B',['*.json','*.safetensors','*.model','*.txt','*.jinja']),
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(tokenizer)] + [pool.submit(fetch,j) for j in jobs]
        errors=[]
        for future in concurrent.futures.as_completed(futures):
            try: future.result()
            except Exception as exc:
                errors.append(str(exc)); print('ERROR',repr(exc),flush=True)
        if errors: raise RuntimeError(errors)
