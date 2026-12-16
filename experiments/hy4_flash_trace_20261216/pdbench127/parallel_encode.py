"""Optional offline ID-only CPU experiment, no result cache and no client changes."""
import hashlib
import json
from pathlib import Path
import re

# The very first Split isolates all decimal runs in groups of at most 3.
# A digit immediately followed by an ASCII space ends such a run. No added token
# spans an ASCII space in this tokenizer. Identity normalization, ByteLevel
# without add_prefix_space and a postprocessor that only changes offsets mean
# each side can be encoded independently when only IDs are requested.
CUT = re.compile(r'[0-9](?= )')
SHA = '2e3f3d22065c2be5765ce99ab2410411ae338b32ce809ea20dcdb61d00198e83'


def validate(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SHA:
        raise ValueError('Unreviewed tokenizer')
    t=json.loads(raw)
    assert all(' ' not in a['content'] and not any(a[k] for k in
        ['lstrip','rstrip','normalized','single_word']) for a in t['added_tokens'])
    assert t['normalizer']=={'type':'Sequence','normalizers':[]}
    assert t['model']['dropout'] is None and t['padding'] is None and t['truncation'] is None
    assert t['post_processor']['type']=='ByteLevel'
    assert t['pre_tokenizer']['pretokenizers'][0]==dict(type='Split',pattern={'Regex':r'\p{N}{1,3}'},behavior='Isolated',invert=False)
    assert not t['pre_tokenizer']['pretokenizers'][-1]['add_prefix_space']


def pieces(text, size):
    if size<1:
        raise ValueError('Invalid size')
    pos=0
    while len(text)-pos>size*1.25:
        match=CUT.search(text,pos+size)
        if not match:
            break
        yield text[pos:match.end()]
        pos=match.end()
    yield text[pos:]


def only_ids(tok, text, size):
    items=list(pieces(text,size)) if size else [text]
    out=tok.encode_batch_fast(items,add_special_tokens=False)
    return [x for item in out for x in item.ids]


def measure(root, n=5):
    import os
    import time
    import itertools
    from transformers import AutoTokenizer
    file=root/'ref_tokenizer/tokenizer.json'
    validate(file)
    hf=AutoTokenizer.from_pretrained(file.parent,local_files_only=True)
    tok=hf.backend_tokenizer
    assert tok.padding is None and tok.truncation is None
    tests=['', '一二三４5 ⑳ 123 45 中文 ABC 4  5 ',' 0 <|im_start|>9 2 4\n🙂',
           '０１２3 1ß𠮷\u0308 8 1\n', 'はじめまして1 '+'三'*400]
    tests.extend(a+'2 ３4 注1 ' for a in hf.get_added_vocab())
    for text in tests:
        expected=tok.encode(text, add_special_tokens=False).ids
        if only_ids(tok,text,1)!=expected: raise RuntimeError('Edge case mismatch')
    for bucket in ('1m','256k'):
        file,=(root/'prep'/bucket/'datasets').glob('*_c1.jsonl')
        with file.open() as f:
            messages=[[dict(role='user',content=[dict(type='text',text=json.loads(r)['prompt'])])]
                      for r in itertools.islice(f,n)]
        texts=[hf.apply_chat_template(m,tokenize=False,add_generation_prompt=True) for m in messages]
        reference=[hf.apply_chat_template(m,tokenize=True,return_dict=False,add_generation_prompt=True)
                   for m in messages]
        for block in [0,65536,32768,16384]:
            start=time.perf_counter()
            actual=[only_ids(tok,s,block) for s in texts]
            elapsed=time.perf_counter()-start
            if actual!=reference: raise RuntimeError('Mismatch with whole chat template')
            print(json.dumps(dict(bucket=bucket,workers=int(os.environ['RAYON_NUM_THREADS']),
                   n=n,block_chars=block,ms=round(elapsed*1000/n,3),match=True,edge_tests=len(tests),
                   token_count=len(actual[0]))),flush=True)


if __name__=='__main__':
    measure(Path.cwd())
