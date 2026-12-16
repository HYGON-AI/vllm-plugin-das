"""Use the server libraries offline and compare every ID, including fallback calls."""
import itertools
import json
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from transformers import AutoTokenizer
from parallel_chat import make_parallel_apply, text_only
from parallel_encode import validate


def main():
    validate("ref_tokenizer/tokenizer.json")
    tokenizer=AutoTokenizer.from_pretrained("ref_tokenizer",local_files_only=True)
    modified,workers=make_parallel_apply(tokenizer)
    template=tokenizer.chat_template
    def kwargs(s):
        return dict(conversation=[dict(role="user",content=[dict(type="text",text=s)])],
                    chat_template=template, tokenize=True, return_dict=False, tools=None,
                    continue_final_message=False, add_generation_prompt=True, documents=None)
    for s in ["123", "a"*150000, ("你好3 456 🙂"+"\n")*24000]:
        d=kwargs(s)
        assert modified(**d)==tokenizer.apply_chat_template(**d)
    for opts in [dict(tokenize=False),dict(return_dict=True),dict(sanitize_control_tokens=True),
                 dict(padding=True),dict(return_tensors='pt'),dict(truncation=True),
                 dict(tools=[{}]),dict(conversation=[[{}]])]:
        assert not text_only(dict(d,**opts))
    for bucket in ("1m","256k"):
        f,=(Path("prep")/bucket/"datasets").glob("*_c1_r2.jsonl")
        with f.open() as data:
            batch=[kwargs(json.loads(row)['prompt']) for row in itertools.islice(data,10)]
        assert all(text_only(item) for item in batch)
        t=time.monotonic()
        ref=[tokenizer.apply_chat_template(**item) for item in batch]
        a=time.monotonic()
        ids=[modified(**item) for item in batch]
        b=time.monotonic()
        assert ids==ref
        with ThreadPoolExecutor(max_workers=4) as pool:
            fast=list(pool.map(lambda item:modified(**item),batch))
        c=time.monotonic()
        assert fast==ref
        print(json.dumps(dict(bucket=bucket,n=len(batch),same_ids=True,
              full_ms=round((a-t)*1000/len(batch),2),segmented_ms=round((b-a)*1000/len(batch),2),
              concurrent_rps=round(len(batch)/(c-b),2))),flush=True)
    workers.shutdown()

if __name__=="__main__":
    main()
