"""Time real text rendering, with per-thread HF tokenizers, off the HTTP serving path."""
import argparse
import concurrent.futures as futures
import copy
import glob
import itertools
import json
import statistics
import threading
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path.cwd())
    p.add_argument("--profile", choices=["1m","256k"], required=True)
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--workers", nargs="+", type=int, default=[1, 2, 4])
    args = p.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.root / 'ref_tokenizer', local_files_only=True)
    assert tokenizer.is_fast
    file, = glob.glob(str(args.root / "prep" / args.profile / "datasets" / "*_c1.jsonl"))
    def message(text):
        return [{"role":"user","content":[{"type":"text","text":text}]}]
    with open(file) as f:
        lines = [message(json.loads(s)["prompt"]) for s in itertools.islice(f, args.n)]
    assert len(lines) == args.n
    def render(tok, msgs):
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=False)
    local = threading.local()
    def do_tokenize(msg):
        start = time.perf_counter()
        ids=render(local.instance, msg)
        return time.perf_counter()-start, ids
    correct = None
    for count in args.workers:
        barrier=threading.Barrier(count,timeout=60)
        def warmup():
            local.instance = copy.deepcopy(tokenizer)
            render(local.instance, message("Hello"))
            barrier.wait()
        with futures.ThreadPoolExecutor(max_workers=count) as pool:
            tasks=[pool.submit(warmup) for _ in range(count)]
            for task in tasks:
                task.result()
            t=time.perf_counter()
            elapsed, ids=zip(*pool.map(do_tokenize, lines))
            wall=time.perf_counter()-t
            if correct is None:
                correct=ids
            assert ids==correct
            print(json.dumps(dict(bucket=args.profile,n=args.n,workers=count,matched=True,
                  min_length=min(map(len,ids)),max_length=max(map(len,ids)),
                  cpu_requests_per_s=round(args.n/wall,3),elapsed_s=round(wall,3),
                  mean_task_ms=round(1000*statistics.mean(elapsed),2))), flush=True)
if __name__=="__main__":
    main()
