"""Verify a 128K handoff through the same proxy used by the SLO run."""
from concurrent.futures import ThreadPoolExecutor
from ipaddress import IPv6Address
from itertools import cycle
import json
from urllib.parse import unquote, urlsplit
import urllib.request


def through_eos(tokens, eos_token_id):
    return tokens[:tokens.index(eos_token_id)+1] if eos_token_id in tokens else tokens


def _endpoint_key(base):
    url = urlsplit(base)
    if url.scheme not in ('http', 'https') or not url.hostname or url.query or url.fragment:
        raise ValueError("Expected an HTTP(S) server base URL")
    port = url.port if url.port is not None else (443 if url.scheme == 'https' else 80)
    # urllib.request unquotes the authority. Normalize IPv6 spelling without
    # folding case-sensitive interface names or changing the request path.
    host = unquote(url.hostname, errors='strict')
    host = IPv6Address(host).compressed if ':' in host else host.lower()
    return url.scheme, host, port, url.path.rstrip('/')


def verify(groups, endpoint, output_dir, port, model, *, reference_endpoint=None):
    """Check the P first token and PD repeatability through the first EOS.

    Supply an independent non-PD greedy server as reference_endpoint to
    additionally check both continuations and produce an exact-match report.
    """
    from transformers import AutoTokenizer

    groups = list(groups)
    names = [group['name'] for group in groups]
    if not names or len(set(names)) != len(names):
        raise ValueError("Provide at least one group and use unique group names")
    if reference_endpoint is not None and _endpoint_key(reference_endpoint) == _endpoint_key(endpoint):
        raise ValueError("The independent reference cannot be the PD proxy")
    # A later handoff-only run must never inherit an earlier exact verdict.
    # Check every group before issuing the first request.
    for name in names:
        for kind in ("golden", "handoff"):
            prior = output_dir / f"{kind}-{port}-{name}.json"
            if prior.exists():
                raise FileExistsError(f"{prior} already exists. Use a fresh handoff directory.")
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=False)
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("The tokenizer must define an EOS token")
    marker = 'UniqueContentMarker729136'
    rendered = tokenizer.apply_chat_template([{'role':'user','content':marker}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False, thinking_mode=False)
    head, tail = rendered.split(marker)
    head = tokenizer.encode(head, add_special_tokens=False)
    tail = tokenizer.encode(tail+'</think>', add_special_tokens=False)
    filler = tokenizer.encode('Reference note: the background records contain ordinary neutral information. ',
                              add_special_tokens=False)

    def ask(base, prompt, count, extra_headers):
        payload = json.dumps({'model':'step5','prompt':prompt,'max_tokens':count,'temperature':0,
                              'ignore_eos':True,'stream':False,'return_token_ids':True}).encode()
        request = urllib.request.Request(base.rstrip('/')+'/v1/completions', data=payload,
                                         headers={'Content-Type':'application/json', **extra_headers})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=600) as response:
            result = json.load(response)
        choices = result['choices']
        if len(choices) != 1 or choices[0].get('index', 0) != 0:
            raise ValueError("Expected a single completion for each 128K prompt")
        tokens = choices[0]['token_ids']
        if (not isinstance(tokens, list) or len(tokens) != count
                or any(type(t) is not int or t < 0 for t in tokens)
                or result['usage']['prompt_tokens'] != 131072):
            raise ValueError("Invalid token IDs or token count in 128K handoff response")
        return tokens

    def group_check(item):
        group, word = item
        suffix = tokenizer.encode('\nIgnore the reference notes. Reply with exactly the word '+word+
                                  ' and nothing else.', add_special_tokens=False)
        room = 131072-len(head)-len(tail)-len(suffix)
        if room < 0 or not filler:
            raise ValueError("Cannot construct the 128K token prompt")
        prompt = head+(filler*((room+len(filler)-1)//len(filler)))[:room]+suffix+tail
        first = ask(group['url'], prompt, 1, {'X-data-parallel-rank':'0'})
        reference = ask(reference_endpoint, prompt, 8, {}) if reference_endpoint is not None else None
        outputs = [ask(endpoint, prompt, 8, {'X-Step5-Validation-Group':group['name']}) for _ in range(2)]
        natural = [through_eos(tokens, eos) for tokens in outputs]
        checks = {'first_token_match': all(row[:1] == first for row in natural),
                  'repeatable': natural[0] == natural[1]}
        record = {'input': len(prompt), 'prefill_first_token': first, 'actual': outputs,
                  'eos_token_id': eos, 'through_eos': natural}
        kind = 'handoff'
        if reference is not None:
            kind = 'golden'
            record['reference'] = reference
            expected = through_eos(reference, eos)
            checks['exact'] = checks['first_token_match'] and all(row == expected for row in natural)
        record.update(checks)
        path = output_dir / f"{kind}-{port}-{group['name']}.json"
        with path.open('x', encoding='utf-8') as stream:
            json.dump([record], stream, indent=2)
        if not all(checks.values()):
            raise AssertionError((group['name'], record))
        return group['name'], {'prompts': 1, 'pd_runs': 2, **checks}

    with ThreadPoolExecutor(max_workers=3) as pool:
        return dict(pool.map(group_check, zip(groups, cycle(('GREEN', 'RED', 'BLUE')))))
