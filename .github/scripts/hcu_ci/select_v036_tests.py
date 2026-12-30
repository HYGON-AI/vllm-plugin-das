"""Select only v0.36 jobs; unknown executable paths conservatively run both tiers.

No legacy registry/job/image is evidence for this release. Selection does not
certify hardware, model quality, or an installed artifact.
"""
from __future__ import annotations
import fnmatch
import json
from pathlib import Path
from vllm_target import read_target

REPOSITORY = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = REPOSITORY / '.github/configs/hcu-test-map-v036.json'
RELEASE = 'v' + read_target()[0]


def select_jobs(changed_paths, *, full=False, accuracy=False, config_path=DEFAULT_CONFIG):
    config = json.loads(config_path.read_text())
    expected = {'v036-source-contract', 'v036-device-gfx936', 'v036-device-gfx938'}
    if (config.get('version') != 1 or config.get('release') != RELEASE
            or set(config.get('jobs', {})) != expected
            or set(config.get('fallback_jobs', [])) != expected):
        raise ValueError('invalid v0.36 release job/fallback contract')
    paths = sorted({p.strip().replace('\\', '/').removeprefix('./')
                    for p in changed_paths if p.strip()})
    groups = []
    unmapped = []
    executable = []
    for path in paths:
        document = any(fnmatch.fnmatchcase(path, pat)
                       for pat in config['docs_only_patterns'])
        if document:
            continue
        matched = [name for name, patterns in config['groups'].items()
                   if any(fnmatch.fnmatchcase(path, pat) for pat in patterns)]
        executable.append(path)
        if matched:
            groups.extend(matched)
        else:
            unmapped.append(path)
    select_all = full or accuracy or bool(executable)
    jobs = [{'id': name, **details} for name, details in config['jobs'].items()] if select_all else []
    if full or accuracy:
        groups.append('full-v036')
    elif paths and not executable:
        groups.append('docs-only')
    if unmapped:
        groups.append('conservative-fallback')
    return {'jobs': jobs, 'groups': sorted(set(groups)),
            'docs_only': bool(paths) and not executable and not (full or accuracy),
            'fallback': bool(unmapped), 'unmapped_paths': unmapped,
            'changed_paths': paths, 'release': RELEASE}
