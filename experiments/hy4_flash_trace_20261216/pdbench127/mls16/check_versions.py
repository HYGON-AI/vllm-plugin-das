"""Check archived build identities. This does not probe live libraries or driver state."""
import argparse
from email.parser import BytesParser
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile


def check(condition, message):
    if not condition:
        raise ValueError(message)


def inspect(archive, wheel):
    nodes = json.loads((archive/'containers.json').read_bytes())
    target, = [x for x in nodes if str(x['node']) == '127' and x['role'] == 'd']
    image = target['image'].split(':')[-1]
    installer = (Path(__file__).resolve().parent.parent/'install_ef0832.sh').read_text()
    cid, = re.findall(r'test "\$cid" = ([a-f0-9]{64})', installer)
    check(cid == target['id'], 'different target')
    check('--no-deps --no-index' in installer, 'review dependencies')
    folder = archive/'review_20261216/flash_ep16_20261216T021320Z'
    pre = json.loads((folder/'prelaunch_software.json').read_bytes())
    verify = json.loads((folder/'actual_container_artifact_verification.json').read_bytes())
    versions = pre['containers']['d']['versions']
    check(pre['passed'] and verify['passed'] and
          versions == verify['containers']['d']['versions'], 'archive mismatch')
    digest = sha256()
    with wheel.open('rb') as src:
        for chunk in iter(lambda:src.read(1<<20), b''):
            digest.update(chunk)
    check(digest.hexdigest() in installer, 'unrecognized wheel')
    with ZipFile(wheel) as z:
        path, = [x for x in z.namelist() if x.endswith('.dist-info/METADATA')]
        meta = BytesParser().parsebytes(z.read(path))
        tags = BytesParser().parsebytes(z.read(path[:-8]+'WHEEL')).get_all('Tag')
    check(meta['Name'].lower() == 'deepgemm' and meta['Version'].endswith('2612161609.gef0832')
          and tags and all(t.startswith('cp312-cp312-') for t in tags), 'incompatible binary tag')
    check('dtk2610-py3.12' in image and versions['torch'].startswith('2.13.0+dtk2610.')
          and '+dtk2610.torch2130.' in meta['Version'], 'inconsistent build tags')
    return dict(archived_check_utc=pre['updated_utc'], install_target_matched_archive=True,
                image_tag=image, previous_torch=versions['torch'], previous_vllm=versions['vllm'],
                previous_deepgemm=versions['deepgemm'], wheel_version=meta['Version'],
                wheel_sha256=digest.hexdigest(), wheel_tags=tags, installer_no_deps=True,
                live_driver_version=None, live_loaded_library_versions=None)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('wheel', type=Path)
    print(json.dumps(inspect(**vars(p.parse_args())), indent=2))
