import importlib.util
import json
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('minimax_identity',Path(__file__).resolve().parents[2]/'tools/capture_minimax_int8_identity.py')
owner=importlib.util.module_from_spec(spec)
spec.loader.exec_module(owner)

def assets(root):
    (root/'config.json').write_text('{}')
    (root/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{'x':'model-1.safetensors'}}))
    (root/'model-1.safetensors').write_bytes(b'original')

def test_weight_change_changes_identity_even_with_same_name_and_size(tmp_path):
    assets(tmp_path)
    before=owner.checkpoint_identity(tmp_path)
    (tmp_path/'model-1.safetensors').write_bytes(b'modified')
    after=owner.checkpoint_identity(tmp_path)
    assert before['manifest_sha256']!=after['manifest_sha256']
    with pytest.raises(ValueError,match='identity changed'):
        owner.verify_identity(before,after)
    assert all('/' not in key for key in before['assets'])

def test_missing_shard_is_rejected(tmp_path):
    assets(tmp_path)
    (tmp_path/'model-1.safetensors').unlink()
    with pytest.raises(ValueError,match='shard'):
        owner.checkpoint_identity(tmp_path)

def test_provider_change_is_rejected():
    with pytest.raises(ValueError,match='identity changed'):
        owner.verify_identity({'provider':{'published_identity':'old'}},{'provider':{'published_identity':'new'}})

def test_matching_receipts_are_accepted(tmp_path):
    assets(tmp_path)
    owner.verify_identity(owner.checkpoint_identity(tmp_path),owner.checkpoint_identity(tmp_path))
