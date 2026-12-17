"""Offline archive replay, with temporary directories and no service or device."""
from pathlib import Path
import json
import os
import runpy
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import calibration_policy as cp
import run_candidate as rc
from p_budget.policy import MATCHED, command
from hcu_vllm_das.models.hy_v4_flash import flash_static as fs
from hcu_vllm_das.models.hy_v4_flash.flash_static_calibration import calibrate
import placement
from test_budget import config


@unittest.skipUnless(os.getenv('HY4_LAB') and os.getenv('HY4_ARCHIVE'),'offline archive required')
class Paired(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name).resolve()
        cls.lab = Path(os.environ['HY4_LAB']).resolve()
        cls.archive = Path(os.environ['HY4_ARCHIVE']).resolve()
        for d in (placement.DEST, 'p19q32_stage','p19map_stage','p41map_stage','p65map_stage','p41q256_stage','p65q256_stage'):
            shutil.copytree(cls.lab/d,cls.root/d,symlinks=True)
        cls.original=json.loads((cls.archive/'ef0832/state.json').read_bytes())
        cls.reference=json.loads((cls.archive.parent/'long_context/reference.json').read_bytes())['roles']['p']
        for bucket in ('256k','1m'):
            path=cls.root/('trial_precord_'+bucket)/'p'
            (path/'routes').mkdir(parents=True)
            (path/'calibration_only').mkdir()
            plan=calibrate(cls.archive/'routes'/bucket/'counts','p',path/'routes/placement.json')
            record=dict(role='p',bucket=bucket,calibration_only=True,plan=plan)
            (path/'calibration_only/evidence.json').write_text(json.dumps(record))

    def setUp(self):
        for ctx in (patch.object(rc.ct,'N',self.root),
                    patch.object(rc,'prompt_env',return_value={'TEST_FAKE_PROMPT':'1'}),
                    patch.object(cp,'Path',side_effect=lambda p:self.root if
                                 str(p)=='/model_copy/chenhw5_hy4_night_20261216' else Path(p))):
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_overlay(self):
        plugin=Path(__file__).resolve().parents[4]
        pins,_,changes,raw=placement.plan(self.lab,plugin)
        self.assertEqual(pins,rc.placement_pins()['build'])
        self.assertEqual(len(changes),5)
        self.assertEqual((self.root/placement.DEST/'inventory.json').read_bytes(),raw)
        with self.assertRaisesRegex(ValueError,'fresh destination'):
            placement.build(self.lab,plugin)

    def test_pairs(self):
        for bucket in ('256k','1m'):
            for budget in ('p19','p41','p65'):
                off=budget+'off'
                on=budget+'map'
                role, baseline=rc.setup(off,bucket)
                self.assertEqual(role,'p')
                role, mapped=rc.setup(on,bucket)
                self.assertEqual(role,'p')
                self.assertEqual({k:v for k,v in mapped.items() if not k.startswith('HY4_FLASH_MAP_')},baseline)
                self.assertEqual(mapped['HY4_FLASH_MAP_MODE'],'apply')
                self.assertEqual(mapped['HY4_FLASH_MAP_SHA256'],rc.placement_pins()['maps'][bucket])
                self.assertIn(str(placement.DEST),baseline['PYTHONPATH'])
                self.assertEqual(baseline['HY4_P_N1'],'1')
                self.assertEqual(baseline['HY4_PARALLEL_PROMPT'],'1')
                for name,env in ((off,baseline),(on,mapped)):
                    stage=rc.checked_stage(rc.tag_for(name,bucket))
                    fn=runpy.run_path(str(stage/'p.py'))['expected_argv']
                    run=fn.__globals__['ROOT']/'fix_pmlsencode_256k/p'
                    fn.__globals__['CACHE']=run/'cc'
                    with patch.dict(os.environ,env,clear=True):
                        actual=fn(self.reference,run,False)
                    expected=command(self.original['argv'],MATCHED[name])
                    if name==on:
                        expected=cp.update_argv(expected,'p',mapped)
                    self.assertEqual(actual,expected)
                    opts=json.loads(actual[actual.index('--additional-config')+1])
                    self.assertEqual('hy4_flash_static_eplb' in opts,name==on)

    def test_inverse_permutation(self):
        for bucket in ('256k','1m'):
            _,opts=rc.setup('p41map',bucket)
            mapping=cp.selected('p',opts)
            doc=json.loads(Path(mapping['expert_map_path']).read_text())
            cfg=config('p41q256')
            cfg.model_config.hf_text_config.num_hidden_layers=42
            cfg.parallel_config.enable_eplb=False
            cfg.parallel_config.expert_placement_strategy='linear'
            cfg.additional_config=cp.changed(cfg.additional_config,'p',opts)
            fs.validate_static(cfg)
            for idx,row in enumerate(doc['physical_to_logical_map'],1):
                table=fs.placement_for(cfg,idx)
                self.assertEqual([row[i] for i in table],list(range(512)))
            cfg.parallel_config.enable_eplb=True
            with self.assertRaises(ValueError):
                fs.validate_static(cfg)

    def test_swapped_bucket(self):
        route=self.root/'trial_precord_256k/p/routes/placement.json'
        source=self.root/'trial_precord_1m/p/routes/placement.json'
        meta=route.parent.parent/'calibration_only/evidence.json'
        old=route.read_bytes(),meta.read_bytes()
        try:
            route.write_bytes(source.read_bytes())
            with self.assertRaisesRegex(RuntimeError,'calibration map changed'):
                rc.setup('p41map','256k')
            data=json.loads(meta.read_text())
            data['plan']['sha256']=rc.placement_pins()['maps']['1m']
            meta.write_text(json.dumps(data))
            with self.assertRaisesRegex(RuntimeError,'unexpected P16 map'):
                rc.setup('p65map','256k')
        finally:
            route.write_bytes(old[0])
            meta.write_bytes(old[1])


if __name__=='__main__':
    unittest.main()
