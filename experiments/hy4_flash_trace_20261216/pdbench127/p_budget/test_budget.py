"""Offline tests only. No entry point, Docker or device API is invoked."""
from pathlib import Path
import json
import os
import runpy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import run_candidate as rc
from hcu_vllm_das.models.hy_v4_flash.ht_prefill_graph import validate_config
from hcu_vllm_das.dsv41.profile_worker import local_token_bound
from p_budget.policy import CONFIGS, WIDE, command, validate_active
from p_budget.overlap import intersect_length
import prepare

FLAGS = {f'HCU_HY4_FLASH_EXPERIMENTAL_{name}':'1' for name in (
    'PD', 'PARALLEL_PD', 'HT_PREFILL_GRAPH', 'PCP_EP_HT', 'PCP',
    'MEGAMOE', 'SUPERNODE16', 'PCP_LARGE_BUDGET')}


def config(choice):
    t, s, _ = CONFIGS[choice]
    hf = NS(flash_deepep_ht=True, model_type='hy_v4_flash', hidden_size=3072,
            routed_expert_hidden_size=1536, moe_intermediate_size=1536,
            n_routed_experts=512, num_experts_per_tok=16)
    return NS(
        additional_config={k:True for k in ('hy4_flash_pcp_ep_ht','hy4_flash_pcp',
             'hy4_flash_supernode16','hy4_flash_megamoe','hy4_flash_pcp_large_budget',
             'hyv4_flash_engram_ep16')},
        model_config=NS(hf_text_config=hf, dtype='torch.bfloat16', enable_prompt_embeds=False,
                        enforce_eager=False, quantization='compressed-tensors',
                        multimodal_config=NS(language_model_only=True)),
        kv_transfer_config=NS(kv_role='kv_producer', kv_connector='MooncakeConnector',
                             kv_connector_module_path='hcu_vllm_das.hy4_pcp_mooncake'),
        scheduler_config=NS(max_num_seqs=s, max_num_batched_tokens=t,
                            max_num_scheduled_tokens=t, async_scheduling=False),
        parallel_config=NS(tensor_parallel_size=1,data_parallel_size=1,
            data_parallel_rank=0,data_parallel_size_local=1,pipeline_parallel_size=1,
            decode_context_parallel_size=1,prefill_context_parallel_size=16,
            enable_expert_parallel=True,all2all_backend='deepep_high_throughput',
            eplb_config=NS(num_redundant_experts=0)),
        compilation_config=NS(cudagraph_capture_sizes=[1,2,4,8,16,32,64],
            mode=NS(name='VLLM_COMPILE'), cudagraph_mode=NS(name='PIECEWISE'),
            cudagraph_mm_encoder=False, use_inductor_graph_partition=False,
            pass_config=NS(fuse_attn_quant=False), splitting_ops=None),
        kernel_config=NS(moe_backend='deep_gemm_mega_moe',
            ir_op_priority=NS(rms_norm=['native'],fused_add_rms_norm=['native'])),
        cache_config=NS(cache_dtype='fp8_ds_mla',enable_prefix_caching=True),
        use_v2_model_runner=True, speculative_config=None,lora_config=None,
        attention_config=NS(hisparse_config=None))


class Policy(unittest.TestCase):
    def test_gating(self):
        with patch.dict(os.environ,dict(FLAGS, **{WIDE:'0'}),clear=True):
            validate_config(config('pmlsencode'))
            validate_config(config('p19q32'))
            validate_config(config('p41q256'))
            with self.assertRaises(ValueError):
                validate_config(config('p65q256'))
            os.environ[WIDE]='1'
            validate_config(config('p65q256'))
            with self.assertRaises(ValueError):
                validate_config(config('p41q256'))

    def test_reject_other_modes(self):
        with patch.dict(os.environ,dict(FLAGS,**{WIDE:'1'}),clear=True):
            for section, attr, x in (
                    ('parallel_config','prefill_context_parallel_size',8),
                    ('parallel_config','data_parallel_size',2),
                    ('parallel_config','enable_expert_parallel',False),
                    ('scheduler_config','async_scheduling',True),
                    ('scheduler_config','max_num_seqs',1024),
                    ('scheduler_config','max_num_batched_tokens',65535),
                    ('scheduler_config','max_num_scheduled_tokens',40960),
                    ('model_config','dtype','torch.float16'),
                    ('compilation_config','cudagraph_capture_sizes',[4609]),
                    ('kv_transfer_config','kv_role','kv_consumer')):
                cfg=config('p65q256')
                setattr(getattr(cfg,section),attr,x)
                with self.subTest(attr=attr),self.assertRaises(ValueError):
                    validate_config(cfg)
            cfg=config('p65q256')
            cfg.additional_config['hyv4_flash_engram_ep16']=False
            with self.assertRaises(ValueError):
                validate_config(cfg)

    def test_cap(self):
        for total,seqs,expected in [*CONFIGS.values(),(65536,1024,6144)]:
            self.assertEqual(local_token_bound(total,seqs,16),expected)
            for count in range(1,seqs+1):
                # Worst-case rounding on many short sequences and one long one.
                real=(count-1)*2+2*((total-count+1+31)//32)
                self.assertLessEqual(real,expected)

    def test_stream_overlap(self):
        cases=[([],0), ([(0,3),(7,9)],0), ([(1,4),(3,5),(6,9)],3),
               ([(0,8),(2,5),(4,6)],4), ([(3,4),(4,7)],4)]
        for intervals,expected in cases:
            self.assertEqual(intersect_length(intervals,3,7),expected)

    def test_invalid_cli(self):
        args=['--max-num-batched-tokens','40960','--max-num-scheduled-tokens','40960',
              '--max-num-seqs','1024']
        for bad in [args+args,args[:-1],args[:-2],args[:-1]+['8'],args+['--max-num-seqs=8']]:
            with self.assertRaises(ValueError):
                command(bad,'p41q256')

    def test_tags(self):
        for bucket in ('256k','1m'):
            for mode in rc.MLS:
                self.assertEqual(rc.tag_for(mode,bucket),'fix_'+mode+'_'+bucket)
            self.assertEqual(rc.tag_for('pn1encode',bucket),'segment_pn1encode_'+bucket)
            self.assertEqual(rc.tag_for('dencode',bucket),'segment_dencode_'+bucket)


@unittest.skipUnless(os.getenv('HY4_LAB') and os.getenv('HY4_ARCHIVE'),'offline archive required')
class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab=Path(os.environ['HY4_LAB']).resolve()
        folder=Path(os.environ['HY4_ARCHIVE']).resolve()
        cls.original=json.loads((folder/'ef0832/state.json').read_text())
        cls.log=(folder/'ef0832/server.log').read_text(errors='replace')
        cls.reference=json.loads((folder.parent/'long_context/reference.json').read_text())['roles']['p']

    def test_launchers(self):
        with patch.object(rc.ct,'N',self.lab),patch.object(rc,'prompt_env',return_value={}):
            for mode in ('pmlsencode',*rc.BUDGETS):
                for bucket in ('256k','1m'):
                    r,opts=rc.setup(mode,bucket)
                    self.assertEqual(r,'p')
                    self.assertEqual(opts['HY4_P_N1'],'1')
                    self.assertEqual(opts['HY4_P_STORAGE_FIX'],'1')
                    stage=rc.checked_stage(rc.tag_for(mode,bucket))
                    self.assertEqual(stage.name,'mls_stage' if mode=='pmlsencode' else mode+'_stage')
                    self.assertIn('p_n1_ef0832' if mode=='pmlsencode' else 'p_budget_ef0832',
                                  opts['PYTHONPATH'])
                    # Never call run_p, local_dir or main.
                    fn=runpy.run_path(str(stage/'p.py'))['expected_argv']
                    root=fn.__globals__['ROOT']/'fix_pmlsencode_256k/p'
                    fn.__globals__['CACHE']=root/'cc'
                    self.assertEqual(fn(self.reference,root,False),command(self.original['argv'],mode))
                    self.assertEqual(fn.__globals__['FLAGS'].get(WIDE,'0'),str(int(mode=='p65q256')))

    def test_state(self):
        with self.assertRaisesRegex(ValueError,'device failure'):
            validate_active(self.original,self.log,'pmlsencode')
        lines=[x for x in self.log.splitlines() if 'SymmBuffer W4A8-MLS (ipc,' in x]
        self.assertEqual(len(lines),16)
        for mode,(_,_,cap) in CONFIGS.items():
            # Synthetic fixtures solely to test rejection of bad or partial logs.
            state=dict(self.original,phase='service_starting',error=None,
                       environment=dict(self.original['environment'],**{WIDE:str(int(mode=='p65q256'))}))
            log='\n'.join(lines).replace('T_max=4608',f'T_max={cap}')
            validate_active(state,log,mode)
            for bad in [log+'\n'+log,log.split('\n',1)[1],log.replace('T_max=', 'T_bad=',1),
                        log+'\nKERNEL VMFault',log.replace('cached_combine=0','cached_combine=1')]:
                with self.assertRaises(ValueError):
                    validate_active(state,bad,mode)
            for bad in [dict(state,role='d'),dict(state,gpus='1'),dict(state,phase='failed')]:
                with self.assertRaises(ValueError):
                    validate_active(bad,log,mode)

    def test_no_overwrite(self):
        with self.assertRaisesRegex(ValueError,'fresh destination'):
            prepare.prepare(self.lab,self.lab)
        for mode in rc.BUDGETS:
            files=prepare.render(self.lab/'mls_stage',mode)
            for f,data in files.items():
                self.assertEqual((self.lab/(mode+'_stage')/f).read_bytes(),data)


if __name__=='__main__':
    unittest.main()
