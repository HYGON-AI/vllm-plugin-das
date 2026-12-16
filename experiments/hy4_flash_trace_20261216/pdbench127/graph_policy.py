"""One-variable comparison in a separate DP16 instance. Always start from the eager reference."""
import json


def graph_argv(baseline):
    result=list(baseline)
    for option in ('--additional-config','--speculative-config','--compilation-config'):
        if result.count(option)!=1:
            raise ValueError('unexpected role options')
        index=result.index(option)+1
        config=json.loads(result[index])
        if option=='--additional-config':
            if (config.get('hy4_flash_supernode16') is not True
                    or config.pop('hy4_flash_eager_dfly_draft',None) is not True):
                raise ValueError('expected eager DP16')
        elif option=='--speculative-config':
            if (config.get('enforce_eager') is not True or config.get('method')!='dfly'
                    or config.get('num_speculative_tokens')!=5
                    or config.get('rejection_sample_method')!='synthetic'
                    or config.get('synthetic_acceptance_length')!=4.5):
                raise ValueError('expected 70 percent synthetic DFly5')
            config['enforce_eager']=False
        else:
            if (config.get('cudagraph_mode')!='FULL_AND_PIECEWISE'
                    or config['cache_dir'].count('/eager_dfly_draft_v1/')!=1):
                raise ValueError('unexpected compilation policy')
            config['cache_dir']=config['cache_dir'].replace('/eager_dfly_draft_v1/','/reviewed_native_padding_v1/')
        result[index]=json.dumps(config,separators=(',',':'))
    return result


def install():
    import os
    import guarded_startup_probe as probe
    if (os.environ.get('HY4_D_GRAPH_TRIAL')!='1'
            or os.environ.get('HCU_HY4_FLASH_EXPERIMENTAL_EP_DFLY_EAGER_DRAFT','0')!='0'):
        raise RuntimeError('Dedicated graph draft experiment only')
    native=probe.service_argv

    def draft_graph(args):
        cmd=list(native(args))
        if args.role!='d' or cmd.count('--eager-dfly-draft')!=1:
            raise RuntimeError('unexpected draft reference')
        cmd.remove('--eager-dfly-draft')
        return cmd

    probe.service_argv=draft_graph
