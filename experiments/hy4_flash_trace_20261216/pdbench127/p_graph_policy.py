"""Only the local PCP capture buckets change in this isolated P trial."""
import json

OLD = [1, 2, 4, 8, 16, 32, 64]
# Flash W4A8 single P, 16-way zig-zag. The two representative local query
# lengths are 296..298 and 1108. Include the original small buckets for tails.
WIDE = OLD + [304, 608, 912, 1120, 1216, 1520, 1824, 2128, 2240, 2432, 2560]


def wide_config(raw):
    if not (raw.get('mode')==3 and raw.get('cudagraph_mode')=='PIECEWISE'
            and raw.get('cudagraph_capture_sizes')==OLD
            and raw.get('max_cudagraph_capture_size') is None):
        raise ValueError('Expected the reference PIECEWISE configuration')
    return dict(raw, cudagraph_capture_sizes=WIDE.copy())


def wide_argv(argv):
    checked = list(argv)
    if (checked[1:3] != ['serve', '/model_copy/Hy4-flash-Channel-INT4-w4a8']
            or checked[checked.index('--prefill-context-parallel-size')+1] != '16'
            or checked[checked.index('--max-num-batched-tokens')+1] != '40960'):
        raise ValueError('Expected the P16 service')
    i = checked.index('--compilation-config')+1
    checked[i] = json.dumps(wide_config(json.loads(checked[i])), separators=(',',':'))
    return checked


def local_extent(lengths):
    """PCP16, DCP1, prefill only. No assumption that all requests are equal."""
    if not lengths or min(lengths)<=0 or sum(lengths)>40960:
        raise ValueError('Bad prefill step')
    counts = [0]*16
    for q in lengths:
        chunk=(q+31)//32
        for rank in range(16):
            for k in (rank,31-rank):
                counts[rank]+=max(0,min(chunk,q-k*chunk))
    assert sum(counts)==sum(lengths)
    return max(counts)
