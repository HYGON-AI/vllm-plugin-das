# SPDX-License-Identifier: Apache-2.0
"""Cold-path hipBLASLt solution lookup for MiniMax W8A8 on DTK 26.10."""
import ctypes as ct
from contextlib import ExitStack

# hipblaslt.h and hipblas.h in the pinned gfx938 image. Only pass this
# version's result structure to the corresponding hipBLASLt ABI.
_LT_VERSION = 1000  # 0.10.0
_NOT_SUPPORTED = 7
_COMPUTE_32I = 9
_R_32F, _R_8I, _R_32I, _R_16BF = 0, 3, 10, 14
_OP_N, _OP_T = 111, 112
_TRANSA, _TRANSB = 0, 1
_A_SCALE_POINTER, _B_SCALE_POINTER = 5, 6
_A_SCALE_MODE, _B_SCALE_MODE = 31, 32
_OUTER_VEC_32F = 3
_MAX_WORKSPACE_BYTES = 1
_ALGO_CONFIG_ID = 0

_QUERY_SYMBOLS = (
    "Create", "Destroy", "GetVersion",
    "MatmulDescCreate", "MatmulDescDestroy", "MatmulDescSetAttribute",
    "MatmulPreferenceCreate", "MatmulPreferenceDestroy", "MatmulPreferenceSetAttribute",
    "MatrixLayoutCreate", "MatrixLayoutDestroy",
    "MatmulAlgoGetHeuristic", "MatmulAlgoConfigGetAttribute",
)


class _Algo(ct.Structure):
    _fields_ = [("data", ct.c_uint8 * 16), ("max_workspace_bytes", ct.c_size_t)]


class _Result(ct.Structure):
    _fields_ = [
        ("algo", _Algo), ("workspace", ct.c_size_t), ("state", ct.c_int),
        ("waves", ct.c_float), ("reserved", ct.c_int * 4),
    ]


def default_solution(lib, n, m, k, channel_ptr, token_ptr):
    """Query the same library linked by LightOp. Never submit a GEMM here."""
    # LightOp can expose its basic plan API without exporting the underlying
    # Lt symbols. Resolve even the destructors before allocating any handles.
    # Only lookup failures are plan misses. Do not catch errors from calls.
    try:
        api = {name: getattr(lib, "hipblasLt" + name) for name in _QUERY_SYMBOLS}
    except (AttributeError, OSError):
        return None
    if not all(callable(fn) for fn in api.values()):
        return None

    def check(name, *args):
        status = api[name](*args)
        if status:
            raise RuntimeError(f"hipblasLt{name} failed for {n}/{m}/{k} with status {status}")

    def create(kind, *args):
        obj = ct.c_void_p()
        check(kind + "Create", ct.byref(obj), *args)
        cleanup.callback(check, kind + "Destroy", obj)
        return obj

    def layout(dtype, rows, cols):
        return create("MatrixLayout", dtype, ct.c_uint64(rows), ct.c_uint64(cols), ct.c_int64(rows))

    def attr(key, value):
        check("MatmulDescSetAttribute", desc, key, ct.byref(value), ct.c_size_t(ct.sizeof(value)))

    with ExitStack() as cleanup:
        handle = create("")
        version = ct.c_int()
        check("GetVersion", handle, ct.byref(version))
        if version.value != _LT_VERSION or ct.sizeof(_Result) != 56:
            return None

        desc = create("MatmulDesc", _COMPUTE_32I, _R_32F)
        attr(_TRANSA, ct.c_int(_OP_T))
        attr(_TRANSB, ct.c_int(_OP_N))
        attr(_A_SCALE_POINTER, ct.c_void_p(channel_ptr))
        attr(_B_SCALE_POINTER, ct.c_void_p(token_ptr))
        attr(_A_SCALE_MODE, ct.c_int(_OUTER_VEC_32F))
        attr(_B_SCALE_MODE, ct.c_int(_OUTER_VEC_32F))
        pref = create("MatmulPreference")
        zero = ct.c_size_t(0)
        check("MatmulPreferenceSetAttribute", pref, _MAX_WORKSPACE_BYTES,
              ct.byref(zero), ct.c_size_t(ct.sizeof(zero)))
        # Column-major TN: W[N,K] and Q[M,K] produce contiguous BF16 [M,N].
        a, b = layout(_R_8I, k, n), layout(_R_8I, k, m)
        c, d = layout(_R_32I, n, m), layout(_R_16BF, n, m)
        result, count = _Result(), ct.c_int()
        status = api["MatmulAlgoGetHeuristic"](
            handle, desc, a, b, c, d, pref, 1, ct.byref(result), ct.byref(count),
        )
        if status == _NOT_SUPPORTED:
            return None
        if status:
            raise RuntimeError(f"hipBLASLt heuristic failed for {n}/{m}/{k} with status {status}")
        if count.value != 1 or result.state or result.workspace:
            return None

        solution, written = ct.c_int(-1), ct.c_size_t()
        check("MatmulAlgoConfigGetAttribute", ct.byref(result.algo), _ALGO_CONFIG_ID,
              ct.byref(solution), ct.c_size_t(ct.sizeof(solution)), ct.byref(written))
        if written.value != ct.sizeof(solution) or solution.value < 0:
            raise RuntimeError("Invalid hipBLASLt heuristic solution ID")
        return solution.value
