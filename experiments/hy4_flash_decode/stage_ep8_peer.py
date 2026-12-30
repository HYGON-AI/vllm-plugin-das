# SPDX-License-Identifier: Apache-2.0
"""Apply the subset of the colleague's DP8 D environment implemented by HY4-Flash.

This is deliberately an opt-in staging feature. It does not copy HY4.1-only
switches or weights into HY4-Flash.
"""

from stage_d8_peer import change

MARK = '    env["HY4_REPLAY_STRIPE_NEW"] = "1" if args.stripe_new else "0"'
ENV = """    env.update(
        HCU_HY4_FLASH_NATIVE_LL_OPTIMIZATIONS="1",
        HCU_HY4_FLASH_LL_ACTIVATION_WORKERS="16",
        HCU_HY4_FLASH_LL_GEMM_HINT="16",
        HCU_HY4_FLASH_TUNE_IHC_PRE="1",
        HCU_HY4_FLASH_FAST_TEXT_MROPE="1",
    )
"""


def cli(source):
    return change(source, MARK, MARK + "\n" + ENV)
