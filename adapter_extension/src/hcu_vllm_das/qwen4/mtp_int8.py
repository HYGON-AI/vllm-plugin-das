# SPDX-License-Identifier: Apache-2.0
"""Adapt only the Qwen4 draft projection that receives the HC axis."""

from ..quantization.mtp_int8 import configure_hc_int8


def configure_mtp_fc_hidden(model):
    configure_hc_int8(getattr(model, "fc_hidden", None))
