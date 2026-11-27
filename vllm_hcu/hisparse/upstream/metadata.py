# SPDX-License-Identifier: Apache-2.0
"""The PR's extra metadata fields over the deployed wheel's common ABI."""
from dataclasses import dataclass, fields

import numpy as np
import torch
from vllm.v1.attention.backend import CommonAttentionMetadata as NativeMetadata


@dataclass
class CommonAttentionMetadata(NativeMetadata):
    dcp_local_seq_lens_cpu_upper_bound: torch.Tensor | None = None
    req_idx: np.ndarray | None = None

    def unpadded(self, num_actual_tokens, num_actual_reqs):
        native = super().unpadded(num_actual_tokens, num_actual_reqs)
        values = {field.name: getattr(native, field.name) for field in fields(NativeMetadata)}
        values['dcp_local_seq_lens_cpu_upper_bound'] = (
            self.dcp_local_seq_lens_cpu_upper_bound[:num_actual_reqs]
            if self.dcp_local_seq_lens_cpu_upper_bound is not None else None)
        values['req_idx'] = self.req_idx[:num_actual_reqs] if self.req_idx is not None else None
        return type(self)(**values)
