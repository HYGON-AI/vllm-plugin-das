# SPDX-License-Identifier: Apache-2.0
"""Refresh only DSA indexers attached to the updated Step5 model."""
import sys


def refresh_step5_dsa_caches(model) -> None:
    # Weight updates also run on workers without Step5 or its kernel providers.
    text = sys.modules.get("vllm_hcu.models.step5_text")
    attention_cls = getattr(text, "Step5Attention", None)
    indexer_cls = getattr(text, "Step4Indexer", None)
    if model is None or attention_cls is None or indexer_cls is None:
        return
    # Target and draft may coexist. Layer names in the process registry cannot
    # identify which model just finished restoring its Parameters.
    for layer in model.modules():
        if isinstance(layer, attention_cls):
            indexer = getattr(layer, "indexer", None)
            if isinstance(indexer, indexer_cls) and indexer.owner is layer:
                if indexer.pre_projected:
                    layer._refresh_qkvg_indexer_w()
                indexer.refresh_weight_caches()
