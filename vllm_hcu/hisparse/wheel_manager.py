# SPDX-License-Identifier: Apache-2.0
"""Old scheduler methods over the pinned upstream manager's ownership model."""
from .upstream.kv_manager import KVCacheManager


class WheelKVCacheManager(KVCacheManager):
    def get_num_common_prefix_blocks(self, request_id):
        result = []
        for manager in self.coordinator.single_type_managers:
            blocks = manager.req_to_blocks.get(request_id, ())
            owners = len(manager.req_to_blocks)
            count = 0
            for block in blocks:
                if block.is_null or block.ref_cnt != owners:
                    break
                count += 1
            result.append(count)
        return result

    def get_zeroing_block_ids_in_range(self, request_id, start_token, end_token):
        result = []
        for manager in self.coordinator.single_type_managers:
            if manager.records_new_block_ids:
                begin = start_token // manager.block_size
                end = (end_token + manager.block_size - 1) // manager.block_size
                result.extend(block.block_id for block in manager.req_to_blocks[request_id][begin:end]
                              if not block.is_null)
        return result
