"""CPU fakes restricted to attributes read from the installed wheel sources."""
from collections import deque
from dataclasses import dataclass, field


@dataclass
class Request:
    request_id: str
    num_computed_tokens: int = 0


@dataclass
class NewRequestData:
    req_id: str
    block_ids: tuple[list[int], ...]
    num_computed_tokens: int


@dataclass
class CachedRequestData:
    req_ids: list[str] = field(default_factory=list)
    resumed_req_ids: set[str] = field(default_factory=set)
    new_block_ids: list = field(default_factory=list)
    num_computed_tokens: list[int] = field(default_factory=list)


@dataclass
class SchedulerOutput:
    scheduled_new_reqs: list = field(default_factory=list)
    scheduled_cached_reqs: CachedRequestData = field(default_factory=CachedRequestData)
    num_scheduled_tokens: dict = field(default_factory=dict)
    total_num_scheduled_tokens: int = 0
    finished_req_ids: set[str] = field(default_factory=set)
    preempted_req_ids: set[str] | None = None
    kv_connector_metadata: object = None
    has_sync_kv_loads: bool = False


@dataclass
class KVConnectorOutput:
    finished_sending: set[str] | None = None
    finished_recving: set[str] | None = None
    kv_connector_worker_meta: object = None


@dataclass
class KVCacheBlock:
    block_id: int
    ref_cnt: int = 0
    is_null: bool = False


class KVCacheBlocks:
    def __init__(self, blocks):
        self.blocks = blocks

    def get_block_ids(self, allow_none: bool = False):
        if allow_none and all(not group for group in self.blocks):
            return None
        return tuple([block.block_id for block in group] for group in self.blocks)


class BlockPool:
    """Wheel FIFO/refcount semantics; IDs need not equal allocation offsets."""
    def __init__(self, ids):
        self.free_queue = deque(KVCacheBlock(i) for i in ids)

    def get_new_blocks(self, num_blocks: int):
        if num_blocks > self.get_num_free_blocks():
            raise ValueError('not enough free blocks')
        blocks = [self.free_queue.popleft() for _ in range(num_blocks)]
        for block in blocks:
            assert block.ref_cnt == 0
            block.ref_cnt += 1
        return blocks

    def free_blocks(self, ordered_blocks):
        for block in ordered_blocks:
            block.ref_cnt -= 1
            if block.ref_cnt == 0 and not block.is_null:
                self.free_queue.append(block)

    def get_num_free_blocks(self):
        return len(self.free_queue)
