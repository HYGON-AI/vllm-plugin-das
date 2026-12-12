"""Add only the selected provider through Core's native communicator seam."""

from vllm.config import get_current_vllm_config_or_none
from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
from vllm.utils.import_utils import resolve_obj_by_qualname

from hcu_adapter.bridges.vllm_all2all import get_all2all_manager_cls


class HcuV4Communicator(CudaCommunicator):
    def __init__(
        self, cpu_group, device=None, device_group=None, unique_name="",
        global_ranks=None, global_world_size=None, tcp_store_group=None,
        use_all2all=False,
    ):
        config = get_current_vllm_config_or_none()
        backend = None if config is None else config.parallel_config.all2all_backend
        manager_path = get_all2all_manager_cls(backend)
        selected = bool(manager_path and use_all2all and unique_name.split(":")[0] == "ep")
        super().__init__(
            cpu_group, device, device_group, unique_name, global_ranks,
            global_world_size, tcp_store_group,
            use_all2all=False if selected else use_all2all,
        )
        if selected:
            if not self.is_ep_communicator or self.all2all_backend != backend:
                raise RuntimeError("Core communicator configuration changed during creation")
            self.use_all2all = True
            self.all2all_manager = resolve_obj_by_qualname(manager_path)(
                self.cpu_group, tcp_store_group,
            )
