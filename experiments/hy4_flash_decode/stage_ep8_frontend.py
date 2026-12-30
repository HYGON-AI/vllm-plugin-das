# SPDX-License-Identifier: Apache-2.0
"""Stage isolated 2, 4 or 8 API servers without changing the DP or token budgets."""

from pathlib import Path

from stage_d8_peer import change, checked

KEYS = "c8cac85fcdc37309e14e04cb7285ea0c572eb51708e672530b5d158a178419a4"
REL = "hcu_vllm_das/models/hy_v4_flash/ep8_frontend.py"


def additions(count):
    if count not in (2, 4, 8):
        raise ValueError("Unsupported local API count")

    def cli(code):
        key = '    env["HY4_REPLAY_AFFINITY_WAIT_SLOTS"]'
        code = change(
            code,
            key,
            f'    env.update(HY4_EP8_APIS="{count}", VLLM_CHAT_TEMPLATE_RENDER_TIMEOUT="120", VLLM_HTTP_TIMEOUT_KEEP_ALIVE="120")\n'
            + key,
        )
        key = '        "--api-server-count",\n        "1",'
        code = change(
            code,
            key,
            f'        "--api-server-count",\n        "{count}",\n        "--renderer-num-workers",\n        "2",',
        )
        code = change(
            code,
            'Path(__file__).resolve().parent/"eval/experiments/hy4_flash_decode"/n',
            f'src/"{Path(REL).parent}"/n',
        )
        code = change(
            code,
            'for n in ("local_route.py","serve.py")',
            'for n in ("local_route.py","ep8_frontend.py")',
        )
        return change(
            code,
            'str(Path(__file__).parent/"eval/experiments/hy4_flash_decode/serve.py")',
            f'str(Path(environment["PYTHONPATH"])/"{REL}")',
        )

    tools = Path(__file__).parent
    return (
        {},
        {
            "local_route.py": checked(tools / "local_route.py", KEYS).decode(),
            "ep8_frontend.py": (tools / "ep8_frontend.py").read_text(),
        },
        cli,
    )
