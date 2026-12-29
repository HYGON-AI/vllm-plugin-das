# SPDX-License-Identifier: Apache-2.0
"""Entry point for the single-producer reproduction script."""
if __name__ == '__main__':
    import sys
    from vllm.entrypoints.cli.main import main
    from parallel_prompt import install
    install()
    sys.exit(main())
