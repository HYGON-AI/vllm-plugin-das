# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

from __future__ import annotations

import ast
import hashlib
import inspect
import os
import textwrap
import unittest
from unittest.mock import Mock, patch

from vllm_hcu.patch.worker import qwen27b_callbacks as callbacks


class _Base:
    def __init__(self, value):
        self.value = value


class _Initializer(_Base):
    def __init__(self, value):
        super().__init__(value)


class Qwen27bCallbacksTest(unittest.TestCase):
    def test_opt_in_registration(self):
        coordinator = Mock()
        with patch.dict(os.environ, clear=True):
            self.assertEqual(callbacks.register_qwen27b_callbacks(coordinator), [])
            coordinator.register_callback.assert_not_called()
            os.environ["VLLM_HCU_QWEN27B_B1_PAD_DRAFT_HEAD"] = "1"
            registrations = callbacks.register_qwen27b_callbacks(coordinator)
        self.assertEqual(len(registrations), 2)
        self.assertEqual(
            {call.args[1] for call in coordinator.register_callback.call_args_list},
            {callbacks._MTP, callbacks._SPECULATOR},
        )

    def test_rebuild_preserves_super_and_inspection(self):
        original = _Initializer.__init__
        source = textwrap.dedent(inspect.getsource(original))
        fingerprint = hashlib.sha256(ast.dump(ast.parse(source)).encode()).hexdigest()
        edited = callbacks._build_function(
            original,
            fingerprint,
            (("super().__init__(value)", "super().__init__(value + 1)"),),
            "test.initializer",
        )
        instance = _Initializer.__new__(_Initializer)
        edited(instance, 4)
        self.assertEqual(instance.value, 5)
        self.assertIn("super().__init__(value + 1)", inspect.getsource(edited))
        self.assertEqual(inspect.signature(edited), inspect.signature(original))
        self.assertEqual(_Initializer(4).value, 4)

    def test_unknown_source_and_missing_anchor_fail_closed(self):
        original = _Initializer.__init__
        with self.assertRaisesRegex(RuntimeError, "requires its audited source"):
            callbacks._build_function(original, "bad", (), "test.initializer")
        source = textwrap.dedent(inspect.getsource(original))
        fingerprint = hashlib.sha256(ast.dump(ast.parse(source)).encode()).hexdigest()
        with self.assertRaisesRegex(RuntimeError, "anchor is ambiguous or absent"):
            callbacks._build_function(
                original, fingerprint, (("absent", "replacement"),), "test.anchor"
            )

    def test_reload_notifies_only_after_success(self):
        runner = Mock()
        reload = Mock(side_effect=(37, ValueError("reload failed")))
        wrapped = callbacks._with_reload_refresh(reload)
        self.assertEqual(wrapped(runner), 37)
        with self.assertRaisesRegex(ValueError, "reload failed"):
            wrapped(runner)
        runner.on_weights_updated.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
