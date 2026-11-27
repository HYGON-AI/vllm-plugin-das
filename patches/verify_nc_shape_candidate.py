#!/usr/bin/env python3
"""Verify an UNAPPLIED diff entirely in memory, using only Python stdlib."""
from pathlib import Path
import re
import sys
import unittest


def reconstruct(repo, patch):
    lines = patch.read_text().splitlines(keepends=True)
    result = {}
    index = 0
    while index < len(lines):
        if not lines[index].startswith('diff --git '):
            index += 1
            continue
        index += 1
        while index < len(lines) and not lines[index].startswith('--- '):
            index += 1
        old_path = lines[index][4:].strip()
        path = lines[index + 1][6:].strip()
        index += 2
        original = [] if old_path == '/dev/null' else (
            repo / old_path[2:]).read_text().splitlines(keepends=True)
        output, cursor = [], 0
        while index < len(lines) and not lines[index].startswith('diff --git '):
            match = re.match(r'@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@', lines[index])
            if not match:
                raise ValueError(f'Unexpected diff line: {lines[index]!r}')
            start = max(0, int(match[1]) - 1)
            output.extend(original[cursor:start])
            cursor = start
            index += 1
            while index < len(lines) and not lines[index].startswith(('@@ ', 'diff --git ')):
                line = lines[index]
                if line[0] in (' ', '-'):
                    assert cursor < len(original) and original[cursor] == line[1:], (
                        path, cursor, line)
                    cursor += 1
                if line[0] in (' ', '+'):
                    output.append(line[1:])
                index += 1
        output.extend(original[cursor:])
        result[path] = ''.join(output)
    return result


if __name__ == '__main__':
    repo = Path(__file__).resolve().parents[1]
    patch = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        repo / 'patches/0001-dspark-align-padded-nc-metadata-rows.diff')
    sources = reconstruct(repo, patch)
    for name, source in sources.items():
        compile(source, name, 'exec')  # Compile only; no module imports/hooks.
    tests = [name for name in sources if name.startswith(
        'tests/runtime_patch/test_flashmla_nc_') and name.endswith('_offline.py')]
    assert len(tests) == 1, tests
    name = tests[0]
    namespace = {'__name__': 'nc_shape_offline_tests', '__file__': str(repo / name),
                 'SOURCE_OVERRIDES': sources}
    exec(compile(sources[name], name, 'exec'), namespace)
    suite = unittest.TestSuite()
    for value in namespace.values():
        if isinstance(value, type) and issubclass(value, unittest.TestCase):
            suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(value))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    imported = sorted(name for name in sys.modules if name.split('.')[0] in (
        'torch', 'vllm', 'vllm_hcu'))
    print(f'Unapplied candidate files compiled: {len(sources)}')
    print(f'Imported GPU/runtime packages: {imported}')
    assert not imported, imported
    sys.exit(0 if result.wasSuccessful() else 1)
