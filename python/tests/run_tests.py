"""Stdlib test runner for comfyui-krea-mcp (no pytest required).

Usage:
    python tests/run_tests.py            # run every test_* function
    python tests/run_tests.py -v         # same, with tracebacks on failure

Exit code is 0 only when every test passes.
"""

from __future__ import annotations

import importlib
import sys
import traceback
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    verbose = "-v" in argv or "--verbose" in argv

    for path in (str(REPO_ROOT), str(TESTS_DIR)):
        if path not in sys.path:
            sys.path.insert(0, path)

    module = importlib.import_module("test_comfy_mcp")
    tests = [
        (name, value)
        for name, value in vars(module).items()
        if name.startswith("test_") and callable(value)
    ]
    tests.sort(key=lambda item: item[0])

    print(f"comfyui-krea-mcp test-suite: {len(tests)} tests from {module.__file__}")
    failures: list[tuple[str, BaseException]] = []
    started = __import__("time").monotonic()
    for name, function in tests:
        print(f"  RUN   {name} ... ", end="", flush=True)
        try:
            function()
        except BaseException as exc:  # noqa: BLE001 - report every failure
            failures.append((name, exc))
            print("FAIL")
            if verbose:
                traceback.print_exc()
        else:
            print("ok")
    duration = __import__("time").monotonic() - started

    print()
    if failures:
        print(f"FAILED: {len(failures)}/{len(tests)} tests failed in {duration:.2f}s")
        for name, exc in failures:
            print(f"  - {name}: {type(exc).__name__}: {exc}")
            if not verbose:
                traceback.print_exception(type(exc), exc, exc.__traceback__)
        return 1
    print(f"PASSED: {len(tests)}/{len(tests)} tests in {duration:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
