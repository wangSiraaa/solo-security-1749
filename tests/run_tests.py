"""Self-contained test runner (stdlib only; pytest is not available offline).

Run:  python3 -m tests.run_tests
Every ``test_*`` function in every ``tests.test_*`` module is executed and a
summary printed.  Exit code 1 on any failure.
"""

from __future__ import annotations

import importlib
import pkgutil
import sys
import traceback


def main() -> int:
    import tests

    modules = [
        importlib.import_module(f"tests.{info.name}")
        for info in pkgutil.iter_modules(tests.__path__)
        if info.name.startswith("test_")
    ]
    collected = []
    for module in sorted(modules, key=lambda m: m.__name__):
        collected += [
            (f"{module.__name__}.{name}", fn)
            for name, fn in sorted(vars(module).items())
            if name.startswith("test_") and callable(fn)
        ]
    failures = []
    for name, fn in collected:
        try:
            fn()
            print(f"PASS {name}")
        except Exception:  # noqa: BLE001
            failures.append(name)
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"\n{len(collected) - len(failures)}/{len(collected)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
