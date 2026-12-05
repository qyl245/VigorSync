from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TYPO_PREFIX = "VIGOR" + "YSYNC_"
EXCLUDED_PARTS = {
    ".git",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "reports",
    "webdata",
}


class EnvironmentPrefixTests(unittest.TestCase):
    def test_vigorsync_prefix_is_uniform(self) -> None:
        offenders: list[str] = []
        needle = TYPO_PREFIX.encode("ascii")
        for path in ROOT.rglob("*"):
            if not path.is_file():
                continue
            if EXCLUDED_PARTS.intersection(path.parts):
                continue
            if needle in path.read_bytes():
                offenders.append(str(path.relative_to(ROOT)))

        self.assertEqual([], offenders)


if __name__ == "__main__":
    unittest.main()
