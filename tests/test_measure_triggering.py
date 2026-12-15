from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import measure_triggering as mt


class TriggeredTests(unittest.TestCase):
    def test_line_separator_inside_a_json_string_does_not_hide_the_call(self) -> None:
        # U+2028 допустим внутри строки JSON; splitlines() резал бы по нему событие.
        event = {
            "type": "assistant",
            "message": {
                "content": [
                    {"type": "text", "text": "Строка дальше"},
                    {
                        "type": "tool_use",
                        "name": "Skill",
                        "input": {"skill": mt.SKILL_ID},
                    },
                ]
            },
        }
        stdout = json.dumps(event, ensure_ascii=False) + "\n"
        completed = subprocess.CompletedProcess([], 0, stdout, "")

        with mock.patch.object(mt.subprocess, "run", return_value=completed):
            self.assertTrue(mt.triggered("запрос", ROOT, None))


if __name__ == "__main__":
    unittest.main()
