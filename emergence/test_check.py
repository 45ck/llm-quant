import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import check


class DiscoveryChecks(unittest.TestCase):
    def setUp(self):
        self.record = json.loads((check.ROOT / "register.json").read_text())[0]
        self.record = dict(self.record, status="investigating", grade=0, evidence={})

    def test_false_application(self):
        self.record["status"] = "supported"
        with self.assertRaisesRegex(ValueError, "unsupported application"):
            check.validate(self.record)

    def test_skip_confirmation(self):
        self.record["grade"] = 5
        with self.assertRaisesRegex(ValueError, "missing or extra stage"):
            check.validate(self.record)

    def test_no_silent_rejection(self):
        self.record["status"] = "rejected"
        with self.assertRaises(KeyError):
            check.validate(self.record)

    def test_chain(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(check, "ROOT", Path(tmp).resolve()):
            root = check.ROOT
            (root / "evidence").mkdir()
            for grade, step in enumerate(check.STEPS[1:], 1):
                path = root / "evidence" / step
                path.write_text(f"Test fixture for stage {grade} only")
                item = dict(file=str(path.relative_to(root)),
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            reviewer="fixture reviewer", reproduce="fixture command",
                            result="fixture result", limits="fixture limits")
                self.record["evidence"][step] = item
                self.record["grade"] = grade
                check.validate(self.record)
            self.record["status"] = "supported"
            check.validate(self.record)
            dup = copy.deepcopy(self.record)
            dup["evidence"][step] = dup["evidence"][check.STEPS[1]]
            with self.assertRaisesRegex(ValueError, "reused evidence"):
                check.validate(dup)
            path.write_text("changed")
            with self.assertRaisesRegex(ValueError, "changed evidence"):
                check.validate(self.record)


if __name__ == "__main__":
    unittest.main()
