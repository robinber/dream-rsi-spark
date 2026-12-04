import contextlib
import importlib.util
import io
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence" / "milestone4"


def load_verifier():
    spec = importlib.util.spec_from_file_location("milestone4", ROOT / "scripts" / "milestone4.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless((EVIDENCE / "SHA256SUMS").is_file() and (ROOT / "README.md").is_file(),
                     "needs a full checkout with evidence/milestone4")
class Milestone4Evidence(unittest.TestCase):
    @unittest.skipUnless(sys.version_info >= (3, 12), "the sealed analysis uses Python 3.12 float summation")
    def test_quick_verification_passes(self):
        verifier = load_verifier()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = verifier.main(["verify", "--evidence", str(EVIDENCE)])
        self.assertEqual(status, 0, output.getvalue()[-2000:])
        self.assertIn(" 0 failed", output.getvalue())

    def test_independent_script_reproduces_the_headline(self):
        result = subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "milestone4_fable.py"),
                                 str(EVIDENCE / "replay")], capture_output=True, text=True, check=True)
        for expected in ("mismatches with done.json []", "top sets differing from the sealed file 0",
                         "mean -0.003149", "interval [-0.01622, +0.00992], verdict no_useful_gain",
                         "interval [-0.01787, +0.01157], verdict no_useful_gain",
                         "covered requests 130/288 (0.451); fully covered policy-archive runs 0/36"):
            self.assertIn(expected, result.stdout)

    def test_executed_files_match_the_bundle(self):
        verifier = load_verifier()
        report = verifier.Report()
        with contextlib.redirect_stdout(io.StringIO()):
            verifier.provenance(report, ROOT / "replay" / "BUNDLE-SHA256SUMS")
        self.assertEqual(report.failed, [])


if __name__ == "__main__":
    unittest.main()
