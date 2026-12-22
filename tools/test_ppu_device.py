"""Offline checks for native single-card selection. No hardware required."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import ppu_device as device
else:
    import ppu_device as device

REPORT = """| 13  PPU-ZW810E        N/A       | 00000000:26:00.0     | 0 |
| N/A  33C   N/A       87W / 400W | 3MiB / 98304MiB      | 0% Default |
| No running processes found |
"""
DETAIL = "    PPU UUID    : GPU-abc123\n        Bus Id : 00000000:26:00.0\n"


class Selection(unittest.TestCase):
    def test_numeric(self):
        self.assertEqual(device.select(None, None, "13"), (13, "13"))

    def test_uuid(self):
        self.assertEqual(device.select(13, "GPU-abc123", None), (13, "GPU-abc123"))

    def test_conflicts(self):
        for mask in ("14", "-1", "", "13,14", "GPU-def"):
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                device.select(13, "GPU-abc123", mask)

    def test_pci_formats(self):
        self.assertEqual(device.pci_address("00000000:E7:00.0"), "0000:e7:00.0")
        self.assertEqual(device.pci_address("0000:E7:00.0"), "0000:e7:00.0")

    def test_reject_unsafe_reports(self):
        for report, detail in [
            (REPORT + REPORT, DETAIL),
            (REPORT, DETAIL + DETAIL),
            (REPORT, DETAIL.replace("26:", "24:")),
            (REPORT.replace("13 ", "14 "), DETAIL),
            (REPORT.replace("No running processes found", "busy"), DETAIL),
            (REPORT.replace("0%", "1%"), DETAIL),
            (REPORT.replace("98304", "32000"), DETAIL),
            (REPORT.replace("3MiB", "200MiB"), DETAIL),
        ]:
            with patch.object(subprocess, "check_output", side_effect=[report, detail]):
                with self.assertRaises(SystemExit):
                    device.inspect_card("smi", 13, {}, min_free=40960)

    @patch.object(sys, "argv", ["ppu_device.py", "binary"])
    @patch.dict(os.environ, {"HGGC_VISIBLE_DEVICES": "13"}, clear=True)
    @patch.object(device.shutil, "which", return_value="smi")
    @patch.object(subprocess, "check_output", side_effect=[REPORT, DETAIL])
    @patch.object(subprocess, "call", return_value=0)
    def test_wmma(self, run, query, which):
        self.assertEqual(device.main(), 0)
        self.assertNotIn("HGGC_VISIBLE_DEVICES", query.call_args.kwargs["env"])
        env = run.call_args.kwargs["env"]
        self.assertEqual(env["STRATA_EXPECTED_PCI"], "0000:26:00.0")
        self.assertEqual(env["HGGC_VISIBLE_DEVICES"], "13")

    @patch.object(sys, "argv", ["ppu_device.py", "binary"])
    @patch.dict(os.environ, {"HGGC_VISIBLE_DEVICES": "13", "STRATA_EXPECTED_PCI": "0000:24:00.0"}, clear=True)
    @patch.object(device.shutil, "which", return_value="smi")
    @patch.object(subprocess, "check_output", side_effect=[REPORT, DETAIL])
    @patch.object(subprocess, "call")
    def test_wmma_mismatch_before_launch(self, run, query, which):
        with self.assertRaises(SystemExit):
            device.main()
        run.assert_not_called()

    def test_smoke_dry_run(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("native_experts.txt", "index.txt", "dense.bin", "input"):
                (root / name).write_text("1 2 3")
            args = [sys.executable, "-B", str(Path(__file__).with_name("run_ppu_smoke.py")),
                    "--dry-run", "--sdk", folder, "--pack", folder, "--log-dir", str(root / "logs")]
            for opt in ("engine", "native", "ple-gguf", "tokens-file", "expert-profile"):
                args.extend(["--" + opt, str(root / "input")])
            out = subprocess.check_output(args, env=dict(os.environ, HGGC_VISIBLE_DEVICES="13"), text=True)
            self.assertTrue(out.startswith("HGGC_VISIBLE_DEVICES=13 "))
            self.assertNotIn("--gpu", out)
            self.assertFalse((root / "logs").exists())


if __name__ == "__main__":
    unittest.main()
