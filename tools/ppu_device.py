"""Resolve a single numeric HGGC mask against the host PPU-SMI inventory."""
import argparse
import os
import re
import shutil
import subprocess
import sys


def pci_address(value):
    if not re.fullmatch(r"(?:0000)?[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[01][0-9a-fA-F]\.[0-7]", value):
        raise argparse.ArgumentTypeError("Expected dddd:bb:dd.f or 0000dddd:bb:dd.f")
    return value[-12:].lower()


def select(index, uuid, visible):
    if visible is not None:
        if re.fullmatch(r"0|[1-9][0-9]*", visible):
            if index is not None and int(visible) != index:
                raise ValueError("Physical index conflicts with HGGC_VISIBLE_DEVICES")
            index = int(visible)
        elif uuid is None or visible.lower() != uuid.lower():
            raise ValueError("Set one numeric HGGC_VISIBLE_DEVICES or supply the matching --uuid")
    if index is None or index < 0:
        raise ValueError("Set a single HGGC_VISIBLE_DEVICES index or provide --physical-index")
    if uuid and not re.fullmatch(r"GPU-[0-9a-fA-F-]+", uuid):
        raise ValueError("Invalid GPU UUID")
    return index, visible if visible is not None else (uuid or str(index))


def inspect_card(smi, index, env, uuid=None, pci=None, min_free=0):
    host = env.copy()
    for key in ("HGGC_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "PPU_VISIBLE_DEVICES"):
        host.pop(key, None)
    cmd = [smi, "-i", str(index)]
    report = subprocess.check_output(cmd, text=True, env=host, timeout=20)
    detail = subprocess.check_output(cmd + ["-q"], text=True, env=host, timeout=20)
    uuids = re.findall(r"(?mi)^\s*PPU UUID\s*:\s*(GPU-[\da-f-]+)\s*$", detail)
    addresses = re.findall(r"(?mi)^\s*Bus Id\s*:\s*(\S+)\s*$", detail)
    cards = re.findall(r"(?m)^\|\s*(\d+)\s+[^|]+\|\s*([0-9a-fA-F:.]+)\s", report)
    usage = re.findall(r"(\d+)MiB\s*/\s*(\d+)MiB\s*\|\s*(\d+)%", report)
    if not (len(cards) == len(uuids) == len(addresses) == len(usage) == 1):
        raise SystemExit("Cannot identify a unique PPU in PPU-SMI output")
    bus = pci_address(addresses[0])
    if (int(cards[0][0]) != index or pci_address(cards[0][1]) != bus or
            (uuid is not None and uuid.lower() != uuids[0].lower()) or
            (pci is not None and pci_address(pci) != bus)):
        raise SystemExit("PPU identity mismatch")
    used, total, util = map(int, usage[0])
    if "No running processes found" not in report or used > 64 or total-used < min_free or util:
        raise SystemExit("PPU occupied or insufficient free memory")
    return uuids[0], bus, report


def main():
    # The WMMA binary checks the runtime device against this independent address.
    if len(sys.argv) != 2:
        raise SystemExit("Usage: ppu_device.py PATH_TO_PF_WMMA_PARITY")
    env = os.environ.copy()
    mask = env.get("HGGC_VISIBLE_DEVICES", "")
    if mask.isascii() and mask.isdecimal():
        index, _ = select(None, None, mask)
        smi = shutil.which("ppu-smi")
        if not smi:
            raise SystemExit("ppu-smi required to verify a numeric device")
        uuid, pci, _ = inspect_card(smi, index, env, pci=env.get("STRATA_EXPECTED_PCI"))
        env["STRATA_EXPECTED_PCI"] = pci
    elif not mask or not env.get("STRATA_EXPECTED_PCI"):
        print("Select one PPU by index or supply UUID and STRATA_EXPECTED_PCI", file=sys.stderr)
        return 77
    elif not re.fullmatch(r"GPU-[0-9a-fA-F-]+", mask):
        raise SystemExit("Expected one device index or UUID")
    return subprocess.call([sys.argv[1]], env=env)


if __name__ == "__main__":
    sys.exit(main())
