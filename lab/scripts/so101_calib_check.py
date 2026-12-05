#!/usr/bin/env python3
"""Read-only SO-101 calibration verifier for the Intel laptop.

Compares:
  1. Live servo EEPROM (min, max, homing_offset) on both USB serial adapters
     (matched by USB serial number, independent of /dev/ttyACM* numbering)
  2. Physical AI Studio's saved robot records (http://127.0.0.1:7860)
  3. A saved backup JSON (default: ~/so101-lab/calibration/latest.json)

Run on the Intel laptop (host or inside the physical-ai-studio-xpu container):
    python3 ~/so101-lab/scripts/so101_calib_check.py
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

DEFAULT_PROJECT_ID = "76f16744-544b-4bf2-8e39-edb9d00c30f4"
DEFAULT_BACKUP = Path.home() / "so101-lab" / "calibration" / "latest.json"
DEFAULT_CONTAINER = "physical-ai-studio-xpu"
JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)


def serial_by_id_map() -> dict[str, str]:
    """Map adapter serial number suffix -> /dev/ttyACM* path on Linux host."""
    out: dict[str, str] = {}
    for link in sorted(glob.glob("/dev/serial/by-id/*")):
        base = os.path.basename(link)
        # e.g. usb-1a86_USB_Single_Serial_5C94082140-if00
        parts = base.split("_")
        sn = parts[-1].split("-")[0] if parts else base
        out[sn] = os.path.realpath(link)
    return out


def fetch_studio_robots(project_id: str, api_base: str) -> list[dict]:
    url = f"{api_base.rstrip('/')}/api/projects/{project_id}/robots"
    with urllib.request.urlopen(url, timeout=10) as resp:
        return json.loads(resp.read().decode())


def read_eeprom_in_container(container: str, devices: dict[str, str]) -> dict[str, dict]:
    """Read servo EEPROM via scservo_sdk inside the Studio container (read-only)."""
    code = r"""
import json, sys, time
import scservo_sdk as scs

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
devices = json.loads(sys.argv[1])

def read2(pk, ph, sid, addr, tries=5):
    v = 0
    for _ in range(tries):
        v, r, _ = pk.read2ByteTxRx(ph, sid, addr)
        if r == 0:
            return v, True
        time.sleep(0.02)
    return v, False

out = {}
for sn, dev in devices.items():
    ph = scs.PortHandler(dev)
    pk = scs.PacketHandler(0)
    try:
        opened = ph.openPort() and ph.setBaudRate(1000000)
    except Exception as exc:
        out[sn] = {"device": dev, "error": f"port busy or open failed: {exc}"}
        continue
    if not opened:
        out[sn] = {"device": dev, "error": "could not open (port busy?)"}
        continue
    joints = {}
    for sid, jname in enumerate(JOINTS, 1):
        minl, ok1 = read2(pk, ph, sid, 9)
        maxl, ok2 = read2(pk, ph, sid, 11)
        hoff, ok3 = read2(pk, ph, sid, 31)
        pos, ok4 = read2(pk, ph, sid, 56)
        h_signed = -(hoff & 0x7FF) if (hoff & 0x800) else hoff
        joints[jname] = {
            "id": sid,
            "range_min": minl,
            "range_max": maxl,
            "homing_offset": h_signed,
            "present_position": pos,
            "comm_ok": (ok1 and ok2 and ok3 and ok4),
        }
    ph.closePort()
    out[sn] = {"device": dev, "joints": joints}

print(json.dumps(out))
"""
    proc = subprocess.run(
        ["docker", "exec", container, "python3", "-c", code, json.dumps(devices)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return json.loads(proc.stdout)


def compare_cal(name: str, a_label: str, a: dict, b_label: str, b: dict) -> list[str]:
    diffs: list[str] = []
    for j in JOINTS:
        ja = a.get(j, {})
        jb = b.get(j, {})
        for k in ("range_min", "range_max", "homing_offset"):
            va, vb = ja.get(k), jb.get(k)
            if va != vb:
                diffs.append(f"  {name}.{j}.{k}: {a_label}={va} vs {b_label}={vb}")
    return diffs


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify SO-101 servo EEPROM vs Studio vs backup.")
    ap.add_argument("--backup", type=Path, default=DEFAULT_BACKUP)
    ap.add_argument("--project-id", default=DEFAULT_PROJECT_ID)
    ap.add_argument("--api-base", default="http://127.0.0.1:7860")
    ap.add_argument("--container", default=DEFAULT_CONTAINER)
    args = ap.parse_args()

    errors: list[str] = []
    backup = json.loads(args.backup.read_text()) if args.backup.exists() else None
    if backup is None:
        errors.append(f"Backup file not found: {args.backup}")

    studio_robots = fetch_studio_robots(args.project_id, args.api_base)
    studio_by_sn = {r["payload"]["serial_number"]: r for r in studio_robots}

    by_id = serial_by_id_map()
    devices = {}
    for sn, r in studio_by_sn.items():
        devices[sn] = by_id.get(sn, r["payload"]["connection_string"])

    eeprom = read_eeprom_in_container(args.container, devices)

    backup_by_sn = {}
    if backup is not None:
        for r in backup.get("studio_robots", []):
            backup_by_sn[r["payload"]["serial_number"]] = r

    all_sns = sorted(set(studio_by_sn) | set(backup_by_sn))
    for sn in all_sns:
        sr = studio_by_sn.get(sn)
        br = backup_by_sn.get(sn)
        er = eeprom.get(sn)
        label = (sr or br or {}).get("name", sn)
        print(f"[{label}] serial={sn} dev={devices.get(sn, '?')}")

        if sr is None:
            errors.append(f"  {label} ({sn}): missing from Studio DB")
            continue
        if br is not None:
            if sr["type"] != br["type"]:
                errors.append(f"  {label} ({sn}): role mismatch Studio={sr['type']} vs backup={br['type']}")
            diffs = compare_cal(label, "studio", sr["payload"]["calibration"], "backup", br["payload"]["calibration"])
            errors.extend(diffs)

        if er is None or "error" in er:
            errors.append(f"  {label} ({sn}): EEPROM read failed ({er})")
        else:
            bad_comm = [j for j, v in er["joints"].items() if not v.get("comm_ok")]
            if bad_comm:
                errors.append(f"  {label} ({sn}): comm errors on {bad_comm}")
            diffs = compare_cal(label, "eeprom", er["joints"], "studio", sr["payload"]["calibration"])
            errors.extend(diffs)

    if errors:
        print("\nMISMATCHES / ERRORS:")
        for e in errors:
            print(e)
        return 1

    print("\nOK: both arms' servo EEPROM, Physical AI Studio DB, and backup match 100%.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
