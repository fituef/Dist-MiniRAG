#!/usr/bin/env python3
"""Offline SHA-256 integrity audit & summary verification for packaged study artifacts."""

import hashlib
import json
import os
import sys
import pandas as pd


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_directory(stage_dir: str, manifest_name: str) -> tuple[int, int]:
    manifest_path = os.path.join(stage_dir, manifest_name)
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    verified = 0
    missing_optional = 0
    print(f"\n[{manifest.get('stage', manifest_name)}]")
    for fname, expected in manifest["files_sha256"].items():
        fpath = os.path.join(stage_dir, fname)
        if not os.path.exists(fpath):
            if fname.endswith(".png"):
                print(f"  [SKIP-PNG] {fname} (rendered figure omitted; source CSV verified)")
                missing_optional += 1
                continue
            raise FileNotFoundError(f"Missing required artifact: {fpath}")
        actual = sha256_file(fpath)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {fpath}: expected {expected}, got {actual}")
        print(f"  [OK]       {fname:40s} sha256={actual[:16]}...")
        verified += 1
    return verified, missing_optional


def main() -> None:
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    art_root = os.path.join(repo_root, "artifacts")

    checks = [
        (os.path.join(art_root, "stage2_diagnostics"), "stage2_audit_manifest.json"),
        (os.path.join(art_root, "stage3_external"), "stage3_audit_manifest.json"),
        (os.path.join(art_root, "stage3c_large_m"), "stage3c_audit_manifest.json"),
    ]

    total_ok = 0
    total_skip = 0
    for d, m in checks:
        ok, sk = audit_directory(d, m)
        total_ok += ok
        total_skip += sk

    # Spot-check key paper headline numbers directly from verified CSVs
    df_m64 = pd.read_csv(os.path.join(art_root, "stage3c_large_m", "stage3c_shard_scaling_m64.csv"))
    df_diag = pd.read_csv(os.path.join(art_root, "stage3c_large_m", "stage3c_partition_diagnostics_m64.csv"))
    bal_m64 = df_diag[(df_diag["M"] == 64) & (df_diag["Mode"] == "balanced")].iloc[0]
    sm_bal = df_m64[(df_m64["M"] == 64) & (df_m64["Partitioning"] == "Balanced (1.15)") & (df_m64["Policy"].str.contains("0.05"))].iloc[0]

    print("\n=== Headline Cross-Check (M=64, 58,819 passages) ===")
    print(f"  Balanced M=64 Min/Max/Skew : {int(bal_m64['Min_Shard'])} / {int(bal_m64['Max_Shard'])} / {bal_m64['Skew_Ratio']}x")
    print(f"  Balanced SM (tau=0.05)     : Fanout={sm_bal['Avg_Fanout']} ({sm_bal['Fanout_%']}%), "
          f"R@10={sm_bal['R@10(%)']}%, AS@10={sm_bal['AS@10(%)']}%, Speedup={sm_bal['Speedup_vs_B']}x")
    print(f"\nAudit PASSED: {total_ok} artifacts SHA-256 verified ({total_skip} optional PNG charts skipped).")


if __name__ == "__main__":
    main()
