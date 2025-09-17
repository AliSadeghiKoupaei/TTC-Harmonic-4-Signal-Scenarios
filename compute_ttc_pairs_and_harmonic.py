#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import glob
import argparse
import csv
import xml.etree.ElementTree as ET

# ---------- defaults ----------
LANE_PREFIX_DEFAULT = "in_"   # only consider lanes whose id starts with this
L_MIN_DEFAULT       = 0.0     # lower position bound [m]
L_MAX_DEFAULT       = 300.0   # upper position bound [m]
LEADER_LENGTH       = 4.5     # leader vehicle length [m] used for gap
BIN_SEC_DEFAULT     = 1.0     # summarize every N seconds (1.0 = per-second snapshots)
FIRST_N_DEFAULT     = 100     # only the first N vehicles that ever appear are considered
EPS                 = 1e-9
# ------------------------------

def parse_args():
    ap = argparse.ArgumentParser(
        description=(
            "Per-vehicle TTCs and Harmonic TTC for Cap@5 and Remove>5.\n"
            "- Base rule: if dv<=0 -> TTC=5, else TTC=gap/dv with gap = xL - xF - 4.5m.\n"
            "- Each timestep uses FIRST N vehicles that ever appear (default 100) within lane window in [0,300] m.\n"
            "- Cap@5: followers' TTCs (capped where >5) + synthetic TTC=5 for the front-most car; I = #vehicles in window.\n"
            "- Remove>5: followers only (front has TTC=∞ and is excluded); drop TTC>5; I = #vehicles that kept a TTC."
        )
    )
    ap.add_argument("inputs", nargs="+", help="FCD files or globs, e.g. s*_fcd.xml")
    ap.add_argument("--bin", type=float, default=BIN_SEC_DEFAULT,
                    help="Snapshot interval in seconds (default 1.0)")
    ap.add_argument("--lane-prefix", default=LANE_PREFIX_DEFAULT,
                    help="Include only lanes whose id starts with this (default in_)")
    ap.add_argument("--lmin", type=float, default=L_MIN_DEFAULT, help="Lower position bound [m]")
    ap.add_argument("--lmax", type=float, default=L_MAX_DEFAULT, help="Upper position bound [m]")
    ap.add_argument("--first-n", type=int, default=FIRST_N_DEFAULT,
                    help="Only consider the first N vehicles that ever appear (default 100)")
    return ap.parse_args()

def iter_timesteps(fcd_path):
    """Yield (time, list_of_vehicle_dicts) for each timestep in the FCD XML.

    IMPORTANT: process on the 'end' event so all <vehicle> children are present.
    """
    for ev, el in ET.iterparse(fcd_path, events=("end",)):
        if el.tag == "timestep":
            t = float(el.attrib["time"])
            vehs = []
            for v in el.findall("vehicle"):
                vehs.append({
                    "lane":  v.attrib.get("lane", ""),
                    "pos":   float(v.attrib["pos"]),
                    "speed": float(v.attrib["speed"]),
                    "id":    v.attrib["id"],
                })
            yield t, vehs
            el.clear()  # free memory

def filter_sort(vehs, lane_prefix, lmin, lmax):
    """Keep vehicles on lanes starting with lane_prefix and pos in [lmin,lmax]; sort by pos (upstream->downstream)."""
    out = [
        d for d in vehs
        if (not lane_prefix or d["lane"].startswith(lane_prefix))
        and (lmin <= d["pos"] <= lmax)
    ]
    out.sort(key=lambda d: d["pos"])
    return out

def should_process_time(t, bin_sec):
    if bin_sec <= 0:
        return True
    q = t / bin_sec
    return abs(q - round(q)) < 1e-9

def follower_ttc_list(ordered):
    """
    TTC for followers only (length = len(ordered)-1).
    dv = v_f - v_L
    if dv <= 0 -> TTC = 5
    else TTC = gap / dv with gap = xL - xF - LEADER_LENGTH
    """
    n = len(ordered)
    if n < 2:
        return []
    ttcs = []
    for i in range(n - 1):
        f, L = ordered[i], ordered[i + 1]
        gap = (L["pos"] - f["pos"]) - LEADER_LENGTH
        dv = f["speed"] - L["speed"]
        ttc = 5.0 if dv <= 0 else (EPS if gap <= 0 else gap / dv)
        ttcs.append(ttc)
    return ttcs

def harmonic_from_ttcs(I, ttcs):
    """Harmonic TTC = I / sum(1/TTC_i). Returns None if I<=0 or no ttcs."""
    if I <= 0 or not ttcs:
        return None
    denom = 0.0
    for x in ttcs:
        denom += 1.0 / max(EPS, x)
    return (I / denom) if denom > 0 else None

def process_file(fcd_path, bin_sec, lane_prefix, lmin, lmax, first_n):
    base = os.path.basename(fcd_path)
    prefix = base.split("_")[0] if "_" in base else os.path.splitext(base)[0]

    # Output files
    pairs_cap_path = f"{prefix}_pairs_cap5.csv"
    harm_cap_path  = f"{prefix}_harmonic_cap5.csv"
    pairs_rem_path = f"{prefix}_pairs_remove.csv"
    harm_rem_path  = f"{prefix}_harmonic_remove.csv"

    # Writers
    f_pc = open(pairs_cap_path, "w", newline="")
    f_hc = open(harm_cap_path,  "w", newline="")
    f_pr = open(pairs_rem_path, "w", newline="")
    f_hr = open(harm_rem_path,  "w", newline="")
    w_pc = csv.DictWriter(f_pc, fieldnames=["time", "I", "pair_index", "TTC"])
    w_hc = csv.DictWriter(f_hc, fieldnames=["time", "I", "TTC_harmonic"])
    w_pr = csv.DictWriter(f_pr, fieldnames=["time", "I", "pair_index", "TTC"])
    w_hr = csv.DictWriter(f_hr, fieldnames=["time", "I", "TTC_harmonic"])
    for w in (w_pc, w_hc, w_pr, w_hr):
        w.writeheader()

    # Track the first-N vehicles encountered overall
    selected_ids = []
    selected_set = set()

    for t, vehs in iter_timesteps(fcd_path):
        # Build the first-N set
        for d in vehs:
            vid = d["id"]
            if vid not in selected_set and len(selected_ids) < first_n:
                selected_ids.append(vid)
                selected_set.add(vid)

        if not should_process_time(t, bin_sec):
            continue

        # Filter and order vehicles in the lane/segment and selection
        ordered_all = filter_sort(vehs, lane_prefix, lmin, lmax)
        ordered = [d for d in ordered_all if d["id"] in selected_set]
        I_raw = len(ordered)

        # Followers' TTCs (no front here)
        foll_ttcs = follower_ttc_list(ordered)

        # ---------------- CAP@5 ----------------
        # Per-vehicle TTCs: followers (capped only if >5) + synthetic 5 for front-most -> #TTCs == I_raw
        ttcs_cap = [min(5.0, x) for x in foll_ttcs] + ([5.0] if I_raw >= 1 else [])
        I_cap = I_raw  # vehicles in window
        if I_cap == 0:
            w_hc.writerow({"time": t, "I": 0, "TTC_harmonic": ""})
        else:
            for idx, val in enumerate(ttcs_cap, start=1):
                w_pc.writerow({"time": t, "I": I_cap, "pair_index": idx, "TTC": val})
            harm_cap = harmonic_from_ttcs(I_cap, ttcs_cap)
            w_hc.writerow({"time": t, "I": I_cap, "TTC_harmonic": "" if harm_cap is None else harm_cap})

        # ---------------- REMOVE>5 ----------------
        # Front TTC = ∞ -> excluded; keep only followers with TTC <= 5; I = #kept TTCs (active vehicles)
        ttcs_rem = [x for x in foll_ttcs if x <= 5.0]
        I_rem = len(ttcs_rem)
        if I_rem == 0:
            w_hr.writerow({"time": t, "I": 0, "TTC_harmonic": ""})
        else:
            for idx, val in enumerate(ttcs_rem, start=1):
                w_pr.writerow({"time": t, "I": I_rem, "pair_index": idx, "TTC": val})
            harm_rem = harmonic_from_ttcs(I_rem, ttcs_rem)
            w_hr.writerow({"time": t, "I": I_rem, "TTC_harmonic": "" if harm_rem is None else harm_rem})

    f_pc.close(); f_hc.close(); f_pr.close(); f_hr.close()
    print(f"[OK] {fcd_path} -> {pairs_cap_path}, {harm_cap_path}, {pairs_rem_path}, {harm_rem_path}")

def main():
    args = parse_args()
    files = []
    for pat in args.inputs:
        files.extend(glob.glob(pat))
    files = sorted(set(files))
    if not files:
        print("No input files matched.")
        sys.exit(1)

    for f in files:
        process_file(
            f,
            bin_sec=args.bin,
            lane_prefix=args.lane_prefix,
            lmin=args.lmin,
            lmax=args.lmax,
            first_n=args.first_n
        )

if __name__ == "__main__":
    main()
