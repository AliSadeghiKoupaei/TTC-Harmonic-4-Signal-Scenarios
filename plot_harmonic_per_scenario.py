#!/usr/bin/env python3
import os, glob, argparse
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, MultipleLocator

# ---- clean, slide-ready style ----
plt.rcParams.update({
    "figure.figsize": (10, 5),
    "figure.dpi": 140,
    "savefig.dpi": 320,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
    "axes.spines.right": False,
    "axes.spines.top": False,
    "legend.frameon": False,
})
# ----------------------------------

def parse_args():
    ap = argparse.ArgumentParser(
        description="Per-scenario Harmonic TTC vs Time (Cap@5 & Remove>5) with unified y-axis and signal guides."
    )
    ap.add_argument("--scenarios", nargs="*", default=["s1","s2","s3","s4"],
                    help="Scenario prefixes (default: s1 s2 s3 s4)")
    ap.add_argument("--root", default=".", help="Folder with the CSV files")
    ap.add_argument("--outdir", default="plots", help="Where to write PNG/PDF figures")
    # Force the same y-axis for ALL plots; default matches your desired 3..10s
    ap.add_argument("--ylim", type=float, nargs=2, metavar=("YMIN","YMAX"),
                    default=(3.0, 10.0),
                    help="Shared y-axis range for all plots (default: 3 10).")
    ap.add_argument("--ytick-every", type=float, default=1.0,
                    help="Uniform y tick spacing for all plots (default: 1.0s).")
    ap.add_argument("--smooth-sec", type=float, default=0.0,
                    help="Rolling-mean smoothing window in seconds (0=off)")
    ap.add_argument("--show-lines-only", action="store_true",
                    help="Draw ONLY vertical lines (no shaded bands) for phases.")
    return ap.parse_args()

def find_csv(root, prefix, variant):
    cand1 = os.path.join(root, f"{prefix}_harmonic_{variant}.csv")
    cand2 = os.path.join(root, f"{prefix}_post_{variant}.csv")
    if os.path.exists(cand1): return cand1
    if os.path.exists(cand2): return cand2
    matches = glob.glob(os.path.join(root, f"{prefix}*_{variant}.csv"))
    return matches[0] if matches else None

def load_series(path, smooth_sec=0.0):
    df = pd.read_csv(path)
    for c in ("time","I","TTC_harmonic"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["time","TTC_harmonic"]).sort_values("time").reset_index(drop=True)
    if smooth_sec and len(df) > 3:
        dt = float(df["time"].diff().median())
        if dt and dt > 0:
            win = max(1, int(round(smooth_sec / dt)))
            df["TTC_harmonic"] = df["TTC_harmonic"].rolling(win, min_periods=1).mean()
    return df

# ---------- signal phases ----------
def phase_intervals(scen_label, tmax):
    scen = scen_label.lower()
    ivals = []
    if tmax <= 0: return ivals
    if scen == "s1":
        red_end = min(60.0, tmax)
        ivals.append((0.0, red_end, "red"))
        if red_end < tmax: ivals.append((red_end, tmax, "green"))
    elif scen == "s2":
        ivals.append((0.0, tmax, "green"))
    elif scen == "s3":
        t, step, green = 0.0, 30.0, True
        while t < tmax:
            ivals.append((t, min(t+step, tmax), "green" if green else "red"))
            t += step; green = not green
    elif scen == "s4":
        t, step, red = 0.0, 30.0, True
        while t < tmax:
            ivals.append((t, min(t+step, tmax), "red" if red else "green"))
            t += step; red = not red
    return ivals

def draw_phases(ax, scen_label, tmin, tmax, lines_only=False):
    ivals = phase_intervals(scen_label, tmax)
    if not ivals: return
    if not lines_only:
        for s, e, col in ivals:
            if e <= tmin: continue
            left = max(s, tmin)
            ax.axvspan(left, e, color=col, alpha=0.08, zorder=0)
    seen = set()
    for s, e, col in ivals:
        if s >= tmin and s not in seen:
            ax.axvline(s, color=col, alpha=0.6, linewidth=1.1, zorder=1)
            seen.add(s)
    ax.axvline(tmax, color=ivals[-1][2], alpha=0.6, linewidth=1.1, zorder=1)

def plot_one(df, title, out_png, scen_label, ylim, ytick_every, lines_only=False):
    fig, ax = plt.subplots()
    ax.plot(df["time"], df["TTC_harmonic"], linewidth=1.8)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Harmonic TTC [s]")
    ax.set_title(title)
    # unified y-axis for ALL scenarios
    lo, hi = (min(ylim), max(ylim))
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_locator(MultipleLocator(ytick_every))
    ax.grid(True, alpha=0.35, linestyle="--")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8))
    # phases
    tmin = float(df["time"].min()); tmax = float(df["time"].max())
    draw_phases(ax, scen_label, tmin, tmax, lines_only=lines_only)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(out_png.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)

def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    for scen in args.scenarios:
        scen_label = scen.upper()

        # Cap@5
        cap_path = find_csv(args.root, scen, "cap5")
        if cap_path:
            cap_df = load_series(cap_path, args.smooth_sec)
            if not cap_df.empty:
                out_png = os.path.join(args.outdir, f"{scen}_harmonic_cap5.png")
                plot_one(cap_df, f"{scen_label} — Harmonic TTC (Cap@5)",
                         out_png, scen_label, args.ylim, args.ytick_every,
                         lines_only=args.show_lines_only)
                print("saved:", out_png, "and PDF")
            else:
                print(f"[warn] {cap_path} is empty after cleaning.")
        else:
            print(f"[miss] No cap5 file found for {scen}")

        # Remove>5
        rem_path = find_csv(args.root, scen, "remove")
        if rem_path:
            rem_df = load_series(rem_path, args.smooth_sec)
            if not rem_df.empty:
                out_png = os.path.join(args.outdir, f"{scen}_harmonic_remove.png")
                plot_one(rem_df, f"{scen_label} — Harmonic TTC (Remove>5)",
                         out_png, scen_label, args.ylim, args.ytick_every,
                         lines_only=args.show_lines_only)
                print("saved:", out_png, "and PDF")
            else:
                print(f"[warn] {rem_path} is empty after cleaning.")
        else:
            print(f"[miss] No remove file found for {scen}")

if __name__ == "__main__":
    main()
