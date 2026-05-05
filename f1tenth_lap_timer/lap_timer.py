#!/usr/bin/env python3
"""
f1tenth_lap_timer - Detect lap completions and record lap times from TUM trajectories.

Works with any TUM trajectory file from SLAM algorithms or MoCap ground truth.

Usage:
  f1tenth_lap_timer trajectory.tum
  f1tenth_lap_timer trajectory.tum --finish-line 0.0 0.0 --radius 0.3
  f1tenth_lap_timer trajectory.tum --plot
  f1tenth_lap_timer trajectory.tum --export lap_times.csv
"""

import os
import sys
import argparse
import numpy as np
from pathlib import Path


# -- TUM loader ----------------------------------------------------------------

def load_tum(path):
    timestamps, xyz = [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) >= 4:
                timestamps.append(float(parts[0]))
                xyz.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return np.array(timestamps), np.array(xyz)


# -- Lap detection -------------------------------------------------------------

def detect_finish_line(xyz, timestamps, finish_point, radius=0.3, min_lap_time=5.0):
    """
    Detect lap completions by finding when the trajectory passes through
    a finish line zone (circle of given radius around finish_point).

    Returns list of (lap_number, start_time, end_time, duration, distance) tuples.
    """
    finish_point = np.array(finish_point[:2])  # 2D only
    xy = xyz[:, :2]

    # Distance from finish line at each timestep
    dists = np.linalg.norm(xy - finish_point, axis=1)

    # Find crossings � transitions from outside to inside the finish zone
    inside = dists < radius
    crossings = []

    i = 0
    while i < len(inside):
        if inside[i]:
            # Find the closest point while inside the zone
            j = i
            while j < len(inside) and inside[j]:
                j += 1
            # Crossing at the point closest to finish line in this zone
            segment = dists[i:j]
            closest_idx = i + np.argmin(segment)
            crossings.append(closest_idx)
            i = j
        else:
            i += 1

    if len(crossings) < 2:
        return []

    laps = []
    for k in range(1, len(crossings)):
        start_idx = crossings[k-1]
        end_idx = crossings[k]

        start_time = timestamps[start_idx]
        end_time = timestamps[end_idx]
        duration = end_time - start_time

        if duration < min_lap_time:
            continue

        # Lap distance
        lap_xyz = xyz[start_idx:end_idx+1]
        diffs = np.diff(lap_xyz, axis=0)
        distance = np.sum(np.linalg.norm(diffs, axis=1))

        laps.append({
            'lap': len(laps) + 1,
            'start_time': start_time,
            'end_time': end_time,
            'duration': duration,
            'distance': distance,
            'avg_speed': distance / duration if duration > 0 else 0,
            'start_idx': start_idx,
            'end_idx': end_idx,
        })

    return laps


def auto_detect_finish_line(xyz):
    """
    Automatically detect the finish line as the starting position.
    Returns the first pose XY coordinates.
    """
    return xyz[0, :2]


def compute_trajectory_stats(xyz, timestamps):
    """Compute overall trajectory statistics."""
    diffs = np.diff(xyz, axis=0)
    distances = np.linalg.norm(diffs, axis=1)
    total_distance = np.sum(distances)
    total_time = timestamps[-1] - timestamps[0]

    # Speed at each timestep
    dt = np.diff(timestamps)
    dt = np.where(dt < 1e-3, 1e-3, dt)  # min 1ms to avoid noise
    speeds = distances / dt
    # Use 95th percentile to filter outliers from duplicate timestamps
    valid_speeds = speeds[speeds < np.percentile(speeds, 95)]

    return {
        'total_distance': total_distance,
        'total_time': total_time,
        'avg_speed': total_distance / total_time if total_time > 0 else 0,
        'max_speed': np.max(valid_speeds) if len(valid_speeds) > 0 else 0,
        'min_speed': np.min(valid_speeds) if len(valid_speeds) > 0 else 0,
        'num_poses': len(timestamps),
    }


# -- Formatting ----------------------------------------------------------------

def print_results(laps, stats, finish_point, radius, source_file):
    sep = "-" * 65

    print(sep)
    print("  F1TENTH Lap Timer")
    print(sep)
    print(f"  File:         {source_file}")
    print(f"  Finish line:  ({finish_point[0]:.3f}, {finish_point[1]:.3f}) � {radius}m")
    print(f"  Total poses:  {stats['num_poses']:,}")
    print(f"  Total time:   {stats['total_time']:.1f}s")
    print(f"  Total dist:   {stats['total_distance']:.2f}m")
    print(f"  Avg speed:    {stats['avg_speed']:.2f} m/s")
    print(f"  Max speed:    {stats['max_speed']:.2f} m/s")
    print(sep)

    if not laps:
        print("  No laps detected.")
        print(f"  Tip: try --radius {radius*2:.1f} to increase finish zone size")
        print(sep)
        return

    print(f"  {'Lap':>4}  {'Time (s)':>10}  {'Distance (m)':>14}  {'Avg Speed (m/s)':>16}  {'Start (s)':>10}")
    print("  " + "-" * 61)

    for lap in laps:
        print(f"  {lap['lap']:>4}  {lap['duration']:>10.3f}  "
              f"{lap['distance']:>14.3f}  {lap['avg_speed']:>16.3f}  "
              f"{lap['start_time'] - laps[0]['start_time']:>10.1f}")

    if len(laps) > 1:
        durations = [l['duration'] for l in laps]
        print("  " + "-" * 61)
        print(f"  {'Best':>4}  {min(durations):>10.3f}s")
        print(f"  {'Worst':>4}  {max(durations):>10.3f}s")
        print(f"  {'Avg':>4}  {np.mean(durations):>10.3f}s")

    print(sep)


def export_csv(laps, path):
    with open(path, 'w') as f:
        f.write("lap,duration_s,distance_m,avg_speed_ms,start_time,end_time\n")
        for lap in laps:
            f.write(f"{lap['lap']},{lap['duration']:.4f},{lap['distance']:.4f},"
                    f"{lap['avg_speed']:.4f},{lap['start_time']:.6f},{lap['end_time']:.6f}\n")
    print(f"Exported to: {path}")


# -- Plotting ------------------------------------------------------------------

def plot_laps(xyz, timestamps, laps, finish_point, radius, title=None):
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from matplotlib.gridspec import GridSpec
    from matplotlib.collections import LineCollection

    fig = plt.figure(figsize=(14, 6))
    fig.patch.set_facecolor('white')
    gs = GridSpec(1, 2, width_ratios=[1.5, 1], figure=fig)

    ax_map = fig.add_subplot(gs[0])
    ax_laps = fig.add_subplot(gs[1])

    # -- Trajectory map --
    ax_map.set_facecolor('#fafafa')
    ax_map.grid(True, alpha=0.3)
    ax_map.set_aspect('equal')
    ax_map.set_xlabel('X (m)')
    ax_map.set_ylabel('Y (m)')
    ax_map.set_title(title or 'Trajectory with Lap Markers', fontweight='bold')

    colours = plt.cm.tab10(np.linspace(0, 1, max(len(laps), 1)))

    if laps:
        for i, lap in enumerate(laps):
            seg = xyz[lap['start_idx']:lap['end_idx']+1]
            ax_map.plot(seg[:, 0], seg[:, 1],
                       color=colours[i % len(colours)],
                       linewidth=1.8, alpha=0.8,
                       label=f"Lap {lap['lap']} ({lap['duration']:.2f}s)")
            ax_map.scatter(seg[0, 0], seg[0, 1],
                          color=colours[i % len(colours)], s=60, zorder=5)
    else:
        ax_map.plot(xyz[:, 0], xyz[:, 1], color='#2196F3',
                   linewidth=1.5, alpha=0.8)

    # Finish line zone
    circle = patches.Circle(finish_point[:2], radius,
                            color='#F44336', fill=True, alpha=0.2, zorder=4)
    ax_map.add_patch(circle)
    ax_map.scatter(finish_point[0], finish_point[1],
                  color='#F44336', s=100, zorder=5, marker='x',
                  linewidths=2.5, label='Finish line')

    ax_map.legend(fontsize=8, loc='best')

    # -- Lap times bar chart --
    ax_laps.set_facecolor('#fafafa')
    ax_laps.grid(True, alpha=0.3, axis='y')

    if laps:
        lap_nums = [l['lap'] for l in laps]
        lap_times = [l['duration'] for l in laps]

        bars = ax_laps.bar(lap_nums, lap_times,
                          color=[colours[i % len(colours)] for i in range(len(laps))],
                          edgecolor='white', linewidth=0.5, alpha=0.85)

        # Label bars
        for bar, t in zip(bars, lap_times):
            ax_laps.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + 0.1,
                        f'{t:.2f}s', ha='center', va='bottom', fontsize=8)

        # Best lap line
        best = min(lap_times)
        ax_laps.axhline(best, color='#4CAF50', linewidth=1.5,
                       linestyle='--', label=f'Best: {best:.2f}s', alpha=0.8)
        ax_laps.legend(fontsize=9)

    ax_laps.set_xlabel('Lap Number')
    ax_laps.set_ylabel('Lap Time (s)')
    ax_laps.set_title('Lap Times', fontweight='bold')
    if laps:
        ax_laps.set_xticks([l['lap'] for l in laps])

    plt.tight_layout()
    return fig


# -- Main ----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='f1tenth_lap_timer � Detect laps from TUM trajectory files',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  f1tenth_lap_timer trajectory.tum
  f1tenth_lap_timer trajectory.tum --plot
  f1tenth_lap_timer trajectory.tum --finish-line 1.5 0.5 --radius 0.4
  f1tenth_lap_timer trajectory.tum --export laps.csv
  f1tenth_lap_timer trajectory.tum --min-lap-time 10
        """
    )
    parser.add_argument('tum', help='TUM trajectory file')
    parser.add_argument('--finish-line', nargs=2, type=float, metavar=('X', 'Y'),
                        help='Finish line position (default: start position)')
    parser.add_argument('--radius', type=float, default=0.3,
                        help='Finish zone radius in metres (default: 0.3)')
    parser.add_argument('--min-lap-time', type=float, default=5.0,
                        help='Minimum lap time in seconds (default: 5.0)')
    parser.add_argument('--plot', action='store_true',
                        help='Show trajectory and lap time plot')
    parser.add_argument('--save', help='Save plot to file (default: same folder as input TUM)')
    parser.add_argument('--export', help='Export lap times to CSV')
    parser.add_argument('--title', help='Plot title')
    parser.add_argument('--no-show', action='store_true')

    args = parser.parse_args()

    if not os.path.exists(args.tum):
        print(f"Error: File not found: {args.tum}")
        sys.exit(1)

    timestamps, xyz = load_tum(args.tum)
    if len(timestamps) == 0:
        print("Error: No poses loaded from file.")
        sys.exit(1)

    # Finish line
    if args.finish_line:
        finish_point = np.array(args.finish_line)
    else:
        finish_point = auto_detect_finish_line(xyz)

    # Detect laps
    laps = detect_finish_line(
        xyz, timestamps, finish_point,
        radius=args.radius,
        min_lap_time=args.min_lap_time
    )

    # Stats
    stats = compute_trajectory_stats(xyz, timestamps)

    # Print
    print_results(laps, stats, finish_point, args.radius,
                  Path(args.tum).name)

    # Export
    if args.export:
        export_csv(laps, args.export)

    # Plot
    if args.plot or args.save:
        import matplotlib
        if args.no_show or (args.save and not args.plot):
            matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig = plot_laps(xyz, timestamps, laps, finish_point,
                       args.radius, title=args.title)

        # Default save to same folder as TUM file
        if not args.save and args.no_show:
            args.save = os.path.join(
                os.path.dirname(os.path.abspath(args.tum)),
                Path(args.tum).stem + '_laps.png'
            )

        if args.save:
            fig.savefig(args.save, dpi=150, bbox_inches='tight',
                       facecolor='white')
            print(f"Saved: {args.save}")

        if args.plot and not args.no_show:
            plt.show()


if __name__ == '__main__':
    main()
