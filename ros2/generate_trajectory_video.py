
#!/usr/bin/env python3
"""
Standalone script to generate debug videos from saved episode data.

Expects the same directory structure produced by RLTurtleBotNode --debug:

    <episode_dir>/
        goal.jpg
        step_000/
            rgb.jpg
            state.json      # {"gps": {"x":..,"y":..}, "compass": {"degrees":..}, "predicted_distance": ..}
            action.json     # {"action_id": .., "interpretation": ..}
        step_001/
            ...

Usage:
    # Single episode directory
    python generate_debug_video.py path/to/goal_0_episode/

    # Multiple episode directories
    python generate_debug_video.py goal_0_episode/ goal_1_episode/ goal_2_episode/

    # Glob pattern
    python generate_debug_video.py image_goals/*_episode/

    # Custom output filename
    python generate_debug_video.py goal_0_episode/ --output my_video.mp4

    # Custom FPS
    python generate_debug_video.py goal_0_episode/ --fps 5
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np


def format_action_label(action_value):
    """Convert saved action interpretation to a short, readable label."""
    if isinstance(action_value, dict):
        if "move_forward in meters" in action_value:
            return "forward"
        if "turn_left in degrees" in action_value:
            return "left"
        if "turn_right in degrees" in action_value:
            return "right"
        if "stop" in action_value:
            return "stop"
        return "unknown"
    if isinstance(action_value, str):
        action_text = action_value.lower()
        if "move_forward in meters" in action_text:
            return "forward"
        if "turn_left in degrees" in action_text:
            return "left"
        if "turn_right in degrees" in action_text:
            return "right"
        if "stop" in action_text:
            return "stop"
    return "unknown"


def load_steps(episode_dir):
    """Load all step data from an episode directory."""
    steps_data = []
    step_idx = 0

    while True:
        step_dir = os.path.join(episode_dir, f"step_{step_idx:03d}")
        if not os.path.isdir(step_dir):
            break

        rgb_path = os.path.join(step_dir, "rgb.jpg")
        state_path = os.path.join(step_dir, "state.json")
        action_path = os.path.join(step_dir, "action.json")

        rgb = cv2.imread(rgb_path)
        if rgb is not None:
            rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        else:
            rgb = np.zeros((256, 256, 3), dtype=np.uint8)

        state = {}
        if os.path.exists(state_path):
            with open(state_path) as f:
                state = json.load(f)

        action_info = {}
        if os.path.exists(action_path):
            with open(action_path) as f:
                action_info = json.load(f)

        steps_data.append({
            "rgb": rgb,
            "distance": state.get("predicted_distance"),
            "gps": state.get("gps", {"x": 0, "y": 0}),
            "compass": state.get("compass", {"degrees": 0}),
            "action_label": format_action_label(action_info.get("interpretation", "unknown")),
        })

        step_idx += 1

    return steps_data


def generate_video(episode_dir, output_path=None, fps=10, dpi=100):
    """Generate a debug video for a single episode directory."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.gridspec import GridSpec
    except ImportError:
        print("ERROR: matplotlib not installed. Run: pip install matplotlib")
        sys.exit(1)

    # Validate episode dir
    if not os.path.isdir(episode_dir):
        print(f"ERROR: Not a directory: {episode_dir}")
        return False

    # Load goal image
    goal_path = os.path.join(episode_dir, "goal.jpg")
    if os.path.exists(goal_path):
        goal_img = cv2.cvtColor(cv2.imread(goal_path), cv2.COLOR_BGR2RGB)
    else:
        print(f"WARNING: No goal.jpg found in {episode_dir}, using blank image")
        goal_img = np.zeros((256, 256, 3), dtype=np.uint8)

    # Load steps
    steps_data = load_steps(episode_dir)
    if not steps_data:
        print(f"ERROR: No step data found in {episode_dir}")
        return False

    print(f"  Found {len(steps_data)} steps")

    # Determine if distance data is available
    show_distance = all(s["distance"] is not None for s in steps_data)
    distances = [s["distance"] for s in steps_data] if show_distance else None

    if output_path is None:
        output_path = os.path.join(episode_dir, "episode_debug.mp4")

    # Increase figure text sizes for paper-ready exports without overflowing.
    font_scale = 1.6
    title_fontsize = 10 * font_scale
    label_fontsize = 8 * font_scale
    suptitle_fontsize = 11 * font_scale
    tick_fontsize = 7 * font_scale

    # Generate frames
    frames = []
    for step_idx, step in enumerate(steps_data):
        if show_distance:
            fig = plt.figure(figsize=(11.5, 4.3), dpi=dpi)
            gs = GridSpec(1, 3, width_ratios=[1, 1, 1.2], wspace=0.15)
        else:
            fig = plt.figure(figsize=(8.2, 4.3), dpi=dpi)
            gs = GridSpec(1, 2, width_ratios=[1, 1], wspace=0.12)

        # Panel 1: Current RGB view
        ax_rgb = fig.add_subplot(gs[0])
        ax_rgb.imshow(step["rgb"])
        ax_rgb.set_title(
            f'Action: {step["action_label"]}',
            fontsize=title_fontsize,
            fontweight='bold',
            pad=12
        )
        ax_rgb.set_xlabel(
            f'GPS: ({step["gps"]["x"]:.2f}, {step["gps"]["y"]:.2f})\n'
            f'Heading: {step["compass"]["degrees"]:.0f} deg',
            fontsize=label_fontsize
        )
        ax_rgb.set_xticks([])
        ax_rgb.set_yticks([])

        # Panel 2: Goal image
        ax_goal = fig.add_subplot(gs[1])
        ax_goal.imshow(goal_img)
        ax_goal.set_title('Goal Image', fontsize=title_fontsize, fontweight='bold', pad=12)
        ax_goal.set_xticks([])
        ax_goal.set_yticks([])

        if show_distance:
            ax_goal.set_xlabel(
                f'Predicted distance: {step["distance"]:.2f}',
                fontsize=label_fontsize
            )

            # Panel 3: Distance evolution plot
            ax_dist = fig.add_subplot(gs[2])
            ax_dist.plot(range(len(distances)), distances, color='lightgray', linewidth=1.5, zorder=1)
            ax_dist.plot(
                range(step_idx + 1), distances[:step_idx + 1],
                color='#2196F3', linewidth=2.5, zorder=2
            )
            ax_dist.scatter(
                [step_idx], [distances[step_idx]],
                color='#F44336', s=80, zorder=3, edgecolors='white', linewidth=1.5
            )
            ax_dist.set_title(
                'Predicted Distance to Goal',
                fontsize=title_fontsize,
                fontweight='bold',
                pad=12
            )
            ax_dist.set_xlabel('Step', fontsize=label_fontsize)
            ax_dist.set_ylabel('Distance (step units)', fontsize=label_fontsize, labelpad=8)
            ax_dist.yaxis.set_label_coords(-0.08, 0.5)
            ax_dist.tick_params(axis='both', labelsize=tick_fontsize)
            ax_dist.set_xlim(-0.5, len(distances) - 0.5)
            if max(distances) > min(distances):
                margin = (max(distances) - min(distances)) * 0.1
                ax_dist.set_ylim(min(distances) - margin, max(distances) + margin)
            ax_dist.grid(False)

        fig.suptitle(
            f'Step {step_idx}/{len(steps_data) - 1}',
            fontsize=suptitle_fontsize, fontweight='bold', y=0.985
        )
        fig.subplots_adjust(left=0.05, right=0.99, top=0.80, bottom=0.18, wspace=0.34)

        fig.canvas.draw()
        frame = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        if step_idx in [0, 219, 268, 451, len(steps_data) - 1]:  # Save key frames for debugging
            debug_frame_path = os.path.join(episode_dir, f"debug_frame_{step_idx:03d}.png")
            cv2.imwrite(debug_frame_path, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            print(f"  Saved debug frame: {debug_frame_path}")
        
        frames.append(frame)
        plt.close(fig)

        if (step_idx + 1) % 10 == 0 or (step_idx + 1) == len(steps_data):
            print(f"  Rendered {step_idx + 1}/{len(steps_data)} frames...")

    # Write video
    if not frames:
        print("ERROR: No frames generated")
        return False

    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    for frame in frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    # Hold last frame for 3 extra seconds
    for _ in range(fps * 3):
        writer.write(cv2.cvtColor(frames[-1], cv2.COLOR_RGB2BGR))

    writer.release()

    duration = len(frames) // fps + 3
    print(f"  Saved: {output_path}")
    print(f"  {len(frames)} frames, {fps} fps, ~{duration}s duration")
    return True


def main():
    parser = argparse.ArgumentParser(
        description='Generate debug videos from saved RL navigation episode data',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument(
        'episode_dirs', nargs='+',
        help='One or more episode directories (e.g. goal_0_episode/)'
    )
    parser.add_argument(
        '--output', '-o', type=str, default=None,
        help='Output video path (default: <episode_dir>/episode_debug.mp4). '
             'Only used when processing a single directory.'
    )
    parser.add_argument(
        '--fps', type=int, default=10,
        help='Frames per second for output video (default: 10)'
    )
    parser.add_argument(
        '--dpi', type=int, default=100,
        help='DPI for rendered frames (default: 100)'
    )
    parser.add_argument(
        '--overwrite', action='store_true',
        help='Overwrite existing episode_debug.mp4 files (default: skip)'
    )

    args = parser.parse_args()

    if args.output and len(args.episode_dirs) > 1:
        parser.error("--output can only be used with a single episode directory")

    success_count = 0
    skip_count = 0

    for episode_dir in args.episode_dirs:
        episode_dir = episode_dir.rstrip('/')
        output_path = args.output if args.output else os.path.join(episode_dir, "episode_debug.mp4")

        print(f"\nProcessing: {episode_dir}")

        if os.path.exists(output_path) and not args.overwrite:
            print(f"  SKIPPED: {output_path} already exists (use --overwrite to regenerate)")
            skip_count += 1
            continue

        ok = generate_video(episode_dir, output_path=output_path, fps=args.fps, dpi=args.dpi)
        if ok:
            success_count += 1

    print(f"\nDone: {success_count} generated, {skip_count} skipped.")


if __name__ == '__main__':
    main()
