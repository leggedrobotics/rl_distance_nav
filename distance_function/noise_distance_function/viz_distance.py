import argparse
import os
import pickle
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torchvision import transforms
from tqdm.auto import tqdm
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import imageio
import matplotlib
matplotlib.use("Agg")

# --- import your helpers (same functions the loader uses) ---
from camera_utils import projection_success_ratio, relative_cam_T, sym_log
from vint_based import load_distance_model  # teacher/rep model
from model import DistanceEstimator

# ----- Utilities -----
def update_noise(prev_noise, sigma, alpha, spike_prob, spike_scale):
    # Ornstein-Uhlenbeck process (OU noise)
    eps = np.random.randn() * sigma
    new_noise = alpha * prev_noise + eps
    if np.random.rand() < spike_prob:
        new_noise += np.random.randn() * spike_scale
    return new_noise

def add_noise(distances, sigma=4., alpha=0.99, spike_prob=0.10, spike_scale=20.):
    noise = 0
    noised_distances = []
    for d in distances:
        noise = update_noise(noise, sigma, alpha, spike_prob, spike_scale)

        if d < 4:
            noise = np.sign(noise) * np.clip(np.abs(noise), a_min=0, a_max=d/4)
        elif d < 8:
            noise = np.sign(noise) * np.clip(np.abs(noise), a_min=0, a_max=d/1.1)
        else:
            noise = np.clip(noise, a_min=-(d/1.3), a_max=None)

        noised_distances.append(max(d + noise, 0.0))

    return noised_distances

def dist_bins(max_dist, step):
    edges = torch.arange(0, max_dist, step, dtype=torch.float32)  # same as training
    centers = edges  # aligns with one-hot targets (bucketized on edges)
    return edges, centers

def expected_distance_from_logits(logits, centers):
    # logits: [B, C], centers: [C]
    p = torch.softmax(logits, dim=-1)  # [B, C]
    exp = (p * centers.unsqueeze(0).to(p.device)).sum(dim=-1)  # [B]
    return exp

def sample_from_bins(probs: np.ndarray, max_dist: int) -> np.ndarray:
    """
    probs: numpy array [B, n_bins], each row sums to 1
    returns: numpy array [B] with sampled values in [0, max_dist]
    """
    B, n_bins = probs.shape
    bin_edges = np.linspace(0, 1, n_bins + 1)

    # Pick bin index per batch element
    bin_indices = np.array([np.random.choice(n_bins, p=probs[i]) for i in range(B)])

    # Gaussian sample inside chosen bin
    lows = bin_edges[bin_indices]
    highs = bin_edges[bin_indices + 1]
    mid = (lows + highs) / 2
    std = (highs - lows) / 6  # ~99.7% of values within [lows, highs]

    return np.random.normal(mid, std) * max_dist

def compute_feat_13(fov_points_curr, fov_points_goal):
    curr_depth = fov_points_curr['depth']
    world_T_cam_curr = fov_points_curr['se3']
    K_curr = fov_points_curr['K']

    goal_depth = fov_points_goal['depth']
    world_T_cam_goal = fov_points_goal['se3']
    K_goal = fov_points_goal['K']

    ratio = projection_success_ratio(
        goal_depth, K_goal, world_T_cam_goal,
        curr_depth, K_curr, world_T_cam_curr,
        depth_thresh=0.5, sample_every=1
    )
    R_rel, t_rel = relative_cam_T(world_T_cam_goal, world_T_cam_curr)
    t_rel_enc = sym_log(t_rel, alpha=1.0)
    feat_13 = np.concatenate([[ratio], R_rel.reshape(-1), t_rel_enc], axis=0).astype(np.float32)
    return torch.from_numpy(feat_13)  # [13]

def load_points(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

def build_preprocess():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

@torch.no_grad()
def teacher_distance_batch_goal_fixed(distance_model, im0_batch, imG, chunk=64):
    """
    distance_model: expects [B,3,224,224] each
    im0_batch: [N,3,224,224]  (currents)
    imG: [3,224,224]          (fixed goal)
    returns: np.array length N
    """
    N = im0_batch.shape[0]
    outs = []
    for i in range(0, N, chunk):
        j = min(i + chunk, N)
        b = j - i
        imG_rep = imG.unsqueeze(0).expand(b, -1, -1, -1)
        d, _ = distance_model(im0_batch[i:j], imG_rep)  # (distance, conf)
        outs.append(d.detach().float().cpu())
    return torch.cat(outs, dim=0).numpy()

def fig_to_rgb(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()

def images_to_video(
    images: list,
    output_path: str,
    fps: int = 10,
    quality: float = 5.0,
    verbose: bool = True,
    **kwargs,
):
    """
    Saves a list of RGB images to a video file using imageio/FFMPEG.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    writer = imageio.get_writer(
        output_path,
        fps=fps,
        quality=quality,
        **kwargs,
    )
    iterator = images if not verbose else tqdm(images, desc='Writing frames', leave=False)
    for frame in iterator:
        writer.append_data(frame)
    writer.close()

# --- NEW: helper to plot a distribution over uniform bins
def plot_dist_hist(ax, probs_row: np.ndarray, bin_edges: np.ndarray, step_size: float, max_dist: float):
    """
    Draws a histogram-like bar plot for a categorical distribution over uniform bins.
    probs_row: [C] probabilities that sum to 1
    bin_edges: [C] left edges for each bin (align='edge')
    """
    ax.bar(bin_edges, probs_row, width=step_size, align='edge', edgecolor='black')
    ax.set_xlim(0.0, float(max_dist))
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Distance")
    ax.set_ylabel("Probability")
    ax.set_title("P(distance | current, goal)")

def main():
    # --- args ---
    parser = argparse.ArgumentParser()
    parser.add_argument("--traj_dir", required=True, help="Folder with trajectory.mp4 and fov_points.pkl")
    parser.add_argument("--ckpt", required=True, help="Path to your trained checkpoint (step_*.pt or last.pt)")
    parser.add_argument("--save_path", required=True, type=str, help="output directory for image or video")
    parser.add_argument("--mode", choices=["image", "video"], default='video',
                        help="choose one: 'image' to save static PNG, 'video' to save MP4 animation")
    parser.add_argument("--fps", type=int, default=10, help="FPS for animation")
    parser.add_argument("--dpi", type=int, default=120, help="DPI for figure rendering")
    parser.add_argument("--in_dim", type=int, default=13)
    parser.add_argument("--hidden", type=int, nargs="+", default=[256,128,64])
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max_dist", type=int, default=100)
    parser.add_argument("--step_size_dist", type=int, default=2)
    parser.add_argument("--step_size_conf", type=float, default=0.05)
    parser.add_argument("--length", type=int, default=100,
                        help="use last `length` frames as currents (goal is fixed last frame)")
    parser.add_argument("--rep", type=str, default="dist_decoder_conf_100max", help="teacher model id")
    parser.add_argument("--use_sampling", action="store_true", help="use inverse-CDF sampling for your model")
    parser.add_argument("--batch_size", type=int, default=256, help="batch size for teacher & student")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- Load video ---
    vid_path = os.path.join(args.traj_dir, "trajectory.mp4")
    frames, _, _ = torchvision.io.read_video(vid_path, pts_unit='sec', output_format='TCHW')  # T x C x H x W
    frames = frames.to(torch.float32).div(255.0)
    T = frames.shape[0]
    assert T > 0, f"Empty video: {vid_path}"

    # --- Fix GOAL as last frame, sweep currents over the last `length` frames before it ---
    length = int(args.length)
    length = max(1, min(length, T-1))
    g = T - 1
    c_start = max(0, g - length)     # inclusive
    c_end   = g - 1                  # inclusive
    currents = list(range(c_start, c_end + 1))
    N = len(currents)

    # --- Load fov points ---
    fov_points = load_points(os.path.join(args.traj_dir, "fov_points.pkl"))

    # --- Preprocess (matches DataBuffer) ---
    preprocess = build_preprocess()

    # Prepare fixed goal once
    imG_raw = frames[g].clamp(0,1)
    imG = preprocess(imG_raw).to(device)

    # Prepare current frames (raw + preprocessed batch)
    im0_raw_list = [frames[c].clamp(0,1) for c in currents]
    im0_batch = torch.stack([preprocess(x) for x in im0_raw_list], dim=0).to(device)  # [N,3,224,224]

    # Build teacher model
    teacher = load_distance_model(modelid=args.rep).eval().to(device)

    # Bins for your model
    dist_edges, dist_centers = dist_bins(args.max_dist, args.step_size_dist)
    n_dist = len(dist_edges)
    n_conf = int(np.ceil(1.0 / args.step_size_conf))

    # Load your model
    model = DistanceEstimator(args.in_dim, args.hidden, args.dropout, n_dist=n_dist, n_conf=n_conf).to(device)
    ckpt = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # --- Compute series ---
    xs = currents
    gts = np.array([g - c for c in currents], dtype=np.float32)  # should decrease toward 0
    gts_noised = add_noise(gts)

    with torch.no_grad():
        # Teacher distances: (currents, fixed goal)
        teachers = teacher_distance_batch_goal_fixed(teacher, im0_batch, imG, chunk=args.batch_size)

        # Feature matrix [N,13] for (curr, goal)
        feat_list = [compute_feat_13(fov_points[c], fov_points[g]) for c in currents]
        feats = torch.stack(feat_list, dim=0).to(device)  # [N,13]

        # Geometric overlap model model (batched)
        dist_logits, _ = model(feats)  # [N, n_dist]

        # Always keep the full distribution for viz
        probs_np = torch.softmax(dist_logits, dim=-1).cpu().numpy()  # [N, n_dist]

        if args.use_sampling:
            noise_dist = sample_from_bins(probs_np, args.max_dist)
        else:
            exp = expected_distance_from_logits(dist_logits, dist_centers.to(device))  # [N]
            noise_dist = exp.detach().cpu().numpy()

    if args.mode == "image":
        # static PNG (3 panels)
        out_png = args.save_path
        fig_static, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=args.dpi)
        ax_curve, ax_curr, ax_goal = axes

        ax_curve.plot(xs, gts, label="GT (frames to goal)")
        ax_curve.plot(xs, teachers, label=" VLD")
        ax_curve.plot(xs, gts_noised, label=" OU-noised distance")
        ax_curve.plot(xs, noise_dist, label="Geometric-overlap distance" + (" (sampled)" if args.use_sampling else " (expectation)"))
        ax_curve.set_xlabel("Current frame index")
        ax_curve.set_ylabel("Temporal distance to fixed goal")
        ax_curve.set_title(f"Distance to goal (g={g}) over last {length} currents")
        ax_curve.legend()

        ax_curr.imshow(im0_raw_list[0].permute(1,2,0).cpu().numpy())
        ax_curr.axis("off"); ax_curr.set_title(f"Earliest current c={currents[0]}")
        ax_goal.imshow(imG_raw.permute(1,2,0).cpu().numpy())
        ax_goal.axis("off"); ax_goal.set_title(f"Fixed goal g={g}")

        fig_static.tight_layout()
        fig_static.savefig(out_png, dpi=args.dpi)
        plt.close(fig_static)
        print(f"[viz] static saved to {out_png}")
    elif args.mode == "video":
        # MP4 animation (2x2 grid: curve, current frame, goal frame, histogram)
        out_mp4 = args.save_path
        fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=args.dpi)
        ax_curve, ax_curr, ax_hist, ax_goal = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
        frames_rgb = []

        ax_goal.imshow(imG_raw.permute(1, 2, 0).cpu().numpy())
        ax_goal.axis("off")
        ax_goal.set_title(f"Fixed goal g={g}")

        max_y = max(gts.max(), teachers.max(), noise_dist.max()) if len(gts) else 1.0
        bin_edges_np = dist_edges.cpu().numpy()

        for i in range(N):
            # Clear all axes
            ax_curve.clear()
            ax_curr.clear()
            ax_goal.clear()
            ax_hist.clear()

            # Top-left: Distance curve
            x = xs[:i + 1]
            ax_curve.plot(x, gts[:i + 1], label="GT (frames to goal)")
            ax_curve.plot(x, teachers[:i + 1], label="VLD")
            ax_curve.plot(x, noise_dist[:i + 1], label="Geometric-overlap distance" + (" (sampled)" if args.use_sampling else " (exp)"))
            ax_curve.plot(x, gts_noised[:i + 1], label=" OU-noised distance")
            ax_curve.set_xlim(xs[0], xs[-1])
            ax_curve.set_ylim(0, max_y * 1.05)
            ax_curve.set_xlabel("Current frame index")
            ax_curve.set_ylabel("Temporal distance to fixed goal")
            ax_curve.set_title(f"Distance to goal (step {i + 1}/{N})")
            ax_curve.legend(loc="upper right", fontsize="small")

            # Top-right: Current frame
            ax_curr.imshow(im0_raw_list[i].permute(1, 2, 0).cpu().numpy())
            ax_curr.axis("off")
            ax_curr.set_title(f"Current c={currents[i]}")

            # Bottom-left: Goal frame
            ax_goal.imshow(imG_raw.permute(1, 2, 0).cpu().numpy())
            ax_goal.axis("off")
            ax_goal.set_title(f"Fixed goal g={g}")

            # Bottom-right: Histogram
            plot_dist_hist(
                ax_hist,
                probs_np[i],                                  # current softmax
                bin_edges_np,
                step_size=float(args.step_size_dist),
                max_dist=float(args.max_dist),
            )
            ax_hist.set_title(f"Histogram at c={currents[i]}")

            fig.tight_layout()
            frames_rgb.append(fig_to_rgb(fig))

        plt.close(fig)
        images_to_video(frames_rgb, out_mp4, fps=args.fps)
        print(f"[viz] video saved to {out_mp4}")


if __name__ == "__main__":
    main()
