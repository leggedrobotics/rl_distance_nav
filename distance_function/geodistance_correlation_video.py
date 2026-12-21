# This file includes code adapted from [Ma et al., 2023], originally
# licensed under CC BY-NC 4.0:
# https://github.com/facebookresearch/vip/blob/main/LICENSE
# Modifications have been made; see git history for details.
# These portions remain under CC BY-NC 4.0.
import cv2
import glob
import numpy as np
import os
import pickle
import torch
import random

from matplotlib import pyplot as plt
from PIL import Image
from tqdm.auto import tqdm 
import textwrap

from utils import load_embedding, compute_correlation, images_to_video
from vint_based.utils.utils import load_and_generate_navigation_prompt

def animate_video(
    video_path: str,
    reps: list,
    max_len: int = 100,
    env_name: str = '',
    writer_fps: int = 25,
    corr_method: str = 'kendall',
    sample_p: float = 0.0,
    quality: float = 5.0,
    pause_sec: float = 0.0,
):
    # Load models and transforms
    models_transforms = {rep: load_embedding(rep) for rep in reps}

    # Prepare output directory
    save_dir = os.path.join('embedding_curves', env_name) if env_name else 'embedding_curves'
    os.makedirs(save_dir, exist_ok=True)

    # Determine list of inputs
    if os.path.isdir(video_path) and glob.glob(f"{video_path}/*"):
        inputs = glob.glob(f"{video_path}/*")
    else:
        inputs = [video_path]

    # Compute extra frames for pause
    pause_frames = int(writer_fps * pause_sec)

    plt.rcParams.update({
        "font.size": 13,         # base font size
        "axes.titlesize": 18,    # subplot titles
        "axes.labelsize": 20,    # x/y labels
        "legend.fontsize": 12,   # legend
        "xtick.labelsize": 14,   # x-tick labels
        "ytick.labelsize": 14,   # y-tick labels
    })

    for inp in tqdm(inputs, desc='Videos'):
        if random.random() < sample_p:
            continue

        # Identify video file and base path
        if os.path.isdir(inp):
            video_file = os.path.join(inp, 'trajectory.mp4')
            task_name = os.path.basename(inp)
            base_path = inp
            is_dir = True
        elif inp.endswith('.mp4'):
            video_file = inp
            task_name = os.path.splitext(os.path.basename(inp))[0]
            base_path = os.path.dirname(inp)
            is_dir = False
        else:
            continue

        print(f"Processing {task_name}...")

        # Read frames
        cap = cv2.VideoCapture(video_file)
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()

        if len(frames) < 2:
            print(f"  Skipping {task_name}: not enough frames.")
            continue

        # Limit frames
        frames = frames[-(max_len+1):]

        # Load geodistance
        idx = task_name.split('_')[-1]
        gt_file = os.path.join(base_path, 'distances.pkl') if is_dir \
                  else os.path.join(base_path, f"distances_{idx}.pkl")
        geo = None
        if os.path.exists(gt_file):
            with open(gt_file, 'rb') as f:
                geo_full = np.array(pickle.load(f), dtype=float)
            geo = geo_full[-(max_len+1):]

        # Try to load text goal
        try:
            text_goal = load_and_generate_navigation_prompt(path=base_path)
        except Exception:
            text_goal = None

        # Compute embedding distances
        distances = {}
        confidences = {}
        for rep, (model, transform) in models_transforms.items():
            model.eval()
            batch = torch.stack([transform(Image.fromarray(f)) for f in frames]).to('cuda')
            if rep in ('vip', 'r3m'):
                batch = batch * 255

            with torch.no_grad():
                if rep.startswith(('dist_vld', 'VLD')):
                    goal_img = batch[-1:].repeat(len(batch), 1, 1, 1)
                    if text_goal is None:
                        if rep.startswith(('dist_vld_conf', 'VLD')):
                            d_arr, conf = model(batch, goal_image=goal_img)
                            d_arr = d_arr.cpu().numpy()
                            conf = conf.cpu().numpy()
                            confidences[rep] = conf.squeeze()
                        else:
                            d_arr = model(batch, goal_image=goal_img).cpu().numpy()
                    else:
                        goal_text = getattr(model, 'module', model).preprocess_text(text_goal)
                        goal_text = {k: v.repeat(len(batch), 1).to('cuda') for k, v in goal_text.items()}

                        d_arr = {}
                        if rep.startswith(('dist_vld_conf', 'VLD')):
                            d_conf = {}
                            text_dist, conf_text = model(batch, goal_text=goal_text)
                            img_dist, conf_img = model(batch, goal_image=goal_img)
                            mm_dist, conf_mm = model(batch, goal_text=goal_text, goal_image=goal_img)

                            d_arr['text_goal']  = text_dist.cpu().numpy()
                            d_arr['image_goal'] = img_dist.cpu().numpy()
                            d_arr['mm_goal']    = mm_dist.cpu().numpy()

                            confidences[f'{rep}_text_goal']  = conf_text.cpu().numpy().squeeze()
                            confidences[f'{rep}_image_goal'] = conf_img.cpu().numpy().squeeze()
                            confidences[f'{rep}_mm_goal']    = conf_mm.cpu().numpy().squeeze()
                        else:   
                            d_arr['text_goal'] = model(batch, goal_text=goal_text).cpu().numpy()
                            d_arr['image_goal'] = model(batch, goal_image=goal_img).cpu().numpy()
                            d_arr['mm_goal'] = model(batch, goal_text=goal_text, goal_image=goal_img).cpu().numpy()
                elif rep.startswith(('dist_decoder_conf')):
                    goal = batch[-1:].repeat(len(batch), 1, 1, 1)
                    d_arr, conf = model(batch, goal)
                    d_arr = d_arr.cpu().numpy()
                    conf = conf.cpu().numpy()
                    confidences[rep] = conf.squeeze()                    
                elif rep.startswith(('vint', 'dist_decoder_multiview', 'dist_multiview_vld')):
                    context = getattr(model, 'context_size', None) or getattr(model.module, 'context_size', None)
                    if context is None:
                        raise ValueError("Context size not found.")
                    N = batch.shape[0]
                    obs_list, goal_list, past_list = [], [], []
                    final_frame = batch[-1].unsqueeze(0)
                    for i in range(N):
                        obs_list.append(batch[i])
                        goal_list.append(final_frame[0])
                        if i >= context:
                            past = batch[i-context:i]
                        else:
                            pads = batch[0:1].repeat(context-i, 1, 1, 1)
                            past = torch.cat([pads, batch[:i]], dim=0) if i > 0 else pads
                        past_list.append(past)

                    obs_imgs = torch.stack(obs_list, dim=0)
                    goal_imgs = torch.stack(goal_list, dim=0)
                    past_imgs = torch.stack(past_list, dim=0)
                    if rep.startswith(('dist_multiview_vld_conf')):
                        if text_goal is None:
                            raise ValueError(f"Missing text goal at {base_path}")
                        goal_text = getattr(model, 'module', model).preprocess_text(text_goal)
                        goal_text = {k: v.repeat(N, 1).to('cuda') for k, v in goal_text.items()}

                        d_arr, d_conf = {}, {}
                        text_dist, conf_text = model(batch, goal_text=goal_text, prev=past_imgs)
                        img_dist, conf_img = model(batch, goal_image=goal_imgs, prev=past_imgs)
                        mm_dist, conf_mm = model(batch, goal_text=goal_text, goal_image=goal_imgs, prev=past_imgs)

                        d_arr['text_goal']  = text_dist.cpu().numpy()
                        d_arr['image_goal'] = img_dist.cpu().numpy()
                        d_arr['mm_goal']    = mm_dist.cpu().numpy()

                        confidences[f'{rep}_text_goal']  = conf_text.cpu().numpy().squeeze()
                        confidences[f'{rep}_image_goal'] = conf_img.cpu().numpy().squeeze()
                        confidences[f'{rep}_mm_goal']    = conf_mm.cpu().numpy().squeeze()                        
                    elif rep.startswith(('dist_decoder_multiview_conf')):
                        d_arr, conf = model(obs_imgs, goal_imgs, past_imgs)
                        d_arr = d_arr.cpu().numpy()
                        conf = conf.cpu().numpy()
                        confidences[rep] = conf.squeeze()
                    else:
                        d_arr = model(obs_imgs, goal_imgs, past_imgs).cpu().numpy()
                elif rep.startswith(('dist_decoder_classification')):
                    goal = batch[-1:].repeat(len(batch), 1, 1, 1)
                    d_arr = model(batch, goal, value_type='exp').cpu().numpy().squeeze()
                elif rep.startswith(('dist_decoder', 'quasi', 'vip-nav-decoder')):
                    goal = batch[-1:].repeat(len(batch), 1, 1, 1)
                    d_arr = model(batch, goal).cpu().numpy().squeeze()
                elif rep == 'dino':
                    model = model.cuda()
                    batch = batch.cuda()
                    emb = model(batch).pooler_output.cpu().numpy()
                    goal_emb = emb[-1]
                    d_arr = np.linalg.norm(emb - goal_emb, axis=1)
                else:
                    emb = model(batch).cpu().numpy()
                    goal = emb[-1]
                    d_arr = np.linalg.norm(emb - goal, axis=1)

            if isinstance(d_arr, dict):
                for goal_type, dist_arr_type in d_arr.items():
                    label = f"{rep}_{goal_type}"
                    distances[label] = dist_arr_type
                # distances[f"{rep}_image_goal"] = d_arr['image_goal']
                # distances[f"{rep}_text_goal"] = d_arr['text_goal']
            else:
                distances[rep] = d_arr

        # Linear baseline
        baseline = np.linspace(distances[list(distances.keys())[0]][0], 0.0, len(frames))

        # Compute correlations
        corr_stats = {}
        for rep, d_arr in distances.items():
            cb, _, sym_b = compute_correlation(d_arr, baseline, corr_method)
            cg = None
            if geo is not None:
                cg, _, _ = compute_correlation(d_arr, geo, corr_method)
            corr_stats[rep] = (cb, cg, sym_b)

        # Color map for reps
        cmap = plt.get_cmap('tab10')
        color_map = {label: cmap(i % 10) for i, label in enumerate(distances)}

        # Prepare rendering
        rendered = []
        if confidences:
            fig, axes = plt.subplots(2, 2, figsize=(12, 12))
        else:
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.tight_layout()

        if confidences:
            ax_curve, ax_conf, ax_video, ax_goal = axes.flatten()
        else:
            ax_curve, ax_video, ax_goal = axes
            ax_conf = None

        max_y = max([d.max() for d in distances.values()] + [baseline.max()] + ([geo.max()] if geo is not None else [0]))

        cmap = plt.get_cmap('tab10')
        rep_map = {
            "dist_vld_conf_found_100max_image_goal": "VLD Image Goal",
            "dist_vld_conf_found_100max_text_goal": "VLD Text Goal",
            "dist_vld_conf_found_100max_mm_goal": "VLD Image-Text Goal",
            "VLD_image_goal": "VLD Image Goal",
            "VLD_text_goal": "VLD Text Goal",
            "VLD_mm_goal": "VLD Image-Text Goal",

            "dist_vld_conf_found_100max": "VLD",
            "vint_dist_tuned": "ViNT-Tuned",
            "vip-nav-decoder": "VIP-DINOv2",
            "vip-resnet50-nav": "VIP-Nav",
        }

        color_map = {
            **color_map,
            "dist_vld_conf_found_100max_image_goal": cmap(0),
            "dist_vld_conf_found_100max_text_goal": cmap(3),
            "dist_vld_conf_found_100max_mm_goal": cmap(8),
            "VLD_image_goal": cmap(0),
            "VLD_text_goal": cmap(3),
            "VLD_mm_goal": cmap(8),

            "VLD": cmap(0),
            "dist_vld_conf_found_100max": cmap(0),
            "vint_dist_tuned": cmap(1),
            "vip-nav-decoder": cmap(2),
            "vip-resnet50-nav": cmap(2),
        }


        def render_frame(i):
            idx_frame = min(i, len(frames)-1)
            x = np.arange(idx_frame+1)
            ax_curve.clear(); ax_video.clear()
            if ax_conf:
                ax_conf.clear()

            # Plot distances
            for rep in distances:
                cb, cg, sym = corr_stats[rep]
                label = f"{rep_map.get(rep, rep)} ({sym}: {cb:.2f}"")"
                ax_curve.plot(x, distances[rep][:idx_frame+1], color=color_map[rep], label=label, linewidth=3)

                conf = confidences.get(rep)
                if conf is not None:
                    ax_conf.plot(x, conf[:idx_frame+1], color=color_map[rep], label=rep_map.get(rep, rep), linewidth=3)
                
            ax_curve.plot(x, baseline[:idx_frame+1], '--', color='black', label='Linear baseline', linewidth=3)
            if geo is not None:
                ax_curve.plot(x, geo[:idx_frame+1], ':', color='purple', label='GeoDist', linewidth=3)

            ax_curve.set_xlim(0, len(frames)-1)
            ax_curve.set_ylim(0, max_y)
            ax_curve.set_xlabel('Frame'); ax_curve.set_ylabel('Distance')
            ax_curve.set_title('Distances vs Baseline & Geo')
            ax_curve.legend(loc='upper right', fontsize='small')

            if ax_conf:
                ax_conf.set_xlim(0, len(frames)-1)
                ax_conf.set_ylim(0, 1)
                ax_conf.set_xlabel('Frame')
                ax_conf.set_ylabel('Confidence')
                ax_conf.set_title('Model Confidence')
                ax_conf.legend(loc='upper right', fontsize='small')

            # Show trajectory and goal image, add text goal to goal frame if available
            ax_video.imshow(frames[idx_frame]); ax_video.axis('off'); ax_video.set_title('Trajectory')
            ax_goal.imshow(frames[-1]); ax_goal.axis('off')
            if text_goal is not None:
                goal_title = "Goal: " + "\n".join(textwrap.wrap(text_goal, 35))
                ax_goal.set_title(goal_title, pad=3, loc='center')
            else:
                ax_goal.set_title('Goal Image')

            fig.tight_layout()
            fig.canvas.draw()
            rendered.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())

        # Render each frame + optional pause
        total_steps = len(frames) + pause_frames
        for i in range(total_steps):
            render_frame(i)

        plt.close(fig)

        # Write video
        out_path = os.path.join(save_dir, f"{task_name}_{'_'.join(reps)}.mp4")
        images_to_video(rendered, out_path, fps=writer_fps, quality=quality)
        print(f"Saved animation to {out_path}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Animate embeddings vs baseline & geo')
    parser.add_argument('-v', '--video-path', required=True, help='Video file or directory')
    parser.add_argument('-r', '--reps', nargs='+', required=True, help='Representation IDs')
    parser.add_argument('-m', '--max-len', type=int, default=20, help='Max frames')
    parser.add_argument('-e', '--env-name', default='hm3d-videos', help='Save subfolder')
    parser.add_argument('-f', '--fps', type=int, default=10, help='Video FPS')
    parser.add_argument('-c', '--corr', choices=['spearman','kendall'], default='kendall', help='Correlation')
    parser.add_argument('-s', '--sample', type=float, default=0.0, help='Skip probability')
    parser.add_argument('-q', '--quality', type=float, default=5.0, help='Video quality (0-10)')
    parser.add_argument('--pause-sec', type=float, default=0.0, help='Seconds to pause on goal frame')
    args = parser.parse_args()
    animate_video(
        args.video_path,
        args.reps,
        args.max_len,
        args.env_name,
        args.fps,
        args.corr,
        args.sample,
        quality=args.quality,
        pause_sec=args.pause_sec
    )
