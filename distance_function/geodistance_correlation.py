# This file includes code adapted from [Ma et al., 2023], originally
# licensed under CC BY-NC 4.0:
# https://github.com/facebookresearch/vip/blob/main/LICENSE
# Modifications have been made; see git history for details.
# These portions remain under CC BY-NC 4.0.
import cv2
import glob
import numpy as np
import os
import torch
import pickle
import textwrap
import matplotlib as mpl

from collections import defaultdict
from matplotlib import pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from tqdm.auto import tqdm
from PIL import Image
from torchvision import transforms as T

from utils import load_embedding, compute_correlation
from vint_based.utils.utils import load_and_generate_navigation_prompt


import matplotlib as mpl

mpl.rcParams.update({
    "font.size": 9,          # base font size
    "axes.titlesize": 10,    # subplot titles
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "legend.title_fontsize": 9,
})

def main(args):
    # Prepare models and transforms
    models_transforms = {}
    for rep in args.reps:
        model, transform = load_embedding(rep)
        model.to('cuda')
        model.eval()
        models_transforms[rep] = (model, transform)

    # Color map for consistent styling
    cmap = plt.get_cmap('tab10')
    # color_map = {rep: cmap(i % 10) for i, rep in enumerate(args.reps)}
    # define a style per goal type
    style_map = {
        'text_goal':    '-',
        'image_goal':   '--',
        'mm_goal':      ':'
    }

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


    # Storage for correlations
    correlations_avg = defaultdict(list)
    baseline_corrs = defaultdict(list)

    os.makedirs(args.output_dir, exist_ok=True)
    videos = glob.glob(os.path.join(args.video_path, '*'))

    for vid in tqdm(videos, desc='Videos'):
        # Identify task
        if os.path.isdir(vid):
            video_file = os.path.join(vid, 'trajectory.mp4')
            task_name = os.path.basename(vid)
            base_path = vid
            is_dir = True
        elif vid.endswith('.mp4'):
            video_file = vid
            task_name = os.path.splitext(os.path.basename(vid))[0]
            base_path = os.path.dirname(vid)
            is_dir = False
        else:
            continue

        # Read frames to get last frame for inset
        cap = cv2.VideoCapture(video_file)
        imgs = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            imgs.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
        if len(imgs) < args.min_frames:
            continue
        last_frame = imgs[-1]

        try:
            text_goal = load_and_generate_navigation_prompt(path=base_path)
        except:
            text_goal = None

        # Stack and move to GPU
        frames = imgs[-(args.max_len+1):]
        N_eval = len(frames) - args.start

        if N_eval < args.min_frames:
            continue
        batch = torch.stack([models_transforms[args.reps[0]][1](Image.fromarray(im))
                             for im in frames]).to('cuda')

        # Load ground-truth distances
        idx = task_name.split('_')[-1]
        gt_file = os.path.join(base_path, 'distances.pkl') if is_dir \
                  else os.path.join(base_path, f"distances_{idx}.pkl")
        if os.path.exists(gt_file):
            with open(gt_file, 'rb') as f:
                gt = np.array(pickle.load(f), dtype=float)

            # Crop to max_len, normalize GT
            gt = gt[-len(frames):None if args.start == 0 else -args.start]
            gt = gt / gt[0]
            if gt[-1] == 1.0:
                continue

            assert len(gt) == N_eval
        else:
            gt = None

        # Precompute baseline
        baseline_full = np.linspace(1.0, 0.0, len(frames))[:None if args.start == 0 else -args.start]
        assert len(baseline_full) == N_eval

        # Linear baseline
        if gt is not None:
            cb, pb, sym_b = compute_correlation(baseline_full, gt, args.correlation)
            correlations_avg['Linear baseline'].append(cb)
        else:
            sym_b = None

        # Plot setup
        if args.plot:
            # create one row figure: [Normalized Distance | Confidence | Goal Image]
            img_h, img_w = last_frame.shape[:2]
            # give more weight to plots than the image; scale last col roughly by aspect
            fig, (ax_dist, ax_conf, ax_goal) = plt.subplots(
                1, 3,
                figsize=(12, 3.2),
                gridspec_kw={'width_ratios': [2.2, 2.2, max(1.2, img_w / img_h * 0.9)]},
                constrained_layout=True
            )

            any_conf_plotted = False  # track if any confidence was plotted

            if gt is not None:
                ax_dist.plot(np.arange(N_eval), gt,
                             label='Ground Truth',
                             color='tab:purple', linewidth=3, alpha=0.4)

            # plot baseline on distances
            baseline_label = f'Linear baseline ({sym_b}: {cb:.2f})' if gt is not None else 'Linear baseline'
            # ax_dist.plot(np.arange(N_eval), baseline_full,
            #              '--', label=baseline_label,
            #              color='black', linewidth=2)

        # Process each representation
        for rep, (model, transform) in models_transforms.items():
            # Re-transform batch for this rep (in case transform differs)
            batch = torch.stack([transform(Image.fromarray(im))
                                 for im in frames]).to('cuda')

            with torch.no_grad():
                if rep.startswith(('dist_vld', 'VLD')):
                    goal_img = batch[-1:].repeat(len(batch), 1, 1, 1)
                    if text_goal is None:
                        if rep.startswith(('dist_vld_conf', 'VLD')):
                            d_arr, conf = model(batch, goal_image=goal_img)
                            d_arr = d_arr.cpu().numpy()
                            d_conf = {'image_goal': np.squeeze(conf.cpu().numpy())}
                        else:
                            d_arr = model(batch, goal_image=goal_img).cpu().numpy()
                            d_conf = None
                    else:
                        goal_text = getattr(model, 'module', model).preprocess_text(text_goal)
                        goal_text = {k: v.repeat(len(batch), 1).to('cuda') for k, v in goal_text.items()}

                        d_arr = {}
                        d_conf = {}
                        if rep.startswith(('dist_vld_conf', 'VLD')):
                            text_dist, conf_text = model(batch, goal_text=goal_text)
                            img_dist, conf_img = model(batch, goal_image=goal_img)
                            mm_dist, conf_mm = model(batch, goal_text=goal_text, goal_image=goal_img)

                            d_arr['text_goal']  = text_dist.cpu().numpy()
                            d_arr['image_goal'] = img_dist.cpu().numpy()
                            d_arr['mm_goal']    = mm_dist.cpu().numpy()

                            d_conf['text_goal']  = np.squeeze(conf_text.cpu().numpy())
                            d_conf['image_goal'] = np.squeeze(conf_img.cpu().numpy())
                            d_conf['mm_goal']    = np.squeeze(conf_mm.cpu().numpy())
                        else:   
                            d_arr['text_goal']  = model(batch, goal_text=goal_text).cpu().numpy()
                            d_arr['image_goal'] = model(batch, goal_image=goal_img).cpu().numpy()
                            d_arr['mm_goal']    = model(batch, goal_text=goal_text, goal_image=goal_img).cpu().numpy()
                elif rep.startswith(('dist_decoder_conf')):
                    goal = batch[-1:].repeat(len(batch), 1, 1, 1)
                    d_arr, conf = model(batch, goal)
                    d_arr = d_arr.cpu().numpy()
                    d_conf = {'image_goal': np.squeeze(conf.cpu().numpy())}
                elif rep.startswith(('vint', 'dist_decoder_multiview', 'dist_multiview_vld_conf')):
                    # grab context_size whether wrapped in DataParallel or not
                    context = getattr(model, 'context_size', None) \
                        or getattr(model.module, 'context_size', None)
                    if context is None:
                        raise ValueError("Context size not found.")

                    N = batch.shape[0]
                    
                    # prepare lists for every time step 0..N-1
                    obs_list, goal_list, past_list = [], [], []
                    final_frame = batch[-1].unsqueeze(0)

                    for i in range(N):
                        # current observation
                        obs_list.append(batch[i])

                        # goal is always the final frame
                        goal_list.append(final_frame[0])

                        # build past_imgs_i: want exactly `context` frames before i
                        if i >= context:
                            past = batch[i-context:i]
                        else:
                            # pad by repeating frame 0
                            n_pad = context - i
                            pads = batch[0:1].repeat(n_pad, 1, 1, 1)
                            if i > 0:
                                past = torch.cat([pads, batch[0:i]], dim=0)
                            else:
                                past = pads  # all padding if i==0
                        past_list.append(past)

                    # now stack into full batch
                    obs_imgs  = torch.stack(obs_list,  dim=0)               # [N, C, H, W]
                    goal_imgs = torch.stack(goal_list, dim=0)               # [N, C, H, W]
                    past_imgs = torch.stack(past_list, dim=0)               # [N, context, C, H, W]

                    # run the model to get one distance per time step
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

                        d_conf['text_goal']  = np.squeeze(conf_text.cpu().numpy())
                        d_conf['image_goal'] = np.squeeze(conf_img.cpu().numpy())
                        d_conf['mm_goal']    = np.squeeze(conf_mm.cpu().numpy())      
                    elif rep.startswith(('dist_decoder_multiview_conf')):
                        obs_imgs = torch.stack(obs_list, dim=0)
                        goal_imgs = torch.stack(goal_list, dim=0)
                        past_imgs = torch.stack(past_list, dim=0)
                        d_arr, conf = model(obs_imgs, goal_imgs, past_imgs)
                        d_arr = d_arr.cpu().numpy()
                        d_conf = {'image_goal': np.squeeze(conf.cpu().numpy())}
                    else:
                        d_arr = model(obs_imgs, goal_imgs, past_imgs)       # [N]
                        d_arr = d_arr.cpu().numpy()
                        d_conf = None
                elif rep.startswith(('dist_decoder_classification')):
                    goal = batch[-1:].repeat(len(batch), 1, 1, 1)
                    d_arr = model(batch, goal, value_type='exp').cpu().numpy().squeeze()
                    d_conf = None
                elif rep.startswith(('dist_decoder', 'quasi', 'vip-nav-decoder')):
                    goal = batch[-1:].repeat(len(batch), 1, 1, 1)
                    d_arr = model(batch, goal).cpu().numpy().squeeze()
                    d_conf = None
                elif rep == 'dino':
                    emb = model(batch).pooler_output.cpu().numpy()
                    goal_emb = emb[-1]
                    d_arr = np.linalg.norm(emb - goal_emb, axis=1)
                    d_conf = None
                else:
                    emb = model(batch).cpu().numpy()
                    goal_emb = emb[-1]
                    d_arr = np.linalg.norm(emb - goal_emb, axis=1)
                    d_conf = None

                # normalize
                if isinstance(d_arr, dict):
                    # skip any branch with zero initial distance
                    if any(arr[0] == 0 for arr in d_arr.values()):
                        continue
                    d_norm_dict = {k: arr[:None if args.start == 0 else -args.start] / arr[0] for k, arr in d_arr.items()}
                else:
                    if d_arr[0] == 0:
                        continue
                    d_norm = d_arr[:None if args.start == 0 else -args.start] / d_arr[0]

                # Compute correlations and plot
                if isinstance(d_arr, dict):
                    for goal_type, norm_arr in d_norm_dict.items():
                        key = f"{rep}_{goal_type}"
                        label = rep_map.get(key, key)
                        linestyle = style_map.get(goal_type, '-')
                        if gt is not None:
                            c_val, _, sym = compute_correlation(norm_arr, gt, args.correlation)
                            if not np.isnan(c_val):
                                correlations_avg[label].append(c_val)
                        c_b, _, _ = compute_correlation(norm_arr, baseline_full, args.correlation)
                        if not np.isnan(c_b):
                            baseline_corrs[label].append(c_b)

                        if args.plot:
                            # normalized distance curve
                            if not np.isnan(c_b):
                                plot_label = f"{label} ({sym}: {c_b:.2f})"
                            else:
                                plot_label = label
                            ax_dist.plot(
                                norm_arr,
                                label=plot_label,
                                color=color_map.get(key),
                                # linestyle=linestyle,
                                linewidth=2
                            )

                            # confidence curve (if available)
                            if d_conf is not None and goal_type in d_conf:
                                conf_arr = np.asarray(d_conf[goal_type])
                                conf_arr = conf_arr[:None if args.start == 0 else -args.start]
                                ax_conf.plot(
                                    conf_arr,
                                    label=f"{label}",
                                    color=color_map.get(key),
                                    # linestyle=linestyle,
                                    linewidth=2,
                                    alpha=0.85
                                )
                                any_conf_plotted = True
                else:
                    if gt is not None:
                        c_val, p_val, sym = compute_correlation(d_norm, gt, args.correlation)
                        if not np.isnan(c_val):
                            correlations_avg[rep].append(c_val)
                    c_b, _, sym = compute_correlation(d_norm, baseline_full, args.correlation)
                    if not np.isnan(c_b):
                        baseline_corrs[rep].append(c_b)

                    # Plot normalized distance
                    if args.plot:
                        label = rep_map.get(rep, rep)
                        if not np.isnan(c_b):
                            plot_label = f"{label} ({sym}: {c_b:.2f})"
                            # plot_label = f"{label} ({sym}: {c_val:.2f})"
                        else:
                            plot_label = rep
                        ax_dist.plot(
                            d_norm,
                            label=plot_label,
                            color=color_map.get(rep),
                            linewidth=2
                        )
                        # Confidence (if present)
                        if d_conf is not None and 'image_goal' in d_conf:
                            conf_arr = np.asarray(d_conf['image_goal'])
                            conf_arr = conf_arr[:None if args.start == 0 else -args.start]
                            ax_conf.plot(
                                conf_arr,
                                label=f"{label}",
                                color=color_map.get(rep),
                                # linestyle='--',
                                linewidth=2,
                                alpha=0.85
                            )
                            any_conf_plotted = True

        # Finalize plot
        if args.plot:
            # distances subplot
            ax_dist.set_title('Normalized Distance')
            ax_dist.set_xlabel('Frame')
            ax_dist.set_ylabel('Distance')
            leg = ax_dist.legend(loc='upper right', title='Curves')
            leg._legend_box.align = 'left'

            # confidence subplot
            if any_conf_plotted:
                ax_conf.set_title('Confidence')
                ax_conf.set_xlabel('Frame')
                ax_conf.set_ylabel('Confidence')
                legc = ax_conf.legend(loc='upper right', title='Confidence')
                legc._legend_box.align = 'left'
            else:
                ax_conf.set_title('Confidence (none)')
                ax_conf.axis('off')

            save_dir = os.path.join(args.output_dir, args.env_name) \
                       if args.env_name else args.output_dir
            os.makedirs(save_dir, exist_ok=True)
            out_path = os.path.join(save_dir, f"{task_name}.pdf")

            # goal image subplot
            goal_vis_transform = T.Compose([
                T.ToPILImage(),    # convert np.uint8 HxWx3 -> PIL
                T.Resize(256),
                T.CenterCrop(224),
            ])

            goal_img_pil = goal_vis_transform(last_frame)
            goal_img_np = np.array(goal_img_pil)
            ax_goal.set_box_aspect(1)                      # make this axes itself square

            im = ax_goal.imshow(goal_img_np)
            ax_goal.axis('off')
            ax_goal.set_anchor('W')  # pin to the left so it doesn’t float centered

            if text_goal is not None:
                wrapped_title = "\n".join(textwrap.wrap("Goal: " + text_goal, 30))
                ax_goal.set_title(wrapped_title, fontsize=9, pad=4)
            else:
                ax_goal.set_title("Goal Image")            

            # fig.tight_layout(),
            fig.subplots_adjust(wspace=0.18)

            # save
            fig.savefig(out_path, bbox_inches='tight')
            plt.close(fig)

            # optionally save observation montage plot
            if args.plot_obs:
                # pick observation frames at 0, 10%, ..., 100% of the trajectory
                num_obs = 11
                if len(imgs) <= num_obs:
                    obs_indices = list(range(len(imgs)))
                else:
                    obs_indices = np.linspace(0, len(imgs) - 1, num=num_obs, dtype=int)
                    obs_indices = sorted(set(obs_indices.tolist()))

                if len(obs_indices) > 0:
                    fig_obs, axes_obs = plt.subplots(
                        1, len(obs_indices),
                        figsize=(1.6 * len(obs_indices), 2.8),
                        constrained_layout=True
                    )
                    if len(obs_indices) == 1:
                        axes_obs = [axes_obs]

                    obs_transform = T.Compose([
                        T.ToPILImage(),    # convert np.uint8 HxWx3 -> PIL
                        T.Resize(256),
                        T.CenterCrop(224),
                    ])

                    for ax_o, frame_idx in zip(axes_obs, obs_indices):
                        obs_img = imgs[frame_idx]
                        obs_pil = obs_transform(obs_img)
                        ax_o.imshow(np.array(obs_pil))
                        ax_o.axis('off')
                        ax_o.set_title(f"Observation {frame_idx}", fontsize=10, pad=2)

                    out_path_obs = os.path.join(save_dir, f"{task_name}_obs.pdf")
                    fig_obs.savefig(out_path_obs, bbox_inches='tight')
                    plt.close(fig_obs)


    # Print summary
    print(f"\n{'-' * 20}{args.max_len}max from {args.start}{'-' * 20}")
    print(f'Average {args.correlation} correlations vs Geodistance GT:')
    for rep, vals in correlations_avg.items():
        print(f"  {rep}: {np.mean(vals):.4f}")
    print(f'\nAverage {args.correlation} correlations vs Linear Baseline:')
    for rep, vals in baseline_corrs.items():
        print(f"  {rep}: {np.mean(vals):.4f}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(
        description='Plot and compare embedding distance curves to GT and baseline'
    )
    parser.add_argument('--video-path', '-v', required=True,
                        help='Directory containing model folders or .mp4 files')
    parser.add_argument('--reps', '-r', nargs='+', required=True,
                        help='Representation IDs (matching model IDs)')
    parser.add_argument('--correlation', '-c', choices=['spearman', 'kendall'],
                        default='kendall', help='Correlation method')
    parser.add_argument('--max-len', '-m', type=int, default=20,
                        help='Maximum number of frames to evaluate')
    parser.add_argument('--start', '-s', type=int, default=0,
                        help='Starting ')
    parser.add_argument('--min-frames', type=int, default=10,
                        help='Minimum frames required to process a video')
    parser.add_argument('--output-dir', '-o', default='embedding_curves',
                        help='Directory to save plots')
    parser.add_argument('--env-name', '-e', default='hm3d', 
                        help='Save subfolder')
    parser.add_argument('--plot', action='store_true',
                        help='Enable plotting of curves')
    parser.add_argument('--plot-obs', action='store_true',
                        help='Additionally save observation montage plots')
    args = parser.parse_args()
    main(args)