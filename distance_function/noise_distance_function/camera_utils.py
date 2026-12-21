import numpy as np
import math
import quaternion
import cv2

# ---------- intrinsics from FOV ----------
def K_from_fov(width: int, height: int, hfov_deg: float) -> np.ndarray:
    hfov = math.radians(hfov_deg)
    vfov = 2.0 * math.atan(math.tan(hfov/2.0) * (height/width))
    fx = 0.5 * width  / math.tan(hfov/2.0)
    fy = 0.5 * height / math.tan(vfov/2.0)
    cx = (width  - 1) * 0.5
    cy = (height - 1) * 0.5
    return np.array([[fx, 0,  cx],
                     [0,  fy, cy],
                     [0,   0,  1]], dtype=np.float32)

# ---------- build world_T_cam with +Z forward ----------
def se3_world_T_cam_plusZ(position, rotation_quat) -> np.ndarray:
    """Return 4x4 world_T_cam where the *camera* frame is +Z forward (OpenCV).
    Habitat's native camera is -Z forward; we fix that with a constant flip."""
    R_wc_hab = quaternion.as_rotation_matrix(rotation_quat)  # world <- cam(Habitat basis)
    F = np.diag([1, 1, -1])                                  # cam(+Z) -> cam(Habitat)
    # world <- cam(+Z)
    R_wc = R_wc_hab @ F
    T = np.eye(4, dtype=np.float32)
    T[:3,:3] = R_wc
    T[:3, 3] = np.asarray(position, dtype=np.float32)
    return T

# ---------- symmetric log encoding ----------
def sym_log(x: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    return np.sign(x) * np.log1p(alpha * np.abs(x))

# ---------- relative transform (goal -> current, all in +Z camera basis) ----------
def relative_cam_T(goal_world_T_cam: np.ndarray, curr_world_T_cam: np.ndarray):
    curr_cam_T_world = np.linalg.inv(curr_world_T_cam)
    curr_cam_T_goal_cam = curr_cam_T_world @ goal_world_T_cam
    R_rel = curr_cam_T_goal_cam[:3,:3]        # (3,3)
    t_rel = curr_cam_T_goal_cam[:3, 3]        # (3,)
    return R_rel, t_rel


def projection_success_ratio(
    depth_goal: np.ndarray, K_goal: np.ndarray, world_T_cam_goal: np.ndarray,
    depth_curr: np.ndarray, K_curr: np.ndarray, world_T_cam_curr: np.ndarray,
    depth_thresh: float = 0.10, sample_every: int = 1
) -> float:
    """All inputs assume +Z-forward camera frames and metric depths in meters."""
    Hg, Wg = depth_goal.shape
    # Habitat uses 0 for invalid; set to -1 for our logic
    dg = depth_goal.copy()
    dg[dg <= 0] = -1.0

    valid = dg > 0
    if sample_every > 1:
        # downsample to speed up if you want
        mask = np.zeros_like(valid)
        mask[::sample_every, ::sample_every] = True
        valid = valid & mask

    total = int(valid.sum())
    if total == 0:
        return 0.0

    vg, ug = np.where(valid)               # (N,)
    zg = dg[vg, ug]                        # (N,)

    pix = np.stack([ug, vg, np.ones_like(ug)], 0)   # (3,N)
    Kg_inv = np.linalg.inv(K_goal)
    pts_cam_goal = Kg_inv @ pix * zg                 # (3,N)
    pts_h_goal = np.vstack([pts_cam_goal, np.ones((1, pts_cam_goal.shape[1]))])

    # goal-cam -> world -> current-cam
    curr_cam_T_goal_cam = np.linalg.inv(world_T_cam_curr) @ world_T_cam_goal
    pts_h_curr = curr_cam_T_goal_cam @ pts_h_goal
    pts_curr = pts_h_curr[:3, :]                       # (3,N)

    Z = pts_curr[2, :]
    in_front = Z > 0                                   # +Z forward

    # project to current image
    pix_curr_h = K_curr @ pts_curr
    u = pix_curr_h[0, :] / (pix_curr_h[2, :] + 1e-8)
    v = pix_curr_h[1, :] / (pix_curr_h[2, :] + 1e-8)
    ui = np.round(u).astype(np.int32)
    vi = np.round(v).astype(np.int32)

    Hc, Wc = depth_curr.shape
    in_bounds = (ui >= 0) & (ui < Wc) & (vi >= 0) & (vi < Hc)
    ok = in_front & in_bounds
    if not np.any(ok):
        return 0.0

    Z_curr_img = depth_curr[vi[ok], ui[ok]]
    valid_curr = Z_curr_img > 0
    dep_ok = np.abs(Z[ok] - Z_curr_img) < depth_thresh
    success = valid_curr & dep_ok
    return float(success.sum()) / float(total)
