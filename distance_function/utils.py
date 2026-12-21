import torch
import torchvision.transforms as T
import torchvision.models as models
from transformers import AutoImageProcessor, Dinov2Model
import imageio
import os

from scipy import stats
from tqdm.auto import tqdm

from vint_based import load_distance_model
from vip import load_vip
from vint_based.models.vint.vint import ViNT


def l2_dist(current_view, goal_view):
    """
        Tensors of shape: (B, H)
    """

    return torch.linalg.norm(goal_view - current_view, dim=-1)

def knn_dist(current_view, goal_view):
    """
        Tensors of shape: (B, N, H)
    """
    dists = torch.cdist(goal_view - current_view)
    min_dists, _ = dists.min(dim=-1)
    return min_dists.mean(dim=-1)


def get_default_transform(normalize=True):
    transforms = [T.Resize(256), T.CenterCrop(224), T.ToTensor()]
    if normalize:
        transforms.append(T.Normalize([0.485, 0.456, 0.406],
                                      [0.229, 0.224, 0.225]))
    return T.Compose(transforms)


def load_embedding(rep: str):
    """
    Dynamically load a model and its transform based on the representation name.
    Model IDs must match rep exactly for decoders (e.g. 'one_scene_decoder_20').
    """
    # VIP-based models
    if rep.startswith('vip-'):
        model = load_vip(modelid=rep)
        transform = get_default_transform()
    # VIP original model
    elif rep == 'vip':
        model = load_vip(modelid='resnet50')
        transform = get_default_transform(normalize=False)
    # ViNT original model
    elif rep == "vint":
        model = ViNT(obs_encoder='efficientnet-b0', mha_num_attention_layers=4)
        path = os.path.expanduser(os.environ.get("VINT_RELEASED_CKPT", "~/.dist_models/vint/vint.pt"))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.load_state_dict(torch.load(path, map_location=device))
        model = model.to(device)
        transform = get_default_transform()
    # VLD
    elif rep.startswith(('dist', 'vint_dist', 'quasi', 'VLD')):
        model = load_distance_model(modelid=rep)
        transform = get_default_transform()
    # Standard ResNet
    elif rep == 'resnet':
        model = models.resnet50(pretrained=True, progress=False)
        transform = get_default_transform()
    # DINO-V2 ViT-B/14
    elif rep == 'dino':
        model = Dinov2Model.from_pretrained("facebook/dinov2-small")
        transform = get_default_transform()
    else:
        raise ValueError(f"Unsupported representation: '{rep}'")
    return model, transform


def compute_correlation(distances, gt, method: str):
    if method == 'spearman':
        corr = stats.spearmanr(distances, gt)
        symbol = '$S_\\rho$'
    elif method == 'kendall':
        corr = stats.kendalltau(distances, gt)
        symbol = '$\\tau$'
    else:
        raise ValueError(f"Unsupported correlation: {method}")
    return corr.statistic, corr.pvalue, symbol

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

def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
