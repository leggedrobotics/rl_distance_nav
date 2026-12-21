# This file includes code adapted from [Ma et al., 2023], originally
# licensed under CC BY-NC 4.0:
# https://github.com/facebookresearch/vip/blob/main/LICENSE
# Modifications have been made; see git history for details.
# These portions remain under CC BY-NC 4.0.
from vint_based.models.classic_decoder import DistanceModel
from vint_based.models.multiview_decoder import MultiViewDistanceModel
from vint_based.models.multiview_decoder import MultiViewDistanceConfidenceModel
from vint_based.models.late_fusion_decoder import LateFusionDistanceModel
from vint_based.models.vint.vint import ViNT
from vint_based.models.quasimetric_model import QuasimetricDistanceModel
from vint_based.models.quasimetric_decoder import QuasimetricDistanceDecoder
from vint_based.models.classic_decoder_conf import DistanceConfidenceModel
from vint_based.models.vld import VLD
from vint_based.models.vld_conf import VLDConfidence
from vint_based.models.vld_multiview import MultiViewVLDConfidence

import os 
from os.path import expanduser
import omegaconf
import hydra
import torch
from torch.hub import load_state_dict_from_url
import copy

VALID_ARGS = [
    "_target_", "device", "lr", "dino_model_name", "freeze_encoder", "freeze_decoder",
    "decoder_layers", "nhead", "output_dim", "encoder_type", "distance_kwargs",
    "distance_type", "mha_num_attention_layers", "obs_encoder", "use_softplus",
    "encoder_layers", "prev_views", "use_relu", "freeze_clip", "clip_version",
    "view_att_layers", "use_view_attention", "use_view_positional", "max_views",
    "temporal_only", "use_positional", "use_modality", "text_tokens_len", "max_dist",
]

if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

models_map = {
    "models.classic_decoder.DistanceModel": "vint_based.DistanceModel",
    "vint_based.DistanceModel": "vint_based.DistanceModel",
    "models.multiview_decoder.MultiViewDistanceModel": "vint_based.MultiViewDistanceModel",
    "vint_based.MultiViewDistanceConfidenceModel": "vint_based.MultiViewDistanceModel",
    "models.multiview_decoder.MultiViewDistanceConfidenceModel": "vint_based.MultiViewDistanceConfidenceModel",
    "vint_based.MultiViewDistanceModel": "vint_based.MultiViewDistanceConfidenceModel",
    "models.vint.vint.ViNT": "vint_based.ViNT",
    "vint_based.ViNT": "vint_based.ViNT",
    'models.quasimetric_model.QuasimetricDistanceModel': "vint_based.QuasimetricDistanceModel",
    "vint_based.QuasimetricDistanceModel": "vint_based.QuasimetricDistanceModel",
    "models.quasimetric_decoder.QuasimetricDistanceDecoder": "vint_based.QuasimetricDistanceDecoder",
    "vint_based.QuasimetricDistanceDecoder": "vint_based.QuasimetricDistanceDecoder",
    "models.classic_decoder_conf.DistanceConfidenceModel": "vint_based.DistanceConfidenceModel",
    "vint_based.DistanceConfidenceModel": "vint_based.DistanceConfidenceModel",
    "models.vld.VLD": "vint_based.VLD",
    "vint_based.VLD": "vint_based.VLD",
    "models.vld_conf.VLDConfidence": "vint_based.VLDConfidence",
    "vint_based.VLDConfidence": "vint_based.VLDConfidence",
    "models.vld_multiview.MultiViewVLDConfidence": "vint_based.MultiViewVLDConfidence",
    "vint_based.MultiViewVLDConfidence": "vint_based.MultiViewVLDConfidence",
}

def cleanup_config(cfg):
    config = copy.deepcopy(cfg)
    keys = config.agent.keys()
    for key in list(keys):
        if key not in VALID_ARGS:
            del config.agent[key]
    assert config.agent["_target_"] in models_map
    config.agent["_target_"] = models_map[config.agent["_target_"]]
    config["device"] = device

    return config.agent

def load_distance_model(modelid='classic_decoder'):
    home = os.path.join(expanduser("~"), ".dist_models")

    if not os.path.exists(os.path.join(home, modelid)):
        os.makedirs(os.path.join(home, modelid))
    folderpath = os.path.join(home, modelid)
    modelpath = os.path.join(home, modelid, "model.pt")
    configpath = os.path.join(home, modelid, "config.yaml")

    if not os.path.exists(modelpath):
        raise ValueError(f"{modelpath} model not given")
        
    if not os.path.exists(modelpath):
        load_state_dict_from_url(modelurl, folderpath)
        load_state_dict_from_url(configurl, folderpath)

    modelcfg = omegaconf.OmegaConf.load(configpath)
    cleancfg = cleanup_config(modelcfg)
    rep = hydra.utils.instantiate(cleancfg)
    rep = torch.nn.DataParallel(rep).to(device)
    model_state_dict = torch.load(modelpath, map_location=torch.device(device), weights_only=False)['model']    
    rep.load_state_dict(model_state_dict)
    print(count_parameters(rep))
    return rep

def load_model_from_config(configpath: str):
    """
    Loads a distance model from a given config file path.
    """
    if not os.path.exists(configpath):
        raise ValueError(f"{configpath} config not given")
        
    modelcfg = omegaconf.OmegaConf.load(configpath)
    cleancfg = cleanup_config(modelcfg)
    rep = hydra.utils.instantiate(cleancfg)
    rep = torch.nn.DataParallel(rep).to(device)
    print(count_parameters(rep))
    return rep
    
def count_parameters(model: torch.nn.Module):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"Parameters Total": total_params, "Trainable": trainable_params}
