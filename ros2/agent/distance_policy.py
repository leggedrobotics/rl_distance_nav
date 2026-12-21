import numpy as np
import torch
import torch.nn as nn
from gym import spaces
from agent.policy_utils import Net, NetPolicy

from agent.rnn_state_encoder import build_rnn_state_encoder
from agent.models import TemporalDistanceEncoder
from typing import Dict, Optional, Tuple
from efficientnet_pytorch import EfficientNet
from torchvision import transforms


class EpisodicCompassSensor:
    cls_uuid = "compass"

class EpisodicGPSSensor:
    cls_uuid = "gps"

class ImageGoalSensor:
    cls_uuid = "imagegoal"

class TemporalDistanceNavPolicy(NetPolicy):
    """
    Policy using a temporal-distance image-goal encoder and RNN state encoder.
    """
    def __init__(
        self,
        observation_space,
        action_space,
        hidden_size=512,
        num_recurrent_layers=2,
        rnn_type="GRU",
        random_crop=False,
        rgb_color_jitter=0.0,
        encoder_base="dist_decoder_conf_100max",
        freeze_encoder=True,
        distance_scale=1.0,
        use_confidence=False,
        use_vision=False,
        vision_backbone='efficientnet-b0',
        pretrained_weights=None,
        policy_config = None,
        loading_policy=False,
        **kwargs
    ):
        if policy_config is not None:
            discrete_actions = (
                policy_config.action_distribution_type == "categorical"
            )
            self.action_distribution_type = (
                policy_config.action_distribution_type
            )
        else:
            discrete_actions = True
            self.action_distribution_type = "categorical"

        # build network and pass to PPO Policy
        net = TemporalDistanceNavNet(
            observation_space=observation_space,
            action_space=action_space,
            hidden_size=hidden_size,
            num_recurrent_layers=num_recurrent_layers,
            rnn_type=rnn_type,
            random_crop=random_crop,
            rgb_color_jitter=rgb_color_jitter,
            encoder_base=encoder_base,
            freeze_encoder=freeze_encoder,
            distance_scale=distance_scale,
            use_confidence=use_confidence,
            use_vision=use_vision,
            vision_backbone=vision_backbone,
            loading_policy=loading_policy)

        super().__init__(net, action_space, policy_config=policy_config)

        if pretrained_weights:
            checkpoint = torch.load(pretrained_weights, map_location="cpu", weights_only=False)
            result = self.load_state_dict(checkpoint.get("state_dict", checkpoint), strict=False)
            missing = [k for k in result.missing_keys if not k.startswith("net.distance_encoder")]
            unexpected = [k for k in result.unexpected_keys if not k.startswith("net.dist_estimator")]
            if missing or unexpected:
                raise RuntimeError(f"Incompatible policy weights: {missing=}, {unexpected=}")

    @classmethod
    def from_config(
        cls,
        config,
        observation_space: spaces.Dict,
        action_space,
        **kwargs,
    ):
        agent_name = None
        if "agent_name" in kwargs:
            agent_name = kwargs["agent_name"]

        if agent_name is None:
            if len(config.habitat.simulator.agents_order) > 1:
                raise ValueError(
                    "If there is more than an agent, you need to specify the agent name"
                )
            else:
                agent_name = config.habitat.simulator.agents_order[0]


        ppo_cfg = config.habitat_baselines.rl.ppo
        ddppo_cfg = config.habitat_baselines.rl.ddppo
        return cls(
            observation_space=observation_space,
            action_space=action_space,
            hidden_size=ppo_cfg.hidden_size,
            num_recurrent_layers=ddppo_cfg.num_recurrent_layers,
            rnn_type=ddppo_cfg.rnn_type,
            random_crop=getattr(ppo_cfg, 'random_crop', False),
            rgb_color_jitter=getattr(ppo_cfg, 'rgb_color_jitter', 0.0),
            encoder_base=getattr(ddppo_cfg, 'encoder_backbone', 'dist_decoder_conf_100max'),
            freeze_encoder=getattr(ddppo_cfg, 'freeze_encoder', True),
            distance_scale=getattr(ddppo_cfg, 'distance_scale', 1.0),
            use_confidence=getattr(ddppo_cfg, "use_confidence", False),
            use_vision=getattr(ddppo_cfg, "use_vision", False),
            vision_backbone=getattr(ddppo_cfg, "backbone", 'efficientnet-b0'),
            # PPOAgent restores the full policy, including vision, after construction.
            # The training-time initialization checkpoint is not needed here.
            loading_policy=True,
            policy_config=config.habitat_baselines.rl.policy[agent_name],
        )


class TemporalDistanceNavNet(Net):
    """
    Net combining TemporalDistanceEncoder with other sensor embeddings into an RNN.
    """
    def __init__(
        self,
        observation_space,
        action_space,
        hidden_size,
        num_recurrent_layers,
        rnn_type,
        random_crop,
        rgb_color_jitter,
        encoder_base,
        freeze_encoder,
        distance_scale,
        use_confidence,
        use_vision,
        vision_backbone,
        loading_policy=False,
    ):
        super().__init__()
        self._hidden_size = hidden_size
        self.use_confidence = use_confidence

        # 1) Previous action embedding
        self.prev_action_embedding = nn.Embedding(action_space.n + 1, 32)
        prev_emb_size = 32
        rnn_input_size = prev_emb_size

        # 2) Joint image-goal encoder
        self.distance_encoder = TemporalDistanceEncoder(
            encoder_base=encoder_base,
            freeze=freeze_encoder,
            random_crop=random_crop,
            rgb_color_jitter=rgb_color_jitter,
            mode='sparse',
            loading_policy=loading_policy,
            distance_scale=distance_scale,
        )

        if self.use_confidence:
            self.tgt_emb = nn.Linear(2, 32)
        else:
            self.tgt_emb = nn.Linear(1, 32)
        rnn_input_size += 32

        # 3) Visual Encoder
        self.use_vision = use_vision
        if self.use_vision:
            assert "rgb" in observation_space.spaces
            assert vision_backbone.startswith('efficientnet')
    
            self.transform = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])

            self.visual_encoder = EfficientNet.from_name(vision_backbone, in_channels=3, num_classes=self._hidden_size)

            # Freeze all vision_backbone layers
            for param in self.visual_encoder.parameters():
                param.requires_grad = False

            rnn_input_size += self._hidden_size

        # 4) Sensor embeddings
        if EpisodicGPSSensor.cls_uuid in observation_space.spaces:
            gps_dim = observation_space.spaces[EpisodicGPSSensor.cls_uuid].shape[0]
            self.gps_emb = nn.Linear(gps_dim, 32)
            rnn_input_size += 32
        if EpisodicCompassSensor.cls_uuid in observation_space.spaces:
            self.compass_emb = nn.Linear(2, 32)
            rnn_input_size += 32

        # 5) RNN State Encoder
        self.state_encoder = build_rnn_state_encoder(
            rnn_input_size,
            self._hidden_size,
            rnn_type=rnn_type,
            num_layers=num_recurrent_layers,
        )

        self.train()

    @property
    def output_size(self):
        return self._hidden_size

    @property
    def num_recurrent_layers(self):
        return self.state_encoder.num_recurrent_layers
    
    @property
    def is_blind(self):
        return False

    @property
    def perception_embedding_size(self):
        return self._hidden_size
    
    @property
    def recurrent_hidden_size(self):
        return self._hidden_size

    def _format_pose(self, pose_tensor):
        x, y, theta, t = torch.unbind(pose_tensor, dim=1)
        return torch.stack([x, y, torch.cos(theta), torch.sin(theta), torch.exp(-t)], dim=1)

    def forward(
        self,
        observations: Dict[str, torch.Tensor],
        rnn_hidden_states,
        prev_actions,
        masks,
        rnn_build_seq_info: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        features = []
        aux_loss_state = {}

        if self.use_vision:
            rgb = observations['rgb']
            if rgb.shape[-1] == 3:
                if rgb.ndim == 4:
                    rgb = rgb.permute(0, 3, 1, 2) # → [B, 3, H, W]
                elif rgb.ndim == 3:
                    rgb = rgb.permute(2, 0, 1) # → [3, H, W]

            rgb = rgb.div(255.0)
            rgb = self.transform(rgb)
            rgb_encoded = self.visual_encoder(rgb).contiguous()
            features.append(rgb_encoded)

        # Joint image-goal
        rgb = observations.get('rgb', None)
        goal_img = observations.get(ImageGoalSensor.cls_uuid, None)
        assert rgb is not None and goal_img is not None, \
            "Missing 'rgb' or goal image in observations"
        
        dist = self.distance_encoder(rgb, goal_img)
        if self.use_confidence:
            features.append(self.tgt_emb(dist[:, :2]))
        else:
            features.append(self.tgt_emb(dist[:, :1]))

        # Other sensors
        if EpisodicGPSSensor.cls_uuid in observations:
            features.append(self.gps_emb(observations[EpisodicGPSSensor.cls_uuid]))
        if EpisodicCompassSensor.cls_uuid in observations:
            c = observations[EpisodicCompassSensor.cls_uuid]
            vec = torch.stack([torch.cos(c), torch.sin(c)], dim=-1).squeeze(1)
            features.append(self.compass_emb(vec))

        # Prev action
        pa = ((prev_actions.float() + 1) * masks).long().squeeze(-1)
        features.append(self.prev_action_embedding(pa))

        # Concat and RNN
        h_in = torch.cat(features, dim=1)
        out, h_out = self.state_encoder(h_in, rnn_hidden_states, masks, rnn_build_seq_info)
        aux_loss_state["rnn_output"] = h_in

        return out, h_out, aux_loss_state, (dist[:, :1] * self.distance_encoder.distance_scale).detach().cpu()
