from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTEncoder, ACTPolicy
import torch
from torch import nn

from .data import ACTION, DIM, STATE, image_key


class CameraIdentityEncoder(ACTEncoder):
    """Add a camera embedding to each visual token before observation attention."""

    def __init__(self, config):
        super().__init__(config)
        self.prefix_tokens = 1 + int(config.robot_state_feature is not None) + int(
            config.env_state_feature is not None
        )
        self.camera_ids = nn.Embedding(len(config.image_features), config.dim_model)
        nn.init.normal_(self.camera_ids.weight, std=0.02)

    def forward(self, x, pos_embed=None, key_padding_mask=None):
        # ACT stacks latent/state tokens first, then an equal-size block per
        # camera in feature order. The image normalizer gives every view the
        # same resolution. Keep spatial position encoding independent of ID.
        visual = x[self.prefix_tokens:]
        tokens_per_camera, remainder = divmod(len(visual), self.camera_ids.num_embeddings)
        if remainder or not tokens_per_camera:
            raise ValueError("ACT camera identity requires equally sized visual token blocks")
        ids = self.camera_ids.weight.to(x.dtype).repeat_interleave(tokens_per_camera, dim=0)
        tokens = torch.cat((x[:self.prefix_tokens], visual + ids[:, None]), dim=0)
        return super().forward(tokens, pos_embed=pos_embed, key_padding_mask=key_padding_mask)


class LoopedDecoder(nn.Module):
    """Refine one sequence of action queries with the same decoder layer."""

    def __init__(self, decoder, depth):
        super().__init__()
        self.layer = decoder.layers[0]
        self.norm = decoder.norm
        self.depth = depth

    def forward(self, x, encoder_out, decoder_pos_embed=None, encoder_pos_embed=None):
        for _ in range(self.depth):
            x = self.layer(
                x,
                encoder_out,
                decoder_pos_embed=decoder_pos_embed,
                encoder_pos_embed=encoder_pos_embed,
            )
        return self.norm(x)


def policy(config, device, *, initialize_backbone=False):
    features = {STATE: PolicyFeature(FeatureType.STATE, (DIM,))}
    for camera in config["cameras"]:
        size = config["image_size"]
        features[image_key(camera)] = PolicyFeature(FeatureType.VISUAL, (3, size, size))
    variant = config["variant"]
    model = ACTPolicy(
        ACTConfig(
            input_features=features,
            output_features={ACTION: PolicyFeature(FeatureType.ACTION, (DIM,))},
            chunk_size=config["chunk"],
            n_action_steps=config["chunk"],
            n_decoder_layers=config["depth"] if variant == "deep" else 1,
            pretrained_backbone_weights=(
                "ResNet18_Weights.IMAGENET1K_V1"
                if config["pretrained"] and initialize_backbone
                else None
            ),
            device=device.type,
        )
    )
    if config.get("camera_ids"):
        encoder = CameraIdentityEncoder(model.config)
        encoder.load_state_dict(model.model.encoder.state_dict(), strict=False)
        model.model.encoder = encoder
    if variant == "looped":
        model.model.decoder = LoopedDecoder(model.model.decoder, config["depth"])
    return model.to(device)


def parameter_counts(model):
    def count(module):
        return sum(param.numel() for param in module.parameters() if param.requires_grad)

    return {"parameters": count(model), "decoder_parameters": count(model.model.decoder)}


def load_initial_weights(model, checkpoint, config):
    if config.get("camera_ids") and not checkpoint["config"].get("camera_ids"):
        # Only the new camera table may be absent when fine-tuning an old model.
        state = dict(checkpoint["model"])
        key = "model.encoder.camera_ids.weight"
        if key in state:
            raise ValueError("Checkpoint contains camera IDs but its config does not enable them")
        state[key] = model.model.encoder.camera_ids.weight.detach()
        model.load_state_dict(state)
    else:
        model.load_state_dict(checkpoint["model"])


def load_policy(path, device):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    checkpoint.pop("optimizer", None)
    model = policy(checkpoint["config"], device)
    model.load_state_dict(checkpoint.pop("model"))
    model.eval()
    return model, checkpoint
