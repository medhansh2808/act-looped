from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
import torch
from torch import nn

from .data import ACTION, DIM, STATE, image_key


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
    if variant == "looped":
        model.model.decoder = LoopedDecoder(model.model.decoder, config["depth"])
    return model.to(device)


def parameter_counts(model):
    def count(module):
        return sum(param.numel() for param in module.parameters() if param.requires_grad)

    return {"parameters": count(model), "decoder_parameters": count(model.model.decoder)}


def load_policy(path, device):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    checkpoint.pop("optimizer", None)
    model = policy(checkpoint["config"], device)
    model.load_state_dict(checkpoint.pop("model"))
    model.eval()
    return model, checkpoint
