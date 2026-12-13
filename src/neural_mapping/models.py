import tinycudann as tcunn
from torch import nn
import torch
import numpy as np


AUXILLARY_INPUTS = 16
SH_COEFS = [
    .5 * np.sqrt(1 / np.pi),
    .25 * np.sqrt(3 / np.pi),
    .5 * np.sqrt(5 / np.pi),
    .5 * np.sqrt(7 / np.pi)
]


def get_auxillary_inputs(rays: torch.Tensor) -> torch.Tensor:
    # polynomials borrowed from https://en.wikipedia.org/wiki/Table_of_spherical_harmonics#Real_spherical_harmonics
    b = poses.shape[0]
    phi = torch.atan2(rays[:, 0], rays[:, 1])
    theta = torch.asin(torch.linalg.vector_norm(rays[:, :2], p=2, dim=-1) / rays[:, 2])
    x = rays[:, 0]
    y = rays[:, 1]
    z = rays[:, 2]
    return torch.stack([
        torch.full(b, SH_COEFS[0]),

        torch.sin(theta) * torch.sin(phi) * SH_COEFS[1],
        torch.cos(theta) * SH_COEFS[1],
        torch.sin(theta) * torch.cos(phi) * SH_COEFS[1],

        torch.sin(theta) ** 2 * torch.sin(2 * phi) * np.sqrt(3) * SH_COEFS[2],
        torch.sin(2 * theta) * torch.sin(phi) * np.sqrt(3) * SH_COEFS[2],
        (3 * torch.cos(theta) - 1) * SH_COEFS[2],
        torch.sin(2 * theta) * torch.cos(phi) * np.sqrt(3) * SH_COEFS[2],
        torch.sin(theta) ** 2 * torch.cos(2 * phi) * np.sqrt(3) * SH_COEFS[2],

        y * (3 * x ** 2 - y ** 2) * 0.5 * np.sqrt(2.5) * SH_COEFS[3],
        x * y * z * np.sqrt(15) * SH_COEFS[3],
        y * (5 * z ** 2 - 1) * 0.5 * np.sqrt(1.5) * SH_COEFS[3],
        (5 * z ** 3 - 3 * z) * 0.5 * SH_COEFS[3],
        x * (5 * z ** 2 - 1) * 0.5 *  np.sqrt(1.5) * SH_COEFS[3],
        z * (x ** 2 - y ** 2) * 0.5 * np.sqrt(15) * SH_COEFS[3],
        x * (x ** 2 - 3 * y ** 2) * 0.5 * np.sqrt(2.5) * SH_COEFS[3]
    ], dim=-1)


class NGPWithHashEncoding(nn.Module):
    def __init__(
        self,
        encoding_levels: int = 8,
        encoding_features_per_layer: int = 2,
        encoding_max_params_per_layer_log: int = 12,
        encoding_base_res: int = 16,
        encoding_per_level_scale: float = 1.5,
        scale_hidden_layers: int = 2,
        scale_neurons_per_layer: int = 64,
        colors_hidden_layers: int = 2,
        colors_neurons_per_layer: int = 2,
        bottleneck_dim: int = 16,
        seed: int = 2137,
    ):
        super().__init__()
        self.encoder = tcunn.Encoding(
            n_input_dims=3,
            seed=seed,
            encoding_config={
                "otype": "HashGrid",
                "n_levels": encoding_levels,
                "n_features_per_level": encoding_features_per_layer,
                "log2_hashmap_size": encoding_max_params_per_layer_log,
                "base_resolution": encoding_base_res,
                "per_level_scale": encoding_per_level_scale,
                "fixed_point_pos": False
            }
        )

        self.scale_network = tcunn.Network(
            n_input_dims=encoding_levels * encoding_features_per_layer,
            n_output_dims=bottleneck_dim,
            network_config={
                "otype": "FullyFusedMLP",
                "activation": "ReLU",
                "output_activation": "None",
                "n_neurons": scale_neurons_per_layer,
                "n_hidden_layers": scale_hidden_layers
            }
        )

        self.color_network = tcunn.Network(
            n_input_dims=bottleneck_dim + AUXILLARY_INPUTS,
            n_output_dims=3,
            network_config={
                "otype": "FullyFusedMLP",
                "activation": "ReLU",
                "output_activation": "None",
                "n_neurons": scale_neurons_per_layer,
                "n_hidden_layers": scale_hidden_layers
            }
        )

    def forward(self, x, rays):
        enc = self.encoder(x)
        b = self.scale_network(enc)
        aux = get_auxillary_inputs(rays)
        colors = self.color_network(torch.cat([b, aux], dim=-1))
        return b[:, 0], colors