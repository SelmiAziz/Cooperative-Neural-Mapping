import torch
from torch import nn

from neural_mapping.datasets.sampling import ray_marching
from neural_mapping.datasets.occupancy_sampling import occupancy_ray_marching


@torch.no_grad()
def render_image(
    net: nn.Module,
    cam_pose: torch.Tensor,
    cam_config: dict,
    chunk_size: int = 1024,
    device: str = "cuda",
    sampling_mode: str = "uniform",
    occupancy_grid=None,
) -> torch.Tensor:

    net.eval()

    if sampling_mode not in ("uniform", "occupancy"):
        raise ValueError("Invalid sampling mode")

    if sampling_mode == "occupancy" and occupancy_grid is None:
        raise ValueError("Occupancy grid is required")

    cam_pose = cam_pose.to(
        device=device,
        dtype=torch.float32
    )

    camera = cam_config["camera"]

    w, h = camera["w"], camera["h"]
    fx, fy = camera["fx"], camera["fy"]
    cx, cy = camera["cx"], camera["cy"]

    v, u = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij"
    )

    directions_cam = torch.stack([
        (u - cx) / fx,
        (v - cy) / fy,
        torch.ones_like(u)
    ], dim=-1).reshape(-1, 3)

    directions_cam = torch.nn.functional.normalize(
        directions_cam,
        dim=-1
    )

    directions_world = (
        directions_cam @ cam_pose[:3, :3].T
    )

    cam_position = cam_pose[:3, 3]

    rendered_colors = []

    for start in range(0, len(directions_world), chunk_size):

        rays = directions_world[start:start + chunk_size]

        if sampling_mode == "uniform":

            colors = ray_marching(
                net,
                cam_position,
                rays
            )

        else:

            colors = occupancy_ray_marching(
                net,
                cam_position,
                rays,
                occupancy_grid
            )

        rendered_colors.append(colors.cpu())

    image = torch.cat(rendered_colors, dim=0)

    return image.reshape(h, w, 3).clamp(0, 1)
