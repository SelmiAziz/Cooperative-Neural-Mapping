import torch
from torch import nn
from neural_mapping.datasets.sampling import ray_marching


@torch.no_grad()
def render_image(
    net: nn.Module,
    cam_pose: torch.Tensor,
    cam_config: dict,
    chunk_size: int = 1024,
    device: str = "cuda"
) -> torch.Tensor:

    """
    Renders a complete RGB image from a camera pose.
    Returns a tensor of shape (H, W, 3).
    """

    net.eval()

    cam_pose = cam_pose.to(device=device, dtype=torch.float32)

    camera = cam_config["camera"]

    w = camera["w"]
    h = camera["h"]

    fx = camera["fx"]
    fy = camera["fy"]
    cx = camera["cx"]
    cy = camera["cy"]

    # Generate pixel coordinates
    v, u = torch.meshgrid(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(w, device=device, dtype=torch.float32),
        indexing="ij"
    )

    # Camera-space ray directions
    directions_cam = torch.stack([
        (u - cx) / fx,
        (v - cy) / fy,
        torch.ones_like(u)
    ], dim=-1)

    directions_cam = directions_cam.reshape(-1, 3)

    # Normalize ray directions
    directions_cam = torch.nn.functional.normalize(
        directions_cam, dim=-1
    )

    # Transform directions into world coordinates
    directions_world = directions_cam @ cam_pose[:3, :3].T

    cam_position = cam_pose[:3, 3]

    # Render rays in chunks
    rendered_colors = []

    for start in range(0, len(directions_world), chunk_size):

        rays = directions_world[start:start + chunk_size]

        colors = ray_marching(net, cam_position, rays)

        rendered_colors.append(colors.cpu())

    # Reconstruct the complete image
    image = torch.cat(rendered_colors, dim=0)

    return image.reshape(h, w, 3).clamp(0, 1)
