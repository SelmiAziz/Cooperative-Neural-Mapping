"""sampling utilities for training procedure"""
import numpy as np
import random
from typing import Tuple
import torch


# raymarching config as in instant-ngp paper
SCENE_DIAGONAL = np.sqrt(3)
MARCHING_GRANUALITY = 1024


def ray_marching(
    model: nn.Module,
    cam_position: torch.Tensor,
    directions: torch.Tensor,
    scene_diagonal: float = SCENE_DIAGONAL,
    marching_granuality: float = MARCHING_GRANUALITY,
    scene_bounds: tuple = (0, 0, 0, 1, 1, 1)) -> torch.Tensor:
    """
    Calculates color for each direction by sampling the model with the use of ray marching algorithm.
    Does uniform ray marching with step size equal to scene_diagonal / MARCHING_GRANUALITY
    returns positions to query the model
    expects the input to come in form of 2 tensors:
    cam_position: shape=(3,); position of the camera
    directions: shape=(N_rays, 3); unit vectors in the directions of rays to sample
    returns: (N_rays, 3) array: color for each ray
    """
    steps = torch.arange(0, SCENE_DIAGONAL, marching_granuality, device=directions.device)
    pts = cam_position[None, None, :] + (directions[:, None, :] * steps[None, :, None])
    densities, colors = model(pts, cam_position)
    dens_left = torch.cumprod(1 - densities)
    # we dont care about points outside of the scene
    colors[
        pts[..., 0] < scene_bounds[0] | 
        pts[..., 0] > scene_bounds[3] |
        pts[..., 1] < scene_bounds[1] | 
        pts[..., 1] > scene_bounds[4] |
        pts[..., 2] < scene_bounds[2] | 
        pts[..., 2] > scene_bounds[5]
    ] = 0.
    return (colors * dens_left[:, None]).sum(dim=1).clamp(0, 1)


def sample_rays(cam_pose: torch.Tensor, cam_params: dict, n: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    samples rays for training
    cam_pose: 4x4 matrix for current camera pose
    cam_params: camera params taken from the dataset
    returns array of directions (in world frame) outgoing from cam position and (temporarily) list of image positons to sample
    """
    # todo proper implementation of paper's algorithm, for now sampling uniformly points from image
    indexes = random.sample(range(cam_params["camera"]["w"] * cam_params["camera"]["h"]), n)
    points = np.array([[i % cam_params["camera"]["w"], i // cam_params["camera"]["w"], 1] for i in indexes], dtype=int)
    directions_cam = (points.astype(float) - np.array([[cam_params["camera"]["cx"], cam_params["camera"]["cy"], 0]])) / np.array([[cam_params["camera"]["fx"], cam_params["camera"]["fy"], 1]])
    directions_cam_norm = directions_cam / np.linalg.norm(directions_cam, axis=-1)[..., None]
    directions_world = cam_pose[:3, :3].T @ torch.tensor(directions_cam_norm).T
    return directions_world.T, torch.tensor(points[..., :2])


def sample_image_at_rays(image: torch.Tensor, indexes: torch.Tensor) -> torch.Tensor:
    """
    Gets colors' ground from image at given cam pose and outgoing rays 
    """
    return image[indexes[:, 0], indexes[:, 1]]
