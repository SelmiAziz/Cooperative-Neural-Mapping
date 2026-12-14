import math
import torch
from torch import nn


OCCUPANCY_RESOLUTION = 128
UPDATE_INTERVAL = 16
DENSITY_DECAY = 0.95
WARMUP_STEPS = 256

MIN_STEP_SIZE = math.sqrt(3) / 1024
MAX_STEP_SIZE = math.sqrt(3) / 128
DENSITY_THRESHOLD = 0.01 / MIN_STEP_SIZE
CONE_ANGLE = 1.0 / 256


class OccupancyGrid(nn.Module):

    def __init__(
        self,
        resolution=OCCUPANCY_RESOLUTION,
        decay=DENSITY_DECAY,
        threshold=DENSITY_THRESHOLD,
    ):
        super().__init__()

        self.resolution = resolution
        self.decay = decay
        self.threshold = threshold

        self.register_buffer(
            "density_grid",
            torch.zeros(resolution, resolution, resolution)
        )

        self.register_buffer(
            "occupancy_grid",
            torch.ones(
                resolution,
                resolution,
                resolution,
                dtype=torch.bool
            )
        )

    def query(self, points):

        inside = (
            (points >= 0.0) & (points <= 1.0)
        ).all(dim=-1)

        indices = (
            points * self.resolution
        ).long().clamp(0, self.resolution - 1)

        occupied = self.occupancy_grid[
            indices[..., 0],
            indices[..., 1],
            indices[..., 2]
        ]

        return occupied & inside

    @torch.no_grad()
    def update(self, model, step, chunk_size=65536):

        if step % UPDATE_INTERVAL != 0:
            return

        device = self.density_grid.device
        total_cells = self.resolution ** 3

        density = self.density_grid.view(-1)

        # Density decay
        density.mul_(self.decay)

        # Cell selection
        if step < WARMUP_STEPS:

            indices = torch.arange(
                total_cells,
                device=device
            )

        else:

            num_samples = total_cells // 4

            uniform_indices = torch.randint(
                total_cells,
                (num_samples,),
                device=device
            )

            occupied_indices = torch.nonzero(
                self.occupancy_grid.view(-1),
                as_tuple=True
            )[0]

            if len(occupied_indices) > 0:

                selected = occupied_indices[
                    torch.randint(
                        len(occupied_indices),
                        (num_samples,),
                        device=device
                    )
                ]

                indices = torch.cat([
                    uniform_indices,
                    selected
                ])

            else:
                indices = uniform_indices

        # Density estimation
        for chunk in indices.split(chunk_size):

            x = chunk // self.resolution ** 2
            y = (chunk // self.resolution) % self.resolution
            z = chunk % self.resolution

            coords = torch.stack([x, y, z], dim=-1)

            points = (
                coords.float() +
                torch.rand_like(coords, dtype=torch.float32)
            ) / self.resolution

            sigma = model.query_density(points).reshape(-1).float()

            density.scatter_reduce_(
                0,
                chunk,
                sigma,
                reduce="amax",
                include_self=True
            )

        # Occupancy thresholding
        threshold = self.density_grid.mean().clamp(
            max=self.threshold
        )

        if step < WARMUP_STEPS:
            self.occupancy_grid.fill_(True)
        else:
            self.occupancy_grid.copy_(
                self.density_grid >= threshold
            )

    def occupancy_ratio(self):

        return self.occupancy_grid.float().mean().item()


def ray_box_intersection(origins, directions):

    parallel = directions.abs() < 1e-10

    safe_directions = torch.where(
        parallel,
        torch.ones_like(directions),
        directions
    )

    t0 = -origins / safe_directions
    t1 = (1.0 - origins) / safe_directions

    t_min = torch.minimum(t0, t1)
    t_max = torch.maximum(t0, t1)

    t_min = t_min.masked_fill(parallel, -torch.inf)
    t_max = t_max.masked_fill(parallel, torch.inf)

    outside = (
        parallel &
        ((origins < 0.0) | (origins > 1.0))
    ).any(dim=-1)

    near = t_min.max(dim=-1).values.clamp_min(0.0)
    far = t_max.min(dim=-1).values

    valid = (far > near) & ~outside

    return near, far, valid


def distance_to_next_voxel(points, directions, resolution):

    indices = (
        points * resolution
    ).floor().clamp(0, resolution - 1)

    boundary = torch.where(
        directions > 0,
        indices + 1,
        indices
    ) / resolution

    parallel = directions.abs() < 1e-10

    safe_directions = torch.where(
        parallel,
        torch.ones_like(directions),
        directions
    )

    distances = (boundary - points) / safe_directions

    distances = distances.masked_fill(
        parallel,
        torch.inf
    )

    distances = distances.clamp_min(0.0)

    return distances.min(dim=-1).values


@torch.no_grad()
def sample_occupied_points(
    cam_position,
    directions,
    grid,
    min_step=MIN_STEP_SIZE,
    max_step=MAX_STEP_SIZE,
    cone_angle=CONE_ANGLE,
):

    directions = directions.float()
    cam_position = cam_position.float()

    origins = cam_position.reshape(1, 3).expand_as(directions)

    near, far, valid = ray_box_intersection(
        origins,
        directions
    )

    t = near.clone()

    active = torch.where(valid)[0]

    all_points = []
    all_ray_indices = []
    all_deltas = []
    all_distances = []

    epsilon = 1e-6

    while active.numel() > 0:

        current_t = t[active]

        ray_origins = origins[active]
        ray_directions = directions[active]

        points = (
            ray_origins +
            current_t[:, None] * ray_directions
        )

        occupied = grid.query(points)

        # Adaptive step size
        steps = (current_t * cone_angle).clamp(
            min=min_step,
            max=max_step
        )

        remaining = far[active] - current_t

        steps = torch.minimum(steps, remaining)

        # Distance to the next voxel boundary
        voxel_distance = distance_to_next_voxel(
            points,
            ray_directions,
            grid.resolution
        )

        # Keep samples inside the current occupied voxel
        sample_steps = torch.minimum(
            steps,
            voxel_distance.clamp_min(epsilon)
        )

        # Save samples from occupied cells
        occupied_rays = active[occupied]

        occupied_steps = sample_steps[occupied]

        midpoints = (
            current_t[occupied] +
            occupied_steps / 2.0
        )

        sampled_points = (
            origins[occupied_rays] +
            midpoints[:, None] * directions[occupied_rays]
        )

        all_points.append(sampled_points)
        all_ray_indices.append(occupied_rays)
        all_deltas.append(occupied_steps)
        all_distances.append(midpoints)

        # Empty space skipping
        skip_steps = voxel_distance + epsilon

        advances = torch.where(
            occupied,
            sample_steps,
            skip_steps
        )

        t[active] += advances.clamp_min(epsilon)

        active = active[t[active] < far[active]]

    if not all_points:

        return (
            directions.new_empty((0, 3)),
            torch.empty(
                0,
                dtype=torch.long,
                device=directions.device
            ),
            directions.new_empty(0),
            directions.new_empty(0)
        )

    points = torch.cat(all_points)
    ray_indices = torch.cat(all_ray_indices)
    deltas = torch.cat(all_deltas)
    distances = torch.cat(all_distances)

    # Stable sorting preserves the sample order along each ray
    order = torch.argsort(ray_indices, stable=True)

    return (
        points[order],
        ray_indices[order],
        deltas[order],
        distances[order]
    )


def packed_volume_rendering(
    densities,
    colors,
    ray_indices,
    deltas,
    n_rays
):

    densities = densities.reshape(-1).float()
    colors = colors.float()
    deltas = deltas.float()

    if densities.numel() == 0:
        return colors.new_zeros((n_rays, 3))

    # Optical thickness
    optical_depth = densities * deltas

    # Alpha compositing
    alpha = -torch.expm1(-optical_depth)

    # Exclusive cumulative optical depth
    cumulative = torch.cat([
        optical_depth.new_zeros(1),
        torch.cumsum(optical_depth, dim=0)[:-1]
    ])

    # Identify the first sample of every ray
    new_ray = torch.ones_like(
        ray_indices,
        dtype=torch.bool
    )

    new_ray[1:] = (
        ray_indices[1:] != ray_indices[:-1]
    )

    ray_starts = torch.zeros(
        n_rays,
        device=densities.device,
        dtype=densities.dtype
    )

    ray_starts = ray_starts.scatter(
        0,
        ray_indices[new_ray],
        cumulative[new_ray]
    )

    # Reset cumulative optical depth for each ray
    ray_depth = (
        cumulative - ray_starts[ray_indices]
    ).clamp_min(0.0)

    transmittance = torch.exp(-ray_depth)

    weights = transmittance * alpha

    # Accumulate RGB contributions per ray
    rendered = torch.zeros(
        (n_rays, 3),
        device=colors.device,
        dtype=colors.dtype
    )

    rendered = rendered.index_add(
        0,
        ray_indices,
        weights[:, None] * colors
    )

    return rendered


def occupancy_ray_marching(
    model,
    cam_position,
    directions,
    grid,
    return_stats=False
):

    points, ray_indices, deltas, distances = (
        sample_occupied_points(
            cam_position,
            directions,
            grid
        )
    )

    n_rays = len(directions)

    if len(points) == 0:

        rendered = torch.zeros(
            (n_rays, 3),
            device=directions.device,
            dtype=torch.float32
        )

        # Preserve a valid backward pass for empty batches
        if torch.is_grad_enabled():
            rendered = rendered + next(
                model.parameters()
            ).reshape(-1)[0].float() * 0.0

    else:

        sample_directions = directions[ray_indices]

        densities, colors = model.forward_samples(
            points,
            sample_directions
        )

        rendered = packed_volume_rendering(
            densities,
            colors,
            ray_indices,
            deltas,
            n_rays
        )

    if return_stats:

        stats = {
            "num_samples": len(points),
            "samples_per_ray": len(points) / max(n_rays, 1),
            "occupancy_ratio": grid.occupancy_ratio()
        }

        return rendered, stats

    return rendered
