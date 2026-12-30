import torch
import numpy as np
import lpips

from skimage.metrics import structural_similarity
from neural_mapping.rendering import render_image
from tqdm import tqdm


def compute_psnr(pred, target):

    mse = torch.mean((pred - target) ** 2)

    return (
        -10 * torch.log10(mse.clamp_min(1e-12))
    ).item()


def compute_ssim(pred, target):

    return float(
        structural_similarity(
            target.numpy(),
            pred.numpy(),
            channel_axis=-1,
            data_range=1.0
        )
    )


def compute_lpips(pred, target, metric, device):

    pred = pred.permute(2, 0, 1).unsqueeze(0).to(device)
    target = target.permute(2, 0, 1).unsqueeze(0).to(device)

    pred = pred * 2 - 1
    target = target * 2 - 1

    return metric(pred, target).item()


@torch.no_grad()
def evaluate(
    net,
    eval_data,
    cam_config,
    max_images=5,
    chunk_size=1024,
    device="cuda",
    sampling_mode="uniform",
    occupancy_grid=None,
):

    net.eval()

    if len(eval_data) == 0:
        raise ValueError("No evaluation images selected")

    lpips_metric = lpips.LPIPS(net="alex").to(device)
    lpips_metric.eval()

    results = []
    renders = []

    if max_images is None or max_images <= 0 or max_images >= len(eval_data):
        indexes = np.arange(len(eval_data), dtype=int)
    else:
        indexes = np.unique(
            np.linspace(
                0,
                len(eval_data) - 1,
                min(max_images, len(eval_data)),
                dtype=int
            )
        )

    frame_indices = getattr(
        eval_data,
        "frame_indices",
        list(range(len(eval_data)))
    )

    for idx in tqdm(indexes, desc="Evaluation"):

        cam_pose, target_image = eval_data[int(idx)]

        cam_pose = torch.as_tensor(cam_pose).float()

        target = (
            torch.as_tensor(target_image).float() / 255.0
        )

        pred = render_image(
            net,
            cam_pose,
            cam_config,
            chunk_size=chunk_size,
            device=device,
            sampling_mode=sampling_mode,
            occupancy_grid=occupancy_grid
        )

        if pred.shape != target.shape:
            raise ValueError("Prediction and target shapes differ")

        orig_frame = int(frame_indices[int(idx)])

        results.append({
            "frame": orig_frame,
            "psnr": compute_psnr(pred, target),
            "ssim": compute_ssim(pred, target),
            "lpips": compute_lpips(
                pred,
                target,
                lpips_metric,
                device
            )
        })

        renders.append({
            "frame": orig_frame,
            "prediction": pred,
            "ground_truth": target
        })

    summary = {
        "num_images": len(results),
        "selected_eval_frames": [r["frame"] for r in results],
        "psnr": float(np.mean([r["psnr"] for r in results])),
        "ssim": float(np.mean([r["ssim"] for r in results])),
        "lpips": float(np.mean([r["lpips"] for r in results]))
    }

    return summary, results, renders
