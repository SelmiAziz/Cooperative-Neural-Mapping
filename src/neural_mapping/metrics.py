from pathlib import Path
import torch
import time
import json
import csv


def start_measurement(device="cuda"):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    return time.perf_counter()


def stop_measurement(start_time, device="cuda"):
    peak_memory = 0

    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
        peak_memory = torch.cuda.max_memory_allocated(device)

    elapsed = time.perf_counter() - start_time

    return {
        "elapsed_seconds": elapsed,
        "peak_gpu_memory_bytes": peak_memory,
        "peak_gpu_memory_mib": peak_memory / (1024 ** 2)
    }


def measure_model(net):
    num_parameters = sum(
        p.numel() for p in net.parameters()
    )

    trainable_parameters = sum(
        p.numel() for p in net.parameters()
        if p.requires_grad
    )

    parameter_bytes = sum(
        p.numel() * p.element_size()
        for p in net.parameters()
    )

    buffer_bytes = sum(
        b.numel() * b.element_size()
        for b in net.buffers()
    )

    model_bytes = parameter_bytes + buffer_bytes

    return {
        "num_parameters": num_parameters,
        "trainable_parameters": trainable_parameters,
        "parameter_bytes": parameter_bytes,
        "buffer_bytes": buffer_bytes,
        "model_size_bytes": model_bytes,
        "model_size_mib": model_bytes / (1024 ** 2)
    }


def save_metrics(metrics, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)


def save_frame_metrics(results, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(
        output_dir / "metrics_per_image.csv",
        "w",
        newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["frame", "psnr", "ssim", "lpips"]
        )

        writer.writeheader()
        writer.writerows(results)
