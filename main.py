from pathlib import Path
from neural_mapping.datasets.download import download_replica
from neural_mapping.datasets.replica import get_cam_params, train_eval_sets
from neural_mapping.training import train
from neural_mapping.models import NGPWithHashEncoding
from neural_mapping.evaluation import evaluate
from neural_mapping.visualization import (
    plot_training_loss,
    save_render_comparisons,
    plot_evaluation_metrics
)
from neural_mapping.metrics import (
    start_measurement,
    stop_measurement,
    measure_model,
    save_metrics,
    save_frame_metrics
)
from torch.utils.data import DataLoader
import torch
import random
import numpy as np
import json


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"

SCENE = "office0"
SEED = 2137
EPOCHS = 5
DEVICE = "cuda"

RESUME = False
MAX_EVAL_IMAGES = 5
CHUNK_SIZE = 1024


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Cooperative Neural Mapping ===")

    # 1. Dataset preparation
    print("\n[1] Dataset preparation")

    ds_path = download_replica(DATA_DIR)

    ds_train, ds_eval, scene_norm = train_eval_sets(
        ds_path / SCENE
    )

    cam_config = get_cam_params(ds_path)

    dl_train = DataLoader(ds_train, 1, shuffle=True)

    print(f"Training images: {len(ds_train)}")
    print(f"Evaluation images: {len(ds_eval)}")

    # 2. Model initialization
    print("\n[2] Model initialization")

    net = NGPWithHashEncoding().to(DEVICE)

    model_metrics = measure_model(net)

    # 3. Centralized training
    print("\n[3] Centralized training")

    start = start_measurement(DEVICE)

    hist = train(
        net,
        dl_train,
        EPOCHS,
        cam_config,
        device=DEVICE,
        checkpoint_path=CHECKPOINT_DIR / "latest_checkpoint.pt",
        resume=RESUME
    )

    training_metrics = stop_measurement(start, DEVICE)

    # 4. Save model and training history
    print("\n[4] Saving model and training history")

    model_path = CHECKPOINT_DIR / "centralized_model.pt"

    torch.save(net.state_dict(), model_path)

    model_metrics["model_file_bytes"] = model_path.stat().st_size

    with open(
        CHECKPOINT_DIR / "training_history.json", "w"
    ) as f:
        json.dump(hist, f, indent=4)

    plot_training_loss(hist, RESULTS_DIR)

    # 5. Evaluation
    print("\n[5] Evaluation")

    start = start_measurement(DEVICE)

    summary, frame_metrics, renders = evaluate(
        net,
        ds_eval,
        cam_config,
        max_images=MAX_EVAL_IMAGES,
        chunk_size=CHUNK_SIZE,
        device=DEVICE
    )

    evaluation_metrics = stop_measurement(start, DEVICE)

    # 6. Visualization
    print("\n[6] Visualization")

    save_render_comparisons(renders, RESULTS_DIR)
    plot_evaluation_metrics(frame_metrics, RESULTS_DIR)

    # 7. Save experimental metrics
    print("\n[7] Saving metrics")

    metrics = {
        "configuration": {
            "scene": SCENE,
            "seed": SEED,
            "epochs": EPOCHS,
            "resume": RESUME,
            "sampling": "uniform",
            "training_images": len(ds_train),
            "available_evaluation_images": len(ds_eval),
            "chunk_size": CHUNK_SIZE
        },
        "model": model_metrics,
        "training": training_metrics,
        "evaluation": {
            **summary,
            **evaluation_metrics
        }
    }

    save_metrics(metrics, RESULTS_DIR)
    save_frame_metrics(frame_metrics, RESULTS_DIR)

    print(json.dumps(metrics, indent=4))

    print("\nPipeline completed successfully!")


if __name__ == "__main__":
    main()
