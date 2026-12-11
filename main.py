from pathlib import Path
from neural_mapping.datasets.download import download_replica

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"


def main():
    print("=== Cooperative Neural Mapping ===")

    print("\n[1] Dataset preparation")
    zip_path = download_replica(DATA_DIR)

    print(f"Dataset: {zip_path}")
    print("\nPipeline completed successfully!")


if __name__ == "__main__":
    main()
