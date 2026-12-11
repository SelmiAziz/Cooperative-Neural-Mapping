from pathlib import Path
import gdown

FILE_ID = "1unupqkWSlFyE9iuE3CBS0DVB0Bw1SjIl"
EXPECTED_SIZE = 12442855671


def download_replica(data_dir):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    zip_path = data_dir / "Replica.zip"

    if zip_path.exists():
        if zip_path.stat().st_size == EXPECTED_SIZE:
            print("Dataset already available.")
            return zip_path

    print("Downloading Replica dataset...")

    gdown.download(
        id=FILE_ID,
        output=str(zip_path),
        quiet=False
    )

    if not zip_path.exists() or zip_path.stat().st_size != EXPECTED_SIZE:
        raise RuntimeError("Dataset download incomplete.")

    print("Download completed.")

    return zip_path
