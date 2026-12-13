from pathlib import Path
import gdown
import zipfile

FILE_ID = "1unupqkWSlFyE9iuE3CBS0DVB0Bw1SjIl"
EXPECTED_SIZE = 12442855671


def download_replica(data_dir):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    zip_path = data_dir / "Replica.zip"
    unpacked_path = data_dir / "Replica"

    if unpacked_path.exists():
        print("Dataset already available.")
        return unpacked_path

    if not zip_path.exists() or zip_path.stat().st_size != EXPECTED_SIZE:
        print("Downloading Replica dataset...")

        gdown.download(
            id=FILE_ID,
            output=str(zip_path),
            quiet=False
        )

        if not zip_path.exists() or zip_path.stat().st_size != EXPECTED_SIZE:
            raise RuntimeError("Dataset download incomplete.")

        print("Download completed.")

    print("Unpacking...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(data_dir)

    return unpacked_path
