from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

URL = "https://github.com/jaygala24/pothole-detection/releases/download/v1.0.0/Pothole.Dataset.IVCNZ.zip"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
ZIP_PATH = RAW_DIR / "Pothole.Dataset.IVCNZ.zip"


def download_with_progress(url, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading: {url}")

    def progress(block_count, block_size, total_size):
        downloaded = block_count * block_size
        if total_size > 0:
            percent = min(downloaded * 100 // total_size, 100)
            print(f"\rProgress: {percent}%", end="", flush=True)

    urlretrieve(url, destination, reporthook=progress)
    print("\nDownload complete.")


def main():
    if not ZIP_PATH.exists():
        download_with_progress(URL, ZIP_PATH)

    print("Extracting dataset...")
    with ZipFile(ZIP_PATH, "r") as archive:
        archive.extractall(RAW_DIR)

    images = list(RAW_DIR.rglob("*.jpg"))
    labels = list(RAW_DIR.rglob("*.txt"))
    print(f"Extracted {len(images)} images and {len(labels)} label files.")
    print("Dataset source: Jay Gala et al., Pothole Detection Dataset (MIT License)")


if __name__ == "__main__":
    main()
