"""
Dataset setup:

- PhysioNet EEG Motor Movement/Imagery: no script needed — use run_pipeline.py --dataset physionet;
  MNE auto-downloads to data/physionet_eegbci/ (or MNE data dir) on first load.

- BCI Competition IV 2a: optional script below to try download; otherwise download manually
  from https://www.bbci.de/competition/iv/ and place GDF files in data/BCI_IV_2a/.
"""

import urllib.request
import zipfile
from pathlib import Path


BCI_2A_URL = "https://lampx.tugraz.at/~bci/database/001-2014/BCICIV_2a_gdf.zip"
# Alternative: https://www.bbci.de/competition/iv/ (may require registration)


def download_bci_iv_2a(target_dir: Path) -> bool:
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    zip_path = target_dir.parent / "BCICIV_2a_gdf.zip"
    try:
        print(f"Downloading BCI IV 2a from {BCI_2A_URL} ...")
        urllib.request.urlretrieve(BCI_2A_URL, zip_path)
        print("Extracting ...")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(target_dir.parent)
        # Move/copy GDF files if they are in a subfolder
        for f in (target_dir.parent / "A01T.gdf", target_dir.parent / "A01E.gdf"):
            if f.exists():
                import shutil
                shutil.move(str(f), str(target_dir / f.name))
        print(f"Done. Data in {target_dir}")
        return True
    except Exception as e:
        print(f"Download failed: {e}. Download manually from bbci.de/competition/iv and place GDF in data/BCI_IV_2a/")
        return False


if __name__ == "__main__":
    import sys
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "data" / "BCI_IV_2a"
    download_bci_iv_2a(data_dir)
