import zipfile
import os
import re
import h5py
import numpy as np
from io import BytesIO
from collections import defaultdict
from tqdm import tqdm
import utils
from config import get_config


def main():
    cfg = get_config()
    speakers = utils.get_speaker_list(cfg)
    pattern = re.compile(r"^dataset/(sub\d{3})/2drt/recon/[^/]+\.h5$")
    with zipfile.ZipFile(cfg["zip_path"], "r") as zf:
        grouped_files = defaultdict(list)
        for file in zf.namelist():
            m = pattern.match(file)
            if m and m.group(1) in speakers:
                grouped_files[os.path.dirname(file)].append(file)
        print(f"Extracting {sum(map(len, grouped_files.values()))} files...")

        for files in tqdm(grouped_files.values(), unit="speaker"):
            all_data = []
            for file in tqdm(files, unit="file", leave=False):
                with zf.open(file) as src:
                    h5_bytes = BytesIO(src.read())
                    with h5py.File(h5_bytes, "r") as h5f:
                        # The data carries no more than float32 precision
                        recon_data = np.array(h5f["recon"]).astype(np.float32)
                        all_data.append(recon_data)

            # Normalize with the mean/std over all sessions of the speaker
            all_data_concat = np.concatenate(all_data)
            mean = all_data_concat.mean()
            std = all_data_concat.std()
            del all_data_concat

            dest_dir_path = os.path.join(cfg["extract_root"], os.path.dirname(files[0]))
            os.makedirs(dest_dir_path, exist_ok=True)
            for i, file in enumerate(files):
                dest_path = os.path.join(
                    dest_dir_path, os.path.splitext(os.path.basename(file))[0] + ".npy"
                )
                normalized_data = (all_data[i] - mean) / std
                np.save(dest_path, normalized_data)

    print("Done.")


if __name__ == "__main__":
    main()
