import os
import glob
import subprocess
import tempfile
import shutil
import numpy as np
import soxr
from tqdm import tqdm
import utils
from config import get_config

model_type = "mask"
target_rate = 16000
chunk_seconds = 100000  # process each recording without splitting
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def run_cleanmel(project_path, input_dir, output_dir):
    with tempfile.TemporaryDirectory() as temp_input_dir, tempfile.TemporaryDirectory() as temp_output_dir:
        for wav_path in glob.glob(os.path.join(input_dir, "*.wav")):
            rate, data, _ = utils.read_wav(wav_path)
            if rate != target_rate:
                data = soxr.resample(data, rate, target_rate, "VHQ")
            utils.write_wav(
                os.path.join(temp_input_dir, os.path.basename(wav_path)),
                target_rate,
                data,
                np.dtype("f4"),
            )
        cmd = [
            "python",
            "-m",
            f"model.CleanMelTrainer_{model_type}",
            "predict",
            "--config",
            "./configs/model/cleanmel_offline.yaml",
            "--config",
            "./configs/dataset/inference.yaml",
            "--trainer.devices=0,",
            "--model.vocos_ckpt",
            "./pretrained/vocos/vocos_offline.pt",
            "--model.vocos_config",
            "./configs/model/vocos_offline.yaml",
            "--model.arch.init_args.n_layers=16",
            "--model.arch.init_args.dim_hidden=144",
            f"--model.chunk_seconds={chunk_seconds}",
            "--data.speech_dir",
            temp_input_dir,
            "--model.output_path",
            temp_output_dir,
            f"--model.arch_ckpt=./pretrained/enhancement/offline_CleanMel_L_{model_type}.ckpt",
        ]
        subprocess.run(cmd, check=True, cwd=project_path)
        shutil.copytree(
            os.path.join(temp_output_dir, "version_0", "wav"),
            output_dir,
            dirs_exist_ok=True,
        )


def main():
    cfg = get_config()
    wav_dirs = sorted(
        glob.glob(
            os.path.join(cfg["extract_root"], "dataset", "sub???", "2drt", "audio")
        )
    )
    for wav_dir in tqdm(wav_dirs, unit="speaker"):
        run_cleanmel(cfg["cleanmel_root"], wav_dir, f"{wav_dir}_denoised_{model_type}")


if __name__ == "__main__":
    main()
