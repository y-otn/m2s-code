import os
import glob
import logging
import fractions
import warnings
import torch
import numpy as np
from scipy.io import wavfile
from scipy.io.wavfile import WavFileWarning

py_dir = os.path.dirname(os.path.abspath(__file__))


def get_speaker_list(cfg):
    all_speakers = {f"sub{i:03}" for i in range(1, 75 + 1)}
    with open(os.path.join(py_dir, cfg["exclude_spks"]), encoding="utf-8") as f:
        exclude_speakers = set(f.read().splitlines())
    speakers = sorted(list(all_speakers - exclude_speakers))
    return speakers


def get_session_list(cfg, speaker):
    dir_path = os.path.join(cfg["extract_root"], "dataset", speaker, "2drt", "audio")
    sessions = sorted(glob.glob(os.path.join(dir_path, "*.wav")))
    sessions = [os.path.splitext(os.path.basename(s))[0][:-6] for s in sessions]
    sessions = [s for s in sessions if "postures" not in s]
    return sessions


def get_data_path(cfg, speaker, session, data_type, suffix):
    dir_path = os.path.join(cfg["extract_root"], "dataset", speaker, "2drt", data_type)
    return os.path.join(dir_path, f"{session}_{suffix}")


def get_logger(log_dir, name):
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.DEBUG)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(os.path.join(log_dir, name + ".log"))
    file_handler.setLevel(logging.INFO)
    logger.addHandler(file_handler)

    return logger


def check_checkpoint(cfg):
    ckpt_dir = None
    paths = sorted(
        glob.glob(os.path.join(cfg["ckpt_root_dir"], f"{cfg['specify_ckpt']}*"))
    )
    if paths:
        if cfg["latest_ckpt"] or cfg["specify_ckpt"]:
            ckpt_dir = paths[-1]
        else:
            for num, path in enumerate(paths):
                print(str(num + 1) + ":", path)
            number = input(
                "Please select the model you want to use (leave blank if not using): "
            )
            if number:
                ckpt_dir = paths[int(number) - 1]
    return ckpt_dir


def _get_epoch(ckpt_path):
    return int(os.path.basename(ckpt_path)[6:-3])


def load_checkpoint(cfg, ckpt_dir, latest=False):
    if cfg["specify_epoch"]:
        with torch.serialization.safe_globals([fractions.Fraction]):
            return torch.load(
                os.path.join(ckpt_dir, f"epoch_{cfg['specify_epoch']:03}.pt")
            )
    else:
        best_checkpoint = {"val_loss": float("inf")}
        ckpt_paths = sorted(glob.glob(os.path.join(ckpt_dir, "epoch_*.pt")))
        assert ckpt_paths, "No checkpoint files found"
        if latest:
            ckpt_paths = [max(ckpt_paths, key=_get_epoch)]
        for ckpt_path in ckpt_paths:
            with torch.serialization.safe_globals([fractions.Fraction]):
                checkpoint = torch.load(ckpt_path)
            if checkpoint["val_loss"] < best_checkpoint["val_loss"]:
                best_checkpoint = checkpoint
        return best_checkpoint


def save_checkpoint(state, ckpt_dir):
    torch.save(state, os.path.join(ckpt_dir, f"epoch_{state['epoch']:03}.pt"))
    # Keep only the best and the latest checkpoints
    for ckpt_path in glob.glob(os.path.join(ckpt_dir, "epoch_*.pt")):
        if _get_epoch(ckpt_path) not in (state["best_epoch"], state["epoch"]):
            os.remove(ckpt_path)


def read_wav(name):  # output: float32 or float64, [-1.0, (1.0)]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=WavFileWarning)
        rate, wave = wavfile.read(name)
    dtype = wave.dtype
    if dtype.kind != "f":
        wave = wave.astype(np.promote_types(dtype, np.float32))
        scale = np.iinfo(dtype).max + 1
        if dtype.kind == "u":
            scale /= 2
            wave -= scale
        wave /= scale
    return rate, wave, dtype


def write_wav(name, rate, wave, outdtype):  # input: float, [-1.0, (1.0)]
    if wave.dtype != outdtype:
        if outdtype.kind == "f":
            wave = wave.astype(outdtype)
        else:
            middtype = np.promote_types(wave.dtype, outdtype)
            if wave.dtype != middtype:
                wave = wave.astype(middtype)
            scale = np.iinfo(outdtype).max + 1
            if outdtype.kind == "u":
                scale /= 2
                wave += 1.0
            wave = (
                np.rint(wave * scale)
                .clip(np.iinfo(outdtype).min, np.iinfo(outdtype).max)
                .astype(outdtype)
            )
    wavfile.write(name, rate, wave)
