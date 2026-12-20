import os
import argparse
from fractions import Fraction


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--ignore_ckpt", action="store_true")
    parser.add_argument("-l", "--latest_ckpt", action="store_true")
    parser.add_argument("-c", "--specify_ckpt", type=str, default="")
    parser.add_argument("-e", "--specify_epoch", type=int, default=0)
    parser.add_argument("-s", "--infer_splits", type=str, default="test")
    parser.add_argument("-g", "--skip_griffin_lim", action="store_true")
    return vars(parser.parse_args())


def _init_config(_args):
    random_state = 42
    _py_root_dir = os.path.dirname(os.path.abspath(__file__))
    ckpt_root_dir = os.path.join(_py_root_dir, "checkpoint")

    zip_path = os.path.join(_py_root_dir, "dataset.zip")
    extract_root = os.path.join(_py_root_dir, "usc75_proc")
    cleanmel_root = os.path.join(_py_root_dir, "CleanMel")
    meta_path = os.path.join(extract_root, "dataset", "metafile_public_20210129.json")
    exclude_spks = "exclude_speakers.txt"
    valid_test_ratio = 0.08

    input_frames = 384
    mri_height = 84
    mri_width = 84
    mri_channels = 1
    fps = Fraction(65040, 781)

    hop_length = 192
    rate_t = fps * hop_length
    n_fft = hop_length * 4
    n_mels = 80

    batch_size = 16
    max_epochs = 500
    val_interval = 128
    num_workers = 12

    rate_o = 16000
    speaker_mlp_depth = 3  # 1: linear (affine) speaker conditioning
    lambda_mri_speaker_aux = 0.1
    lambda_mri_mel = 0.4
    f0_aux_weight = 0.1
    f0_ap_threshold = 0.5

    use_mixed_precision = True
    inference_speaker_source = "mri"  # "audio" or "mri"

    return {k: v for k, v in locals().items() if not k.startswith("_")}


def get_config():
    args = _parse_args()
    cfg = _init_config(args)
    return args | cfg
