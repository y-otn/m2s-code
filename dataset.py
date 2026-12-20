import random
import json
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms.v2 as transforms
import soxr
import utils
from mel_utils import mel_spectrogram


class MRIAugmentation:
    def __init__(
        self,
        translation_factor=0.1,
        zoom_factor=0.1,
        rotation_degrees=15,
    ):
        self.transform = transforms.RandomAffine(
            degrees=rotation_degrees,
            translate=(translation_factor, translation_factor),
            scale=(1.0 - zoom_factor, 1.0 + zoom_factor),
            interpolation=transforms.InterpolationMode.BILINEAR,
        )

    def __call__(self, mri_data):
        # The same transform parameters are applied to all frames
        # [T, H, W] -> [T, 1, H, W] -> [T, H, W]
        mri_data = mri_data.unsqueeze(1)
        mri_data = self.transform(mri_data)
        mri_data = mri_data.squeeze(1)

        return mri_data


def load_speaker_genders(meta_path, speakers):
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    genders = {}
    for speaker in speakers:
        gender = str(meta[speaker]["demographic"]["sex"])
        assert gender in ("F", "M")
        genders[speaker] = gender
    return genders


def _split_speakers(speakers_list, valid_test_size):
    train_size = len(speakers_list) - 2 * valid_test_size
    train = speakers_list[:train_size]
    valid = speakers_list[train_size : train_size + valid_test_size]
    test = speakers_list[train_size + valid_test_size :]
    return train, valid, test


def train_valid_test_stratified(cfg):
    random.seed(cfg["random_state"])
    speakers = utils.get_speaker_list(cfg)
    genders = load_speaker_genders(cfg["meta_path"], speakers)

    random.shuffle(speakers)
    f_list = [s for s in speakers if genders.get(s) == "F"]
    m_list = [s for s in speakers if genders.get(s) == "M"]

    valid_test_size = round(len(speakers) * cfg["valid_test_ratio"])
    valid_test_size_f = round(valid_test_size * len(f_list) / len(speakers))
    valid_test_size_m = valid_test_size - valid_test_size_f

    train_f, valid_f, test_f = _split_speakers(f_list, valid_test_size_f)
    train_m, valid_m, test_m = _split_speakers(m_list, valid_test_size_m)

    train = sorted(train_f + train_m)
    valid = sorted(valid_f + valid_m)
    test = sorted(test_f + test_m)
    return {"train": train, "valid": valid, "test": test}


class MRISpecDataset(Dataset):
    def __init__(
        self,
        cfg,
        speakers,
        global_mean_std,
        is_train=False,
        full_sequence=False,
        return_wave_data=False,
    ):
        self.hop_length = cfg["hop_length"]
        self.rate_t = float(cfg["rate_t"])
        self.n_fft = cfg["n_fft"]
        self.n_mels = cfg["n_mels"]
        self.input_frames = cfg["input_frames"]
        self.full_sequence = full_sequence  # use the whole sequence (inference)
        self.return_wave_data = return_wave_data

        self.speaker_sample_rate = cfg["rate_o"]
        self.samples_per_frame = float(self.speaker_sample_rate / cfg["fps"])
        self.speaker_segment_samples = round(self.input_frames * self.samples_per_frame)

        self.augmentation = MRIAugmentation() if is_train else None

        self.mri_path = utils.get_data_path(
            cfg, "{speaker}", "{session}", "recon", "recon.npy"
        )
        self.wave_path = utils.get_data_path(
            cfg, "{speaker}", "{session}", "audio_denoised_mask", "audio.wav"
        )
        self.f0_path = utils.get_data_path(
            cfg, "{speaker}", "{session}", "world", "f0.npy"
        )
        self.ap_path = utils.get_data_path(
            cfg, "{speaker}", "{session}", "world", "ap.npy"
        )

        self.data = []
        for speaker in speakers:
            sessions = utils.get_session_list(cfg, speaker)
            for session in sessions:
                self.data.append((speaker, session))

        # Global mean/std of the mel spectrogram over all train speakers
        self.global_mean_std = global_mean_std

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        speaker, session = self.data[idx]
        mri_data = np.load(self.mri_path.format(speaker=speaker, session=session))

        rate, wave_data_raw, _ = utils.read_wav(
            self.wave_path.format(speaker=speaker, session=session)
        )
        wave_data = soxr.resample(wave_data_raw, rate, self.rate_t, "VHQ")

        f0_data = np.load(self.f0_path.format(speaker=speaker, session=session))
        ap_data = np.load(self.ap_path.format(speaker=speaker, session=session))

        len_candidates = [len(mri_data), len(wave_data) // self.hop_length]
        if self.return_wave_data:
            len_candidates.append(int(len(wave_data_raw) / self.samples_per_frame))
        len_candidates.extend([len(f0_data), len(ap_data)])
        len_data = min(len_candidates)

        # Whole sequence in full_sequence mode, random crop otherwise
        if self.full_sequence:
            start_idx = 0
            end_idx = len_data
        else:
            if len_data > self.input_frames:
                start_idx = np.random.randint(len_data - self.input_frames + 1)
            else:
                start_idx = 0
            end_idx = start_idx + self.input_frames

        mri_data = mri_data[start_idx:end_idx]
        mri_data = torch.from_numpy(mri_data)

        if self.augmentation is not None:
            mri_data = self.augmentation(mri_data)

        # The mel spectrogram is computed from the range aligned with mri_data
        wave_data_for_spec = wave_data[
            start_idx * self.hop_length : end_idx * self.hop_length
        ]
        wave_data_for_spec = torch.from_numpy(wave_data_for_spec)
        spec_data = mel_spectrogram(
            wave_data_for_spec.unsqueeze(0),
            n_fft=self.n_fft,
            num_mels=self.n_mels,
            sampling_rate=self.rate_t,
            hop_size=self.hop_length,
            win_size=self.n_fft,
        )[0].transpose(0, 1)
        spec_data = (spec_data - self.global_mean_std[0]) / self.global_mean_std[1]

        f0_data = torch.from_numpy(f0_data[start_idx:end_idx])
        ap_data = torch.from_numpy(ap_data[start_idx:end_idx])

        if self.return_wave_data:
            # Waveform segment for the speaker encoder
            if self.full_sequence:
                wave_segment = torch.from_numpy(wave_data_raw)
            else:
                start_sample = round(start_idx * self.samples_per_frame)
                end_sample = start_sample + self.speaker_segment_samples
                wave_segment = wave_data_raw[start_sample:end_sample]
                assert len(wave_segment) == self.speaker_segment_samples
                wave_segment = torch.from_numpy(wave_segment)
            return mri_data, spec_data, wave_segment, f0_data, ap_data
        return mri_data, spec_data, f0_data, ap_data
