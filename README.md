# m2s-code

Source code for "Speaker-Independent Speech Synthesis from Real-time MRI Articulatory Data" (Interspeech 2026).

[Paper](https://www.isca-archive.org/interspeech_2026/otani26_interspeech.html) | [Demo](https://y-otn.github.io/m2s/)

## Setup

Tested with Python 3.12.

```bash
pip install torch==2.7.1 torchaudio==2.7.1 torchvision==0.22.1
pip install -r requirements.txt
pip install --no-deps espnet==202412  # only its E-Branchformer encoder is used
```

`ffmpeg` and `ffprobe` are also required for preprocessing.

## Data preparation

Place `dataset.zip` of the [USC 75-Speaker Speech MRI Database](https://doi.org/10.6084/m9.figshare.13725546) in the repository root.
`denoise_audio` uses [CleanMel](https://github.com/y-otn/CleanMel) cloned into the repository root with its pretrained models (`offline_CleanMel_L_mask.ckpt` and `vocos_offline.pt`).

```bash
python -m scripts.pre_proc.unzip_audio
python -m scripts.pre_proc.unzip_video
python -m scripts.pre_proc.denoise_audio  # in the CleanMel environment
python -m scripts.pre_proc.extract_world
```

## Training

```bash
python train.py -i
```

| Option | Description |
| --- | --- |
| `-i` | Start a new run |
| `-l` | Use the latest run |
| `-c <prefix>` | Use the run whose directory name starts with `<prefix>` |
| `-e <epoch>` | Use the checkpoint of the given epoch |

## Inference

```bash
python inference.py -l
```

The results are saved in `checkpoint/<run>/inference_results_mri/`.
To use an X-vector of reference speech instead of the speaker representation derived from rtMRI, set `inference_speaker_source = "audio"` in `config.py` (`inference_results_audio/`).
`-s` selects the splits (e.g. `-s train,valid`) and `-g` skips Griffin-Lim.

## Vocoder

Waveforms are synthesized with [BigVGAN-v2](https://github.com/y-otn/BigVGAN), pre-trained on LibriTTS and fine-tuned with the mel-spectrograms estimated from the training speakers (4.36M and 2,000 steps in our experiments).

```bash
# In this repository (<results> below is checkpoint/<run>/inference_results_mri or inference_results_audio)
python inference.py -l -g -s train,valid,test

# In the BigVGAN repository
# Pre-training
python train.py \
    --config configs/bigvgan_v2_16khz_80band_192x.json \
    --input_wavs_dir filelists/LibriTTS \
    --input_training_file filelists/LibriTTS/train-full.txt \
    --input_validation_file filelists/LibriTTS/val-full.txt \
    --list_input_unseen_wavs_dir filelists/LibriTTS filelists/LibriTTS \
    --list_input_unseen_validation_file filelists/LibriTTS/dev-clean.txt filelists/LibriTTS/dev-other.txt \
    --checkpoint_path exp/pretrained

# Fine-tuning (copy the latest g_* and do_* of exp/pretrained to exp/finetuned beforehand)
python train.py \
    --config configs/bigvgan_v2_16khz_80band_192x.json \
    --input_wavs_dir <results>/train_valid_gt \
    --input_mels_dir <results>/train_valid \
    --input_training_file <results>/train_files.txt \
    --input_validation_file <results>/valid_files.txt \
    --checkpoint_path exp/finetuned \
    --checkpoint_interval 2000 \
    --validation_interval 2000 \
    --fine_tuning True

# Synthesis
python inference_e2e.py \
    --checkpoint_file exp/finetuned/g_XXXXXXXX \
    --input_mels_dir <results>/test \
    --output_dir <output directory>
```

## Notes

The experiments in the paper were conducted with an earlier revision of the EfficientNetV2 implementation in `deepvision`.
This repository uses a revision in which issues of its PyTorch implementation (dropout in evaluation mode, stochastic depth, and BatchNorm momentum) are fixed, so the results are not expected to match the paper exactly.

## Citation

```bibtex
@inproceedings{otani26_interspeech,
  title     = {{Speaker-Independent Speech Synthesis from Real-time MRI Articulatory Data}},
  author    = {Yuto Otani and Shun Sawada and Hidefumi Ohmura and Kouichi Katsurada},
  year      = {2026},
  booktitle = {{Interspeech 2026}},
  pages     = {5429--5434},
  doi       = {10.21437/Interspeech.2026-3379},
  issn      = {2958-1796},
}
```

## License

MIT License. `mel_utils.py` is adapted from [BigVGAN](https://github.com/NVIDIA/BigVGAN) and [HiFi-GAN](https://github.com/jik876/hifi-gan); their licenses are in `incl_licenses/`.
