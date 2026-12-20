import os
import glob
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import librosa
import soxr
from config import get_config
from model import MRISpecModel
from dataset import MRISpecDataset
from mel_utils import dynamic_range_decompression
import utils
from speaker_emb import (
    SpeakerEncoder,
    compute_speaker_utterance_embeddings,
    standardize_embeddings,
)


def inference(
    model,
    test_loader,
    criterion,
    device,
    speaker_embeddings,
    output_dir,
    gt_output_dir,
    orig_output_dir,
    global_mean_std,
):
    """
    Run inference on each session and save the results.

    Args:
        speaker_embeddings: {(speaker, session): embedding} for the audio path,
            None to derive the speaker representation from MRI
        output_dir: output directory for estimated mel spectrograms
        gt_output_dir: output directory for ground truth waveforms (at rate_t)
        orig_output_dir: output directory for ground truth waveforms (original rate)
    """
    model.eval()
    dataset = test_loader.dataset
    running_loss = 0.0
    file_list = []

    with torch.no_grad():
        for idx, (inputs, targets, _, _) in enumerate(test_loader):
            speaker, session = dataset.data[idx]
            inputs, targets = inputs.to(device), targets.to(device)

            if speaker_embeddings is not None:
                speaker_emb = speaker_embeddings[(speaker, session)].to(device)
                outputs, _, _, _, _ = model(inputs, speaker_emb.unsqueeze(0))
            else:
                _, _, _, outputs, _ = model(inputs)
            loss = criterion(outputs, targets).item()
            running_loss += loss

            filename = f"{session}_loss{loss:.4f}.npy"
            file_list.append(filename)

            # Estimated mel spectrogram: [n_mels, T]
            mean, std = global_mean_std.numpy()
            pred_mel = outputs[0].cpu().numpy() * std + mean
            np.save(os.path.join(output_dir, filename), pred_mel.T)

            # Ground truth waveforms (for vocoder fine-tuning)
            rate, gt_wave, dtype = utils.read_wav(
                dataset.wave_path.format(speaker=speaker, session=session)
            )
            orig_path = os.path.join(
                orig_output_dir, os.path.splitext(filename)[0] + ".wav"
            )
            utils.write_wav(orig_path, rate, gt_wave, dtype)
            gt_wave = soxr.resample(gt_wave, rate, dataset.rate_t, "VHQ")
            gt_wave = gt_wave[: targets.shape[1] * dataset.hop_length]
            np.save(os.path.join(gt_output_dir, filename), gt_wave)

            if (idx + 1) % 10 == 0:
                print(f"Processed [{idx + 1}/{len(test_loader)}] sessions")

    return running_loss / len(test_loader), file_list


def compute_speaker_embeddings_from_mean(speaker_utterance_embeddings):
    """
    Average the per-utterance embeddings of each speaker, excluding the target session.

    Returns:
        dict: {(speaker, exclude_session): embedding_tensor}
    """
    speaker_embeddings = {}

    for speaker, utterance_embeddings in speaker_utterance_embeddings.items():
        for exclude_session in utterance_embeddings:
            embeddings = [
                embedding
                for session, embedding in utterance_embeddings.items()
                if session != exclude_session
            ]
            speaker_embeddings[(speaker, exclude_session)] = torch.stack(
                embeddings
            ).mean(dim=0)

    return speaker_embeddings


def griffin_lim(cfg, output_dir):
    spec_paths = glob.glob(os.path.join(output_dir, "*.npy"))
    waves = []
    for spec_path in tqdm(spec_paths):
        spec = np.load(spec_path)
        spec = dynamic_range_decompression(spec)
        wave = librosa.feature.inverse.mel_to_audio(
            spec,
            sr=cfg["rate_t"],
            n_fft=cfg["n_fft"],
            hop_length=cfg["hop_length"],
            center=True,
            pad_mode="reflect",
            power=1.0,
            n_iter=32,
        )
        wave = soxr.resample(wave, cfg["rate_t"], cfg["rate_o"], "VHQ")
        wave[: cfg["hop_length"]], wave[-cfg["hop_length"] :] = 0.0, 0.0
        waves.append(wave)
    scale = np.amax([np.amax(np.abs(wave)) for wave in waves])
    for spec_path, wave in zip(spec_paths, waves):
        utils.write_wav(
            os.path.splitext(spec_path)[0] + ".wav",
            cfg["rate_o"],
            wave / scale,
            np.dtype("f4"),
        )


def main():
    cfg = get_config()
    device = torch.device("cuda")

    ckpt_dir = utils.check_checkpoint(cfg)
    assert ckpt_dir, "No checkpoint found"
    checkpoint = utils.load_checkpoint(cfg, ckpt_dir)
    global_mean_std = checkpoint["global_mean_std"]

    speaker_source = cfg["inference_speaker_source"]
    assert speaker_source in ("audio", "mri")

    # train/valid results are used for vocoder fine-tuning
    output_subdirs = {"train": "train_valid", "valid": "train_valid", "test": "test"}
    splits = cfg["infer_splits"].split(",")
    speakers = [s for split in splits for s in checkpoint["speakers"][split]]

    # Audio path: X-vector averaged over the other sessions of the target speaker
    speaker_embeddings = None
    if speaker_source == "audio":
        speaker_encoder = SpeakerEncoder(device=device, sample_rate=16000)
        emb_mean = checkpoint["speaker_emb_stats"]["mean"]
        emb_std = checkpoint["speaker_emb_stats"]["std"]

        print("Computing per-utterance speaker embeddings...")
        speaker_utterance_embeddings = compute_speaker_utterance_embeddings(
            cfg, speakers, speaker_encoder, device
        )
        for utterance_embeddings in speaker_utterance_embeddings.values():
            for session, emb in utterance_embeddings.items():
                utterance_embeddings[session] = standardize_embeddings(
                    emb, emb_mean, emb_std
                )
        speaker_embeddings = compute_speaker_embeddings_from_mean(
            speaker_utterance_embeddings
        )

    model = MRISpecModel(
        mri_channels=cfg["mri_channels"],
        mri_height=cfg["mri_height"],
        mri_width=cfg["mri_width"],
        n_mels=cfg["n_mels"],
        speaker_mlp_depth=checkpoint["cfg"]["speaker_mlp_depth"],
    ).to(device)
    model.load_state_dict(checkpoint["model"])

    criterion = torch.nn.MSELoss()

    base_output_dir = os.path.join(ckpt_dir, f"inference_results_{speaker_source}")
    os.makedirs(base_output_dir, exist_ok=True)

    logger = utils.get_logger(base_output_dir, "inference")
    logger.info(f"Checkpoint: {ckpt_dir}")
    logger.info(f"Epoch: {checkpoint['epoch']}")
    logger.info(f"Validation Loss (from checkpoint): {checkpoint['val_loss']:.4f}")

    for split in splits:
        # Whole sessions have variable lengths, so the batch size is 1
        dataset = MRISpecDataset(
            cfg, checkpoint["speakers"][split], global_mean_std, full_sequence=True
        )
        loader = DataLoader(
            dataset,
            batch_size=1,
            pin_memory=True,
            num_workers=cfg["num_workers"],
        )

        mel_output_dir = os.path.join(base_output_dir, output_subdirs[split])
        gt_output_dir = mel_output_dir + "_gt"
        orig_output_dir = mel_output_dir + "_orig"
        os.makedirs(mel_output_dir, exist_ok=True)
        os.makedirs(gt_output_dir, exist_ok=True)
        os.makedirs(orig_output_dir, exist_ok=True)

        print(f"Starting inference for {split}...")
        split_loss, file_list = inference(
            model,
            loader,
            criterion,
            device,
            speaker_embeddings,
            mel_output_dir,
            gt_output_dir,
            orig_output_dir,
            global_mean_std,
        )
        logger.info(f"{split.capitalize()} Loss: {split_loss:.4f}")
        logger.info(f"{split.capitalize()} Samples: {len(dataset)}")

        # File lists for vocoder fine-tuning
        if split != "test":
            with open(os.path.join(base_output_dir, f"{split}_files.txt"), "w") as f:
                for filename in sorted(file_list):
                    f.write(f"{os.path.splitext(filename)[0]}\n")

        if not cfg["skip_griffin_lim"]:
            print(f"Running Griffin-Lim for {split}...")
            griffin_lim(cfg, mel_output_dir)

    print(f"Results saved to: {base_output_dir}")


if __name__ == "__main__":
    main()
