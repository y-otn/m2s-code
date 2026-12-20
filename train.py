import os
import time
from datetime import datetime
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from torchinfo import summary
from timm.scheduler import CosineLRScheduler
import soxr
from config import get_config
from model import MRISpecModel
from dataset import MRISpecDataset, train_valid_test_stratified
from mel_utils import mel_spectrogram
import utils
from speaker_emb import (
    SpeakerEncoder,
    compute_speaker_embedding_stats,
    standardize_embeddings,
)


def _f0_corr_loss(pred_log_f0, target_f0, ap_mean, ap_threshold, eps=1e-6):
    mask = (target_f0 > 0) & (ap_mean < ap_threshold)
    if mask.ndim == 1:
        mask = mask.unsqueeze(0)

    losses = []
    for i in range(mask.shape[0]):
        valid = mask[i]
        if valid.sum() < 2:
            continue
        pred = pred_log_f0[i][valid]
        target = torch.log(target_f0[i][valid].clamp_min(eps))

        pred_mean = pred.mean()
        target_mean = target.mean()
        pred_std = pred.std(unbiased=False) + eps
        target_std = target.std(unbiased=False) + eps

        pred_z = (pred - pred_mean) / pred_std
        target_z = (target - target_mean) / target_std
        corr = (pred_z * target_z).mean()
        losses.append(1.0 - corr)

    if not losses:
        return torch.zeros(1, device=pred_log_f0.device).squeeze(0)
    return torch.stack(losses).mean()


def compute_global_mean_std(cfg, train_speakers):
    """
    Compute the global mean/std of the mel spectrogram over all sessions of the train speakers.

    Returns:
        torch.Tensor: shape [2], [mean, std]
    """
    print("Computing global mean/std from train speakers...")
    wave_path_template = utils.get_data_path(
        cfg, "{speaker}", "{session}", "audio_denoised_mask", "audio.wav"
    )

    specs = []
    for speaker in train_speakers:
        sessions = utils.get_session_list(cfg, speaker)
        for session in sessions:
            wave_path = wave_path_template.format(speaker=speaker, session=session)
            rate, wave_data_raw, _ = utils.read_wav(wave_path)
            wave_data = soxr.resample(wave_data_raw, rate, float(cfg["rate_t"]), "VHQ")

            len_data = len(wave_data) // cfg["hop_length"]
            wave_data = wave_data[: len_data * cfg["hop_length"]]

            spec = (
                mel_spectrogram(
                    torch.from_numpy(wave_data).unsqueeze(0),
                    n_fft=cfg["n_fft"],
                    num_mels=cfg["n_mels"],
                    sampling_rate=cfg["rate_t"],
                    hop_size=cfg["hop_length"],
                    win_size=cfg["n_fft"],
                )[0]
                .transpose(0, 1)
                .numpy()
            )

            specs.append(spec)

    specs = np.concatenate(specs)
    global_mean = specs.mean()
    global_std = specs.std()

    print(f"Global mean: {global_mean:.6f}, std: {global_std:.6f}")
    print(f"Computed from {len(train_speakers)} speakers")

    return torch.tensor([global_mean, global_std], dtype=torch.float32)


def train_epoch(
    model,
    train_loader,
    criterion,
    optimizer,
    device,
    val_interval,
    speaker_encoder,
    speaker_emb_stats,
    lambda_mri_speaker_aux,
    lambda_mri_mel,
    f0_aux_weight,
    f0_ap_threshold,
    scaler,
    use_mixed_precision,
):
    model.train()
    running_loss = torch.zeros(1, device=device)
    running_mel_loss = torch.zeros(1, device=device)
    running_f0_loss = torch.zeros(1, device=device)
    running_spk_aux_loss = torch.zeros(1, device=device)
    running_mri_mel_loss = torch.zeros(1, device=device)
    num_batches = len(train_loader)

    step = -1
    for step, batch in enumerate(train_loader):
        inputs, targets, wave_data, f0_data, ap_data = batch
        inputs, targets = (
            inputs.to(device, non_blocking=True),
            targets.to(device, non_blocking=True),
        )
        wave_data = wave_data.to(device, non_blocking=True)
        f0_data = f0_data.to(device, non_blocking=True)
        ap_data = ap_data.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        # Keep speaker encoder in fp32 to preserve embedding quality.
        with autocast("cuda", enabled=False):
            speaker_emb = speaker_encoder.encode(wave_data)
            emb_mean, emb_std = speaker_emb_stats
            speaker_emb = standardize_embeddings(speaker_emb, emb_mean, emb_std)

        # Mixed Precision Training
        with autocast("cuda", enabled=use_mixed_precision):
            (
                outputs,
                f0_pred,
                mri_speaker_emb,
                outputs_mri,
                speaker_emb_proj,
            ) = model(inputs, speaker_emb)
            speaker_emb_target = speaker_emb_proj.detach()

            mel_loss = criterion(outputs, targets)
            f0_loss = _f0_corr_loss(f0_pred, f0_data, ap_data, f0_ap_threshold)
            spk_aux_loss = (
                1.0
                - F.cosine_similarity(
                    mri_speaker_emb, speaker_emb_target, dim=-1
                ).mean()
            )
            mri_mel_loss = criterion(outputs_mri, targets)
            loss = (
                mel_loss
                + f0_aux_weight * f0_loss
                + lambda_mri_speaker_aux * spk_aux_loss
                + lambda_mri_mel * mri_mel_loss
            )
            running_mel_loss += mel_loss.detach()
            running_f0_loss += f0_loss.detach()
            running_spk_aux_loss += spk_aux_loss.detach()
            running_mri_mel_loss += mri_mel_loss.detach()

        # Backward pass with gradient scaling
        # Note: GradScaler with enabled=False acts as a no-op pass-through
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        running_loss += loss.detach()
        if (step + 1) % val_interval == 0:
            avg_loss = running_loss / (step + 1)
            print(f"Iter [{step + 1}/{num_batches}], loss: {avg_loss.item():.4f}")

    avg_loss = running_loss / (step + 1)
    avg_mel_loss = running_mel_loss / (step + 1)
    avg_f0_loss = running_f0_loss / (step + 1)
    avg_spk_aux_loss = running_spk_aux_loss / (step + 1)
    avg_mri_mel_loss = running_mri_mel_loss / (step + 1)
    return (
        avg_loss.item(),
        avg_mel_loss.item(),
        avg_f0_loss.item(),
        avg_spk_aux_loss.item(),
        avg_mri_mel_loss.item(),
    )


def validate(
    model,
    valid_loader,
    criterion,
    device,
    speaker_encoder,
    speaker_emb_stats,
    lambda_mri_speaker_aux,
    lambda_mri_mel,
    f0_aux_weight,
    f0_ap_threshold,
    use_mixed_precision,
):
    model.eval()
    running_loss = torch.zeros(1, device=device)
    running_mel_loss = torch.zeros(1, device=device)
    running_f0_loss = torch.zeros(1, device=device)
    running_spk_aux_loss = torch.zeros(1, device=device)
    running_mri_mel_loss = torch.zeros(1, device=device)
    total_samples = 0

    with torch.no_grad():
        for batch in valid_loader:
            inputs, targets, wave_data, f0_data, ap_data = batch
            inputs, targets = (
                inputs.to(device, non_blocking=True),
                targets.to(device, non_blocking=True),
            )
            wave_data = wave_data.to(device, non_blocking=True)
            f0_data = f0_data.to(device, non_blocking=True)
            ap_data = ap_data.to(device, non_blocking=True)

            with autocast("cuda", enabled=False):
                speaker_emb = speaker_encoder.encode(wave_data)
                emb_mean, emb_std = speaker_emb_stats
                speaker_emb = standardize_embeddings(speaker_emb, emb_mean, emb_std)

            # Mixed Precision Inference
            with autocast("cuda", enabled=use_mixed_precision):
                (
                    outputs,
                    f0_pred,
                    mri_speaker_emb,
                    outputs_mri,
                    speaker_emb_proj,
                ) = model(inputs, speaker_emb)
                speaker_emb_target = speaker_emb_proj.detach()

                mel_loss = criterion(outputs, targets)
                f0_loss = _f0_corr_loss(f0_pred, f0_data, ap_data, f0_ap_threshold)
                spk_aux_loss = (
                    1.0
                    - F.cosine_similarity(
                        mri_speaker_emb, speaker_emb_target, dim=-1
                    ).mean()
                )
                mri_mel_loss = criterion(outputs_mri, targets)
                loss = (
                    mel_loss
                    + f0_aux_weight * f0_loss
                    + lambda_mri_speaker_aux * spk_aux_loss
                    + lambda_mri_mel * mri_mel_loss
                )
                batch_size = inputs.size(0)
                running_loss += loss.detach() * batch_size
                running_mel_loss += mel_loss.detach() * batch_size
                running_f0_loss += f0_loss.detach() * batch_size
                running_spk_aux_loss += spk_aux_loss.detach() * batch_size
                running_mri_mel_loss += mri_mel_loss.detach() * batch_size
                total_samples += batch_size

    avg_loss = running_loss / total_samples
    avg_mel_loss = running_mel_loss / total_samples
    avg_f0_loss = running_f0_loss / total_samples
    avg_spk_aux_loss = running_spk_aux_loss / total_samples
    avg_mri_mel_loss = running_mri_mel_loss / total_samples
    return (
        avg_loss.item(),
        avg_mel_loss.item(),
        avg_f0_loss.item(),
        avg_spk_aux_loss.item(),
        avg_mri_mel_loss.item(),
    )


def train(cfg):
    device = torch.device("cuda")

    speaker_encoder = SpeakerEncoder(device=device, sample_rate=16000)

    model = MRISpecModel(
        mri_channels=cfg["mri_channels"],
        mri_height=cfg["mri_height"],
        mri_width=cfg["mri_width"],
        n_mels=cfg["n_mels"],
        speaker_mlp_depth=cfg["speaker_mlp_depth"],
    ).to(device)
    model_summary = str(
        summary(
            model,
            (
                cfg["batch_size"],
                cfg["input_frames"],
                cfg["mri_height"],
                cfg["mri_width"],
            ),
            verbose=0,
        )
    )
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, fused=True)
    scheduler = CosineLRScheduler(
        optimizer,
        t_initial=cfg["max_epochs"],
        lr_min=1e-6,
        warmup_t=cfg["max_epochs"] // 10,
        warmup_lr_init=1e-6,
        warmup_prefix=False,
    )

    scaler = GradScaler("cuda", enabled=cfg["use_mixed_precision"])

    ckpt_dir = None if cfg["ignore_ckpt"] else utils.check_checkpoint(cfg)
    if ckpt_dir:
        checkpoint = utils.load_checkpoint(cfg, ckpt_dir, latest=True)
        speakers = checkpoint["speakers"]
        global_mean_std = checkpoint["global_mean_std"]
        speaker_emb_stats = checkpoint["speaker_emb_stats"]
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = checkpoint["epoch"]
        train_state = {
            "best_epoch": checkpoint["best_epoch"],
            "best_val_loss": checkpoint["best_val_loss"],
        }
    else:
        ckpt_dir = os.path.join(
            cfg["ckpt_root_dir"], datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        )
        os.makedirs(ckpt_dir)
        speakers = train_valid_test_stratified(cfg)
        global_mean_std = compute_global_mean_std(cfg, speakers["train"])
        print("Computing speaker embedding mean/std from train speakers...")
        emb_mean, emb_std, emb_count = compute_speaker_embedding_stats(
            cfg, speakers["train"], speaker_encoder, device
        )
        speaker_emb_stats = {"mean": emb_mean, "std": emb_std, "count": emb_count}
        start_epoch = 0
        train_state = {"best_epoch": 0, "best_val_loss": float("inf")}

    emb_mean = speaker_emb_stats["mean"].to(device)
    emb_std = speaker_emb_stats["std"].to(device)

    torch.backends.cudnn.benchmark = True
    compiled_model = torch.compile(model)

    logger = utils.get_logger(ckpt_dir, "train")
    logger.info(model_summary)

    loader_kwargs = {
        "batch_size": cfg["batch_size"],
        "pin_memory": True,
        "num_workers": cfg["num_workers"],
    }
    train_loader = DataLoader(
        MRISpecDataset(
            cfg,
            speakers["train"],
            global_mean_std,
            is_train=True,
            return_wave_data=True,
        ),
        shuffle=True,
        drop_last=True,
        **loader_kwargs,
    )
    valid_loader = DataLoader(
        MRISpecDataset(
            cfg,
            speakers["valid"],
            global_mean_std,
            is_train=False,
            return_wave_data=True,
        ),
        **loader_kwargs,
    )

    for epoch in range(start_epoch, cfg["max_epochs"]):
        start_time = time.time()
        (
            train_loss,
            train_mel_loss,
            train_f0_loss,
            train_spk_aux_loss,
            train_mri_mel_loss,
        ) = train_epoch(
            compiled_model,
            train_loader,
            criterion,
            optimizer,
            device,
            cfg["val_interval"],
            speaker_encoder,
            (emb_mean, emb_std),
            cfg["lambda_mri_speaker_aux"],
            cfg["lambda_mri_mel"],
            cfg["f0_aux_weight"],
            cfg["f0_ap_threshold"],
            scaler,
            cfg["use_mixed_precision"],
        )
        (
            val_loss,
            val_mel_loss,
            val_f0_loss,
            val_spk_aux_loss,
            val_mri_mel_loss,
        ) = validate(
            compiled_model,
            valid_loader,
            criterion,
            device,
            speaker_encoder,
            (emb_mean, emb_std),
            cfg["lambda_mri_speaker_aux"],
            cfg["lambda_mri_mel"],
            cfg["f0_aux_weight"],
            cfg["f0_ap_threshold"],
            cfg["use_mixed_precision"],
        )
        logger.info(
            f"Epoch [{epoch + 1}/{cfg['max_epochs']}], {int(time.time() - start_time)}s, "
            f"loss: {train_loss:.4f}, mel_loss: {train_mel_loss:.4f}, f0_loss: {train_f0_loss:.4f}, "
            f"spk_aux: {train_spk_aux_loss:.4f}, mri_mel: {train_mri_mel_loss:.4f}, "
            f"val_loss: {val_loss:.4f}, val_mel_loss: {val_mel_loss:.4f}, val_f0_loss: {val_f0_loss:.4f}, "
            f"val_spk_aux: {val_spk_aux_loss:.4f}, val_mri_mel: {val_mri_mel_loss:.4f}, "
            f"lr: {optimizer.param_groups[0]['lr']:.2e}"
        )
        scheduler.step(epoch + 1)

        if val_loss < train_state["best_val_loss"]:
            train_state.update({"best_epoch": epoch + 1, "best_val_loss": val_loss})
        utils.save_checkpoint(
            {
                "epoch": epoch + 1,
                "val_loss": val_loss,
                **train_state,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "cfg": cfg,
                "speakers": speakers,
                "global_mean_std": global_mean_std,
                "speaker_emb_stats": speaker_emb_stats,
            },
            ckpt_dir,
        )
    logger.info(
        f"best_epoch: {train_state['best_epoch']}, best_val_loss: {train_state['best_val_loss']:.4f}"
    )


def main():
    cfg = get_config()
    train(cfg)


if __name__ == "__main__":
    main()
