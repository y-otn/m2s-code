import multiprocessing as mp
import os

import numpy as np
import pyworld

import utils
from config import get_config


def _process_one(task):
    speaker, session, cfg, frame_period_ms, f0_floor = task
    audio_path = utils.get_data_path(
        cfg, speaker, session, "audio_denoised_mask", "audio.wav"
    )
    out_dir = os.path.join(cfg["extract_root"], "dataset", speaker, "2drt", "world")
    os.makedirs(out_dir, exist_ok=True)

    f0_path = utils.get_data_path(cfg, speaker, session, "world", "f0.npy")
    ap_path = utils.get_data_path(cfg, speaker, session, "world", "ap.npy")

    rate, wave, _ = utils.read_wav(audio_path)
    wave = wave.astype(np.float64)

    f0, time_axis = pyworld.harvest(
        wave, rate, frame_period=frame_period_ms, f0_floor=f0_floor
    )
    ap = pyworld.d4c(wave, f0, time_axis, rate)
    ap = ap.mean(axis=1)

    np.save(f0_path, f0)
    np.save(ap_path, ap)
    return f"done {speaker} {session}"


def main():
    cfg = get_config()
    fps = float(cfg["fps"])
    frame_period_ms = 1000.0 / fps

    speakers = utils.get_speaker_list(cfg)
    f0_floor = 40.0
    tasks = []
    for speaker in speakers:
        sessions = utils.get_session_list(cfg, speaker)
        for session in sessions:
            tasks.append((speaker, session, cfg, frame_period_ms, f0_floor))

    cpu_count = os.cpu_count() or 1
    num_workers = max(1, cpu_count // 2)
    print(
        f"tasks={len(tasks)}, workers={num_workers}, frame_period_ms={frame_period_ms:.6f}"
    )

    with mp.Pool(processes=num_workers) as pool:
        for result in pool.imap_unordered(_process_one, tasks):
            print(result)


if __name__ == "__main__":
    main()
