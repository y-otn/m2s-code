import zipfile
import os
import re
import subprocess
import tempfile
from tqdm import tqdm
import utils
from config import get_config


def decode_video_audio(zf, video_file, dest_path):
    with tempfile.TemporaryDirectory() as temp_dir:
        video_path = os.path.join(temp_dir, "video.mp4")
        with zf.open(video_file) as src, open(video_path, "wb") as dst:
            dst.write(src.read())
        # Cut at the stream duration to drop the decoder padding at the end
        duration = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0"]
            + ["-show_entries", "stream=duration", "-of", "csv=p=0", video_path],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", video_path, "-map", "0:a:0"]
            + ["-ac", "1", "-c:a", "pcm_f32le", "-t", duration, dest_path],
            check=True,
        )


def main():
    cfg = get_config()
    speakers = utils.get_speaker_list(cfg)
    pattern = re.compile(r"^dataset/(sub\d{3})/2drt/video/[^/]+_video\.mp4$")
    with zipfile.ZipFile(cfg["zip_path"], "r") as zf:
        zf.extract("dataset/metafile_public_20210129.json", cfg["extract_root"])

        names = set(zf.namelist())
        video_files = sorted(
            f for f in names if (m := pattern.match(f)) and m.group(1) in speakers
        )
        print(f"Extracting {len(video_files)} files...")

        for video_file in tqdm(video_files, unit="file"):
            file = video_file.replace("/video/", "/audio/")
            file = file.replace("_video.mp4", "_audio.wav")
            dest_path = os.path.join(cfg["extract_root"], file)
            os.makedirs(os.path.dirname(dest_path), exist_ok=True)
            if file in names:
                with zf.open(file) as src, open(dest_path, "wb") as dst:
                    dst.write(src.read())
            else:
                # Some sessions have no wav file; use the audio track of the video
                decode_video_audio(zf, video_file, dest_path)

    print("Done.")


if __name__ == "__main__":
    main()
