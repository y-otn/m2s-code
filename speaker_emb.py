import torch
from speechbrain.inference.speaker import EncoderClassifier
import utils


class SpeakerEncoder:
    """
    Frozen speaker encoder (SpeechBrain x-vector).

    Args:
        device (str): Device to use ('cuda' or 'cpu')
        sample_rate (int): Sampling rate of the input audio (default: 16000)
    """

    def __init__(
        self,
        device="cuda",
        sample_rate=16000,
        source="speechbrain/spkrec-xvect-voxceleb",
    ):
        self.device = device
        self.sample_rate = sample_rate
        self.source = source

        self.encoder = EncoderClassifier.from_hparams(
            source=source, run_opts={"device": device}
        )
        self.encoder.eval()

        for param in self.encoder.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def encode(self, wavs, wav_lens=None):
        """
        Args:
            wavs: torch.Tensor of shape [B, T]
            wav_lens: torch.Tensor of shape [B] - relative lengths (optional)

        Returns:
            embeddings: torch.Tensor of shape [B, 512]
        """
        if wav_lens is None:
            wav_lens = torch.ones(wavs.shape[0], device=self.device)

        embeddings = self.encoder.encode_batch(wavs, wav_lens)

        return embeddings.squeeze(1)  # [B, 1, 512] -> [B, 512]


def standardize_embeddings(embeddings, emb_mean, emb_std, eps=1e-6):
    return (embeddings - emb_mean) / (emb_std + eps)


@torch.no_grad()
def compute_speaker_embedding_stats(cfg, speakers, speaker_encoder, device):
    """
    Compute the mean/std of the embeddings over all utterances of the given speakers.
    """
    audio_path_template = utils.get_data_path(
        cfg, "{speaker}", "{session}", "audio_denoised_mask", "audio.wav"
    )
    emb_sum = None
    emb_sumsq = None
    count = 0

    for speaker in speakers:
        sessions = utils.get_session_list(cfg, speaker)
        for session in sessions:
            audio_path = audio_path_template.format(speaker=speaker, session=session)
            rate, wave, _ = utils.read_wav(audio_path)
            assert rate == speaker_encoder.sample_rate
            audio_tensor = torch.from_numpy(wave).unsqueeze(0).to(device)
            emb = speaker_encoder.encode(audio_tensor).squeeze(0).float()

            if emb_sum is None:
                emb_sum = torch.zeros_like(emb)
                emb_sumsq = torch.zeros_like(emb)
            emb_sum += emb
            emb_sumsq += emb * emb
            count += 1

    emb_mean = emb_sum / count
    emb_var = emb_sumsq / count - emb_mean * emb_mean
    emb_std = torch.sqrt(torch.clamp_min(emb_var, 0.0))
    return emb_mean.cpu(), emb_std.cpu(), count


@torch.no_grad()
def compute_speaker_utterance_embeddings(cfg, speakers, speaker_encoder, device):
    """
    Compute per-utterance embeddings for each speaker.

    Returns:
        dict: {speaker: {session: embedding_tensor}}
    """
    speaker_utterance_embeddings = {}
    audio_path_template = utils.get_data_path(
        cfg, "{speaker}", "{session}", "audio_denoised_mask", "audio.wav"
    )

    for speaker in speakers:
        sessions = utils.get_session_list(cfg, speaker)
        speaker_utterance_embeddings[speaker] = {}
        for session in sessions:
            audio_path = audio_path_template.format(speaker=speaker, session=session)
            rate, wave, _ = utils.read_wav(audio_path)
            assert rate == speaker_encoder.sample_rate
            audio_tensor = torch.from_numpy(wave).unsqueeze(0).to(device)
            embedding = speaker_encoder.encode(audio_tensor)
            speaker_utterance_embeddings[speaker][session] = embedding.squeeze(0).cpu()
        print(f"Computed per-utterance embeddings for speaker: {speaker}")

    return speaker_utterance_embeddings
