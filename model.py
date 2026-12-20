import torch
import torch.nn as nn
import torch.nn.functional as F
import deepvision
from espnet2.asr.encoder.e_branchformer_encoder import EBranchformerEncoder


class SpeakerEmbeddingProjection(nn.Module):
    """
    Projects a speaker representation to a low-dimensional bottleneck.
    """

    def __init__(self, input_dim, output_dim, hidden_dim=512, dropout=0.1, depth=3):
        super().__init__()

        if depth == 1:
            layers = [nn.Linear(input_dim, output_dim)]
        else:
            layers = [
                nn.Linear(input_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, output_dim),
            ]
        self.mlp = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.mlp(x)


class EnhancedFiLM(nn.Module):
    """
    FiLM whose gamma and beta are generated from the bottleneck speaker representation.
    """

    def __init__(self, speaker_dim, feature_dim, hidden_dim=512, dropout=0.1, depth=3):
        super().__init__()

        self.dropout = nn.Dropout(dropout)

        if depth == 1:
            layers = [nn.Linear(speaker_dim, feature_dim * 2)]
        else:
            layers = [
                nn.Linear(speaker_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, feature_dim * 2),
            ]
        self.film_generator = nn.Sequential(*layers)

        self._init_weights()
        self._init_as_identity()

    def _init_weights(self):
        for i, m in enumerate(self.film_generator):
            if isinstance(m, nn.Linear) and i < len(self.film_generator) - 1:
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _init_as_identity(self):
        # Zero-init the last layer so that FiLM starts as an identity mapping
        nn.init.zeros_(self.film_generator[-1].weight)
        nn.init.zeros_(self.film_generator[-1].bias)

    def forward(self, features, speaker_emb):
        # features: [B, T, feature_dim]
        # speaker_emb: [B, speaker_dim]

        params = self.film_generator(speaker_emb)
        gamma, beta = params.chunk(2, dim=-1)

        gamma = gamma.unsqueeze(1)
        beta = beta.unsqueeze(1)

        delta = gamma * features + beta
        output = features + self.dropout(delta)

        return output


class MRISpecModel(nn.Module):
    """
    MRI to Mel-Spectrogram model using EfficientNetV2B0 and E-Branchformer with Speaker Embedding.

    Args:
        mri_channels (int): Number of input MRI channels (default: 1)
        mri_height (int): Height of input MRI frames (default: 84)
        mri_width (int): Width of input MRI frames (default: 84)
        n_mels (int): Number of mel frequency bins in output (default: 80)
        dropout (float): Dropout probability (default: 0.0)
        speaker_emb_dim (int): Speaker embedding dimension (default: 512)
        speaker_mlp_depth (int): Depth of the speaker conditioning layers (default: 3)
            If 1, they are linear and FiLM becomes affine in the speaker embedding

    Input:
        x: torch.Tensor of shape [B, T, mri_height, mri_width]
        speaker_emb: torch.Tensor of shape [B, speaker_emb_dim] (optional)

    Output:
        output: [B, T, n_mels] conditioned on speaker_emb (None if not given)
        f0_pred: [B, T] log F0
        mri_speaker_emb: [B, 96] speaker representation predicted from MRI
        output_mri: [B, T, n_mels] conditioned on mri_speaker_emb
        speaker_emb_proj: [B, 96] projected speaker_emb (None if not given)
    """

    def __init__(
        self,
        mri_channels: int = 1,
        mri_height: int = 84,
        mri_width: int = 84,
        n_mels: int = 80,
        dropout: float = 0.0,
        speaker_emb_dim: int = 512,
        speaker_mlp_depth: int = 3,
    ):
        super().__init__()

        self.mri_channels = mri_channels

        # 1. Image Encoder: EfficientNetV2B0
        # Output dimension is 1280 with pooling="avg" and include_top=False
        self.image_encoder = deepvision.models.EfficientNetV2B0(
            input_shape=(mri_channels, mri_height, mri_width),
            include_top=False,
            pooling="avg",
            backend="pytorch",
        )

        efficientnet_output_dim = 1280

        # 2. E-Branchformer Encoder (ESPnet implementation)
        # input_layer='linear' provides: Linear + LayerNorm + Dropout + Positional Encoding
        branchformer_dim = 256
        branchformer_layers = 16
        branchformer_ffn_factor = 4

        self.branchformer = EBranchformerEncoder(
            input_size=efficientnet_output_dim,
            output_size=branchformer_dim,
            attention_heads=branchformer_dim // 64,
            cgmlp_linear_units=branchformer_dim * 6,
            num_blocks=branchformer_layers,
            input_layer="linear",
            use_ffn=True,
            macaron_ffn=False,
            linear_units=branchformer_dim * branchformer_ffn_factor,
            merge_conv_kernel=31,
        )

        # 3. Speaker conditioning
        speaker_bottleneck_dim = 96
        self.speaker_projection = SpeakerEmbeddingProjection(
            input_dim=speaker_emb_dim,
            output_dim=speaker_bottleneck_dim,
            dropout=dropout,
            depth=speaker_mlp_depth,
        )
        self.speaker_fusion = EnhancedFiLM(
            speaker_dim=speaker_bottleneck_dim,
            feature_dim=branchformer_dim,
            dropout=dropout,
            depth=speaker_mlp_depth,
        )
        # Head that predicts the speaker representation from the MRI features
        self.mri_speaker_attention = nn.Sequential(
            nn.Linear(branchformer_dim, branchformer_dim // 4),
            nn.Tanh(),
            nn.Linear(branchformer_dim // 4, 1),
        )
        self.mri_speaker_head = SpeakerEmbeddingProjection(
            input_dim=branchformer_dim,
            output_dim=speaker_bottleneck_dim,
            dropout=dropout,
            depth=speaker_mlp_depth,
        )
        self._init_mri_speaker_attention()

        # 4. Output projection layer: Branchformer output -> Mel dimension
        self.output_projection = nn.Linear(branchformer_dim, n_mels)

        # 5. Auxiliary F0 head
        self.f0_head = nn.Linear(branchformer_dim, 1)

    def _init_mri_speaker_attention(self):
        for m in self.mri_speaker_attention.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _extract_mri_speaker_emb(self, branchformer_out):
        # branchformer_out: [B, T, D]
        attn_scores = self.mri_speaker_attention(branchformer_out)
        attn_weights = F.softmax(attn_scores, dim=1)
        pooled = (branchformer_out * attn_weights).sum(dim=1)
        return self.mri_speaker_head(pooled)

    def _encode_mri(self, x):
        B, T, H, W = x.shape

        # Process all frames at once: [B, T, H, W] -> [B*T, C, H, W]
        x = x.view(B * T, self.mri_channels, H, W)

        # [B*T, C, H, W] -> [B*T, 1280]
        features = self.image_encoder(x)

        # [B*T, 1280] -> [B, T, 1280]
        features = features.view(B, T, -1)

        # [B, T, 1280] -> [B, T, branchformer_dim]
        ilens = torch.full((B,), T, dtype=torch.long, device=features.device)
        branchformer_out, _, _ = self.branchformer(features, ilens)
        return branchformer_out

    def _decode_from_branchformer(self, branchformer_out, speaker_emb_projected):
        branchformer_out = self.speaker_fusion(branchformer_out, speaker_emb_projected)
        return self.output_projection(branchformer_out)

    def forward(self, x, speaker_emb=None):
        branchformer_out = self._encode_mri(x)
        mri_speaker_emb = self._extract_mri_speaker_emb(branchformer_out)

        output = None
        speaker_emb_proj = None
        if speaker_emb is not None:
            speaker_emb_proj = self.speaker_projection(speaker_emb)
            output = self._decode_from_branchformer(branchformer_out, speaker_emb_proj)

        # F0 is predicted from the features before speaker conditioning
        f0_pred = self.f0_head(branchformer_out).squeeze(-1)

        output_mri = self._decode_from_branchformer(branchformer_out, mri_speaker_emb)

        return output, f0_pred, mri_speaker_emb, output_mri, speaker_emb_proj
