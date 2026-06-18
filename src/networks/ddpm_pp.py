# coding=utf-8
# Adapted from the score-based generative modeling code of Song et al. (2021),
# "Score-Based Generative Modeling through Stochastic Differential Equations"
# (https://github.com/yang-song/score_sde_pytorch), licensed under Apache-2.0. See THIRD_PARTY_LICENSES.md.

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def get_timestep_embedding(timesteps, embedding_dim):
    """Build sinusoidal timestep embeddings."""
    assert len(timesteps.shape) == 1
    half_dim = embedding_dim // 2
    emb = math.log(10000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float32, device=timesteps.device) * -emb)
    emb = timesteps.float()[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    if embedding_dim % 2 == 1:  # zero pad
        emb = F.pad(emb, (0, 1, 0, 0))
    return emb


class Downsample(nn.Module):
    """Downsampling layer with optional convolution."""
    def __init__(self, channels, with_conv=True):
        super().__init__()
        if with_conv:
            self.downsample = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)
        else:
            self.downsample = nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        return self.downsample(x)


class Upsample(nn.Module):
    """Upsampling layer with optional convolution."""
    def __init__(self, channels, with_conv=True):
        super().__init__()
        self.with_conv = with_conv
        if with_conv:
            self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        if self.with_conv:
            x = self.conv(x)
        return x


class ResnetBlockDDPMpp(nn.Module):
    """DDPM++ residual block with rescaled skip connections and time embedding."""

    def __init__(self, in_channels, out_channels=None, dropout=0.1, temb_channels=512, num_groups=32):
        super().__init__()
        out_channels = in_channels if out_channels is None else out_channels

        # First conv block
        self.norm1 = nn.GroupNorm(num_groups=num_groups, num_channels=in_channels)
        self.act = nn.SiLU()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

        # Time embedding projection
        if temb_channels > 0:
            self.temb_proj = nn.Linear(temb_channels, out_channels)

        # Second conv block
        self.norm2 = nn.GroupNorm(num_groups=num_groups, num_channels=out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        # Skip connection
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x, temb=None):
        """Forward pass with optional time embedding and rescaled skip connection."""
        h = self.norm1(x)
        h = self.act(h)
        h = self.conv1(h)

        if temb is not None:
            h = h + self.temb_proj(self.act(temb))[:, :, None, None]

        h = self.norm2(h)
        h = self.act(h)
        h = self.dropout(h)
        h = self.conv2(h)

        return (self.shortcut(x) + h) / math.sqrt(2.0)


class AttnBlock(nn.Module):
    """Self-attention block with group normalization."""
    def __init__(self, channels, num_groups=32):
        super().__init__()
        self.channels = channels
        self.norm = nn.GroupNorm(num_groups=num_groups, num_channels=channels)
        self.q = nn.Conv2d(channels, channels, kernel_size=1)
        self.k = nn.Conv2d(channels, channels, kernel_size=1)
        self.v = nn.Conv2d(channels, channels, kernel_size=1)
        self.proj_out = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x):
        """Apply self-attention with residual connection."""
        h_ = self.norm(x)
        q = self.q(h_)
        k = self.k(h_)
        v = self.v(h_)

        b, c, h, w = q.shape
        q = q.reshape(b, c, h * w).permute(0, 2, 1)  # b, hw, c
        k = k.reshape(b, c, h * w)  # b, c, hw
        w_ = torch.bmm(q, k)  # b, hw, hw
        w_ = w_ * (int(c) ** (-0.5))
        w_ = F.softmax(w_, dim=2)

        # Attend to values
        v = v.reshape(b, c, h * w)  # b, c, hw
        w_ = w_.permute(0, 2, 1)  # b, hw, hw
        out = torch.bmm(v, w_)  # b, c, hw
        out = out.reshape(b, c, h, w)

        out = self.proj_out(out)

        return x + out


class DDPMpp(nn.Module):
    """DDPM++ U-Net with rescaled skip connections, optimized for 28x28 images."""

    def __init__(self, nf, ch_mult, num_res_blocks, attn_resolutions, dropout, 
                 resamp_with_conv, num_groups, in_channels, out_channels, centered):
        super().__init__()
        self.nf = nf
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.attn_resolutions = attn_resolutions
        self.centered = centered

        # Timestep embedding (DDPM-style sinusoidal, not random Fourier)
        self.temb_ch = nf * 4
        self.temb_dense0 = nn.Linear(nf, self.temb_ch)
        self.temb_dense1 = nn.Linear(self.temb_ch, self.temb_ch)
        self.act = nn.SiLU()

        # Initial convolution
        self.conv_in = nn.Conv2d(in_channels, nf, kernel_size=3, padding=1)

        # Downsampling
        self.down_blocks = nn.ModuleList()
        self.down_attns = nn.ModuleList()
        self.down_samples = nn.ModuleList()

        # Track skip connection channels for upsampling
        skip_channels = [nf]
        ch_now = nf
        for i_level in range(self.num_resolutions):
            # Residual blocks for this resolution
            block_list = nn.ModuleList()
            attn_list = nn.ModuleList()
            ch_out = nf * ch_mult[i_level]
            for i_block in range(num_res_blocks):
                block_list.append(ResnetBlockDDPMpp(
                    in_channels=ch_now,
                    out_channels=ch_out,
                    dropout=dropout,
                    temb_channels=self.temb_ch,
                    num_groups=num_groups
                ))
                ch_now = ch_out
                skip_channels.append(ch_now)
                attn_list.append(AttnBlock(ch_now, num_groups=num_groups) if True else None)

            self.down_blocks.append(block_list)
            self.down_attns.append(attn_list)

            # Downsample
            if i_level != self.num_resolutions - 1:
                self.down_samples.append(Downsample(ch_now, with_conv=resamp_with_conv))
                skip_channels.append(ch_now)
            else:
                self.down_samples.append(None)

        # Middle
        self.mid_block1 = ResnetBlockDDPMpp(ch_now, ch_now, dropout=dropout,
                                           temb_channels=self.temb_ch, num_groups=num_groups)
        self.mid_attn = AttnBlock(ch_now, num_groups=num_groups)
        self.mid_block2 = ResnetBlockDDPMpp(ch_now, ch_now, dropout=dropout,
                                           temb_channels=self.temb_ch, num_groups=num_groups)

        # Upsampling
        self.up_blocks = nn.ModuleList()
        self.up_attns = nn.ModuleList()
        self.up_samples = nn.ModuleList()

        for i_level in reversed(range(self.num_resolutions)):
            block_list = nn.ModuleList()
            attn_list = nn.ModuleList()
            ch_out = nf * ch_mult[i_level]
            for i_block in range(num_res_blocks + 1):
                skip_ch = skip_channels.pop()
                block_list.append(ResnetBlockDDPMpp(
                    in_channels=ch_now + skip_ch,
                    out_channels=ch_out,
                    dropout=dropout,
                    temb_channels=self.temb_ch,
                    num_groups=num_groups
                ))
                ch_now = ch_out
                attn_list.append(AttnBlock(ch_now, num_groups=num_groups) if True else None)

            self.up_blocks.append(block_list)
            self.up_attns.append(attn_list)

            # Upsample
            if i_level != 0:
                self.up_samples.append(Upsample(ch_now, with_conv=resamp_with_conv))
            else:
                self.up_samples.append(None)

        # Final output
        self.norm_out = nn.GroupNorm(num_groups=num_groups, num_channels=ch_now)
        self.conv_out = nn.Conv2d(ch_now, out_channels, kernel_size=3, padding=1)
        # Initialize output layer to zero for better initial loss
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)

    def forward(self, x, t):
        """Forward pass with support for flattened or spatial input."""
        input_was_flattened = False
        if x.ndim == 2:
            input_was_flattened = True
            B = x.shape[0]
            total_pixels = x.shape[1]
            channels = 1
            img_size = int(math.sqrt(total_pixels / channels))
            x = x.reshape(B, channels, img_size, img_size)

        # Handle timestep shape
        if t.ndim == 2:
            t = t.squeeze(-1)

        # Normalize input to [-1, 1]
        if not self.centered:
            x = 2 * x - 1.

        # Timestep embedding
        temb = get_timestep_embedding(t, self.nf)
        temb = self.temb_dense0(temb)
        temb = self.act(temb)
        temb = self.temb_dense1(temb)

        # Initial convolution
        h = self.conv_in(x)
        hs = [h]

        # Downsampling
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                h = self.down_blocks[i_level][i_block](h, temb)
                if h.shape[2] in self.attn_resolutions:
                    h = self.down_attns[i_level][i_block](h)
                hs.append(h)

            if i_level != self.num_resolutions - 1:
                h = self.down_samples[i_level](h)
                hs.append(h)

        # Middle
        h = self.mid_block1(h, temb)
        h = self.mid_attn(h)
        h = self.mid_block2(h, temb)

        # Upsampling with rescaled skip connections
        for i_level in reversed(range(self.num_resolutions)):
            for i_block in range(self.num_res_blocks + 1):
                skip = hs.pop()

                # Match spatial dimensions
                if h.shape[2:] != skip.shape[2:]:
                    h = F.interpolate(h, size=skip.shape[2:], mode='nearest')

                # DDPM++ modification: rescale skip before concatenation
                skip = skip / math.sqrt(2.0)
                h = torch.cat([h, skip], dim=1)

                h = self.up_blocks[self.num_resolutions - 1 - i_level][i_block](h, temb)
                if h.shape[2] in self.attn_resolutions:
                    h = self.up_attns[self.num_resolutions - 1 - i_level][i_block](h)

            if i_level != 0:
                h = self.up_samples[self.num_resolutions - 1 - i_level](h)

        assert len(hs) == 0

        # Final output
        h = self.norm_out(h)
        h = self.act(h)
        h = self.conv_out(h)

        # Flatten output if input was flattened
        if input_was_flattened:
            h = h.reshape(B, -1)

        return h
