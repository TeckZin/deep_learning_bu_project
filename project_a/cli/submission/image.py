"""The full-resolution image inside the loop (TA ruling 2026-11-18: any CNN inside step() may see it).

The staff interface only hands step() the features f, so the image travels inside f:
    pack:    f [B, C, h, w] + image [B, 3, H, W]  ->  [B, C + 3*s*s, h, w]    (pixel_unshuffle at stride s)
    unpack:  [B, C + 3*s*s, h, w]  ->  f [B, C, h, w], image [B, 3, h*s, w*s]   (pixel_shuffle)
Crops on the patch grid keep the packed image aligned with the features.
"""
import torch
from torch import nn
from torch.nn import functional as F

# ImageNet normalization, as the DINOv2 encoder uses.
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def packed_channels(cfg):
    """How many channels of f hold the packed image for this RefinerConfig (0 = no image)."""
    return 3 * cfg.image.stride ** 2 if cfg.image.use else 0


def pack_image(features, image, stride):
    """Append the normalized RGB image [B, 3, H, W] in [0, 1] to features [B, C, h, w] as 3*stride^2 channels."""
    h, w = features.shape[-2:]
    x = (image - MEAN.to(image)) / STD.to(image)
    if tuple(x.shape[-2:]) != (h * stride, w * stride):      # image not a multiple of the stride
        x = F.interpolate(x, size=(h * stride, w * stride), mode="bilinear", align_corners=False)
    return torch.cat([features, F.pixel_unshuffle(x, stride).to(features.dtype)], dim=1)


def unpack_image(features, stride):
    """Packed features -> (encoder features [B, C, h, w], normalized image [B, 3, h*stride, w*stride])."""
    n = 3 * stride ** 2
    return features[:, :-n], F.pixel_shuffle(features[:, -n:], stride)


class ImagePackedBase(nn.Module):
    """Wraps a frozen base so base(image) returns (features with the image packed in, y0)."""

    def __init__(self, base, stride) -> None:
        super().__init__()
        self.base = base
        self.stride = stride
        self.feature_channels = base.feature_channels + 3 * stride ** 2

    def forward(self, image, which=None):
        features, logits = self.base(image) if which is None else self.base(image, which)
        return pack_image(features, image, self.stride), logits


class ImageCNN(nn.Module):
    """Normalized image [B, 3, H, W] (+ loop state) -> edge features E [B, hidden, H, W].

    A few 3x3 convs at full resolution and no downsampling, so E keeps pixel-exact road boundaries.
    cfg.cond (docs/experiments/DatedDevelopmentPlans/image_cnn_focus.md) decides what the CNN sees of the loop state
    s = [p_t, 4p_t(1-p_t), up(z_t)]:
        none:   image only (E identical at every step)
        concat: s is part of the input
        spade:  h = conv(h) * (1 + gamma(s)) + beta(s) after each conv, gamma/beta per pixel and channel
    """

    def __init__(self, cfg, cz=0) -> None:
        super().__init__()
        if cfg.cond not in ("none", "concat", "spade"):
            raise ValueError(f"image.cond must be none, concat or spade, got {cfg.cond!r}")
        self.cond = cfg.cond
        c_state = 2 + cz
        layers, c = [], 3 + (c_state if cfg.cond == "concat" else 0)
        for _ in range(cfg.layers):
            layers += [nn.Conv2d(c, cfg.hidden, 3, padding=1), nn.GELU()]
            c = cfg.hidden
        self.net = nn.Sequential(*layers)                  # same keys as before for cond=none
        if cfg.cond == "spade":
            self.trunk = nn.Sequential(nn.Conv2d(c_state, cfg.cond_hidden, 3, padding=1), nn.GELU())
            self.film = nn.ModuleList(nn.Conv2d(cfg.cond_hidden, 2 * cfg.hidden, 3, padding=1)
                                      for _ in range(cfg.layers))
            for conv in self.film:                         # gamma = beta = 0: starts as cond=none
                nn.init.zeros_(conv.weight)
                nn.init.zeros_(conv.bias)

    def forward(self, image, logits=None, z=None):
        if self.cond == "none":
            return self.net(image)
        if logits is None or z is None:
            raise ValueError(f"image.cond={self.cond} needs the step's logits and z")
        p = torch.sigmoid(logits.to(image.dtype))
        z = F.interpolate(z.to(image.dtype), size=image.shape[-2:], mode="bilinear", align_corners=False)
        state = torch.cat([p, 4 * p * (1 - p), z], dim=1)
        if self.cond == "concat":
            return self.net(torch.cat([image, state], dim=1))
        s = self.trunk(state)
        h = image
        for i, film in enumerate(self.film):
            conv, act = self.net[2 * i], self.net[2 * i + 1]
            gamma, beta = film(s).chunk(2, dim=1)
            h = act(conv(h) * (1 + gamma) + beta)
        return h


def _conv_gn(c_in, c_out, stride=1):
    return [nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1), nn.GroupNorm(8, c_out), nn.GELU()]


class ImageUNet(nn.Module):
    """image.trunk=unet (B1): normalized image [B, 3, H, W] -> edge features E [B, hidden, H, W].

    Image only (TA ruling 2026-11-18: a CNN inside the loop may see the image). Levels at strides 1, 2, 4, 8
    (trunk_channels), two conv + GroupNorm + GELU per level, bilinear upsampling with skip connections back to
    full resolution, then a 1x1 conv + GELU to `hidden` channels (the same E width as the flat CNN, so the
    tokenizer, head and point head are unchanged). Any H, W: the upsampling follows each skip's size.

    cfg.cond="spade" (U-Net + loop state, docs/experiments/DatedDevelopmentPlans/presentation_plan.md §8): the step's state
    s = [p_t, 4p_t(1-p_t), up(z_t)] goes through one conv (cond_hidden channels), is average-pooled to each decoder
    level, and sets per-pixel gamma/beta there: h = h * (1 + gamma) + beta on the bottleneck and after every
    up-block (after GroupNorm + GELU). The gamma/beta convs are zero-initialized, so it starts as cond=none.
    The encoder half stays image-only. concat is not offered (GroupNorm washes out a mask fed as input).
    """

    def __init__(self, cfg, cz=0) -> None:
        super().__init__()
        if cfg.cond not in ("none", "spade"):
            raise ValueError(f"image.trunk=unet supports image.cond none or spade, got {cfg.cond!r}")
        self.cond = cfg.cond
        ch = tuple(cfg.trunk_channels)
        if len(ch) < 2 or any(c % 8 for c in ch):
            raise ValueError(f"image.trunk_channels needs >= 2 levels, each a multiple of 8 (GroupNorm), got {ch}")
        self.stem = nn.Sequential(*_conv_gn(3, ch[0]), *_conv_gn(ch[0], ch[0]))
        self.down = nn.ModuleList(nn.Sequential(*_conv_gn(a, b, stride=2), *_conv_gn(b, b))
                                  for a, b in zip(ch[:-1], ch[1:]))
        self.up = nn.ModuleList(nn.Sequential(*_conv_gn(b + a, a), *_conv_gn(a, a))
                                for a, b in zip(ch[:-1], ch[1:]))
        self.out = nn.Sequential(nn.Conv2d(ch[0], cfg.hidden, 1), nn.GELU())
        if self.cond == "spade":
            self.trunk = nn.Sequential(nn.Conv2d(2 + cz, cfg.cond_hidden, 3, padding=1), nn.GELU())
            # film[0] on the bottleneck (ch[-1]); film[i] after the up-block that outputs ch[-1 - i]
            self.film = nn.ModuleList(nn.Conv2d(cfg.cond_hidden, 2 * c, 3, padding=1) for c in reversed(ch))
            for conv in self.film:                         # gamma = beta = 0: starts as cond=none
                nn.init.zeros_(conv.weight)
                nn.init.zeros_(conv.bias)

    def _modulate(self, h, s, i):
        if s is None:
            return h
        gamma, beta = self.film[i](F.adaptive_avg_pool2d(s, h.shape[-2:])).chunk(2, dim=1)
        return h * (1 + gamma) + beta

    def forward(self, image, logits=None, z=None):
        s = None
        if self.cond == "spade":
            if logits is None or z is None:
                raise ValueError("image.cond=spade needs the step's logits and z")
            p = torch.sigmoid(logits.to(image.dtype))
            z = F.interpolate(z.to(image.dtype), size=image.shape[-2:], mode="bilinear", align_corners=False)
            s = self.trunk(torch.cat([p, 4 * p * (1 - p), z], dim=1))
        skips = [self.stem(image)]
        for down in self.down:
            skips.append(down(skips[-1]))
        h = self._modulate(skips.pop(), s, 0)
        for i, up in enumerate(reversed(self.up), 1):
            skip = skips.pop()
            h = F.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            h = self._modulate(up(torch.cat([h, skip], dim=1)), s, i)
        return self.out(h)


def build_image_cnn(cfg, cz=0):
    """The image CNN for ImageConfig cfg (image.trunk): the flat full-resolution CNN or the U-Net."""
    if cfg.trunk == "flat":
        return ImageCNN(cfg, cz)
    if cfg.trunk == "unet":
        return ImageUNet(cfg, cz)
    raise ValueError(f"image.trunk must be flat or unet, got {cfg.trunk!r}")
