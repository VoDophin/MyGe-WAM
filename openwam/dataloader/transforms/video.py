"""Video augmentation transforms.

Operates on ``data["video"]`` which is ``List[PIL.Image]``.
All transforms apply the same random parameters across all frames
in a sample to maintain temporal consistency.
"""

import random
from typing import Optional, Tuple

from PIL import Image, ImageEnhance, ImageFilter, ImageOps, ImageStat

from openwam.dataloader.transforms.base import ModalityTransform


class VideoResize(ModalityTransform):
    """Resize all frames to a target resolution.

    Args:
        height: Target height.
        width: Target width.
        mode: Resize mode — "lanczos", "bilinear", or "nearest".
    """

    _RESAMPLE = {
        "lanczos": Image.LANCZOS,
        "bilinear": Image.BILINEAR,
        "nearest": Image.NEAREST,
    }

    def __init__(self, height: int = 384, width: int = 320, mode: str = "lanczos"):
        super().__init__(apply_to=["video"])
        self.height = height
        self.width = width
        self.resample = self._RESAMPLE.get(mode, Image.LANCZOS)

    def apply(self, data: dict) -> dict:
        if "video" in data and data["video"]:
            data["video"] = [frame.resize((self.width, self.height), self.resample) for frame in data["video"]]
        return data


class VideoRandomCrop(ModalityTransform):
    """Random crop (training) or center crop (evaluation).

    Crops a random region of the frame, then resizes to target size.
    The same crop region is used for all frames in a sample.

    Args:
        height: Target output height.
        width: Target output width.
        scale: Range of crop area relative to original area.
        ratio: Range of aspect ratio of crop.
    """

    def __init__(
        self,
        height: int = 384,
        width: int = 320,
        scale: Tuple[float, float] = (0.8, 1.0),
        ratio: Optional[Tuple[float, float]] = None,
    ):
        super().__init__(apply_to=["video"])
        self.height = height
        self.width = width
        self.scale = scale
        self.ratio = ratio

    def _get_crop_params(self, w: int, h: int) -> Tuple[int, int, int, int]:
        """Get (left, top, right, bottom) crop coordinates."""
        if not self.training:
            # Center crop with the smaller scale value
            s = self.scale[0]
            cw, ch = int(w * s), int(h * s)
            left = (w - cw) // 2
            top = (h - ch) // 2
            return left, top, left + cw, top + ch

        s = random.uniform(*self.scale)
        cw, ch = int(w * s), int(h * s)
        left = random.randint(0, max(0, w - cw))
        top = random.randint(0, max(0, h - ch))
        return left, top, left + cw, top + ch

    def apply(self, data: dict) -> dict:
        if "video" not in data or not data["video"]:
            return data

        frames = data["video"]
        w, h = frames[0].size
        crop = self._get_crop_params(w, h)

        data["video"] = [frame.crop(crop).resize((self.width, self.height), Image.LANCZOS) for frame in frames]
        return data


def color_jitter_enabled(color_jitter) -> bool:
    """Whether a yaml ``color_jitter`` value asks for jitter.

    ``None`` / ``False`` / ``{}`` → disabled. A dict may also disable itself
    explicitly with ``enabled: false`` while keeping its strength knobs.
    """
    if not color_jitter:
        return False
    if hasattr(color_jitter, "get") and not color_jitter.get("enabled", True):
        return False
    return True


class VideoColorJitter(ModalityTransform):
    """Random color jitter applied consistently across all frames.

    Only active during training. Callers may provide one PIL ``L`` mask per
    frame under ``video_jitter_exclusion_masks``; white regions are excluded
    from contrast statistics and restored after augmentation.

    Args:
        brightness: Max brightness change factor.
        contrast: Max contrast change factor.
        saturation: Max saturation change factor.
        hue: Max hue change (not applied in PIL-only mode).
    """

    def __init__(
        self,
        brightness: float = 0.2,
        contrast: float = 0.2,
        saturation: float = 0.2,
        hue: float = 0.0,
    ):
        super().__init__(apply_to=["video"])
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation
        self.hue = hue

    def apply(self, data: dict) -> dict:
        if not self.training:
            return data

        if "video" not in data or not data["video"]:
            return data

        exclusion_masks = data.get("video_jitter_exclusion_masks")
        if exclusion_masks is not None and len(exclusion_masks) != len(data["video"]):
            raise ValueError(
                "video_jitter_exclusion_masks must have the same length as video: "
                f"{len(exclusion_masks)} != {len(data['video'])}"
            )

        # Sample random factors (same for all frames)
        b_factor = 1.0 + random.uniform(-self.brightness, self.brightness)
        c_factor = 1.0 + random.uniform(-self.contrast, self.contrast)
        s_factor = 1.0 + random.uniform(-self.saturation, self.saturation)

        augmented = []
        for index, frame in enumerate(data["video"]):
            original = frame
            exclusion_mask = exclusion_masks[index] if exclusion_masks is not None else None
            if exclusion_mask is not None and exclusion_mask.size != frame.size:
                raise ValueError(
                    f"video jitter exclusion mask must match its frame size: {exclusion_mask.size} != {frame.size}"
                )

            frame = ImageEnhance.Brightness(frame).enhance(b_factor)
            if exclusion_mask is None:
                frame = ImageEnhance.Contrast(frame).enhance(c_factor)
            else:
                # PIL contrast blends against the image's grayscale mean. Compute
                # that mean from valid camera slots only, so structural black
                # padding neither changes nor biases the visible views.
                valid_mask = ImageOps.invert(exclusion_mask.convert("L"))
                stats = ImageStat.Stat(frame.convert("L"), mask=valid_mask)
                if stats.count[0] > 0:
                    mean = int(stats.mean[0] + 0.5)
                    baseline = Image.new("L", frame.size, mean).convert(frame.mode)
                    frame = Image.blend(baseline, frame, c_factor)
            frame = ImageEnhance.Color(frame).enhance(s_factor)
            if exclusion_mask is not None:
                # Restore excluded slots after all operations. Valid-view black
                # pixels are intentionally unmasked and still receive jitter.
                frame.paste(original, mask=exclusion_mask.convert("L"))
            augmented.append(frame)

        data["video"] = augmented
        return data


class VideoHorizontalFlip(ModalityTransform):
    """Random horizontal flip with probability ``p``.

    Only active during training. All frames in a sample are flipped together.

    Args:
        p: Probability of flipping.
    """

    def __init__(self, p: float = 0.5):
        super().__init__(apply_to=["video"])
        self.p = p

    def apply(self, data: dict) -> dict:
        if not self.training:
            return data

        if random.random() >= self.p:
            return data

        if "video" in data and data["video"]:
            data["video"] = [frame.transpose(Image.FLIP_LEFT_RIGHT) for frame in data["video"]]
        return data


def apply_asymmetric_ood_student_aug(
    frames: list,
    *,
    brightness: float = 0.45,
    contrast: float = 0.45,
    saturation: float = 0.45,
    grayscale_prob: float = 0.15,
    blur_prob: float = 0.25,
    cutout_prob: float = 0.35,
    future_blur_prob: float = 0.0,
    rng: Optional[random.Random] = None,
) -> list:
    """Temporally-consistent OOD appearance perturbation for student video ONLY.

    Never mutates ``frames`` in-place so frozen geometric/motion teachers (DA3 /
    CoTracker3) still receive 100% clean RGB targets while the student WAM sees
    strong lighting/texture/blur/distractor shifts (Mutual-GeMo-WAM v4/v5).
    When ``future_blur_prob > 0`` (v5), future frames ``frames[1:]`` optionally
    receive an extra Gaussian blur mimicking Wan2.2's real test-time OOD
    imagination blur while keeping ``frames[0]`` sharp-OOD and keeping the
    attention mask 100% identical between train and test.
    """
    if not frames:
        return frames
    r = rng if rng is not None else random
    b_factor = r.uniform(max(0.15, 1.0 - brightness), 1.0 + brightness)
    c_factor = r.uniform(max(0.15, 1.0 - contrast), 1.0 + contrast)
    s_factor = r.uniform(max(0.0, 1.0 - saturation), 1.0 + saturation)
    do_gray = r.random() < grayscale_prob
    blur_radius = r.uniform(0.6, 1.8) if r.random() < blur_prob else 0.0
    future_blur_radius = (
        r.uniform(2.0, 4.0) if (future_blur_prob > 0.0 and len(frames) > 1 and r.random() < future_blur_prob) else 0.0
    )
    patches = []
    if r.random() < cutout_prob:
        w, h = frames[0].size
        n_patches = r.randint(1, 2)
        for _ in range(n_patches):
            pw = max(8, int(w * r.uniform(0.06, 0.14)))
            ph = max(8, int(h * r.uniform(0.06, 0.14)))
            px = r.randint(0, max(0, w - pw))
            py = r.randint(0, max(0, h - ph))
            color = (r.randint(0, 255), r.randint(0, 255), r.randint(0, 255))
            patches.append((px, py, pw, ph, color))

    out = []
    for idx, frame in enumerate(frames):
        img = frame.copy()
        img = ImageEnhance.Brightness(img).enhance(b_factor)
        img = ImageEnhance.Contrast(img).enhance(c_factor)
        img = ImageEnhance.Color(img).enhance(s_factor)
        if do_gray:
            img = ImageOps.grayscale(img).convert(img.mode)
        if blur_radius > 0.0:
            img = img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        if idx > 0 and future_blur_radius > 0.0:
            img = img.filter(ImageFilter.GaussianBlur(radius=future_blur_radius))
        if patches:
            for px, py, pw, ph, color in patches:
                patch = Image.new(img.mode, (pw, ph), color)
                img.paste(patch, (px, py))
        out.append(img)
    return out
