from __future__ import annotations
from typing import Any, Tuple, Callable

import numpy as np

# ART 1.20.1: PoisoningAttackBackdoor requires `perturbation`
from art.attacks.poisoning import PoisoningAttackBackdoor


class SimpleImageMaskBackdoor(PoisoningAttackBackdoor):
    """
    ART-compatible backdoor for HiddenTriggerBackdoor (ART 1.20.1).
    Must be instance of PoisoningAttackBackdoor and must pass `perturbation` to super().__init__.
    """

    def __init__(
        self,
        trigger_image: np.ndarray,
        trigger_mask: np.ndarray,
        location: str,
        alpha: float,
        scale: float = 1.0,
    ):
        self.location = location
        self.alpha = float(alpha)
        self.scale = float(scale)
        if self.scale <= 0.0:
            raise ValueError("scale must be greater than 0.0")

        trigger_image_u8 = self._ensure_hwc_uint8(trigger_image)
        trigger_mask_u8 = self._ensure_hw_uint8(trigger_mask)

        if abs(self.scale - 1.0) < 1e-6:
            self.trigger_image = trigger_image_u8
            self.trigger_mask = trigger_mask_u8
        else:
            target_h = max(1, int(round(trigger_image_u8.shape[0] * self.scale)))
            target_w = max(1, int(round(trigger_image_u8.shape[1] * self.scale)))
            self.trigger_image = self._resize_nn_hwc_uint8(trigger_image_u8, target_h, target_w)
            self.trigger_mask = self._resize_nn_hw_uint8(trigger_mask_u8, target_h, target_w)

        # IMPORTANT: ART expects a callable perturbation
        super().__init__(perturbation=self._perturbation)

    def _ensure_hwc_uint8(self, img: np.ndarray) -> np.ndarray:
        if img.dtype != np.uint8:
            img = np.clip(img, 0.0, 1.0)
            img = (img * 255.0).astype(np.uint8)
        if img.ndim == 2:
            img = np.stack([img, img, img], axis=-1)
        if img.shape[-1] == 4:
            img = img[..., :3]
        if img.shape[-1] == 1:
            img = np.repeat(img, 3, axis=-1)
        return img

    def _ensure_hw_uint8(self, m: np.ndarray) -> np.ndarray:
        if m.ndim == 3:
            m = m[..., 0]
        if m.dtype != np.uint8:
            m = np.clip(m, 0.0, 1.0)
            m = (m * 255.0).astype(np.uint8)
        return m

    @staticmethod
    def _resize_nn_hw_uint8(mask_hw: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
        in_h, in_w = mask_hw.shape
        if in_h == out_h and in_w == out_w:
            return mask_hw
        ys = (np.linspace(0, in_h - 1, out_h)).astype(np.int64)
        xs = (np.linspace(0, in_w - 1, out_w)).astype(np.int64)
        return mask_hw[ys][:, xs]

    @staticmethod
    def _resize_nn_hwc_uint8(img_hwc: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
        if img_hwc.shape[0] == out_h and img_hwc.shape[1] == out_w:
            return img_hwc
        out_c = img_hwc.shape[2]
        img_hw = img_hwc[..., 0] if out_c == 1 else None
        ys = (np.linspace(0, img_hwc.shape[0] - 1, out_h)).astype(np.int64)
        xs = (np.linspace(0, img_hwc.shape[1] - 1, out_w)).astype(np.int64)
        if out_c == 1:
            out_img = img_hwc[ys][:, xs, 0]
            return out_img[..., np.newaxis]
        else:
            return img_hwc[ys][:, xs, :]

    def _paste(self, img_hwc_uint8: np.ndarray) -> np.ndarray:
        H, W, C = img_hwc_uint8.shape

        trig = self.trigger_image
        # align channels to image
        if trig.shape[-1] != C:
            if C == 1 and trig.shape[-1] == 3:
                w = np.array([0.2989, 0.5870, 0.1140], dtype=np.float32).reshape((1, 1, 3))
                trig = (trig.astype(np.float32) * w).sum(axis=-1, keepdims=True).astype(np.uint8)
            elif C == 3 and trig.shape[-1] == 1:
                trig = np.repeat(trig, 3, axis=-1)
            else:
                raise ValueError(f"trigger channels {trig.shape[-1]} incompatible with image channels {C}")

        th, tw = trig.shape[0], trig.shape[1]
        th = min(th, H)
        tw = min(tw, W)

        if self.location == "top-left":
            top, left = 0, 0
        elif self.location == "top-right":
            top, left = 0, W - tw
        elif self.location == "bottom-left":
            top, left = H - th, 0
        elif self.location == "random":
            top = np.random.randint(0, max(1, H - th + 1))
            left = np.random.randint(0, max(1, W - tw + 1))
        else:
            top, left = H - th, W - tw

        out = img_hwc_uint8.copy()
        patch = out[top : top + th, left : left + tw, :].astype(np.float32)

        trig_use = trig[:th, :tw, :].astype(np.float32)
        mask_use = self.trigger_mask

        # resize mask to match trig/patch
        if mask_use.shape[0] != th or mask_use.shape[1] != tw:
            mask_use = self._resize_nn_hw_uint8(mask_use, th, tw)

        mask = (mask_use > 127).astype(np.float32)[..., None]  # (th,tw,1)

        blended = (1 - self.alpha * mask) * patch + (self.alpha * mask) * trig_use
        out[top : top + th, left : left + tw, :] = np.clip(blended, 0, 255).astype(np.uint8)
        return out

    def _perturbation(self, x: np.ndarray, *args, **kwargs) -> np.ndarray:
        """
        Callable passed into PoisoningAttackBackdoor.
        ART may call with extra args/kwargs; accept and ignore.
        """
        data = np.copy(x)
        x_uint8 = data
        if x_uint8.dtype != np.uint8:
            x_uint8 = np.clip(x_uint8, 0.0, 1.0)
            x_uint8 = (x_uint8 * 255.0).astype(np.uint8)

        for i in range(x_uint8.shape[0]):
            x_uint8[i] = self._paste(x_uint8[i])

        if data.dtype == np.uint8:
            return x_uint8
        return (x_uint8.astype(np.float32) / 255.0).astype(np.float32)

    # keep poison() for compatibility with your own code paths
    def poison(self, x: np.ndarray, y: Any = None, broadcast: bool = True, **kwargs) -> Tuple[np.ndarray, Any]:
        return self._perturbation(x), y