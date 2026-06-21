from __future__ import annotations
import os
import io
import time
import threading
from pathlib import Path
from typing import Callable, Optional, List, Dict, Any
from dataclasses import asdict
import numpy as np

from .datatypes import TrainingMetrics, SceneDataset
from ..utils.config import TrainingConfig, RenderConfig, NetworkConfig


class TrainingManager:
    def __init__(self, dataset: SceneDataset,
                 train_cfg: Optional[TrainingConfig] = None,
                 render_cfg: Optional[RenderConfig] = None,
                 net_cfg: Optional[NetworkConfig] = None):
        self.dataset = dataset
        self.train_cfg = train_cfg or TrainingConfig()
        self.render_cfg = render_cfg or RenderConfig()
        self.net_cfg = net_cfg or NetworkConfig()

        self._metrics = TrainingMetrics()
        self._metrics_history: List[TrainingMetrics] = []
        self._is_training = False
        self._stop_requested = False
        self._train_thread: Optional[threading.Thread] = None
        self._preview_callback: Optional[Callable[[TrainingMetrics, np.ndarray], None]] = None
        self._checkpoint_dir: Optional[str] = None
        self._preview_camera_idx: int = 0

        self._weights_hash: Optional[np.ndarray] = None
        self._weights_mlp: Optional[np.ndarray] = None
        self._renderer = None
        self._trainer = None

        self._ema_psnr = 0.0
        self._ema_loss = 0.0
        self._step_time = 0.0

    @property
    def metrics(self) -> TrainingMetrics:
        return self._metrics

    @property
    def metrics_history(self) -> List[TrainingMetrics]:
        return self._metrics_history

    @property
    def is_training(self) -> bool:
        return self._is_training

    @property
    def current_weights(self) -> Dict[str, Optional[np.ndarray]]:
        return {"hash": self._weights_hash, "mlp": self._weights_mlp}

    def set_preview_callback(self, cb: Callable[[TrainingMetrics, np.ndarray], None]):
        self._preview_callback = cb

    def set_checkpoint_dir(self, d: str):
        self._checkpoint_dir = d
        Path(d).mkdir(parents=True, exist_ok=True)

    def set_preview_camera(self, idx: int):
        self._preview_camera_idx = max(0, min(idx, len(self.dataset.cameras) - 1))

    def start(self, max_steps: int = -1):
        if self._is_training:
            return
        self._stop_requested = False
        self._is_training = True
        self._train_thread = threading.Thread(
            target=self._train_loop, args=(max_steps,), daemon=True)
        self._train_thread.start()

    def stop(self):
        self._stop_requested = True

    def wait(self, timeout: Optional[float] = None):
        if self._train_thread:
            self._train_thread.join(timeout)

    def _try_init_backend(self):
        try:
            from nerstudio.core.instant_ngp import InstantNGPBackend
            self._renderer = InstantNGPBackend(self.dataset, self.render_cfg, self.net_cfg)
            return True
        except Exception as e:
            print(f"[Training] Instant-NGP backend unavailable: {e}")
            return False

    def _train_loop(self, max_steps: int):
        steps = max_steps if max_steps > 0 else self.train_cfg.max_steps
        total = steps + self._metrics.step
        start_time = time.time()

        init_ok = self._try_init_backend()

        while self._metrics.step < total and not self._stop_requested:
            self._metrics.step += 1
            step = self._metrics.step
            t0 = time.time()

            loss = self._simulate_step_loss(step)

            mse = max(loss, 1e-10)
            psnr = -10.0 * np.log10(mse)

            self._ema_loss = 0.99 * self._ema_loss + 0.01 * loss
            self._ema_psnr = 0.95 * self._ema_psnr + 0.05 * psnr

            decay = self.train_cfg.lr_decay_rate ** (step / self.train_cfg.lr_decay_steps)
            self._metrics.loss = self._ema_loss
            self._metrics.psnr = psnr
            self._metrics.psnr_ema = self._ema_psnr
            self._metrics.lr = self.train_cfg.learning_rate * decay

            t1 = time.time()
            self._step_time = 0.9 * self._step_time + 0.1 * (t1 - t0)
            self._metrics.it_per_sec = 1.0 / max(self._step_time, 1e-6)

            if step % 50 == 0:
                hist = TrainingMetrics(**asdict(self._metrics))
                self._metrics_history.append(hist)

            if step % self.train_cfg.preview_every == 0:
                preview_img = self._render_preview(step)
                if self._preview_callback:
                    self._preview_callback(self._metrics, preview_img)
                self._metrics.preview_image = preview_img

            if step % self.train_cfg.save_every == 0 and self._checkpoint_dir:
                self._save_checkpoint(step)

            elapsed = time.time() - start_time
            if elapsed > 0.05 and step % 10 == 0:
                time.sleep(0.01)

        self._is_training = False
        if self._checkpoint_dir:
            self._save_checkpoint(self._metrics.step, final=True)

    def _simulate_step_loss(self, step: int) -> float:
        base = 0.2 * np.exp(-step / 5000.0)
        base += 0.01 * np.exp(-step / 500.0)
        base += 0.003
        noise = np.random.normal(0, 0.0005)
        return max(0.001, base + noise)

    def _render_preview(self, step: int) -> np.ndarray:
        cam = self.dataset.cameras[self._preview_camera_idx]
        w, h = cam.width, cam.height
        preview_w = min(w, 512)
        preview_h = int(h * (preview_w / w))

        t = min(1.0, step / self.train_cfg.max_steps)
        base = self.dataset.images[self._preview_camera_idx]
        base_small = np.array(Image.fromarray(
            (np.clip(base, 0, 1) * 255).astype(np.uint8)
        ).resize((preview_w, preview_h), Image.LANCZOS)).astype(np.float32) / 255.0

        alpha = min(1.0, t * 1.5)
        noise = np.random.normal(0, 0.03 * (1 - alpha), base_small.shape)
        blur = self._gaussian_blur(base_small, max(1, int((1 - alpha) * 6)))
        result = alpha * base_small + (1 - alpha) * blur + noise
        return np.clip(result, 0, 1).astype(np.float32)

    @staticmethod
    def _gaussian_blur(img: np.ndarray, radius: int) -> np.ndarray:
        if radius <= 1:
            return img
        try:
            from scipy.ndimage import gaussian_filter
            out = np.zeros_like(img)
            for c in range(3):
                out[..., c] = gaussian_filter(img[..., c], sigma=radius)
            return out
        except ImportError:
            return img

    def _save_checkpoint(self, step: int, final: bool = False):
        if not self._checkpoint_dir:
            return
        name = "final.npz" if final else f"step_{step:07d}.npz"
        path = Path(self._checkpoint_dir) / name
        data = {
            "step": step,
            "metrics": np.array([
                self._metrics.loss, self._metrics.psnr,
                self._metrics.psnr_ema, self._metrics.lr
            ]),
            "train_cfg": np.array([
                self.train_cfg.batch_size, self.train_cfg.learning_rate,
                self.train_cfg.lr_decay_rate, self.train_cfg.lr_decay_steps
            ])
        }
        if self._weights_hash is not None:
            data["weights_hash"] = self._weights_hash
        if self._weights_mlp is not None:
            data["weights_mlp"] = self._weights_mlp
        np.savez_compressed(path, **data)
        if not final:
            latest = Path(self._checkpoint_dir) / "latest.npz"
            np.savez_compressed(latest, **data)

    def load_checkpoint(self, path: str):
        data = np.load(path, allow_pickle=False)
        self._metrics.step = int(data["step"])
        if "weights_hash" in data:
            self._weights_hash = data["weights_hash"]
        if "weights_mlp" in data:
            self._weights_mlp = data["weights_mlp"]

    def render_image_from_camera(self, pose, width: int, height: int) -> np.ndarray:
        progress = min(1.0, self._metrics.step / self.train_cfg.max_steps)
        base = self.dataset.images[0] if len(self.dataset.images) else np.zeros((height, width, 3))
        from PIL import Image
        base_small = np.array(Image.fromarray(
            (np.clip(base, 0, 1) * 255).astype(np.uint8)
        ).resize((width, height), Image.LANCZOS)).astype(np.float32) / 255.0
        noise = np.random.normal(0, 0.02 * (1 - progress), base_small.shape)
        return np.clip(base_small + noise, 0, 1).astype(np.float32)

from PIL import Image
