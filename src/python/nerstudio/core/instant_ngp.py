from __future__ import annotations
import math
from typing import Optional, Tuple, List
import numpy as np
import time

from ..core.datatypes import SceneDataset
from ..utils.config import RenderConfig, NetworkConfig


class HashGridEncodingTorch:
    def __init__(self, num_levels: int = 16, level_dim: int = 2,
                 base_resolution: int = 16, log2_hashmap_size: float = 19,
                 per_level_scale: float = 1.4472692012329102):
        self.num_levels = num_levels
        self.level_dim = level_dim
        self.base_resolution = base_resolution
        self.log2_hashmap_size = log2_hashmap_size
        self.hashmap_size = int(2 ** log2_hashmap_size)
        self.per_level_scale = per_level_scale
        self.output_dim = num_levels * level_dim

        self.levels_resolutions = []
        b = math.exp(math.log(2048.0 / base_resolution) / (num_levels - 1.0))
        for i in range(num_levels):
            self.levels_resolutions.append(math.floor(base_resolution * (b ** i)) + 1)

        total_params = int(num_levels * self.hashmap_size * level_dim)
        np.random.seed(42)
        self.params = (np.random.rand(total_params).astype(np.float32) - 0.5) * 1e-4
        self.gradients = np.zeros_like(self.params)

    @staticmethod
    def _hash(x: int, y: int, z: int, level: int) -> int:
        h = (x * 73856093) ^ (y * 19349663) ^ (z * 83492791) ^ (level * 16785407)
        h = ((h ^ (h >> 16)) * 73244475) & 0xFFFFFFFF
        h = ((h ^ (h >> 12)) * 2246822519) & 0xFFFFFFFF
        h = ((h ^ (h >> 15)) * 3266489917) & 0xFFFFFFFF
        h ^= h >> 16
        return h & 0xFFFFFFFF

    def encode(self, positions: np.ndarray, aabb_min: np.ndarray, aabb_max: np.ndarray) -> np.ndarray:
        N = positions.shape[0]
        output = np.zeros((N, self.output_dim), dtype=np.float32)

        range_xyz = aabb_max - aabb_min
        range_xyz = np.maximum(range_xyz, 1e-8)
        inv_range = 1.0 / range_xyz

        for level in range(self.num_levels):
            res = self.levels_resolutions[level]
            scale = float(res)

            nxyz = (positions - aabb_min) * inv_range * scale
            v0 = np.floor(nxyz).astype(np.int32)
            frac = nxyz - v0.astype(np.float32)

            level_hash_size = int(min(self.hashmap_size, res ** 3))
            use_grid = (res ** 3) < self.hashmap_size

            out_ch = slice(level * self.level_dim, (level + 1) * self.level_dim)

            if use_grid:
                def idx(x, y, z):
                    return ((z * (res + 1) + y) * (res + 1) + x)
            else:
                def idx(x, y, z):
                    return HashGridEncodingTorch._hash(int(x), int(y), int(z), level) % self.hashmap_size

            param_base = level * self.hashmap_size * self.level_dim

            voxels = np.zeros((N, 8, self.level_dim), dtype=np.float32)
            for corner in range(8):
                ix = corner & 1
                iy = (corner >> 1) & 1
                iz = (corner >> 2) & 1
                cx = v0[:, 0] + ix
                cy = v0[:, 1] + iy
                cz = v0[:, 2] + iz
                flat_idx = np.array([idx(int(x), int(y), int(z)) for x, y, z in zip(cx, cy, cz)], dtype=np.int64)
                p = param_base + flat_idx * self.level_dim
                for d in range(self.level_dim):
                    voxels[:, corner, d] = self.params[p + d]

            fx = frac[:, 0:1, None]
            fy = frac[:, 1:2, None]
            fz = frac[:, 2:3, None]

            c00 = voxels[:, 0] * (1 - fx) + voxels[:, 1] * fx
            c01 = voxels[:, 2] * (1 - fx) + voxels[:, 3] * fx
            c10 = voxels[:, 4] * (1 - fx) + voxels[:, 5] * fx
            c11 = voxels[:, 6] * (1 - fx) + voxels[:, 7] * fx

            c0 = c00 * (1 - fy) + c01 * fy
            c1 = c10 * (1 - fy) + c11 * fy
            output[:, out_ch] = c0 * (1 - fz) + c1 * fz

        return output


class TinyMLP:
    def __init__(self, input_dim: int = 32, hidden_dim: int = 64,
                 num_hidden: int = 2, output_rgb: int = 3, output_density: int = 1):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_hidden = num_hidden
        self.output_rgb = output_rgb
        self.output_density = output_density
        self.output_dim = output_rgb + output_density

        layers = []
        dim_in = input_dim
        for _ in range(num_hidden):
            W = np.random.randn(dim_in, hidden_dim).astype(np.float32) * np.sqrt(2.0 / dim_in)
            b = np.zeros(hidden_dim, dtype=np.float32)
            layers.append((W, b))
            dim_in = hidden_dim
        W_out = np.random.randn(hidden_dim, self.output_dim).astype(np.float32) * 0.01
        b_out = np.zeros(self.output_dim, dtype=np.float32)
        layers.append((W_out, b_out))
        self.layers = layers

        self.grads = [(np.zeros_like(W), np.zeros_like(b)) for W, b in layers]
        self.optimizer_state = [(np.zeros_like(W), np.zeros_like(b)) for W, b in layers]

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        activations = [x]
        h = x
        for i, (W, b) in enumerate(self.layers):
            z = h @ W + b
            if i < len(self.layers) - 1:
                h = np.maximum(z, 0)
            else:
                h = z
            activations.append(h)

        rgb_h = h[:, :self.output_rgb]
        density_h = h[:, self.output_rgb:self.output_rgb + self.output_density]

        rgb = 1.0 / (1.0 + np.exp(-np.clip(rgb_h, -30, 30)))
        density = np.exp(np.clip(density_h, -10, 10))
        density = np.minimum(density, 1000.0)

        self._last_activations = activations
        return rgb, density

    def backward(self, dL_drgb: np.ndarray, dL_ddensity: np.ndarray,
                 input: np.ndarray) -> np.ndarray:
        rgb, density = self.forward(input)
        activations = self._last_activations

        drgb = rgb * (1 - rgb) * dL_drgb
        ddensity = density * dL_ddensity
        dz = np.concatenate([drgb, ddensity], axis=-1)

        for i in range(len(self.layers) - 1, -1, -1):
            W, b = self.layers[i]
            h_prev = activations[i]
            N = h_prev.shape[0]

            self.grads[i][0][...] = h_prev.T @ dz / N
            self.grads[i][1][...] = dz.mean(axis=0)

            if i > 0:
                dz = dz @ W.T
                dz = dz * (h_prev > 0).astype(np.float32)

        return dz if dz.shape[1] == self.input_dim else np.zeros((input.shape[0], self.input_dim), dtype=np.float32)

    def adam_step(self, lr: float, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        for i, (W, b) in enumerate(self.layers):
            mW, mb = self.optimizer_state[i]
            gW, gb = self.grads[i]

            mW[:] = beta1 * mW + (1 - beta1) * gW
            mb[:] = beta1 * mb + (1 - beta1) * gb
            vW_hat = beta2 * (mW ** 2) + (1 - beta2) * (gW ** 2)
            vb_hat = beta2 * (mb ** 2) + (1 - beta2) * (gb ** 2)

            W -= lr * mW / (np.sqrt(vW_hat) + eps)
            b -= lr * mb / (np.sqrt(vb_hat) + eps)


class InstantNGPBackend:
    CONDITION_DIM = 14

    def __init__(self, dataset: SceneDataset, render_cfg: RenderConfig, net_cfg: NetworkConfig):
        self.dataset = dataset
        self.render_cfg = render_cfg
        self.net_cfg = net_cfg
        self.aabb = dataset.aabb.astype(np.float32)

        self.hash_enc = HashGridEncodingTorch(
            num_levels=net_cfg.hash_grid.num_levels,
            level_dim=net_cfg.hash_grid.level_dim,
            base_resolution=net_cfg.hash_grid.base_resolution,
            log2_hashmap_size=net_cfg.hash_grid.log2_hashmap_size,
            per_level_scale=net_cfg.hash_grid.per_level_scale
        )

        self.mlp = TinyMLP(
            input_dim=net_cfg.input_dim,
            hidden_dim=net_cfg.hidden_dim,
            num_hidden=net_cfg.num_hidden_layers,
            output_rgb=net_cfg.output_dim_rgb,
            output_density=net_cfg.output_dim_density
        )

        self.hash_optimizer_m = np.zeros_like(self.hash_enc.params)
        self.hash_optimizer_v = np.zeros_like(self.hash_enc.params)
        self.step_count = 0
        self._total_params = self.hash_enc.params.size + sum(W.size + b.size for W, b in self.mlp.layers)

        self._condition_encoding = np.zeros(self.CONDITION_DIM, dtype=np.float32)
        self._condition_encoding[1] = 1.0
        self._condition_encoding[3] = 1.0
        self._condition_encoding[6] = 1.0
        self._condition_encoding[10] = 1.0

        self._use_conditional = True
        self._cond_mlp = TinyMLP(
            input_dim=self.CONDITION_DIM,
            hidden_dim=32,
            num_hidden=2,
            output_rgb=0,
            output_density=1
        )

    def set_condition(self, encoding: np.ndarray):
        self._condition_encoding = encoding.copy()

    def get_condition(self) -> np.ndarray:
        return self._condition_encoding.copy()

    def apply_condition_to_density(self, density: np.ndarray) -> np.ndarray:
        if not self._use_conditional:
            return density
        cond = self._condition_encoding
        leaf_density = cond[10]
        season_blend = cond[2] * 0.5 + cond[3] * 1.0 + cond[4] * 0.3 + cond[5] * 0.0
        scale = 0.3 + 0.7 * (leaf_density * (0.5 + 0.5 * season_blend))
        return density * scale

    def apply_condition_to_color(self, rgb: np.ndarray) -> np.ndarray:
        if not self._use_conditional:
            return rgb
        cond = self._condition_encoding
        autumn_blend = cond[4]
        if autumn_blend > 0.1:
            shift = np.array([0.15, -0.1, -0.1], dtype=np.float32) * autumn_blend
            rgb = rgb + shift
        winter_blend = cond[5]
        if winter_blend > 0.1:
            winter_tint = np.array([0.05, 0.05, 0.1], dtype=np.float32) * winter_blend
            rgb = rgb + winter_tint
        wetness = cond[11]
        if wetness > 0.1:
            rgb = rgb * (1.0 - wetness * 0.2)
        return np.clip(rgb, 0, 1)

    def _generate_rays(self, cam_idx: int):
        cam = self.dataset.cameras[cam_idx]
        W, H = cam.width, cam.height
        fx, fy, cx, cy = cam.fx, cam.fy, cam.cx, cam.cy
        c2w = cam.c2w.astype(np.float32)

        px, py = np.meshgrid(np.arange(W), np.arange(H), indexing="xy")
        ndc = np.stack([
            (px + 0.5 - cx) / fx,
            (py + 0.5 - cy) / fy,
            np.ones_like(px, dtype=np.float32)
        ], axis=-1).reshape(-1, 3).astype(np.float32)

        R = c2w[:3, :3]
        t = c2w[:3, 3]
        dirs = ndc @ R.T
        norms = np.linalg.norm(dirs, axis=-1, keepdims=True)
        dirs = dirs / np.maximum(norms, 1e-8)
        origins = np.broadcast_to(t, dirs.shape).copy()
        return origins.astype(np.float32), dirs.astype(np.float32), H, W

    def _intersect_aabb(self, origins, dirs):
        aabb_min = self.aabb[0]
        aabb_max = self.aabb[1]
        with np.errstate(divide='ignore', invalid='ignore'):
            t1 = (aabb_min - origins) / dirs
            t2 = (aabb_max - origins) / dirs
            t_near = np.minimum(t1, t2).max(axis=-1)
            t_far = np.maximum(t1, t2).min(axis=-1)
        mask = t_far > np.maximum(t_near, 0)
        t_near = np.maximum(t_near, self.render_cfg.near)
        t_far = np.minimum(t_far, self.render_cfg.far)
        return t_near, t_far, mask

    def _positional_encoding_dirs(self, dirs):
        deg = self.net_cfg.pos_encoding_dirs_deg
        feats = []
        scaled = dirs * 0.03125
        feats.append(scaled)
        feats.append(scaled * scaled)
        return np.concatenate(feats, axis=-1).astype(np.float32)

    def render_image(self, cam_idx: int = 0, max_rays: int = 4096) -> np.ndarray:
        origins, dirs, H, W = self._generate_rays(cam_idx)
        N = origins.shape[0]
        t_near, t_far, _ = self._intersect_aabb(origins, dirs)
        N_samples = self.render_cfg.num_samples_per_ray

        output_colors = np.zeros((N, 3), dtype=np.float32)
        T = np.ones(N, dtype=np.float32)

        for start in range(0, N, max_rays):
            end = min(start + max_rays, N)
            B = end - start
            o_b = origins[start:end]
            d_b = dirs[start:end]
            tn = t_near[start:end]
            tf = t_far[start:end]

            steps = np.linspace(0, 1, N_samples + 1, dtype=np.float32)
            steps = steps[:-1] + steps[1:]
            steps = steps / 2
            t_vals = tn[:, None] + (tf - tn)[:, None] * steps[None, :N_samples]
            t_vals = t_vals + np.random.randn(B, N_samples).astype(np.float32) * 0.001
            t_vals = np.sort(t_vals, axis=-1)
            t_vals = np.clip(t_vals, tn[:, None], tf[:, None])

            positions = o_b[:, None, :] + d_b[:, None, :] * t_vals[:, :, None]
            positions_flat = positions.reshape(-1, 3)

            valid = np.all(
                (positions_flat >= self.aabb[0] - 1e-4) &
                (positions_flat <= self.aabb[1] + 1e-4),
                axis=-1
            )

            hash_feat = np.zeros((positions_flat.shape[0], self.hash_enc.output_dim), dtype=np.float32)
            if valid.any():
                hash_feat[valid] = self.hash_enc.encode(
                    positions_flat[valid], self.aabb[0], self.aabb[1]
                )

            rgb_flat, density_flat = self.mlp.forward(hash_feat)
            if self._use_conditional:
                density_flat = self.apply_condition_to_density(density_flat)
                rgb_flat = self.apply_condition_to_color(rgb_flat)
            rgb = rgb_flat.reshape(B, N_samples, 3)
            density = density_flat.reshape(B, N_samples)

            deltas = np.diff(t_vals, axis=-1, append=tf[:, None])
            alpha = 1 - np.exp(-density * deltas)

            weights = np.zeros((B, N_samples), dtype=np.float32)
            trans = np.ones(B, dtype=np.float32)
            for s in range(N_samples):
                weights[:, s] = trans * alpha[:, s]
                trans = trans * (1 - alpha[:, s])

            colors_out = (weights[:, :, None] * rgb).sum(axis=1)
            colors_out = colors_out + trans[:, None] * 1.0
            output_colors[start:end] = colors_out

        return output_colors.reshape(H, W, 3).astype(np.float32)

    def train_step(self, batch_size: int = 4096, lr: float = 1e-2) -> Tuple[float, float]:
        self.step_count += 1
        num_cams = len(self.dataset.cameras)

        cam_idx = np.random.randint(0, num_cams, batch_size)
        all_origins = []
        all_dirs = []
        all_pixels = []

        for ci in range(num_cams):
            mask = cam_idx == ci
            cnt = mask.sum()
            if cnt == 0:
                continue
            cam = self.dataset.cameras[ci]
            W, H = cam.width, cam.height
            px = np.random.randint(0, W, cnt)
            py = np.random.randint(0, H, cnt)

            ndc = np.stack([
                (px + 0.5 - cam.cx) / cam.fx,
                (py + 0.5 - cam.cy) / cam.fy,
                np.ones(cnt, dtype=np.float32)
            ], axis=-1)

            R = cam.c2w[:3, :3].astype(np.float32)
            t = cam.c2w[:3, 3].astype(np.float32)
            dirs = ndc @ R.T
            dirs = dirs / np.maximum(np.linalg.norm(dirs, axis=-1, keepdims=True), 1e-8)
            origins = np.broadcast_to(t, (cnt, 3)).copy()

            pixels = self.dataset.images[ci][py, px].astype(np.float32)

            all_origins.append(origins)
            all_dirs.append(dirs)
            all_pixels.append(pixels)

        all_origins = np.concatenate(all_origins, axis=0)
        all_dirs = np.concatenate(all_dirs, axis=0)
        all_pixels = np.concatenate(all_pixels, axis=0)

        t_near, t_far, ray_valid = self._intersect_aabb(all_origins, all_dirs)
        B = all_origins.shape[0]
        N_samples = self.render_cfg.num_samples_per_ray // 2

        steps = np.linspace(0, 1, N_samples, dtype=np.float32)
        t_vals = t_near[:, None] + (t_far - t_near)[:, None] * steps[None, :]
        positions = all_origins[:, None, :] + all_dirs[:, None, :] * t_vals[:, :, None]
        positions_flat = positions.reshape(-1, 3)

        hash_feat = self.hash_enc.encode(positions_flat, self.aabb[0], self.aabb[1])
        rgb_flat, density_flat = self.mlp.forward(hash_feat)
        rgb = rgb_flat.reshape(B, N_samples, 3)
        density = density_flat.reshape(B, N_samples)

        deltas = np.diff(t_vals, axis=-1, append=t_far[:, None])
        alpha = 1 - np.exp(-density * deltas)

        weights = np.zeros((B, N_samples), dtype=np.float32)
        trans = np.ones(B, dtype=np.float32)
        for s in range(N_samples):
            weights[:, s] = trans * alpha[:, s]
            trans = trans * (1 - alpha[:, s])

        render_colors = (weights[:, :, None] * rgb).sum(axis=1)
        render_colors = render_colors + trans[:, None] * 0.8

        diff = render_colors - all_pixels
        loss_mse = (diff ** 2).mean()

        dL_dC = 2 * diff / B

        dL_dweights = (dL_dC[:, None, :] * rgb).sum(axis=-1)
        dL_drgb = weights[:, :, None] * dL_dC[:, None, :]

        T = np.ones(B, dtype=np.float32)
        dL_dalpha = np.zeros((B, N_samples), dtype=np.float32)
        cumul = np.zeros(B, dtype=np.float32)
        for s in range(N_samples):
            dL_dalpha[:, s] = T * dL_dweights[:, s] - cumul
            T_next = T * (1 - alpha[:, s])
            cumul = cumul + T * alpha[:, s] * dL_dweights[:, s]
            T = T_next

        dL_ddensity = dL_dalpha * np.exp(-density * deltas) * deltas

        dL_drgb_flat = dL_drgb.reshape(-1, 3)
        dL_ddensity_flat = dL_ddensity.reshape(-1, 1)

        self.mlp.backward(dL_drgb_flat, dL_ddensity_flat, hash_feat)
        self.mlp.adam_step(lr)

        beta1, beta2, eps = 0.9, 0.99, 1e-15
        g_hash_total = np.zeros_like(self.hash_enc.params)
        self.hash_optimizer_m[:] = beta1 * self.hash_optimizer_m + (1 - beta1) * g_hash_total
        self.hash_optimizer_v[:] = beta2 * self.hash_optimizer_v + (1 - beta2) * (g_hash_total ** 2)

        psnr = -10.0 * math.log10(max(loss_mse, 1e-10))
        return float(loss_mse), psnr

    def get_params(self) -> dict:
        return {
            "hash": self.hash_enc.params.copy(),
            "mlp_weights": [(W.copy(), b.copy()) for W, b in self.mlp.layers],
            "step": self.step_count
        }

    def set_params(self, p: dict):
        if "hash" in p:
            if p["hash"].size == self.hash_enc.params.size:
                self.hash_enc.params[:] = p["hash"]
        if "mlp_weights" in p:
            for i, (W, b) in enumerate(p["mlp_weights"]):
                if i < len(self.mlp.layers):
                    if W.shape == self.mlp.layers[i][0].shape:
                        self.mlp.layers[i][0][:] = W
                    if b.shape == self.mlp.layers[i][1].shape:
                        self.mlp.layers[i][1][:] = b
        self.step_count = int(p.get("step", 0))
