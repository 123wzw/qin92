from __future__ import annotations
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any
from dataclasses import dataclass, field, asdict
import numpy as np

from ..core.datatypes import LightSource, HDRIEnvironment, SceneLighting, SceneDataset, ObjectInstance
from ..utils.config import LightingConfig


class SphericalHarmonics:
    DEGREE = 3
    NUM_COEFS = 16

    @staticmethod
    def evaluate_basis(dirs: np.ndarray) -> np.ndarray:
        dirs = dirs.reshape(-1, 3)
        x, y, z = dirs[:, 0], dirs[:, 1], dirs[:, 2]
        c0 = 0.282095
        c1 = 0.488603
        c2_1 = 1.092548
        c2_2 = 0.315392
        c2_3 = 0.546274
        c3_1 = -0.590044
        c3_2 = 2.890611
        c3_3 = 0.457046
        c3_4 = -1.261531
        Y = np.zeros((dirs.shape[0], SphericalHarmonics.NUM_COEFS), dtype=np.float32)
        Y[:, 0] = c0
        Y[:, 1] = c1 * y
        Y[:, 2] = c1 * z
        Y[:, 3] = c1 * x
        Y[:, 4] = c2_1 * x * y
        Y[:, 5] = c2_1 * y * z
        Y[:, 6] = c2_2 * (3 * z * z - 1)
        Y[:, 7] = c2_1 * x * z
        Y[:, 8] = c2_3 * (x * x - y * y)
        Y[:, 9] = c3_1 * y * (3 * x * x - y * y)
        Y[:, 10] = c3_2 * x * y * z
        Y[:, 11] = c3_3 * y * (4 * z * z - x * x - y * y)
        Y[:, 12] = c3_4 * z * (2 * z * z - 3 * x * x - 3 * y * y)
        Y[:, 13] = c3_3 * x * (4 * z * z - x * x - y * y)
        Y[:, 14] = c3_4 * z * (x * x - y * y)
        Y[:, 15] = c3_1 * x * (x * x - 3 * y * y)
        return Y


class HDRILoader:
    def __init__(self, cfg: LightingConfig):
        self.cfg = cfg
        self._hdri_data: Optional[np.ndarray] = None
        self._sh_coeffs: Optional[np.ndarray] = None
        self._intensity = cfg.hdri_intensity
        self._rotation = cfg.hdri_rotation

    def load(self, path: Optional[str] = None) -> bool:
        p = path or self.cfg.hdri_path
        if not p or not Path(p).exists():
            self._create_default()
            return True
        try:
            import imageio
            img = imageio.imread(p)
            if img.dtype != np.float32:
                img = img.astype(np.float32) / 65535.0 if img.dtype == np.uint16 else img.astype(np.float32) / 255.0
            if img.ndim == 3 and img.shape[-1] == 4:
                img = img[..., :3]
            self._hdri_data = img
            self._precompute_sh()
            return True
        except Exception as e:
            print(f"[HDRI] load failed: {e}")
            self._create_default()
            return False

    def _create_default(self):
        h, w = 256, 512
        theta = np.linspace(0, np.pi, h, dtype=np.float32)
        phi = np.linspace(0, 2 * np.pi, w, dtype=np.float32)
        t, p = np.meshgrid(theta, phi, indexing="ij")
        sky = np.stack([
            0.85 + 0.1 * np.cos(p) * np.sin(t),
            0.9 + 0.05 * np.sin(p) * np.sin(t),
            1.0 - 0.2 * np.abs(t - np.pi / 3)
        ], axis=-1).astype(np.float32)
        self._hdri_data = np.clip(sky, 0, 1.5)
        self._precompute_sh()

    def _precompute_sh(self):
        h, w = self._hdri_data.shape[:2]
        theta = np.linspace(0, np.pi, h, dtype=np.float32)
        phi = np.linspace(0, 2 * np.pi, w, dtype=np.float32)
        t, p = np.meshgrid(theta, phi, indexing="ij")
        dirs = np.stack([
            np.sin(t) * np.cos(p),
            np.sin(t) * np.sin(p),
            np.cos(t)
        ], axis=-1)
        dirs = dirs.reshape(-1, 3)
        Y = SphericalHarmonics.evaluate_basis(dirs)
        rgb = self._hdri_data.reshape(-1, 3)
        weights = np.sin(t).reshape(-1)
        coefs = np.zeros((3, SphericalHarmonics.NUM_COEFS), dtype=np.float32)
        for ch in range(3):
            for k in range(SphericalHarmonics.NUM_COEFS):
                coefs[ch, k] = (Y[:, k] * rgb[:, ch] * weights).sum() / weights.sum()
        self._sh_coeffs = coefs

    def sample(self, dirs: np.ndarray) -> np.ndarray:
        if self._hdri_data is None:
            self._create_default()
        dirs = dirs.reshape(-1, 3)
        norms = np.linalg.norm(dirs, axis=-1, keepdims=True)
        dirs_n = dirs / np.maximum(norms, 1e-8)
        if self._rotation != 0:
            c, s = np.cos(self._rotation), np.sin(self._rotation)
            R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
            dirs_n = dirs_n @ R.T
        theta = np.arccos(np.clip(dirs_n[:, 2], -1, 1))
        phi = np.arctan2(dirs_n[:, 1], dirs_n[:, 0]) % (2 * np.pi)
        h, w = self._hdri_data.shape[:2]
        u = phi / (2 * np.pi) * w
        v = theta / np.pi * h
        i0 = np.floor(v).astype(np.int32).clip(0, h - 2)
        j0 = np.floor(u).astype(np.int32)
        i1 = i0 + 1; j1 = (j0 + 1) % w
        fv = v - i0; fu = u - j0
        fv = fv[..., None]; fu = fu[..., None]
        p00 = self._hdri_data[i0, j0]; p10 = self._hdri_data[i1, j0]
        p01 = self._hdri_data[i0, j1]; p11 = self._hdri_data[i1, j1]
        out = (1 - fv) * ((1 - fu) * p00 + fu * p01) + fv * ((1 - fu) * p10 + fu * p11)
        return out * self._intensity

    def irradiance(self, normals: np.ndarray) -> np.ndarray:
        if self._sh_coeffs is None:
            self._precompute_sh()
        normals = normals.reshape(-1, 3)
        Y = SphericalHarmonics.evaluate_basis(normals)
        result = Y @ self._sh_coeffs.T
        return np.maximum(0, result) * self._intensity

    def set_intensity(self, v: float):
        self._intensity = v

    def set_rotation(self, deg: float):
        self._rotation = np.deg2rad(deg)


class LightingSimulator:
    def __init__(self, cfg: LightingConfig, dataset: SceneDataset):
        self.cfg = cfg
        self.dataset = dataset
        self.scene = SceneLighting(
            hdri=HDRIEnvironment(
                enabled=cfg.enable_hdri,
                path=cfg.hdri_path,
                intensity=cfg.hdri_intensity,
                rotation=cfg.hdri_rotation
            ),
            ambient_intensity=cfg.ambient_intensity,
            exposure=cfg.exposure,
            gamma=cfg.gamma
        )
        self.hdri_loader = HDRILoader(cfg)
        self.hdri_loader.load()
        self._light_probes: Optional[np.ndarray] = None
        self._probe_grid_dims: Tuple[int, int, int] = (4, 4, 4)

    def add_light(self, type: str, position: np.ndarray, intensity: float,
                  color: Optional[np.ndarray] = None,
                  radius: float = 0.0, direction: Optional[np.ndarray] = None,
                  inner_angle: float = 0.0, outer_angle: float = 0.0) -> int:
        new_id = 1 + max([l.id for l in self.scene.lights], default=0)
        light = LightSource(
            id=new_id, type=type,
            position=np.asarray(position, dtype=np.float32),
            intensity=float(intensity),
            color=np.asarray(color or [1.0, 1.0, 1.0], dtype=np.float32),
            radius=float(radius),
            direction=np.asarray(direction, dtype=np.float32) if direction is not None else None,
            inner_angle=float(inner_angle),
            outer_angle=float(outer_angle)
        )
        self.scene.lights.append(light)
        if self.cfg.use_light_probes:
            self._update_light_probes()
        return new_id

    def remove_light(self, light_id: int) -> bool:
        for i, l in enumerate(self.scene.lights):
            if l.id == light_id:
                self.scene.lights.pop(i)
                if self.cfg.use_light_probes:
                    self._update_light_probes()
                return True
        return False

    def update_light(self, light_id: int, **kwargs) -> bool:
        light = next((l for l in self.scene.lights if l.id == light_id), None)
        if light is None: return False
        for k, v in kwargs.items():
            if hasattr(light, k):
                if k in ("position", "color", "direction") and v is not None:
                    setattr(light, k, np.asarray(v, dtype=np.float32))
                else:
                    setattr(light, k, v)
        if self.cfg.use_light_probes:
            self._update_light_probes()
        return True

    def all_lights(self) -> List[LightSource]:
        return list(self.scene.lights)

    def set_hdri_path(self, path: str) -> bool:
        ok = self.hdri_loader.load(path)
        if ok:
            self.scene.hdri.path = path
            self.scene.hdri.enabled = True
        return ok

    def set_hdri_intensity(self, v: float):
        self.scene.hdri.intensity = v
        self.hdri_loader.set_intensity(v)

    def set_hdri_rotation(self, deg: float):
        self.scene.hdri.rotation = deg
        self.hdri_loader.set_rotation(deg)

    def set_ambient(self, v: float):
        self.scene.ambient_intensity = v

    def set_exposure(self, v: float):
        self.scene.exposure = v

    def set_gamma(self, v: float):
        self.scene.gamma = v

    def evaluate_surface(self, points: np.ndarray, normals: np.ndarray,
                          view_dirs: np.ndarray, roughness: float = 0.5,
                          metallic: float = 0.0,
                          albedo: Optional[np.ndarray] = None) -> np.ndarray:
        points = points.reshape(-1, 3)
        normals = normals.reshape(-1, 3)
        view_dirs = view_dirs.reshape(-1, 3)
        N = np.maximum(normals / np.linalg.norm(normals, axis=-1, keepdims=True), 1e-8)
        V = np.maximum(view_dirs / np.linalg.norm(view_dirs, axis=-1, keepdims=True), 1e-8)
        albedo = (np.ones_like(points) if albedo is None else albedo).reshape(-1, 3)
        f0 = 0.04 * (1 - metallic) + albedo * metallic
        F = self._fresnel_schlick(N, V, f0, roughness)

        diffuse = np.zeros_like(albedo)
        specular = np.zeros_like(albedo)

        if self.scene.hdri.enabled:
            kd = (1 - F) * (1 - metallic)
            diffuse = kd * albedo * self.hdri_loader.irradiance(N) / np.pi
            refl_dir = 2 * np.sum(N * V, axis=-1, keepdims=True) * N - V
            rough_prefilter = self._prefilter_env(1 - roughness)
            specular = F * self.hdri_loader.sample(refl_dir) * rough_prefilter

        ambient = self.scene.ambient_intensity * albedo
        direct = self._evaluate_direct_lights(points, N, V, roughness, metallic, albedo, f0)

        total = diffuse + specular + ambient + direct
        return total

    def _evaluate_direct_lights(self, points, N, V, roughness, metallic, albedo, f0) -> np.ndarray:
        result = np.zeros_like(points)
        for light in self.scene.lights:
            L = np.asarray(light.position, dtype=np.float32) - points
            dist = np.linalg.norm(L, axis=-1, keepdims=True)
            L = L / np.maximum(dist, 1e-8)
            if light.type == "directional":
                L = -np.asarray(light.direction or [0, -1, 0], dtype=np.float32).reshape(1, 3)
                att = 1.0
            else:
                r = max(light.radius, 0.01)
                att = (r * r) / (dist * dist + r * r)

            ndl = np.clip(np.sum(N * L, axis=-1, keepdims=True), 0, None)
            H = (L + V) / np.maximum(np.linalg.norm(L + V, axis=-1, keepdims=True), 1e-8)
            ndh = np.clip(np.sum(N * H, axis=-1, keepdims=True), 0, None)

            alpha = max(roughness * roughness, 0.001)
            D = alpha ** 2 / (np.pi * (ndh ** 2 * (alpha ** 2 - 1) + 1) ** 2 + 1e-6)
            F = f0 + (1 - f0) * np.power(1 - np.clip(np.sum(V * H, axis=-1, keepdims=True), 0, 1), 5)
            ndv = np.clip(np.sum(N * V, axis=-1, keepdims=True), 1e-4, None)
            k = (roughness + 1) ** 2 / 8
            G1_l = ndl / (ndl * (1 - k) + k)
            G1_v = ndv / (ndv * (1 - k) + k)
            G = G1_l * G1_v
            spec = D * F * G / np.maximum(4 * ndl * ndv, 1e-4)
            kd = (1 - F) * (1 - metallic)
            diff = kd * albedo / np.pi
            col = np.asarray(light.color, dtype=np.float32).reshape(1, 3)
            result += col * light.intensity * ndl * (diff + spec) * att
        return result

    @staticmethod
    def _fresnel_schlick(N, V, f0, roughness):
        c = 1 - np.clip(np.sum(N * V, axis=-1, keepdims=True), 0, 1)
        return f0 + (1 - f0) * np.power(c, 5)

    @staticmethod
    def _prefilter_env(roughness: float) -> float:
        return 0.2 + 0.8 * (1 - roughness)

    def _update_light_probes(self):
        nx, ny, nz = self._probe_grid_dims
        aabb = self.dataset.aabb
        xs = np.linspace(aabb[0, 0], aabb[1, 0], nx)
        ys = np.linspace(aabb[0, 1], aabb[1, 1], ny)
        zs = np.linspace(aabb[0, 2], aabb[1, 2], nz)
        grid = np.meshgrid(xs, ys, zs, indexing="ij")
        positions = np.stack([g.reshape(-1) for g in grid], axis=-1)
        probes = np.zeros((positions.shape[0], SphericalHarmonics.NUM_COEFS, 3), dtype=np.float32)
        for i, pos in enumerate(positions):
            contribution = np.zeros((SphericalHarmonics.NUM_COEFS, 3), dtype=np.float32)
            for light in self.scene.lights:
                to_light = np.asarray(light.position, dtype=np.float32) - pos
                dist = np.linalg.norm(to_light)
                dir = to_light / max(dist, 1e-8)
                Y = SphericalHarmonics.evaluate_basis(dir.reshape(1, 3))[0]
                r = max(light.radius, 0.01)
                att = (r * r) / (dist * dist + r * r) * light.intensity
                col = np.asarray(light.color, dtype=np.float32)
                contribution += np.outer(Y, col) * att
            probes[i] = contribution
        self._light_probes = probes

    def update_probes_around(self, center: np.ndarray, radius: float = 2.0) -> int:
        if self._light_probes is None:
            self._update_light_probes()
            return int(np.prod(self._probe_grid_dims))

        nx, ny, nz = self._probe_grid_dims
        aabb = self.dataset.aabb
        xs = np.linspace(aabb[0, 0], aabb[1, 0], nx)
        ys = np.linspace(aabb[0, 1], aabb[1, 1], ny)
        zs = np.linspace(aabb[0, 2], aabb[1, 2], nz)

        center = np.asarray(center, dtype=np.float32).reshape(3)

        min_gx = max(0, int(np.floor((center[0] - radius - aabb[0, 0]) / (aabb[1, 0] - aabb[0, 0] + 1e-8) * (nx - 1))))
        max_gx = min(nx - 1, int(np.ceil((center[0] + radius - aabb[0, 0]) / (aabb[1, 0] - aabb[0, 0] + 1e-8) * (nx - 1))))
        min_gy = max(0, int(np.floor((center[1] - radius - aabb[0, 1]) / (aabb[1, 1] - aabb[0, 1] + 1e-8) * (ny - 1))))
        max_gy = min(ny - 1, int(np.ceil((center[1] + radius - aabb[0, 1]) / (aabb[1, 1] - aabb[0, 1] + 1e-8) * (ny - 1))))
        min_gz = max(0, int(np.floor((center[2] - radius - aabb[0, 2]) / (aabb[1, 2] - aabb[0, 2] + 1e-8) * (nz - 1))))
        max_gz = min(nz - 1, int(np.ceil((center[2] + radius - aabb[0, 2]) / (aabb[1, 2] - aabb[0, 2] + 1e-8) * (nz - 1))))

        updated_count = 0

        for gz in range(min_gz, max_gz + 1):
            for gy in range(min_gy, max_gy + 1):
                for gx in range(min_gx, max_gx + 1):
                    pos = np.array([xs[gx], ys[gy], zs[gz]], dtype=np.float32)
                    if np.linalg.norm(pos - center) <= radius:
                        pidx = gz * ny * nz + gy * nz + gx
                        contribution = np.zeros((SphericalHarmonics.NUM_COEFS, 3), dtype=np.float32)
                        for light in self.scene.lights:
                            to_light = np.asarray(light.position, dtype=np.float32) - pos
                            dist = np.linalg.norm(to_light)
                            dir = to_light / max(dist, 1e-8)
                            Y = SphericalHarmonics.evaluate_basis(dir.reshape(1, 3))[0]
                            r = max(light.radius, 0.01)
                            att = (r * r) / (dist * dist + r * r) * light.intensity
                            col = np.asarray(light.color, dtype=np.float32)
                            contribution += np.outer(Y, col) * att
                        self._light_probes[pidx] = contribution
                        updated_count += 1

        return updated_count

    def notify_object_moved(self, obj_id: int, old_position: np.ndarray, new_position: np.ndarray,
                             radius: float = 2.0) -> int:
        total_updated = 0
        total_updated += self.update_probes_around(old_position, radius)
        total_updated += self.update_probes_around(new_position, radius)
        return total_updated

    def sample_light_probe(self, position: np.ndarray) -> np.ndarray:
        if self._light_probes is None:
            self._update_light_probes()
        pos = np.asarray(position, dtype=np.float32).reshape(3)
        aabb = self.dataset.aabb
        nx, ny, nz = self._probe_grid_dims
        coord = np.clip((pos - aabb[0]) / (aabb[1] - aabb[0] + 1e-8), 0, 1)
        i0 = (coord * np.array([nx - 1, ny - 1, nz - 1])).astype(np.int32)
        return self._light_probes[i0[0] * ny * nz + i0[1] * nz + i0[2]]

    def apply_post(self, image: np.ndarray) -> np.ndarray:
        img = image * self.scene.exposure
        img = np.power(np.clip(img, 0, None), 1.0 / self.scene.gamma)
        return np.clip(img, 0, 1)
