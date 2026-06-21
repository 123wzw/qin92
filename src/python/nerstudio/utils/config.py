from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional
import yaml
import json
from pathlib import Path


@dataclass
class HashGridConfig:
    num_levels: int = 16
    level_dim: int = 2
    base_resolution: int = 16
    log2_hashmap_size: float = 19
    per_level_scale: float = 1.4472692012329102


@dataclass
class NetworkConfig:
    hash_grid: HashGridConfig = field(default_factory=HashGridConfig)
    input_dim: int = 32
    hidden_dim: int = 64
    num_hidden_layers: int = 2
    output_dim_rgb: int = 3
    output_dim_density: int = 1
    output_dim_semantic: int = 0
    use_semantic: bool = False
    pos_encoding_dirs_deg: int = 4


@dataclass
class RenderConfig:
    num_samples_per_ray: int = 128
    num_levels: int = 4
    near: float = 0.01
    far: float = 10.0
    aabb_scale: float = 1.0
    use_density_grid: bool = True
    density_grid_res: int = 128
    target_fps: int = 30
    target_resolution: tuple = (1920, 1080)


@dataclass
class TrainingConfig:
    batch_size: int = 4096
    learning_rate: float = 1e-2
    lr_decay_rate: float = 0.33
    lr_decay_steps: float = 100000
    max_steps: int = 200000
    preview_every: int = 1000
    save_every: int = 5000
    lambda_sparsity: float = 1e-10
    lambda_distortion: float = 0.005


@dataclass
class SFMPipelineConfig:
    colmap_binary: str = ""
    gpu_index: int = 0
    camera_model: str = "OPENCV"
    quality: str = "medium"
    downscale: int = 1
    auto_scale: bool = True
    near_far_scale: float = 0.9


@dataclass
class SegmentationConfig:
    use_sam: bool = True
    sam_checkpoint: str = ""
    sam_model_type: str = "vit_h"
    device: str = "cuda"
    min_region_pixels: int = 100
    use_semantic_nerf: bool = False
    semantic_classes: List[str] = field(default_factory=list)
    density_threshold: float = 0.3
    edge_density_threshold: float = 0.15
    erosion_iterations: int = 2
    dilation_iterations: int = 1
    min_iou_after_filter: float = 0.5


@dataclass
class LightingConfig:
    enabled: bool = True
    enable_hdri: bool = True
    hdri_path: str = ""
    hdri_intensity: float = 1.0
    hdri_rotation: float = 0.0
    ambient_intensity: float = 0.05
    exposure: float = 1.0
    gamma: float = 2.2
    use_ray_traced_gi: bool = False
    gi_samples: int = 64
    use_light_probes: bool = True
    probe_resolution: int = 8


@dataclass
class WebServerConfig:
    host: str = "127.0.0.1"
    port: int = 8765
    webrtc_udp_min: int = 50000
    webrtc_udp_max: int = 50200
    stun_server: str = "stun:stun.l.google.com:19302"
    enable_https: bool = False
    cert_path: str = ""
    key_path: str = ""


@dataclass
class AppConfig:
    sfm: SFMPipelineConfig = field(default_factory=SFMPipelineConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    lighting: LightingConfig = field(default_factory=LightingConfig)
    server: WebServerConfig = field(default_factory=WebServerConfig)

    @classmethod
    def load(cls, path: str) -> "AppConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls._from_dict(data)

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self._to_dict(), f, allow_unicode=True)

    @classmethod
    def _from_dict(cls, data: Dict[str, Any]) -> "AppConfig":
        def build(cls_type, src):
            if src is None:
                return cls_type()
            fields_map = {}
            for fname, fval in src.items():
                if fname in ("hash_grid", "sfm", "network", "render",
                              "training", "segmentation", "lighting", "server"):
                    continue
                fields_map[fname] = fval
            inst = cls_type(**fields_map)
            if "hash_grid" in src and cls_type is NetworkConfig:
                inst.hash_grid = HashGridConfig(**src["hash_grid"])
            return inst
        cfg = cls()
        if "sfm" in data: cfg.sfm = build(SFMPipelineConfig, data["sfm"])
        if "network" in data: cfg.network = build(NetworkConfig, data["network"])
        if "render" in data: cfg.render = build(RenderConfig, data["render"])
        if "training" in data: cfg.training = build(TrainingConfig, data["training"])
        if "segmentation" in data: cfg.segmentation = build(SegmentationConfig, data["segmentation"])
        if "lighting" in data: cfg.lighting = build(LightingConfig, data["lighting"])
        if "server" in data: cfg.server = build(WebServerConfig, data["server"])
        return cfg

    def _to_dict(self) -> Dict[str, Any]:
        return {
            "sfm": asdict(self.sfm),
            "network": asdict(self.network),
            "render": asdict(self.render),
            "training": asdict(self.training),
            "segmentation": asdict(self.segmentation),
            "lighting": asdict(self.lighting),
            "server": asdict(self.server)
        }
