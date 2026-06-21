from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np


@dataclass
class CameraPose:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    c2w: np.ndarray

    @property
    def k(self) -> np.ndarray:
        return np.array([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1]
        ], dtype=np.float64)


@dataclass
class SceneDataset:
    images: List[np.ndarray]
    cameras: List[CameraPose]
    image_paths: List[str]
    aabb: np.ndarray
    bounds: np.ndarray
    split: str = "train"
    scale: float = 1.0
    scene_center: np.ndarray = field(default_factory=lambda: np.zeros(3))


@dataclass
class TrainingMetrics:
    step: int = 0
    loss: float = 0.0
    psnr: float = 0.0
    psnr_ema: float = 0.0
    lr: float = 0.0
    it_per_sec: float = 0.0
    preview_image: Optional[np.ndarray] = None


@dataclass
class BoundingBox:
    min_corner: np.ndarray
    max_corner: np.ndarray

    @property
    def center(self) -> np.ndarray:
        return (self.min_corner + self.max_corner) / 2

    @property
    def size(self) -> np.ndarray:
        return self.max_corner - self.min_corner

    def points(self) -> np.ndarray:
        xs = [self.min_corner[0], self.max_corner[0]]
        ys = [self.min_corner[1], self.max_corner[1]]
        zs = [self.min_corner[2], self.max_corner[2]]
        return np.array([[x, y, z] for x in xs for y in ys for z in zs])


@dataclass
class ObjectInstance:
    id: int
    name: str
    mask: np.ndarray
    bounding_box: BoundingBox
    transform: np.ndarray = field(default_factory=lambda: np.eye(4))
    material: "MaterialOverride" = field(default_factory=lambda: MaterialOverride())
    semantic_label: str = "object"


@dataclass
class MaterialOverride:
    enabled: bool = False
    base_color: np.ndarray = field(default_factory=lambda: np.ones(3))
    roughness: float = 0.5
    metallic: float = 0.0
    specular: float = 0.5
    ior: float = 1.45


@dataclass
class LightSource:
    id: int
    type: str
    position: np.ndarray
    intensity: float
    color: np.ndarray
    radius: float = 0.0
    direction: Optional[np.ndarray] = None
    inner_angle: float = 0.0
    outer_angle: float = 0.0


@dataclass
class HDRIEnvironment:
    enabled: bool = True
    path: str = ""
    intensity: float = 1.0
    rotation: float = 0.0


@dataclass
class SceneLighting:
    hdri: HDRIEnvironment = field(default_factory=HDRIEnvironment)
    lights: List[LightSource] = field(default_factory=list)
    ambient_intensity: float = 0.05
    exposure: float = 1.0
    gamma: float = 2.2


@dataclass
class EditAction:
    action_type: str
    object_id: int
    old_state: dict
    new_state: dict
    timestamp: float = 0.0
