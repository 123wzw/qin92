from __future__ import annotations
import os
import io
import json
import shutil
import time
from pathlib import Path
from typing import Optional, Dict, Any, List
from dataclasses import asdict
import numpy as np

from ..core.datatypes import SceneDataset, CameraPose, ObjectInstance, EditAction, LightSource
from ..utils.config import AppConfig
from ..editing.scene_editor import SceneEditManager


class ProjectFileManager:
    VERSION = "1.0.0"
    EXT = ".nerproj"

    def __init__(self, workspace_dir: str):
        self.workspace = Path(workspace_dir)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.project_file = self.workspace / f"project{self.EXT}"
        self.meta_file = self.workspace / "project_meta.json"

    def new_project(self, project_name: str, config: AppConfig) -> Path:
        meta = {
            "name": project_name,
            "version": self.VERSION,
            "created_at": time.time(),
            "last_modified": time.time(),
            "config_path": "config.yaml"
        }
        with open(self.meta_file, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        config.save(self.workspace / "config.yaml")
        (self.workspace / "images").mkdir(exist_ok=True)
        (self.workspace / "checkpoints").mkdir(exist_ok=True)
        (self.workspace / "exports").mkdir(exist_ok=True)
        (self.workspace / "cache").mkdir(exist_ok=True)
        self._write_project_stub()
        return self.project_file

    def save_project(self,
                     dataset: Optional[SceneDataset] = None,
                     editor: Optional[SceneEditManager] = None,
                     objects: Optional[List[ObjectInstance]] = None,
                     lights: Optional[List[LightSource]] = None,
                     history: Optional[List[EditAction]] = None,
                     extra: Optional[Dict[str, Any]] = None) -> Path:
        data: Dict[str, Any] = {
            "version": self.VERSION,
            "saved_at": time.time()
        }
        if dataset is not None:
            data["dataset"] = self._serialize_dataset(dataset)
        if objects is not None:
            data["objects"] = [self._serialize_object(o) for o in objects]
        elif editor is not None:
            data["objects"] = [self._serialize_object(o) for o in editor.all_objects()]
        if lights is not None:
            data["lights"] = [self._serialize_light(l) for l in lights]
        if history is not None:
            data["history"] = [self._serialize_action(a) for a in history]
        if extra is not None:
            data["extra"] = extra
        np.savez_compressed(self.project_file,
                            data=json.dumps(data, ensure_ascii=False).encode("utf-8"))
        self._update_meta()
        return self.project_file

    def load_project(self) -> Dict[str, Any]:
        if not self.project_file.exists():
            raise FileNotFoundError(f"Project file not found: {self.project_file}")
        raw = np.load(self.project_file, allow_pickle=False)
        data = json.loads(raw["data"].item() if isinstance(raw["data"].item(), bytes) else raw["data"].tobytes())
        self._update_meta()
        return data

    def export_to_folder(self, export_dir: str, dataset: SceneDataset,
                         objects: Optional[List[ObjectInstance]] = None,
                         format: str = "standard") -> Path:
        exp = Path(export_dir)
        exp.mkdir(parents=True, exist_ok=True)
        imgs_dir = exp / "images"
        imgs_dir.mkdir(exist_ok=True)
        transforms = []
        for i, (path, pose) in enumerate(zip(dataset.image_paths, dataset.cameras)):
            name = f"{i:05d}{Path(path).suffix}"
            shutil.copy(path, imgs_dir / name)
            transforms.append({
                "file_path": f"./images/{name}",
                "transform_matrix": pose.c2w.tolist(),
                "fx": pose.fx, "fy": pose.fy,
                "cx": pose.cx, "cy": pose.cy,
                "w": pose.width, "h": pose.height
            })
        with open(exp / "transforms.json", "w", encoding="utf-8") as f:
            json.dump({"aabb": dataset.aabb.tolist(),
                       "bounds": dataset.bounds.tolist(),
                       "scale": dataset.scale,
                       "frames": transforms}, f, indent=2)
        if objects:
            with open(exp / "objects.json", "w", encoding="utf-8") as f:
                json.dump([self._serialize_object(o) for o in objects], f, indent=2)
        return exp

    def save_weights(self, step: int, weights_hash: Optional[np.ndarray],
                     weights_mlp: Optional[np.ndarray]) -> Path:
        ckpt_dir = self.workspace / "checkpoints"
        ckpt_dir.mkdir(exist_ok=True)
        name = f"step_{step:07d}.npz"
        out: Dict[str, Any] = {"step": step, "saved_at": time.time()}
        if weights_hash is not None:
            out["weights_hash"] = weights_hash
        if weights_mlp is not None:
            out["weights_mlp"] = weights_mlp
        path = ckpt_dir / name
        np.savez_compressed(path, **out)
        latest = ckpt_dir / "latest.npz"
        if latest.exists():
            latest.unlink()
        shutil.copy(path, latest)
        return path

    def load_weights(self, name: str = "latest") -> Optional[Dict[str, np.ndarray]]:
        ckpt_dir = self.workspace / "checkpoints"
        if name == "latest":
            p = ckpt_dir / "latest.npz"
        else:
            p = ckpt_dir / name
        if not p.exists():
            return None
        data = np.load(p, allow_pickle=False)
        return {k: data[k] for k in data.files}

    def list_checkpoints(self) -> List[str]:
        ckpt_dir = self.workspace / "checkpoints"
        if not ckpt_dir.exists():
            return []
        return sorted([p.name for p in ckpt_dir.glob("step_*.npz")])

    def save_render(self, name: str, image: np.ndarray) -> Path:
        exp = self.workspace / "exports"
        exp.mkdir(exist_ok=True)
        from PIL import Image as PILImage
        img = PILImage.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8))
        p = exp / name
        img.save(p)
        return p

    @property
    def project_name(self) -> str:
        if not self.meta_file.exists():
            return self.workspace.name
        with open(self.meta_file, "r", encoding="utf-8") as f:
            return json.load(f).get("name", self.workspace.name)

    @property
    def last_modified(self) -> float:
        if not self.meta_file.exists():
            return 0
        with open(self.meta_file, "r", encoding="utf-8") as f:
            return json.load(f).get("last_modified", 0)

    def get_config_path(self) -> Path:
        return self.workspace / "config.yaml"

    def _update_meta(self):
        meta = {}
        if self.meta_file.exists():
            with open(self.meta_file, "r", encoding="utf-8") as f:
                meta = json.load(f)
        meta["last_modified"] = time.time()
        with open(self.meta_file, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    def _write_project_stub(self):
        np.savez_compressed(self.project_file,
                            data=json.dumps({"version": self.VERSION,
                                             "created": time.time()}).encode("utf-8"))

    @staticmethod
    def _serialize_dataset(ds: SceneDataset) -> Dict[str, Any]:
        cameras = []
        for cam in ds.cameras:
            cameras.append({
                "fx": cam.fx, "fy": cam.fy, "cx": cam.cx, "cy": cam.cy,
                "width": cam.width, "height": cam.height,
                "c2w": cam.c2w.tolist()
            })
        return {
            "image_paths": ds.image_paths,
            "cameras": cameras,
            "aabb": ds.aabb.tolist(),
            "bounds": ds.bounds.tolist(),
            "scale": ds.scale,
            "scene_center": ds.scene_center.tolist(),
            "split": ds.split
        }

    @staticmethod
    def _deserialize_dataset(data: Dict[str, Any]) -> SceneDataset:
        cams = [CameraPose(
            fx=c["fx"], fy=c["fy"], cx=c["cx"], cy=c["cy"],
            width=c["width"], height=c["height"],
            c2w=np.array(c["c2w"], dtype=np.float32)
        ) for c in data["cameras"]]
        return SceneDataset(
            images=[], cameras=cams, image_paths=data["image_paths"],
            aabb=np.array(data["aabb"], dtype=np.float32),
            bounds=np.array(data["bounds"], dtype=np.float32),
            scale=data["scale"],
            scene_center=np.array(data["scene_center"], dtype=np.float32),
            split=data.get("split", "train")
        )

    @staticmethod
    def _serialize_object(obj: ObjectInstance) -> Dict[str, Any]:
        return {
            "id": obj.id,
            "name": obj.name,
            "bounding_box": {
                "min": obj.bounding_box.min_corner.tolist(),
                "max": obj.bounding_box.max_corner.tolist()
            },
            "transform": obj.transform.tolist(),
            "material": {
                "enabled": obj.material.enabled,
                "base_color": obj.material.base_color.tolist(),
                "roughness": obj.material.roughness,
                "metallic": obj.material.metallic,
                "specular": obj.material.specular,
                "ior": getattr(obj.material, "ior", 1.45)
            },
            "semantic_label": obj.semantic_label
        }

    @staticmethod
    def _serialize_light(l: LightSource) -> Dict[str, Any]:
        return {
            "id": l.id, "type": l.type,
            "position": l.position.tolist(),
            "intensity": l.intensity,
            "color": l.color.tolist(),
            "radius": l.radius,
            "direction": l.direction.tolist() if l.direction is not None else None,
            "inner_angle": l.inner_angle,
            "outer_angle": l.outer_angle
        }

    @staticmethod
    def _serialize_action(a: EditAction) -> Dict[str, Any]:
        return {
            "type": a.action_type,
            "object_id": a.object_id,
            "old_state": a.old_state,
            "new_state": a.new_state,
            "timestamp": a.timestamp
        }
