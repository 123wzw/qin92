from __future__ import annotations
import os
import shutil
import subprocess
import tempfile
import json
from pathlib import Path
from typing import List, Optional, Tuple, Dict
import numpy as np
from PIL import Image

try:
    import pycolmap
    HAS_PYCOLMAP = True
except ImportError:
    HAS_PYCOLMAP = False

from .datatypes import CameraPose, SceneDataset


class COLMAPRunner:
    def __init__(self, colmap_bin: Optional[str] = None, gpu_index: int = 0):
        self.colmap_bin = colmap_bin or shutil.which("colmap")
        self.gpu_index = gpu_index
        self.use_pycolmap = HAS_PYCOLMAP

    def run_sfm(self, image_dir: str, output_dir: str,
                camera_model: str = "OPENCV",
                quality: str = "medium") -> Dict:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        db_path = output_path / "database.db"
        sparse_path = output_path / "sparse"
        sparse_path.mkdir(parents=True, exist_ok=True)

        if self.use_pycolmap:
            return self._run_pycolmap(image_dir, str(db_path), str(sparse_path),
                                       camera_model, quality)
        else:
            return self._run_cli_colmap(image_dir, str(db_path), str(sparse_path),
                                         camera_model, quality)

    def _run_pycolmap(self, image_dir: str, db_path: str,
                       sparse_path: str, camera_model: str,
                       quality: str) -> Dict:
        options = {
            "camera_model": camera_model,
            "quality": quality,
        }
        pycolmap.extract_features(db_path, image_dir, camera_model=camera_model)
        pycolmap.match_exhaustive(db_path)
        maps = pycolmap.incremental_mapping(db_path, image_dir, sparse_path)
        if len(maps) == 0:
            raise RuntimeError("COLMAP 未能重建任何相机位姿")

        best_map = max(maps.values(), key=lambda m: m.num_reg_images())
        reconst = best_map

        cameras = {}
        images_list = []

        for img_id, img in reconst.images.items():
            cam = reconst.cameras[img.camera_id]
            c2w = self._qvec_to_c2w(img.qvec, img.tvec)
            pose = CameraPose(
                fx=cam.params[0],
                fy=cam.params[1] if len(cam.params) > 1 else cam.params[0],
                cx=cam.params[2],
                cy=cam.params[3] if len(cam.params) > 3 else cam.params[2],
                width=cam.width,
                height=cam.height,
                c2w=c2w
            )
            cameras[img.name] = pose
            images_list.append(img.name)

        return {
            "status": "success",
            "num_images": len(images_list),
            "images": images_list,
            "cameras": cameras,
            "points3D": len(reconst.points3D)
        }

    def _run_cli_colmap(self, image_dir: str, db_path: str,
                         sparse_path: str, camera_model: str,
                         quality: str) -> Dict:
        if not self.colmap_bin:
            raise RuntimeError("未找到 colmap 可执行文件，请安装 COLMAP 或使用 pycolmap")

        self._exec([
            self.colmap_bin, "feature_extractor",
            "--database_path", db_path,
            "--image_path", image_dir,
            "--ImageReader.camera_model", camera_model,
            "--SiftExtraction.use_gpu", "1",
            f"--SiftExtraction.gpu_index={self.gpu_index}"
        ])

        self._exec([
            self.colmap_bin, "exhaustive_matcher",
            "--database_path", db_path,
            "--SiftMatching.use_gpu", "1",
            f"--SiftMatching.gpu_index={self.gpu_index}"
        ])

        self._exec([
            self.colmap_bin, "mapper",
            "--database_path", db_path,
            "--image_path", image_dir,
            "--output_path", sparse_path,
            "--Mapper.ba_global_use_pba", "1"
        ])

        sparse_0 = Path(sparse_path) / "0"
        if not sparse_0.exists():
            raise RuntimeError("COLMAP 重建失败")

        return self._parse_colmap_output(sparse_0, image_dir)

    def _parse_colmap_output(self, sparse_dir: Path, image_dir: str) -> Dict:
        self._exec([
            self.colmap_bin, "model_converter",
            "--input_path", str(sparse_dir),
            "--output_path", str(sparse_dir),
            "--output_type", "TXT"
        ])

        cameras_file = sparse_dir / "cameras.txt"
        images_file = sparse_dir / "images.txt"
        points_file = sparse_dir / "points3D.txt"

        cams = self._parse_cameras(cameras_file)
        imgs = self._parse_images(images_file)
        num_pts = self._count_points(points_file)

        result = {}
        for name, img_info in imgs.items():
            cam = cams[img_info["camera_id"]]
            c2w = self._qvec_to_c2w(img_info["qvec"], img_info["tvec"])
            result[name] = CameraPose(
                fx=cam["fx"], fy=cam.get("fy", cam["fx"]),
                cx=cam["cx"], cy=cam["cy"],
                width=cam["width"], height=cam["height"],
                c2w=c2w
            )

        return {
            "status": "success",
            "num_images": len(imgs),
            "images": list(imgs.keys()),
            "cameras": result,
            "points3D": num_pts
        }

    def _parse_cameras(self, path: Path) -> Dict:
        cameras = {}
        with open(path) as f:
            for line in f:
                if line.startswith("#") or len(line.strip()) == 0:
                    continue
                parts = line.split()
                cam_id = int(parts[0])
                model = parts[1]
                w, h = int(parts[2]), int(parts[3])
                params = [float(p) for p in parts[4:]]
                if model in ("SIMPLE_PINHOLE", "PINHOLE", "OPENCV"):
                    cameras[cam_id] = {
                        "fx": params[0], "fy": params[1] if len(params) > 1 else params[0],
                        "cx": params[2], "cy": params[3] if len(params) > 3 else params[2],
                        "width": w, "height": h
                    }
        return cameras

    def _parse_images(self, path: Path) -> Dict:
        images = {}
        with open(path) as f:
            lines = [l for l in f.readlines() if not l.startswith("#") and len(l.strip()) > 0]
            for i in range(0, len(lines), 2):
                parts = lines[i].split()
                img_id = int(parts[0])
                qvec = np.array([float(p) for p in parts[1:5]], dtype=np.float64)
                tvec = np.array([float(p) for p in parts[5:8]], dtype=np.float64)
                cam_id = int(parts[8])
                name = parts[9]
                images[name] = {"camera_id": cam_id, "qvec": qvec, "tvec": tvec}
        return images

    def _count_points(self, path: Path) -> int:
        count = 0
        with open(path) as f:
            for line in f:
                if line.startswith("#") or len(line.strip()) == 0:
                    continue
                count += 1
        return count

    @staticmethod
    def _qvec_to_c2w(qvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
        w, x, y, z = qvec
        R = np.array([
            [1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)],
            [2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)],
            [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)]
        ])
        w2c = np.eye(4)
        w2c[:3, :3] = R
        w2c[:3, 3] = tvec
        c2w = np.linalg.inv(w2c)
        return c2w.astype(np.float32)

    def _exec(self, cmd: List[str]):
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"命令失败: {' '.join(cmd)}\nSTDERR: {proc.stderr}\nSTDOUT: {proc.stdout}")


class NeRFDatasetBuilder:
    def __init__(self, colmap_runner: Optional[COLMAPRunner] = None):
        self.colmap = colmap_runner or COLMAPRunner()

    def build_from_images(self, image_paths: List[str],
                           output_workspace: str,
                           downscale: int = 1,
                           auto_scale: bool = True,
                           near_far_scale: float = 0.9) -> SceneDataset:
        workspace = Path(output_workspace)
        workspace.mkdir(parents=True, exist_ok=True)
        raw_img_dir = workspace / "images_raw"
        raw_img_dir.mkdir(parents=True, exist_ok=True)

        for path in image_paths:
            shutil.copy(path, raw_img_dir / Path(path).name)

        if downscale > 1:
            img_dir = workspace / "images"
            img_dir.mkdir(parents=True, exist_ok=True)
            self._downscale_images(raw_img_dir, img_dir, downscale)
        else:
            img_dir = raw_img_dir

        sfm_result = self.colmap.run_sfm(str(img_dir), str(workspace / "sfm"))
        return self._build_dataset_from_sfm(sfm_result, str(img_dir),
                                             auto_scale, near_far_scale)

    def _build_dataset_from_sfm(self, sfm_result: Dict,
                                 image_dir: str,
                                 auto_scale: bool,
                                 near_far_scale: float) -> SceneDataset:
        cameras = sfm_result["cameras"]
        images_list = sfm_result["images"]

        imgs = []
        cams = []
        img_paths = []

        c2w_list = []
        for name in images_list:
            pose = cameras[name]
            img_path = Path(image_dir) / name
            img = np.array(Image.open(img_path).convert("RGB")).astype(np.float32) / 255.0
            imgs.append(img)
            cams.append(pose)
            img_paths.append(str(img_path))
            c2w_list.append(pose.c2w)

        c2w_array = np.stack(c2w_list, axis=0)
        origins = c2w_array[:, :3, 3]

        if auto_scale:
            center = origins.mean(axis=0)
            radius = np.percentile(np.linalg.norm(origins - center, axis=1), 90)
            scale = 1.0 / (radius + 1e-8)
            translated_c2w = []
            for c2w in c2w_array:
                t = c2w.copy()
                t[:3, 3] = (t[:3, 3] - center) * scale
                translated_c2w.append(t.astype(np.float32))
            for i, cam in enumerate(cams):
                cam.c2w = translated_c2w[i]
        else:
            center = np.zeros(3)
            scale = 1.0

        all_dirs = c2w_array[:, :3, 2]
        focal_points = origins + all_dirs * 2.0
        scene_min = np.minimum(origins.min(axis=0), focal_points.min(axis=0))
        scene_max = np.maximum(origins.max(axis=0), focal_points.max(axis=0))
        scene_center = (scene_min + scene_max) / 2
        scene_size = np.max(scene_max - scene_min)
        aabb_min = scene_center - 0.8 * scene_size
        aabb_max = scene_center + 0.8 * scene_size

        dataset = SceneDataset(
            images=imgs, cameras=cams, image_paths=img_paths,
            aabb=np.stack([aabb_min, aabb_max], axis=0),
            bounds=np.array([0.05, max(8.0, scene_size * 2.0)]),
            scale=scale, scene_center=center
        )
        return dataset

    @staticmethod
    def _downscale_images(src_dir: Path, dst_dir: Path, factor: int):
        for p in src_dir.iterdir():
            if p.suffix.lower() in (".png", ".jpg", ".jpeg"):
                img = Image.open(p)
                new_size = (img.width // factor, img.height // factor)
                img.resize(new_size, Image.LANCZOS).save(dst_dir / p.name)
