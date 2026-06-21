from __future__ import annotations
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Callable
from dataclasses import asdict
import numpy as np
from PIL import Image

from ..core.datatypes import ObjectInstance, BoundingBox, MaterialOverride, SceneDataset
from ..utils.config import SegmentationConfig
from ..core.instant_ngp import InstantNGPBackend


class DensityAwareRefiner:
    def __init__(self, cfg: SegmentationConfig, nerf_backend: Optional[InstantNGPBackend] = None):
        self.cfg = cfg
        self.nerf = nerf_backend
        self.density_threshold = cfg.density_threshold
        self.edge_density_threshold = cfg.edge_density_threshold
        self.num_ray_samples = 64

    def set_nerf_backend(self, nerf_backend: InstantNGPBackend):
        self.nerf = nerf_backend

    def _compute_density_projection(self, camera, W: int, H: int) -> np.ndarray:
        if self.nerf is None:
            return np.ones((H, W), dtype=np.float32)

        xs = np.linspace(0, W - 1, W, dtype=np.float32)
        ys = np.linspace(0, H - 1, H, dtype=np.float32)
        xv, yv = np.meshgrid(xs, ys)
        ndc_x = (xv + 0.5 - camera.cx) / camera.fx
        ndc_y = (yv + 0.5 - camera.cy) / camera.fy
        ndc = np.stack([ndc_x, ndc_y, np.ones_like(ndc_x)], axis=-1)
        rays_dir = ndc @ camera.c2w[:3, :3].T
        rays_dir = rays_dir / np.linalg.norm(rays_dir, axis=-1, keepdims=True)
        rays_origin = np.broadcast_to(camera.c2w[:3, 3], rays_dir.shape).copy()

        origins_flat = rays_origin.reshape(-1, 3)
        dirs_flat = rays_dir.reshape(-1, 3)

        max_density = np.zeros(len(origins_flat), dtype=np.float32)
        hit_depth = np.full(len(origins_flat), 50.0, dtype=np.float32)

        aabb = self.nerf.aabb
        t_near = np.maximum(0.1, ((aabb[0] - origins_flat) / np.maximum(dirs_flat, 1e-8)).min(axis=-1))
        t_far = np.minimum(50.0, ((aabb[1] - origins_flat) / np.maximum(dirs_flat, 1e-8)).max(axis=-1))

        for s in range(self.num_ray_samples):
            t = t_near + (t_far - t_near) * s / self.num_ray_samples
            positions = origins_flat + dirs_flat * t[:, None]
            in_bounds = np.all((positions >= aabb[0]) & (positions <= aabb[1]), axis=-1)
            if not np.any(in_bounds):
                continue
            sigma = self.nerf.query_density(positions[in_bounds])
            max_density[in_bounds] = np.maximum(max_density[in_bounds], sigma)
            hit_mask = (sigma > self.edge_density_threshold) & (hit_depth[in_bounds] > t[in_bounds])
            hit_depth[in_bounds] = np.where(hit_mask, t[in_bounds], hit_depth[in_bounds])

        return max_density.reshape(H, W), hit_depth.reshape(H, W)

    def refine_mask(self, sam_mask: np.ndarray, camera, W: int, H: int) -> Tuple[np.ndarray, Dict]:
        if self.nerf is None:
            return sam_mask.astype(bool), {"iou": 1.0, "filtered_pixels": 0}

        density_proj, depth_proj = self._compute_density_projection(camera, W, H)

        from scipy.ndimage import binary_erosion, binary_dilation, laplace

        edges = np.abs(laplace(density_proj)) > 0.1
        edges = binary_dilation(edges, iterations=2)

        threshold = np.where(edges, self.edge_density_threshold, self.density_threshold)
        density_mask = density_proj >= threshold

        sam_bool = sam_mask.astype(bool)
        refined = sam_bool & density_mask

        refined = binary_erosion(refined, iterations=self.cfg.erosion_iterations)
        refined = binary_dilation(refined, iterations=self.cfg.dilation_iterations)

        if sam_bool.sum() > 0:
            intersection = (sam_bool & refined).sum()
            union = (sam_bool | refined).sum()
            iou = intersection / union if union > 0 else 1.0
        else:
            iou = 1.0

        filtered = (sam_bool & ~refined).sum()

        stats = {
            "iou": float(iou),
            "filtered_pixels": int(filtered),
            "original_foreground": int(sam_bool.sum()),
            "refined_foreground": int(refined.sum()),
            "avg_density_foreground": float(density_proj[sam_bool].mean()) if sam_bool.sum() > 0 else 0.0,
            "avg_density_background": float(density_proj[~sam_bool].mean()) if (~sam_bool).sum() > 0 else 0.0,
        }

        return refined, stats


class SAMSegmenter:
    def __init__(self, cfg: SegmentationConfig):
        self.cfg = cfg
        self._sam_predictor = None
        self._initialized = False
        self._device = cfg.device
        self._refiner = DensityAwareRefiner(cfg)

    def set_nerf_backend(self, nerf_backend: InstantNGPBackend):
        self._refiner.set_nerf_backend(nerf_backend)

    def initialize(self):
        if self._initialized:
            return
        try:
            from segment_anything import sam_model_registry, SamPredictor
            ckpt = self.cfg.sam_checkpoint
            if not ckpt or not Path(ckpt).exists():
                raise FileNotFoundError(f"SAM checkpoint not found: {ckpt}")
            sam = sam_model_registry[self.cfg.sam_model_type](checkpoint=ckpt)
            sam.to(device=self._device)
            self._sam_predictor = SamPredictor(sam)
            self._initialized = True
        except Exception as e:
            print(f"[SAM] init failed: {e}, using fallback")
            self._sam_predictor = None

    def segment_from_click(self, image: np.ndarray, click_xy: Tuple[int, int],
                            camera=None, W=None, H=None) -> Optional[np.ndarray]:
        if self._sam_predictor is not None:
            self._sam_predictor.set_image((image * 255).astype(np.uint8))
            point = np.array([list(click_xy)], dtype=np.float32)
            label = np.array([1], dtype=np.int32)
            masks, scores, _ = self._sam_predictor.predict(
                point_coords=point,
                point_labels=label,
                multimask_output=True
            )
            best_idx = int(np.argmax(scores))
            mask = masks[best_idx].astype(bool)
        else:
            mask = self._fallback_click_segment(image, click_xy)

        if mask is None:
            return None

        if mask.sum() > self.cfg.min_region_pixels and camera is not None and W and H:
            mask, stats = self._refiner.refine_mask(mask, camera, W, H)
            if stats["iou"] < self.cfg.min_iou_after_filter:
                print(f"[SAM] Warning: mask IOU {stats['iou']:.3f} below threshold, using original")
                mask = masks[best_idx].astype(bool) if self._sam_predictor else mask

        return mask if mask.sum() > self.cfg.min_region_pixels else None

    def segment_from_box(self, image: np.ndarray, box_xyxy: Tuple[int, int, int, int],
                          camera=None, W=None, H=None) -> Optional[np.ndarray]:
        if self._sam_predictor is not None:
            self._sam_predictor.set_image((image * 255).astype(np.uint8))
            box = np.array(box_xyxy, dtype=np.float32)
            masks, scores, _ = self._sam_predictor.predict(
                box=box, multimask_output=True
            )
            best_idx = int(np.argmax(scores))
            mask = masks[best_idx].astype(bool)
        else:
            mask = self._fallback_box_segment(image, box_xyxy)

        if mask is None:
            return None

        if mask.sum() > self.cfg.min_region_pixels and camera is not None and W and H:
            mask, stats = self._refiner.refine_mask(mask, camera, W, H)
            if stats["iou"] < self.cfg.min_iou_after_filter:
                print(f"[SAM] Warning: mask IOU {stats['iou']:.3f} below threshold, using original")
                mask = masks[best_idx].astype(bool) if self._sam_predictor else mask

        return mask if mask.sum() > self.cfg.min_region_pixels else None

    def auto_segment(self, image: np.ndarray, camera=None, W=None, H=None) -> List[np.ndarray]:
        if self._sam_predictor is not None:
            try:
                from segment_anything import SamAutomaticMaskGenerator
                gen = SamAutomaticMaskGenerator(self._sam_predictor)
                anns = gen.generate((image * 255).astype(np.uint8))
                masks = [a["segmentation"].astype(bool) for a in anns
                         if a["segmentation"].sum() > self.cfg.min_region_pixels]
                masks.sort(key=lambda m: -m.sum())
            except Exception as e:
                print(f"[SAM] auto segment failed: {e}")
                masks = [self._fallback_salient_region(image)]
        else:
            masks = [self._fallback_salient_region(image)]

        if camera is not None and W and H:
            refined_masks = []
            for mask in masks:
                if mask.sum() > self.cfg.min_region_pixels:
                    refined, stats = self._refiner.refine_mask(mask, camera, W, H)
                    if refined.sum() > self.cfg.min_region_pixels:
                        refined_masks.append(refined)
                    else:
                        refined_masks.append(mask)
                else:
                    refined_masks.append(mask)
            return refined_masks

        return masks

    def _fallback_click_segment(self, image: np.ndarray, click_xy: Tuple[int, int]) -> Optional[np.ndarray]:
        h, w = image.shape[:2]
        cx, cy = click_xy
        cx = np.clip(cx, 0, w - 1); cy = np.clip(cy, 0, h - 1)
        base_color = image[cy, cx]
        diff = np.sqrt(((image - base_color) ** 2).sum(axis=-1))
        mask = diff < 0.25
        from scipy.ndimage import binary_dilation, binary_erosion, label
        mask = binary_dilation(mask, iterations=3)
        mask = binary_erosion(mask, iterations=2)
        lbl, n = label(mask)
        if n == 0: return None
        sizes = np.bincount(lbl.flat)[1:]
        seed_lbl = lbl[cy, cx]
        if seed_lbl == 0:
            seed_lbl = int(np.argmax(sizes)) + 1
        final_mask = lbl == seed_lbl
        return final_mask if final_mask.sum() > self.cfg.min_region_pixels else None

    def _fallback_box_segment(self, image: np.ndarray, box_xyxy: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
        h, w = image.shape[:2]
        x1, y1, x2, y2 = [int(np.clip(v, 0, (w if i % 2 == 0 else h) - 1)) for i, v in enumerate(box_xyxy)]
        mask = np.zeros((h, w), dtype=bool)
        mask[y1:y2+1, x1:x2+1] = True
        return mask if mask.sum() > self.cfg.min_region_pixels else None

    def _fallback_salient_region(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        gray = image.mean(axis=-1)
        mu = gray.mean()
        mask = np.abs(gray - mu) > 0.15
        from scipy.ndimage import binary_closing
        mask = binary_closing(mask, iterations=4)
        return mask


class SceneSegmentationPipeline:
    def __init__(self, cfg: SegmentationConfig, dataset: SceneDataset, nerf_backend=None):
        self.cfg = cfg
        self.dataset = dataset
        self.segmenter = SAMSegmenter(cfg)
        if nerf_backend is not None:
            self.segmenter.set_nerf_backend(nerf_backend)
        self.objects: List[ObjectInstance] = []
        self._next_id = 1
        self._masks_per_view: Dict[int, List[np.ndarray]] = {}

    def set_nerf_backend(self, nerf_backend):
        self.segmenter.set_nerf_backend(nerf_backend)

    def initialize(self):
        self.segmenter.initialize()

    def segment_clicked_object(self, view_idx: int, screen_xy: Tuple[int, int]) -> Optional[ObjectInstance]:
        if view_idx < 0 or view_idx >= len(self.dataset.images):
            return None
        img = self.dataset.images[view_idx]
        cam = self.dataset.cameras[view_idx]
        mask = self.segmenter.segment_from_click(img, screen_xy, cam, cam.width, cam.height)
        if mask is None:
            return None
        obj = self._build_object_from_mask(view_idx, mask, "clicked_object")
        self.objects.append(obj)
        return obj

    def auto_segment_all(self, max_objects: int = 10) -> List[ObjectInstance]:
        view_idx = 0
        img = self.dataset.images[view_idx]
        cam = self.dataset.cameras[view_idx]
        masks = self.segmenter.auto_segment(img, cam, cam.width, cam.height)
        created = []
        for i, mask in enumerate(masks[:max_objects]):
            obj = self._build_object_from_mask(view_idx, mask, f"object_{i}")
            self.objects.append(obj)
            created.append(obj)
        return created

    def _build_object_from_mask(self, view_idx: int, mask: np.ndarray, name: str) -> ObjectInstance:
        ys, xs = np.where(mask)
        if len(xs) == 0:
            bb = BoundingBox(np.zeros(3), np.ones(3))
        else:
            cam = self.dataset.cameras[view_idx]
            x1, x2 = xs.min(), xs.max()
            y1, y2 = ys.min(), ys.max()
            center_x = (x1 + x2) / 2.0
            center_y = (y1 + y2) / 2.0
            size = max(x2 - x1, y2 - y1)
            ray = self._unproject(cam, center_x, center_y)
            depth_estimate = 2.0
            center_pos = cam.c2w[:3, 3] + ray * depth_estimate
            half = max(size / max(cam.width, cam.height), 0.1) * depth_estimate
            bb = BoundingBox(center_pos - half, center_pos + half)

        obj = ObjectInstance(
            id=self._next_id,
            name=name,
            mask=mask,
            bounding_box=bb,
            material=MaterialOverride()
        )
        self._next_id += 1
        return obj

    @staticmethod
    def _unproject(cam, x: float, y: float) -> np.ndarray:
        ndc = np.array([
            (x - cam.cx) / cam.fx,
            (y - cam.cy) / cam.fy,
            1.0
        ], dtype=np.float32)
        return cam.c2w[:3, :3] @ ndc

    def get_object(self, obj_id: int) -> Optional[ObjectInstance]:
        for o in self.objects:
            if o.id == obj_id:
                return o
        return None

    def remove_object(self, obj_id: int) -> bool:
        for i, o in enumerate(self.objects):
            if o.id == obj_id:
                self.objects.pop(i)
                return True
        return False

    def update_object_transform(self, obj_id: int, transform_matrix: np.ndarray) -> bool:
        obj = self.get_object(obj_id)
        if obj is None: return False
        obj.transform = transform_matrix.astype(np.float32)
        return True

    def update_object_material(self, obj_id: int, material: MaterialOverride) -> bool:
        obj = self.get_object(obj_id)
        if obj is None: return False
        obj.material = material
        return True

