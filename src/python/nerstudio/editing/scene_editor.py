from __future__ import annotations
import time
import copy
from typing import List, Optional, Dict, Callable, Tuple
from collections import deque
import numpy as np

from ..core.datatypes import (
    ObjectInstance, MaterialOverride, SceneDataset,
    EditAction, BoundingBox
)


class EditOperation:
    def __init__(self, name: str, obj_id: int,
                 apply_fn: Callable, undo_fn: Callable,
                 old_state: Dict, new_state: Dict):
        self.name = name
        self.obj_id = obj_id
        self.apply_fn = apply_fn
        self.undo_fn = undo_fn
        self.old_state = old_state
        self.new_state = new_state
        self.timestamp = time.time()

    def apply(self, manager: "SceneEditManager"):
        self.apply_fn(self.obj_id, self.new_state)

    def undo(self, manager: "SceneEditManager"):
        self.undo_fn(self.obj_id, self.old_state)


class SceneEditManager:
    def __init__(self, dataset: SceneDataset, max_history: int = 100):
        self.dataset = dataset
        self.objects: Dict[int, ObjectInstance] = {}
        self._next_obj_id = 1
        self._undo_stack: deque = deque(maxlen=max_history)
        self._redo_stack: deque = deque(maxlen=max_history)
        self._edit_listeners: List[Callable[[EditAction], None]] = []
        self._inpaint_cache: Dict[int, np.ndarray] = {}

    def add_listener(self, cb: Callable[[EditAction], None]):
        self._edit_listeners.append(cb)

    def _notify(self, action: EditAction):
        for cb in self._edit_listeners:
            try: cb(action)
            except Exception: pass

    def _record(self, op: EditOperation):
        self._undo_stack.append(op)
        self._redo_stack.clear()

    def add_object(self, obj: ObjectInstance) -> int:
        if obj.id <= 0:
            obj.id = self._next_obj_id
            self._next_obj_id += 1
        else:
            self._next_obj_id = max(self._next_obj_id, obj.id + 1)

        def apply_fn(_id, state):
            self.objects[_id] = ObjectInstance(**copy.deepcopy(state))

        def undo_fn(_id, _state):
            self.objects.pop(_id, None)

        state = _serialize_object(obj)
        op = EditOperation("add_object", obj.id, apply_fn, undo_fn, {}, state)
        op.apply(self)
        self._record(op)
        self._notify(EditAction("add", obj.id, {}, state))
        return obj.id

    def get_object(self, obj_id: int) -> Optional[ObjectInstance]:
        return self.objects.get(obj_id)

    def all_objects(self) -> List[ObjectInstance]:
        return list(self.objects.values())

    def translate_object(self, obj_id: int, delta: np.ndarray) -> bool:
        obj = self.objects.get(obj_id)
        if obj is None: return False
        old = _serialize_object(obj)
        delta = np.asarray(delta, dtype=np.float32).reshape(3)
        new_t = np.eye(4, dtype=np.float32)
        new_t[:3, 3] = delta
        obj.transform = new_t @ obj.transform

        def apply_fn(_id, state):
            o = self.objects.get(_id)
            if o: _apply_serialized(o, state)

        def undo_fn(_id, state):
            o = self.objects.get(_id)
            if o: _apply_serialized(o, state)

        new_state = _serialize_object(obj)
        op = EditOperation("translate", obj_id, apply_fn, undo_fn, old, new_state)
        self._record(op)
        self._notify(EditAction("translate", obj_id, old, new_state))
        return True

    def rotate_object(self, obj_id: int, axis_angle: np.ndarray,
                      pivot: Optional[np.ndarray] = None) -> bool:
        obj = self.objects.get(obj_id)
        if obj is None: return False
        old = _serialize_object(obj)
        axis_angle = np.asarray(axis_angle, dtype=np.float32).reshape(3)
        angle = np.linalg.norm(axis_angle)
        if angle < 1e-7: return True
        axis = axis_angle / angle
        c = np.cos(angle); s = np.sin(angle); t = 1 - c
        x, y, z = axis
        R = np.array([
            [t*x*x + c,   t*x*y - z*s, t*x*z + y*s],
            [t*x*y + z*s, t*y*y + c,   t*y*z - x*s],
            [t*x*z - y*s, t*y*z + x*s, t*z*z + c]
        ], dtype=np.float32)
        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = R
        if pivot is not None:
            p = np.asarray(pivot, dtype=np.float32)
            T[:3, 3] = (np.eye(3, dtype=np.float32) - R) @ p
        obj.transform = T @ obj.transform
        new_state = _serialize_object(obj)

        def apply_fn(_id, s):
            o = self.objects.get(_id)
            if o: _apply_serialized(o, s)

        def undo_fn(_id, s):
            o = self.objects.get(_id)
            if o: _apply_serialized(o, s)

        op = EditOperation("rotate", obj_id, apply_fn, undo_fn, old, new_state)
        self._record(op)
        self._notify(EditAction("rotate", obj_id, old, new_state))
        return True

    def scale_object(self, obj_id: int, scale_factor: np.ndarray,
                     pivot: Optional[np.ndarray] = None) -> bool:
        obj = self.objects.get(obj_id)
        if obj is None: return False
        old = _serialize_object(obj)
        s = np.asarray(scale_factor, dtype=np.float32).reshape(3)
        S = np.eye(4, dtype=np.float32)
        S[[0, 1, 2], [0, 1, 2]] = s
        if pivot is not None:
            p = np.asarray(pivot, dtype=np.float32)
            S[:3, 3] = p * (1 - s)
        obj.transform = S @ obj.transform
        new_state = _serialize_object(obj)

        def apply_fn(_id, state):
            o = self.objects.get(_id)
            if o: _apply_serialized(o, state)

        def undo_fn(_id, state):
            o = self.objects.get(_id)
            if o: _apply_serialized(o, state)

        op = EditOperation("scale", obj_id, apply_fn, undo_fn, old, new_state)
        self._record(op)
        self._notify(EditAction("scale", obj_id, old, new_state))
        return True

    def set_object_transform(self, obj_id: int, transform: np.ndarray) -> bool:
        obj = self.objects.get(obj_id)
        if obj is None: return False
        old = _serialize_object(obj)
        obj.transform = np.asarray(transform, dtype=np.float32).reshape(4, 4)
        new_state = _serialize_object(obj)

        def apply_fn(_id, s):
            o = self.objects.get(_id)
            if o: _apply_serialized(o, s)

        def undo_fn(_id, s):
            o = self.objects.get(_id)
            if o: _apply_serialized(o, s)

        op = EditOperation("transform", obj_id, apply_fn, undo_fn, old, new_state)
        self._record(op)
        self._notify(EditAction("transform", obj_id, old, new_state))
        return True

    def set_object_material(self, obj_id: int, material: MaterialOverride) -> bool:
        obj = self.objects.get(obj_id)
        if obj is None: return False
        old = _serialize_object(obj)
        obj.material = MaterialOverride(
            enabled=material.enabled,
            base_color=np.array(material.base_color, dtype=np.float32),
            roughness=material.roughness,
            metallic=material.metallic,
            specular=material.specular,
            ior=getattr(material, "ior", 1.45)
        )
        new_state = _serialize_object(obj)

        def apply_fn(_id, s):
            o = self.objects.get(_id)
            if o: _apply_serialized(o, s)

        def undo_fn(_id, s):
            o = self.objects.get(_id)
            if o: _apply_serialized(o, s)

        op = EditOperation("material", obj_id, apply_fn, undo_fn, old, new_state)
        self._record(op)
        self._notify(EditAction("material", obj_id, old, new_state))
        return True

    def delete_object(self, obj_id: int) -> bool:
        obj = self.objects.get(obj_id)
        if obj is None: return False
        old = _serialize_object(obj)
        old_state_snapshot = dict(old)

        def apply_fn(_id, _state):
            self._inpaint_object_removal(_id)
            self.objects.pop(_id, None)

        def undo_fn(_id, state):
            new_obj = ObjectInstance(
                id=_id,
                name=state["name"],
                mask=np.array(state["mask"]) if isinstance(state["mask"], list) else state["mask"],
                bounding_box=BoundingBox(
                    np.array(state["bbox"]["min"], dtype=np.float32),
                    np.array(state["bbox"]["max"], dtype=np.float32)
                ),
                transform=np.array(state["transform"], dtype=np.float32),
                material=MaterialOverride(
                    enabled=state["material"]["enabled"],
                    base_color=np.array(state["material"]["base_color"], dtype=np.float32),
                    roughness=state["material"]["roughness"],
                    metallic=state["material"]["metallic"],
                    specular=state["material"]["specular"],
                    ior=state["material"].get("ior", 1.45)
                ),
                semantic_label=state.get("semantic_label", "object")
            )
            self.objects[_id] = new_obj

        op = EditOperation("delete", obj_id, apply_fn, undo_fn, old_state_snapshot, {})
        op.apply(self)
        self._record(op)
        self._notify(EditAction("delete", obj_id, old_state_snapshot, {}))
        return True

    def add_model_from_library(self, name: str, position: np.ndarray,
                               scale: float = 1.0) -> Optional[ObjectInstance]:
        from ..core.datatypes import ObjectInstance, BoundingBox, MaterialOverride
        p = np.asarray(position, dtype=np.float32).reshape(3)
        size = 0.3 * scale
        obj = ObjectInstance(
            id=0,
            name=name,
            mask=np.zeros((64, 64), dtype=bool),
            bounding_box=BoundingBox(p - size, p + size),
            material=MaterialOverride(
                enabled=True,
                base_color=np.array([0.8, 0.8, 0.85], dtype=np.float32),
                roughness=0.4, metallic=0.1
            ),
            semantic_label="imported"
        )
        obj.transform[:3, 3] = p
        obj.transform[0, 0] = scale; obj.transform[1, 1] = scale; obj.transform[2, 2] = scale
        self.add_object(obj)
        return obj

    def undo(self) -> bool:
        if not self._undo_stack:
            return False
        op = self._undo_stack.pop()
        op.undo(self)
        self._redo_stack.append(op)
        self._notify(EditAction("undo", op.obj_id, op.new_state, op.old_state))
        return True

    def redo(self) -> bool:
        if not self._redo_stack:
            return False
        op = self._redo_stack.pop()
        op.apply(self)
        self._undo_stack.append(op)
        self._notify(EditAction("redo", op.obj_id, op.old_state, op.new_state))
        return True

    def can_undo(self) -> bool:
        return len(self._undo_stack) > 0

    def can_redo(self) -> bool:
        return len(self._redo_stack) > 0

    def clear_history(self):
        self._undo_stack.clear()
        self._redo_stack.clear()

    def _inpaint_object_removal(self, obj_id: int):
        obj = self.objects.get(obj_id)
        if obj is None: return
        self._inpaint_cache[obj_id] = np.array(obj.bounding_box.min_corner)


def _serialize_object(obj: ObjectInstance) -> Dict:
    return {
        "id": obj.id,
        "name": obj.name,
        "mask": obj.mask.tolist() if hasattr(obj.mask, "tolist") else obj.mask,
        "bbox": {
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


def _apply_serialized(obj: ObjectInstance, state: Dict):
    obj.id = state["id"]
    obj.name = state["name"]
    obj.mask = np.array(state["mask"]) if isinstance(state["mask"], list) else state["mask"]
    obj.bounding_box = BoundingBox(
        np.array(state["bbox"]["min"], dtype=np.float32),
        np.array(state["bbox"]["max"], dtype=np.float32)
    )
    obj.transform = np.array(state["transform"], dtype=np.float32)
    obj.material = MaterialOverride(
        enabled=state["material"]["enabled"],
        base_color=np.array(state["material"]["base_color"], dtype=np.float32),
        roughness=state["material"]["roughness"],
        metallic=state["material"]["metallic"],
        specular=state["material"]["specular"],
        ior=state["material"].get("ior", 1.45)
    )
    obj.semantic_label = state.get("semantic_label", "object")
