from __future__ import annotations
import asyncio
import json
import io
import os
import time
import uuid
import shutil
from pathlib import Path
from typing import Optional, Dict, Any, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field
import numpy as np
from PIL import Image

from ..utils.config import AppConfig
from ..sfm.colmap_runner import NeRFDatasetBuilder
from ..training.training_manager import TrainingManager
from ..segmentation.sam_segmenter import SceneSegmentationPipeline
from ..editing.scene_editor import SceneEditManager
from ..lighting.lighting_simulator import LightingSimulator
from ..lighting.time_system import TimeManager, Season, WeatherType, TimeState, TimeKeyframe
from ..lighting.solar_calculator import SolarCalculator
from ..core.project_manager import ProjectFileManager
from ..streaming.webrtc_manager import WebRTCManager, MJPEGStreamer
from ..core.datatypes import MaterialOverride


class ServerState:
    def __init__(self):
        self.config = AppConfig()
        self.webrtc = WebRTCManager(config.server.stun_server)
        self.project: Optional[ProjectFileManager] = None
        self.dataset_builder: Optional[NeRFDatasetBuilder] = None
        self.trainer: Optional[TrainingManager] = None
        self.segmenter: Optional[SceneSegmentationPipeline] = None
        self.editor: Optional[SceneEditManager] = None
        self.lighting: Optional[LightingSimulator] = None
        self.time_manager: Optional[TimeManager] = None
        self.ws_clients: Dict[str, WebSocket] = {}
        self._render_task = None
        self._last_frame: Optional[np.ndarray] = None

    def broadcast(self, event: str, payload: Any):
        data = json.dumps({"event": event, "payload": payload}, ensure_ascii=False)
        dead = []
        for cid, ws in self.ws_clients.items():
            try:
                asyncio.ensure_future(ws.send_text(data))
            except Exception:
                dead.append(cid)
        for cid in dead:
            self.ws_clients.pop(cid, None)


state = ServerState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        loop = asyncio.get_event_loop()
        state.webrtc.set_event_loop(loop)
    except Exception:
        pass
    yield
    await state.webrtc.close_all()


app = FastAPI(title="NeRStudio API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                    allow_headers=["*"], allow_credentials=True)


class CreateProjectReq(BaseModel):
    name: str = "new_project"
    workspace: str = ""

class UploadImagesReq(BaseModel):
    project_dir: str

class SFMReq(BaseModel):
    project_dir: str
    downscale: int = 1

class TrainReq(BaseModel):
    max_steps: int = -1

class ClickSegmentReq(BaseModel):
    view_idx: int = 0
    screen_x: int
    screen_y: int

class TransformReq(BaseModel):
    object_id: int
    delta: List[float] = Field(default_factory=lambda: [0, 0, 0])
    pivot: Optional[List[float]] = None

class RotateReq(BaseModel):
    object_id: int
    axis_angle: List[float] = Field(default_factory=lambda: [0, 0, 0])
    pivot: Optional[List[float]] = None

class ScaleReq(BaseModel):
    object_id: int
    scale: List[float] = Field(default_factory=lambda: [1, 1, 1])
    pivot: Optional[List[float]] = None

class MaterialReq(BaseModel):
    object_id: int
    enabled: bool = True
    base_color: List[float] = Field(default_factory=lambda: [1, 1, 1])
    roughness: float = 0.5
    metallic: float = 0.0
    specular: float = 0.5

class LightReq(BaseModel):
    type: str = "point"
    position: List[float] = Field(default_factory=lambda: [0, 1, 0])
    intensity: float = 5.0
    color: List[float] = Field(default_factory=lambda: [1, 1, 1])
    radius: float = 0.0

class UpdateLightReq(BaseModel):
    intensity: Optional[float] = None
    position: Optional[List[float]] = None
    color: Optional[List[float]] = None

class WebRTCOfferReq(BaseModel):
    connection_id: str
    sdp: str
    type: str
    width: int = 1280
    height: int = 720
    fps: int = 30

class WebRTCAnswerReq(BaseModel):
    connection_id: str
    sdp: str
    type: str

class WebRTCIceReq(BaseModel):
    connection_id: str
    candidate: str
    sdpMid: str
    sdpMLineIndex: int


@app.get("/api/health")
async def health():
    return {"status": "ok", "project": state.project.project_name if state.project else None}

@app.get("/api/config")
async def get_config():
    return state.config._to_dict()

@app.post("/api/project/create")
async def create_project(req: CreateProjectReq):
    workspace = req.workspace or (f"./workspace/{req.name}_{uuid.uuid4().hex[:6]}")
    state.project = ProjectFileManager(workspace)
    path = state.project.new_project(req.name, state.config)
    return {"status": "ok", "project_dir": str(workspace), "project_name": req.name}

@app.post("/api/project/open/{project_dir:path}")
async def open_project(project_dir: str):
    state.project = ProjectFileManager(project_dir)
    try:
        p = state.project.get_config_path()
        if p.exists():
            state.config = AppConfig.load(str(p))
    except Exception:
        pass
    return {"status": "ok", "name": state.project.project_name}

@app.post("/api/project/save")
async def save_project():
    if state.project is None:
        raise HTTPException(400, "No project loaded")
    path = state.project.save_project(
        dataset=state.trainer.dataset if state.trainer else None,
        editor=state.editor,
        lights=state.lighting.all_lights() if state.lighting else [],
    )
    return {"status": "ok", "path": str(path)}

@app.post("/api/images/upload")
async def upload_images(files: List[UploadFile] = File(...), project_dir: str = ""):
    if not project_dir and state.project:
        project_dir = str(state.project.workspace)
    if not project_dir:
        raise HTTPException(400, "No project directory")
    img_dir = Path(project_dir) / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for f in files:
        p = img_dir / f.filename
        with open(p, "wb") as out:
            shutil.copyfileobj(f.file, out)
        saved.append(str(p))
    return {"status": "ok", "count": len(saved), "paths": saved}

@app.post("/api/sfm/run")
async def run_sfm(req: SFMReq):
    pd = req.project_dir or (str(state.project.workspace) if state.project else "")
    if not pd:
        raise HTTPException(400, "No project directory")
    img_dir = Path(pd) / "images"
    paths = sorted([str(p) for p in img_dir.iterdir()
                    if p.suffix.lower() in (".png", ".jpg", ".jpeg")])
    if not paths:
        raise HTTPException(400, "No images found")
    state.broadcast("sfm_status", {"status": "running", "progress": 0.1})
    state.dataset_builder = NeRFDatasetBuilder()
    try:
        dataset = state.dataset_builder.build_from_images(
            paths, output_workspace=pd, downscale=req.downscale
        )
    except Exception as e:
        state.broadcast("sfm_status", {"status": "error", "error": str(e)})
        raise HTTPException(500, str(e))
    state.trainer = TrainingManager(
        dataset, train_cfg=state.config.training,
        render_cfg=state.config.render, net_cfg=state.config.network
    )
    state.editor = SceneEditManager(dataset)
    state.segmenter = SceneSegmentationPipeline(state.config.segmentation, dataset)
    state.lighting = LightingSimulator(state.config.lighting, dataset)

    def on_preview(metrics, preview_img):
        payload = {
            "step": metrics.step, "loss": metrics.loss, "psnr": metrics.psnr,
            "psnr_ema": metrics.psnr_ema, "lr": metrics.lr, "it_per_sec": metrics.it_per_sec
        }
        state.broadcast("training_progress", payload)
        if preview_img is not None:
            state._last_frame = preview_img
            state.webrtc.set_frame(preview_img)

    state.trainer.set_preview_callback(on_preview)

    cams_summary = [{
        "width": c.width, "height": c.height,
        "position": c.c2w[:3, 3].tolist()
    } for c in dataset.cameras]
    state.broadcast("sfm_status", {"status": "done", "num_images": len(dataset.cameras),
                                     "cameras": cams_summary,
                                     "aabb": dataset.aabb.tolist()})
    return {"status": "ok", "num_cameras": len(dataset.cameras),
            "num_images": len(dataset.images)}

@app.post("/api/training/start")
async def start_training(req: TrainReq):
    if state.trainer is None:
        raise HTTPException(400, "No dataset loaded")
    if state.project:
        state.trainer.set_checkpoint_dir(str(state.project.workspace / "checkpoints"))
    state.trainer.start(req.max_steps)
    return {"status": "ok"}

@app.post("/api/training/stop")
async def stop_training():
    if state.trainer:
        state.trainer.stop()
    return {"status": "ok"}

@app.get("/api/training/metrics")
async def get_training_metrics():
    if state.trainer is None:
        return {"training": False}
    m = state.trainer.metrics
    hist = state.trainer.metrics_history[-200:]
    return {"training": state.trainer.is_training,
            "step": m.step, "loss": m.loss, "psnr": m.psnr,
            "psnr_ema": m.psnr_ema, "lr": m.lr, "it_per_sec": m.it_per_sec,
            "history": [{"step": h.step, "loss": h.loss, "psnr": h.psnr_ema} for h in hist]}

@app.get("/api/training/preview.jpg")
async def get_training_preview():
    if state._last_frame is None:
        frame = np.full((480, 640, 3), 220, dtype=np.uint8)
    else:
        f = state._last_frame
        frame = (np.clip(f, 0, 1) * 255).astype(np.uint8) if f.dtype != np.uint8 else f
    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="JPEG", quality=88)
    return Response(content=buf.getvalue(), media_type="image/jpeg")

@app.post("/api/segmentation/click")
async def segment_click(req: ClickSegmentReq):
    if state.segmenter is None:
        raise HTTPException(400, "Segmentation not ready")
    state.segmenter.initialize()
    obj = state.segmenter.segment_clicked_object(req.view_idx, (req.screen_x, req.screen_y))
    if obj is None:
        return {"status": "no_object"}
    editor_id = state.editor.add_object(obj) if state.editor else obj.id
    state.broadcast("object_added", {
        "id": editor_id, "name": obj.name,
        "bounding_box": {
            "min": obj.bounding_box.min_corner.tolist(),
            "max": obj.bounding_box.max_corner.tolist()
        }
    })
    return {"status": "ok", "object_id": editor_id}

@app.get("/api/objects/list")
async def list_objects():
    objs = state.editor.all_objects() if state.editor else []
    return [{"id": o.id, "name": o.name,
             "bounding_box": {"min": o.bounding_box.min_corner.tolist(),
                              "max": o.bounding_box.max_corner.tolist()},
             "transform": o.transform.tolist(),
             "material": {
                 "enabled": o.material.enabled,
                 "base_color": o.material.base_color.tolist(),
                 "roughness": o.material.roughness,
                 "metallic": o.material.metallic,
                 "specular": o.material.specular
             }} for o in objs]

@app.post("/api/objects/translate")
async def translate_object(req: TransformReq):
    if not state.editor: raise HTTPException(400, "Editor not ready")
    ok = state.editor.translate_object(req.object_id, np.array(req.delta))
    state.broadcast("object_updated", {"id": req.object_id, "type": "translate"})
    return {"status": "ok" if ok else "not_found"}

@app.post("/api/objects/rotate")
async def rotate_object(req: RotateReq):
    if not state.editor: raise HTTPException(400, "Editor not ready")
    pivot = np.array(req.pivot) if req.pivot else None
    ok = state.editor.rotate_object(req.object_id, np.array(req.axis_angle), pivot)
    state.broadcast("object_updated", {"id": req.object_id, "type": "rotate"})
    return {"status": "ok" if ok else "not_found"}

@app.post("/api/objects/scale")
async def scale_object(req: ScaleReq):
    if not state.editor: raise HTTPException(400, "Editor not ready")
    pivot = np.array(req.pivot) if req.pivot else None
    ok = state.editor.scale_object(req.object_id, np.array(req.scale), pivot)
    state.broadcast("object_updated", {"id": req.object_id, "type": "scale"})
    return {"status": "ok" if ok else "not_found"}

@app.post("/api/objects/material")
async def set_material(req: MaterialReq):
    if not state.editor: raise HTTPException(400, "Editor not ready")
    mat = MaterialOverride(
        enabled=req.enabled,
        base_color=np.array(req.base_color, dtype=np.float32),
        roughness=req.roughness, metallic=req.metallic, specular=req.specular
    )
    ok = state.editor.set_object_material(req.object_id, mat)
    state.broadcast("object_updated", {"id": req.object_id, "type": "material"})
    return {"status": "ok" if ok else "not_found"}

@app.delete("/api/objects/{object_id}")
async def delete_object(object_id: int):
    if not state.editor: raise HTTPException(400, "Editor not ready")
    ok = state.editor.delete_object(object_id)
    state.broadcast("object_deleted", {"id": object_id})
    return {"status": "ok" if ok else "not_found"}

@app.post("/api/history/undo")
async def undo():
    if not state.editor: raise HTTPException(400, "Editor not ready")
    return {"status": "ok" if state.editor.undo() else "no_history"}

@app.post("/api/history/redo")
async def redo():
    if not state.editor: raise HTTPException(400, "Editor not ready")
    return {"status": "ok" if state.editor.redo() else "no_history"}

@app.post("/api/lights/add")
async def add_light(req: LightReq):
    if not state.lighting: raise HTTPException(400, "Lighting not ready")
    lid = state.lighting.add_light(
        req.type, np.array(req.position), req.intensity,
        np.array(req.color), radius=req.radius
    )
    state.broadcast("light_added", {"id": lid, "type": req.type})
    return {"status": "ok", "light_id": lid}

@app.get("/api/lights/list")
async def list_lights():
    if not state.lighting: return []
    return [{"id": l.id, "type": l.type,
             "position": l.position.tolist(),
             "intensity": l.intensity,
             "color": l.color.tolist(),
             "radius": l.radius} for l in state.lighting.all_lights()]

@app.patch("/api/lights/{light_id}")
async def update_light(light_id: int, req: UpdateLightReq):
    if not state.lighting: raise HTTPException(400, "Lighting not ready")
    kwargs = {}
    if req.position is not None: kwargs["position"] = req.position
    if req.intensity is not None: kwargs["intensity"] = req.intensity
    if req.color is not None: kwargs["color"] = req.color
    ok = state.lighting.update_light(light_id, **kwargs)
    state.broadcast("light_updated", {"id": light_id})
    return {"status": "ok" if ok else "not_found"}

@app.delete("/api/lights/{light_id}")
async def remove_light(light_id: int):
    if not state.lighting: raise HTTPException(400, "Lighting not ready")
    ok = state.lighting.remove_light(light_id)
    state.broadcast("light_deleted", {"id": light_id})
    return {"status": "ok" if ok else "not_found"}

@app.post("/api/hdri/upload")
async def upload_hdri(file: UploadFile = File(...)):
    if state.project is None:
        raise HTTPException(400, "No project")
    hdri_dir = state.project.workspace / "hdri"
    hdri_dir.mkdir(exist_ok=True)
    p = hdri_dir / file.filename
    with open(p, "wb") as out:
        shutil.copyfileobj(file.file, out)
    if state.lighting:
        state.lighting.set_hdri_path(str(p))
        state.broadcast("hdri_updated", {"path": str(p)})
    return {"status": "ok", "path": str(p)}

@app.post("/api/hdri/settings")
async def set_hdri_settings(intensity: float = 1.0, rotation: float = 0.0, enabled: bool = True):
    if not state.lighting: raise HTTPException(400, "Lighting not ready")
    state.lighting.set_hdri_intensity(intensity)
    state.lighting.set_hdri_rotation(rotation)
    state.lighting.scene.hdri.enabled = enabled
    return {"status": "ok"}

@app.post("/api/webrtc/offer")
async def webrtc_offer(req: WebRTCOfferReq):
    offer = await state.webrtc.create_offer(
        req.connection_id, (req.width, req.height), req.fps
    )
    return offer

@app.post("/api/webrtc/answer")
async def webrtc_answer(req: WebRTCAnswerReq):
    ok = await state.webrtc.set_remote_answer(req.connection_id, req.sdp, req.type)
    return {"status": "ok" if ok else "not_found"}

@app.post("/api/webrtc/ice")
async def webrtc_ice(req: WebRTCIceReq):
    ok = await state.webrtc.add_ice_candidate(
        req.connection_id, req.candidate, req.sdpMid, req.sdpMLineIndex
    )
    return {"status": "ok" if ok else "not_found"}

@app.post("/api/webrtc/close/{connection_id}")
async def webrtc_close(connection_id: str):
    await state.webrtc.close_connection(connection_id)
    return {"status": "ok"}

@app.get("/api/stream/mjpeg")
async def mjpeg_stream():
    streamer = MJPEGStreamer(state.webrtc.provider, target_fps=30)
    return StreamingResponse(streamer.multipart_generator(),
                              media_type="multipart/x-mixed-replace; boundary=frame")

@app.websocket("/ws")
async def ws_handler(ws: WebSocket):
    await ws.accept()
    cid = uuid.uuid4().hex
    state.ws_clients[cid] = ws
    try:
        while True:
            data = await ws.receive_text()
            msg = json.loads(data)
            if msg.get("type") == "ping":
                await ws.send_text(json.dumps({"type": "pong"}))
    except WebSocketDisconnect:
        pass
    finally:
        state.ws_clients.pop(cid, None)


class PlaceModelReq(BaseModel):
    model_name: str
    position: List[float] = Field(default_factory=lambda: [0, 0, 0])
    scale: float = 1.0

class SetTransformReq(BaseModel):
    object_id: int
    transform: List[List[float]]

class ImportModelReq(BaseModel):
    name: str = "imported"


@app.post("/api/project/open")
async def open_project_body(req: CreateProjectReq):
    pd = req.workspace or ("./workspace/" + req.name)
    state.project = ProjectFileManager(pd)
    try:
        p = state.project.get_config_path()
        if p.exists():
            state.config = AppConfig.load(str(p))
    except Exception:
        pass
    phase = "training" if state.project else "upload"
    return {"status": "ok", "dir": pd, "name": state.project.project_name, "phase": phase}

@app.post("/api/objects/{object_id}/translate")
async def object_set_transform(object_id: int, req: SetTransformReq):
    if not state.editor: raise HTTPException(400, "Editor not ready")
    mat = np.array(req.transform, dtype=np.float32)
    if mat.shape != (4, 4): raise HTTPException(400, "transform must be 4x4")
    ok = state.editor.set_object_transform(object_id, mat)
    state.broadcast("object_updated", {"id": object_id, "type": "transform"})
    return {"status": "ok" if ok else "not_found"}

@app.post("/api/objects/{object_id}/rotate")
async def object_rotate_set(object_id: int, req: SetTransformReq):
    if not state.editor: raise HTTPException(400, "Editor not ready")
    mat = np.array(req.transform, dtype=np.float32)
    if mat.shape != (4, 4): raise HTTPException(400, "transform must be 4x4")
    ok = state.editor.set_object_transform(object_id, mat)
    state.broadcast("object_updated", {"id": object_id, "type": "transform"})
    return {"status": "ok" if ok else "not_found"}

@app.post("/api/objects/{object_id}/scale")
async def object_scale_set(object_id: int, req: SetTransformReq):
    if not state.editor: raise HTTPException(400, "Editor not ready")
    mat = np.array(req.transform, dtype=np.float32)
    if mat.shape != (4, 4): raise HTTPException(400, "transform must be 4x4")
    ok = state.editor.set_object_transform(object_id, mat)
    state.broadcast("object_updated", {"id": object_id, "type": "transform"})
    return {"status": "ok" if ok else "not_found"}

@app.post("/api/model/place")
async def place_model(req: PlaceModelReq):
    if not state.editor:
        if state.trainer is None:
            raise HTTPException(400, "Dataset not loaded, run SfM first")
        from ..core.datatypes import SceneDataset
        state.editor = SceneEditManager(state.trainer.dataset)
    obj = state.editor.add_model_from_library(
        req.model_name, np.array(req.position, dtype=np.float32), float(req.scale)
    )
    if obj is None: raise HTTPException(500, "Failed to create model")
    state.broadcast("object_added", {
        "id": obj.id, "name": obj.name,
        "bounding_box": {
            "min": obj.bounding_box.min_corner.tolist(),
            "max": obj.bounding_box.max_corner.tolist()
        }
    })
    return {"status": "ok", "object_id": obj.id}

@app.post("/api/model/import")
async def import_model(file: UploadFile = File(...), name: str = "imported"):
    if state.project is None:
        raise HTTPException(400, "No project loaded")
    models_dir = state.project.workspace / "models"
    models_dir.mkdir(exist_ok=True)
    save_path = models_dir / f"{uuid.uuid4().hex}_{file.filename}"
    with open(save_path, "wb") as out:
        shutil.copyfileobj(file.file, out)
    if not state.editor:
        if state.trainer:
            state.editor = SceneEditManager(state.trainer.dataset)
        else:
            raise HTTPException(400, "Dataset not loaded")
    obj = state.editor.add_model_from_library(
        name or file.filename,
        np.array([0, 0, 0], dtype=np.float32),
        1.0
    )
    state.broadcast("object_added", {
        "id": obj.id, "name": obj.name,
        "bounding_box": {
            "min": obj.bounding_box.min_corner.tolist(),
            "max": obj.bounding_box.max_corner.tolist()
        }
    })
    return {"status": "ok", "object_id": obj.id, "saved_path": str(save_path)}

@app.get("/api/model/library")
async def list_model_library():
    library = [
        {"name": "立方体", "category": "基础体", "color": "#64b5f6"},
        {"name": "球体", "category": "基础体", "color": "#81c784"},
        {"name": "圆柱", "category": "基础体", "color": "#ffb74d"},
        {"name": "圆锥", "category": "基础体", "color": "#ba68c8"},
        {"name": "平面", "category": "基础体", "color": "#a1887f"},
        {"name": "圆环", "category": "基础体", "color": "#4fc3f7"},
        {"name": "沙发", "category": "家具", "color": "#78909c"},
        {"name": "桌子", "category": "家具", "color": "#8d6e63"},
        {"name": "椅子", "category": "家具", "color": "#a1887f"},
        {"name": "床", "category": "家具", "color": "#b0bec5"},
        {"name": "书架", "category": "家具", "color": "#6d4c41"},
        {"name": "衣柜", "category": "家具", "color": "#5d4037"},
        {"name": "轿车", "category": "车辆", "color": "#e53935"},
        {"name": "SUV", "category": "车辆", "color": "#1e88e5"},
        {"name": "卡车", "category": "车辆", "color": "#43a047"},
        {"name": "自行车", "category": "车辆", "color": "#6d4c41"},
        {"name": "树", "category": "植物", "color": "#2e7d32"},
        {"name": "灌木", "category": "植物", "color": "#558b2f"},
        {"name": "花", "category": "植物", "color": "#ec407a"},
        {"name": "房子", "category": "建筑", "color": "#bcaaa4"},
        {"name": "门", "category": "建筑", "color": "#6d4c41"},
        {"name": "窗户", "category": "建筑", "color": "#81d4fa"},
        {"name": "路灯", "category": "装饰", "color": "#424242"},
        {"name": "雕像", "category": "装饰", "color": "#90a4ae"},
    ]
    categories = ["全部", "基础体", "家具", "车辆", "植物", "建筑", "装饰"]
    return {"categories": categories, "models": library}


def run_server(host: str = "127.0.0.1", port: int = 8765):
    import uvicorn
    uvicorn.run(app, host=host, port=port, log_level="info")


class TimeSetReq(BaseModel):
    hour: float = 12.0
    year: int = 2026
    month: int = 6
    day: int = 21

class LocationReq(BaseModel):
    latitude: float
    longitude: float
    timezone_offset: float = 8.0

class SeasonReq(BaseModel):
    season: str = "summer"

class WeatherReq(BaseModel):
    weather: str = "clear"

class AnimationReq(BaseModel):
    is_playing: bool = True
    speed: float = 1.0

class TimeKeyframeReq(BaseModel):
    hour: float
    season: Optional[str] = None
    weather: Optional[str] = None
    label: str = ""


def _ensure_time_manager():
    if state.time_manager is None:
        state.time_manager = TimeManager()
    return state.time_manager


@app.get("/api/time/state")
async def get_time_state():
    tm = _ensure_time_manager()
    return tm.get_combined_lighting_params()


@app.post("/api/time/set")
async def set_time(req: TimeSetReq):
    tm = _ensure_time_manager()
    tm.set_time(req.hour)
    tm.set_date(req.year, req.month, req.day)
    params = tm.get_combined_lighting_params()
    state.broadcast("time_changed", params)
    return params


@app.post("/api/time/location")
async def set_location(req: LocationReq):
    tm = _ensure_time_manager()
    tm.set_location(req.latitude, req.longitude, req.timezone_offset)
    params = tm.get_combined_lighting_params()
    state.broadcast("location_changed", params)
    return params


@app.post("/api/time/season")
async def set_season(req: SeasonReq):
    tm = _ensure_time_manager()
    try:
        season = Season(req.season)
    except ValueError:
        raise HTTPException(400, f"Invalid season: {req.season}")
    tm.set_season(season)
    params = tm.get_combined_lighting_params()
    state.broadcast("season_changed", params)
    return params


@app.post("/api/time/weather")
async def set_weather(req: WeatherReq):
    tm = _ensure_time_manager()
    try:
        weather = WeatherType(req.weather)
    except ValueError:
        raise HTTPException(400, f"Invalid weather: {req.weather}")
    tm.set_weather(weather)
    params = tm.get_combined_lighting_params()
    state.broadcast("weather_changed", params)
    return params


@app.get("/api/time/trajectory")
async def get_sun_trajectory():
    tm = _ensure_time_manager()
    trajectory = tm.get_day_trajectory(step_minutes=10)
    return {
        "points": [
            {
                "hour": p.hour,
                "azimuth": p.azimuth,
                "elevation": p.elevation,
                "color_temperature": p.color_temperature,
                "intensity": p.intensity,
                "color": p.color.tolist(),
            }
            for p in trajectory
        ],
        "sunrise": tm.get_sun_position().sunrise_time,
        "sunset": tm.get_sun_position().sunset_time,
    }


@app.post("/api/time/animation")
async def set_animation(req: AnimationReq):
    tm = _ensure_time_manager()
    tm.state.is_playing = req.is_playing
    tm.state.animation_speed = req.speed
    return {"is_playing": tm.state.is_playing, "speed": tm.state.animation_speed}


@app.post("/api/time/keyframe")
async def add_time_keyframe(req: TimeKeyframeReq):
    tm = _ensure_time_manager()
    season = Season(req.season) if req.season else None
    weather = WeatherType(req.weather) if req.weather else None
    tm.add_keyframe(req.hour, season, weather, req.label)
    return {"keyframes": [
        {"hour": kf.hour, "season": kf.season.value, "weather": kf.weather.value, "label": kf.label}
        for kf in tm.state.keyframes
    ]}


@app.delete("/api/time/keyframe/{index}")
async def remove_time_keyframe(index: int):
    tm = _ensure_time_manager()
    tm.remove_keyframe(index)
    return {"keyframes": [
        {"hour": kf.hour, "season": kf.season.value, "weather": kf.weather.value, "label": kf.label}
        for kf in tm.state.keyframes
    ]}


@app.get("/api/time/keyframes")
async def get_time_keyframes():
    tm = _ensure_time_manager()
    return {"keyframes": [
        {"hour": kf.hour, "season": kf.season.value, "weather": kf.weather.value, "label": kf.label}
        for kf in tm.state.keyframes
    ]}


@app.get("/api/time/nerf_condition")
async def get_nerf_condition():
    tm = _ensure_time_manager()
    enc = tm.get_nerf_condition_encoding()
    return {"encoding": enc.tolist(), "dim": len(enc)}
