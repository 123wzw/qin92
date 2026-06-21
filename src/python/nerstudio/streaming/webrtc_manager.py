from __future__ import annotations
import asyncio
import time
import threading
import fractions
from typing import Optional, Callable, Tuple
import numpy as np

try:
    from aiortc import (
        RTCPeerConnection, RTCSessionDescription, MediaStreamTrack,
        RTCIceCandidate, RTCConfiguration, RTCIceServer
    )
    from av import VideoFrame
    HAS_AIORTC = True
except ImportError:
    HAS_AIORTC = False
    RTCPeerConnection = object
    MediaStreamTrack = object


class RenderFrameProvider:
    def __init__(self):
        self._current_frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._frame_callbacks: list[Callable[[np.ndarray], None]] = []

    def set_frame(self, frame: np.ndarray):
        with self._lock:
            self._current_frame = frame.copy()
        for cb in list(self._frame_callbacks):
            try:
                cb(frame)
            except Exception:
                pass

    def get_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._current_frame is None else self._current_frame.copy()

    def add_callback(self, cb: Callable[[np.ndarray], None]):
        self._frame_callbacks.append(cb)

    def remove_callback(self, cb: Callable[[np.ndarray], None]):
        if cb in self._frame_callbacks:
            self._frame_callbacks.remove(cb)


if HAS_AIORTC:
    class NeRFVideoTrack(MediaStreamTrack):
        kind = "video"

        def __init__(self, provider: RenderFrameProvider,
                      target_fps: int = 30,
                      target_size: Tuple[int, int] = (1280, 720)):
            super().__init__()
            self.provider = provider
            self.target_fps = target_fps
            self.target_w, self.target_h = target_size
            self._start = time.time()
            self._frame_idx = 0

        async def recv(self) -> "VideoFrame":
            pts, time_base = await self.next_timestamp()
            frame_np = self.provider.get_frame()
            if frame_np is None:
                frame_np = np.zeros((self.target_h, self.target_w, 3), dtype=np.uint8)
            if frame_np.dtype != np.uint8:
                frame_np = (np.clip(frame_np, 0, 1) * 255).astype(np.uint8)
            h, w = frame_np.shape[:2]
            if w != self.target_w or h != self.target_h:
                from PIL import Image
                frame_np = np.array(Image.fromarray(frame_np).resize(
                    (self.target_w, self.target_h), Image.BILINEAR
                ))
            frame = VideoFrame.from_ndarray(frame_np, format="rgb24")
            frame.pts = pts
            frame.time_base = time_base
            return frame

        async def next_timestamp(self):
            self._frame_idx += 1
            wait_until = self._start + self._frame_idx / self.target_fps
            delay = wait_until - time.time()
            if delay > 0:
                await asyncio.sleep(delay)
            pts = int(self._frame_idx * fractions.Fraction(90000, self.target_fps))
            time_base = fractions.Fraction(1, 90000)
            return pts, time_base


class WebRTCManager:
    def __init__(self, stun_server: str = "stun:stun.l.google.com:19302"):
        self.stun_server = stun_server
        self.provider = RenderFrameProvider()
        self.connections: dict[str, RTCPeerConnection] = {}
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._tracks: dict[str, MediaStreamTrack] = {}

    def set_event_loop(self, loop: asyncio.AbstractEventLoop):
        self._loop = loop

    def set_frame(self, frame: np.ndarray):
        self.provider.set_frame(frame)

    async def create_offer(self, connection_id: str,
                            target_size: Tuple[int, int] = (1280, 720),
                            target_fps: int = 30) -> dict:
        config = RTCConfiguration([RTCIceServer(self.stun_server)])
        pc = RTCPeerConnection(config)
        self.connections[connection_id] = pc

        if HAS_AIORTC:
            track = NeRFVideoTrack(self.provider, target_fps, target_size)
            pc.addTrack(track)
            self._tracks[connection_id] = track
        offer = await pc.createOffer()
        await pc.setLocalDescription(offer)
        return {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}

    async def set_remote_answer(self, connection_id: str, sdp: str, sdp_type: str) -> bool:
        pc = self.connections.get(connection_id)
        if pc is None:
            return False
        await pc.setRemoteDescription(RTCSessionDescription(sdp=sdp, type=sdp_type))
        return True

    async def add_ice_candidate(self, connection_id: str, candidate: str,
                                 sdp_mid: str, sdp_mline_index: int) -> bool:
        pc = self.connections.get(connection_id)
        if pc is None:
            return False
        await pc.addIceCandidate(RTCIceCandidate(
            candidate=candidate, sdpMid=sdp_mid,
            sdpMLineIndex=sdp_mline_index
        ))
        return True

    async def close_connection(self, connection_id: str):
        pc = self.connections.pop(connection_id, None)
        self._tracks.pop(connection_id, None)
        if pc is not None:
            await pc.close()

    async def close_all(self):
        for cid in list(self.connections.keys()):
            await self.close_connection(cid)

    def active_connection_count(self) -> int:
        return len(self.connections)


class MJPEGStreamer:
    def __init__(self, provider: RenderFrameProvider, target_fps: int = 30,
                  quality: int = 85):
        self.provider = provider
        self.target_fps = target_fps
        self.quality = quality
        self._frame: Optional[bytes] = None
        self._frame_time = 0.0

    def update_frame(self):
        now = time.time()
        if now - self._frame_time < 1.0 / self.target_fps:
            return
        frame = self.provider.get_frame()
        if frame is None:
            return
        if frame.dtype != np.uint8:
            frame = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
        from PIL import Image
        buf = io.BytesIO()
        Image.fromarray(frame).save(buf, format="JPEG", quality=self.quality)
        self._frame = buf.getvalue()
        self._frame_time = now

    def get_jpeg(self) -> bytes:
        self.update_frame()
        return self._frame or b""

    def multipart_generator(self):
        boundary = b"--frame"
        while True:
            frame = self.get_jpeg()
            if not frame:
                time.sleep(0.03)
                continue
            yield (boundary + b"\r\n" +
                   b"Content-Type: image/jpeg\r\n" +
                   b"Content-Length: " + str(len(frame)).encode() + b"\r\n\r\n" +
                   frame + b"\r\n")
            time.sleep(1.0 / self.target_fps)

import io
