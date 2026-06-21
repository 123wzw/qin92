import { useEffect, useRef, useState } from 'react';
import { useStore, apiFetch } from '@/store';
import * as THREE from 'three';
import { FullscreenOutlined } from '@ant-design/icons';

type TabKey = 'render' | 'camera' | 'compare';

export default function RenderViewport() {
  const dispatch = useStore(s => s.dispatch);
  const phase = useStore(s => s.phase);
  const objects = useStore(s => s.objects);
  const selectedObjectId = useStore(s => s.selectedObjectId);
  const selectedTool = useStore(s => s.selectedTool);
  const renderStreamUrl = useStore(s => s.renderStreamUrl);
  const metrics = useStore(s => s.metrics);

  const [activeTab, setActiveTab] = useState<TabKey>('render');
  const [previewUrl, setPreviewUrl] = useState('/api/training/preview.jpg');
  const [resolutionLabel, setResolutionLabel] = useState('1920×1080');

  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const overlayRef = useRef<HTMLDivElement>(null);
  const imgRef = useRef<HTMLImageElement>(null);

  const threeSceneRef = useRef<THREE.Scene | null>(null);
  const threeCameraRef = useRef<THREE.OrthographicCamera | null>(null);
  const threeRendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const animationRef = useRef<number>(0);
  const bboxMeshRef = useRef<THREE.LineSegments | null>(null);
  const gizmoGroupRef = useRef<THREE.Group | null>(null);
  const draggingRef = useRef<{ type: string | null; axis: string | null; startX: number; startY: number; startTransform: number[][] | null }>({
    type: null,
    axis: null,
    startX: 0,
    startY: 0,
    startTransform: null,
  });
  const raycasterRef = useRef<THREE.Raycaster>(new THREE.Raycaster());
  const mouseRef = useRef<THREE.Vector2>(new THREE.Vector2());

  useEffect(() => {
    if (phase !== 'training') return;
    const interval = setInterval(() => {
      setPreviewUrl(`/api/training/preview.jpg?t=${Date.now()}`);
    }, 300);
    return () => clearInterval(interval);
  }, [phase]);

  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (e.key === 'Escape') dispatch({ type: 'SELECT_OBJECT', id: null });
    }
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [dispatch]);

  useEffect(() => {
    if (!canvasRef.current || !overlayRef.current) return;

    const container = overlayRef.current;
    const canvas = canvasRef.current;

    const scene = new THREE.Scene();
    threeSceneRef.current = scene;

    const width = container.clientWidth;
    const height = container.clientHeight;
    const aspect = width / height;
    const frustumSize = 2;
    const camera = new THREE.OrthographicCamera(
      (frustumSize * aspect) / -2,
      (frustumSize * aspect) / 2,
      frustumSize / 2,
      frustumSize / -2,
      -1,
      1000
    );
    camera.position.z = 5;
    camera.lookAt(0, 0, 0);
    threeCameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({
      canvas,
      alpha: true,
      antialias: true,
    });
    renderer.setPixelRatio(window.devicePixelRatio);
    renderer.setSize(width, height);
    threeRendererRef.current = renderer;

    function onResize() {
      if (!container || !threeCameraRef.current || !threeRendererRef.current) return;
      const w = container.clientWidth;
      const h = container.clientHeight;
      const a = w / h;
      const cam = threeCameraRef.current;
      cam.left = (frustumSize * a) / -2;
      cam.right = (frustumSize * a) / 2;
      cam.top = frustumSize / 2;
      cam.bottom = frustumSize / -2;
      cam.updateProjectionMatrix();
      threeRendererRef.current.setSize(w, h);
    }
    const ro = new ResizeObserver(onResize);
    ro.observe(container);

    function animate() {
      if (threeRendererRef.current && threeSceneRef.current && threeCameraRef.current) {
        threeRendererRef.current.render(threeSceneRef.current, threeCameraRef.current);
      }
      animationRef.current = requestAnimationFrame(animate);
    }
    animate();

    return () => {
      ro.disconnect();
      cancelAnimationFrame(animationRef.current);
      renderer.dispose();
    };
  }, []);

  useEffect(() => {
    if (!threeSceneRef.current) return;
    const scene = threeSceneRef.current;

    if (bboxMeshRef.current) {
      scene.remove(bboxMeshRef.current);
      bboxMeshRef.current.geometry.dispose();
      (bboxMeshRef.current.material as THREE.Material).dispose();
      bboxMeshRef.current = null;
    }
    if (gizmoGroupRef.current) {
      scene.remove(gizmoGroupRef.current);
      gizmoGroupRef.current.traverse(obj => {
        if ((obj as THREE.Mesh).geometry) (obj as THREE.Mesh).geometry.dispose();
        if ((obj as THREE.Mesh).material) {
          const m = (obj as THREE.Mesh).material;
          if (Array.isArray(m)) m.forEach(mm => mm.dispose());
          else m.dispose();
        }
      });
      gizmoGroupRef.current = null;
    }

    if (selectedObjectId == null) return;

    const obj = objects.find(o => o.id === selectedObjectId);
    if (!obj) return;

    const center = [
      (obj.bounding_box.min[0] + obj.bounding_box.max[0]) / 2,
      (obj.bounding_box.min[1] + obj.bounding_box.max[1]) / 2,
      (obj.bounding_box.min[2] + obj.bounding_box.max[2]) / 2,
    ];
    const size = [
      Math.abs(obj.bounding_box.max[0] - obj.bounding_box.min[0]),
      Math.abs(obj.bounding_box.max[1] - obj.bounding_box.min[1]),
      Math.abs(obj.bounding_box.max[2] - obj.bounding_box.min[2]),
    ];

    const bboxGeo = new THREE.BoxGeometry(size[0], size[1], size[2]);
    const edges = new THREE.EdgesGeometry(bboxGeo);
    const bboxLine = new THREE.LineSegments(
      edges,
      new THREE.LineBasicMaterial({ color: 0xff9800, linewidth: 2 })
    );
    bboxLine.position.set(center[0], center[1], center[2]);
    bboxMeshRef.current = bboxLine;
    scene.add(bboxLine);

    const gizmo = new THREE.Group();
    gizmo.position.set(center[0], center[1], center[2]);

    if (selectedTool === 'move') {
      const arrowLen = 0.3;
      const xArrow = new THREE.ArrowHelper(
        new THREE.Vector3(1, 0, 0),
        new THREE.Vector3(0, 0, 0),
        arrowLen,
        0xff0000,
        0.06,
        0.04
      );
      xArrow.userData = { type: 'move', axis: 'x' };
      gizmo.add(xArrow);

      const yArrow = new THREE.ArrowHelper(
        new THREE.Vector3(0, 1, 0),
        new THREE.Vector3(0, 0, 0),
        arrowLen,
        0x00ff00,
        0.06,
        0.04
      );
      yArrow.userData = { type: 'move', axis: 'y' };
      gizmo.add(yArrow);

      const zArrow = new THREE.ArrowHelper(
        new THREE.Vector3(0, 0, 1),
        new THREE.Vector3(0, 0, 0),
        arrowLen,
        0x0000ff,
        0.06,
        0.04
      );
      zArrow.userData = { type: 'move', axis: 'z' };
      gizmo.add(zArrow);
    } else if (selectedTool === 'rotate') {
      const torusRadius = 0.25;
      const tubeRadius = 0.008;
      const xRing = new THREE.Mesh(
        new THREE.TorusGeometry(torusRadius, tubeRadius, 16, 48),
        new THREE.MeshBasicMaterial({ color: 0xff0000, side: THREE.DoubleSide })
      );
      xRing.rotation.y = Math.PI / 2;
      xRing.userData = { type: 'rotate', axis: 'x' };
      gizmo.add(xRing);

      const yRing = new THREE.Mesh(
        new THREE.TorusGeometry(torusRadius, tubeRadius, 16, 48),
        new THREE.MeshBasicMaterial({ color: 0x00ff00, side: THREE.DoubleSide })
      );
      yRing.rotation.x = Math.PI / 2;
      yRing.userData = { type: 'rotate', axis: 'y' };
      gizmo.add(yRing);

      const zRing = new THREE.Mesh(
        new THREE.TorusGeometry(torusRadius, tubeRadius, 16, 48),
        new THREE.MeshBasicMaterial({ color: 0x0000ff, side: THREE.DoubleSide })
      );
      zRing.userData = { type: 'rotate', axis: 'z' };
      gizmo.add(zRing);
    } else if (selectedTool === 'scale') {
      const handleSize = 0.04;
      function makeHandle(color: number, axis: 'x' | 'y' | 'z') {
        const box = new THREE.Mesh(
          new THREE.BoxGeometry(handleSize, handleSize, handleSize),
          new THREE.MeshBasicMaterial({ color })
        );
        const len = 0.2;
        if (axis === 'x') box.position.x = len;
        if (axis === 'y') box.position.y = len;
        if (axis === 'z') box.position.z = len;
        box.userData = { type: 'scale', axis };
        return box;
      }
      gizmo.add(makeHandle(0xff0000, 'x'));
      gizmo.add(makeHandle(0x00ff00, 'y'));
      gizmo.add(makeHandle(0x0000ff, 'z'));
    }

    gizmoGroupRef.current = gizmo;
    scene.add(gizmo);
  }, [selectedObjectId, selectedTool, objects]);

  function getNormalizedMouse(e: React.MouseEvent) {
    if (!overlayRef.current) return null;
    const rect = overlayRef.current.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * 2 - 1,
      y: -((e.clientY - rect.top) / rect.height) * 2 + 1,
      rect,
    };
  }

  function handleOverlayMouseDown(e: React.MouseEvent) {
    if (!threeSceneRef.current || !threeCameraRef.current) return;
    const nm = getNormalizedMouse(e);
    if (!nm) return;
    mouseRef.current.set(nm.x, nm.y);
    raycasterRef.current.setFromCamera(mouseRef.current, threeCameraRef.current);

    if (gizmoGroupRef.current) {
      const intersects = raycasterRef.current.intersectObject(gizmoGroupRef.current, true);
      if (intersects.length > 0) {
        const hit = intersects[0];
        const ud = hit.object.userData;
        if (ud.type) {
          e.stopPropagation();
          const selected = objects.find(o => o.id === selectedObjectId);
          draggingRef.current = {
            type: ud.type,
            axis: ud.axis,
            startX: e.clientX,
            startY: e.clientY,
            startTransform: selected ? selected.transform.map(r => [...r]) : null,
          };
          window.addEventListener('mousemove', handleWindowMouseMove);
          window.addEventListener('mouseup', handleWindowMouseUp);
          return;
        }
      }
    }

    const objectMeshes: { mesh: THREE.Mesh; id: number }[] = [];
    objects.forEach(o => {
      const c = [
        (o.bounding_box.min[0] + o.bounding_box.max[0]) / 2,
        (o.bounding_box.min[1] + o.bounding_box.max[1]) / 2,
        (o.bounding_box.min[2] + o.bounding_box.max[2]) / 2,
      ];
      const s = [
        Math.abs(o.bounding_box.max[0] - o.bounding_box.min[0]),
        Math.abs(o.bounding_box.max[1] - o.bounding_box.min[1]),
        Math.abs(o.bounding_box.max[2] - o.bounding_box.min[2]),
      ];
      const mesh = new THREE.Mesh(new THREE.BoxGeometry(s[0], s[1], s[2]));
      mesh.position.set(c[0], c[1], c[2]);
      objectMeshes.push({ mesh, id: o.id });
    });

    const allMeshes = objectMeshes.map(om => om.mesh);
    const objIntersects = raycasterRef.current.intersectObjects(allMeshes, false);
    if (objIntersects.length > 0) {
      const hitMesh = objIntersects[0].object as THREE.Mesh;
      const found = objectMeshes.find(om => om.mesh === hitMesh);
      if (found) {
        dispatch({ type: 'SELECT_OBJECT', id: found.id });
        objectMeshes.forEach(om => {
          om.mesh.geometry.dispose();
        });
        return;
      }
    }
    objectMeshes.forEach(om => {
      om.mesh.geometry.dispose();
    });
    dispatch({ type: 'SELECT_OBJECT', id: null });
  }

  function handleWindowMouseMove(e: MouseEvent) {
    const drag = draggingRef.current;
    if (!drag.type || !drag.axis || selectedObjectId == null) return;
    if (!overlayRef.current) return;

    const rect = overlayRef.current.getBoundingClientRect();
    const dx = (e.clientX - drag.startX) / rect.width * 2;
    const dy = (e.clientY - drag.startY) / rect.height * 2;

    const obj = objects.find(o => o.id === selectedObjectId);
    if (!obj) return;

    const newTransform = obj.transform.map(r => [...r]);

    if (drag.type === 'move') {
      const axis = drag.axis;
      const amount = (axis === 'y' ? -dy : dx) * 0.5;
      const axisIdx = axis === 'x' ? 0 : axis === 'y' ? 1 : 2;
      newTransform[axisIdx][3] += amount;
      dispatch({ type: 'UPDATE_OBJECT', id: selectedObjectId, patch: { transform: newTransform } });
    } else if (drag.type === 'rotate') {
      const delta = dx * Math.PI;
      const axis = drag.axis;
      const axisIdx = axis === 'x' ? 0 : axis === 'y' ? 1 : 2;
      const c = Math.cos(delta);
      const s = Math.sin(delta);
      const rot = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
      if (axisIdx === 0) {
        rot[1] = [0, c, -s];
        rot[2] = [0, s, c];
      } else if (axisIdx === 1) {
        rot[0] = [c, 0, s];
        rot[2] = [-s, 0, c];
      } else {
        rot[0] = [c, -s, 0];
        rot[1] = [s, c, 0];
      }
      for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 3; j++) {
          let sum = 0;
          for (let k = 0; k < 3; k++) sum += rot[i][k] * obj.transform[k][j];
          newTransform[i][j] = sum;
        }
      }
      dispatch({ type: 'UPDATE_OBJECT', id: selectedObjectId, patch: { transform: newTransform } });
    } else if (drag.type === 'scale') {
      const factor = 1 + dx;
      const axisIdx = drag.axis === 'x' ? 0 : drag.axis === 'y' ? 1 : 2;
      for (let r = 0; r < 3; r++) {
        newTransform[r][axisIdx] *= factor;
      }
      dispatch({ type: 'UPDATE_OBJECT', id: selectedObjectId, patch: { transform: newTransform } });
    }
  }

  async function handleWindowMouseUp() {
    window.removeEventListener('mousemove', handleWindowMouseMove);
    window.removeEventListener('mouseup', handleWindowMouseUp);

    const drag = draggingRef.current;
    const objId = selectedObjectId;
    draggingRef.current = { type: null, axis: null, startX: 0, startY: 0, startTransform: null };

    if (!drag.type || objId == null) return;

    const obj = objects.find(o => o.id === objId);
    if (!obj) return;

    try {
      if (drag.type === 'move') {
        await apiFetch(`/api/objects/${objId}/translate`, {
          method: 'POST',
          body: JSON.stringify({ transform: obj.transform }),
        });
      } else if (drag.type === 'rotate') {
        await apiFetch(`/api/objects/${objId}/rotate`, {
          method: 'POST',
          body: JSON.stringify({ transform: obj.transform }),
        });
      } else if (drag.type === 'scale') {
        await apiFetch(`/api/objects/${objId}/scale`, {
          method: 'POST',
          body: JSON.stringify({ transform: obj.transform }),
        });
      }
    } catch {}
  }

  const fps = metrics.it_per_sec > 0 ? Math.round(metrics.it_per_sec) : 0;

  const tabs: { key: TabKey; label: string }[] = [
    { key: 'render', label: '渲染视图' },
    { key: 'camera', label: '相机预览' },
    { key: 'compare', label: '对比视图' },
  ];

  return (
    <div ref={containerRef} className="relative flex-1 flex flex-col bg-black min-h-0 overflow-hidden">
      <div className="flex items-center gap-1 h-9 bg-surface border-b border-border px-2 shrink-0">
        {tabs.map(t => (
          <button
            key={t.key}
            onClick={() => setActiveTab(t.key)}
            className={`px-3 py-1 text-xs rounded-t transition-colors ${
              activeTab === t.key
                ? 'bg-panel text-accent border border-b-0 border-border -mb-px'
                : 'text-subtext hover:text-text hover:bg-border'
            }`}
          >
            {t.label}
          </button>
        ))}
        <div className="flex-1" />
        <button
          onClick={() => containerRef.current?.requestFullscreen()}
          className="p-1.5 rounded hover:bg-border text-subtext hover:text-text text-xs"
          title="全屏"
        >
          <FullscreenOutlined />
        </button>
      </div>

      <div ref={overlayRef} className="relative flex-1 min-h-0 flex items-center justify-center overflow-hidden">
        {activeTab === 'render' && (
          <>
            {renderStreamUrl ? (
              <video
                src={renderStreamUrl}
                autoPlay
                playsInline
                muted
                className="max-w-full max-h-full object-contain"
              />
            ) : (
              <img
                ref={imgRef}
                src={previewUrl}
                alt="渲染预览"
                className="max-w-full max-h-full object-contain pointer-events-none"
                onError={() => {}}
              />
            )}
          </>
        )}
        {activeTab === 'camera' && (
          <div className="text-subtext text-sm flex items-center justify-center w-full h-full">
            相机视图 - 请选择相机
          </div>
        )}
        {activeTab === 'compare' && (
          <div className="flex w-full h-full gap-px">
            <div className="flex-1 flex items-center justify-center bg-surface/50">
              {renderStreamUrl ? (
                <video
                  src={renderStreamUrl}
                  autoPlay
                  playsInline
                  muted
                  className="max-w-full max-h-full object-contain"
                />
              ) : (
                <img src={previewUrl} alt="" className="max-w-full max-h-full object-contain" />
              )}
            </div>
            <div className="flex-1 flex items-center justify-center bg-surface/50 text-subtext text-xs">
              参考图像
            </div>
          </div>
        )}

        <canvas
          ref={canvasRef}
          className="absolute inset-0 w-full h-full cursor-crosshair"
          onMouseDown={handleOverlayMouseDown}
        />

        <div className="absolute bottom-3 right-3 bg-surface/90 backdrop-blur-sm border border-border rounded px-3 py-2 text-xs space-y-1">
          <div className="flex justify-between gap-6">
            <span className="text-subtext">分辨率</span>
            <span className="text-text font-mono">{resolutionLabel}</span>
          </div>
          <div className="flex justify-between gap-6">
            <span className="text-subtext">帧率</span>
            <span className={`font-mono ${fps >= 25 ? 'text-green-400' : fps >= 10 ? 'text-yellow-400' : 'text-red-400'}`}>
              {fps} FPS
            </span>
          </div>
          {phase === 'training' && (
            <div className="flex justify-between gap-6">
              <span className="text-subtext">Step</span>
              <span className="text-accent font-mono">{metrics.step}</span>
            </div>
          )}
        </div>

        {selectedObjectId != null && (
          <div className="absolute top-3 left-3 bg-surface/90 backdrop-blur-sm border border-accent/50 rounded px-3 py-2 text-xs">
            <div className="text-accent font-medium">
              {objects.find(o => o.id === selectedObjectId)?.name || `物体 #${selectedObjectId}`}
            </div>
            <div className="text-subtext mt-0.5">
              工具: {selectedTool === 'move' ? '移动' : selectedTool === 'rotate' ? '旋转' : selectedTool === 'scale' ? '缩放' : selectedTool === 'paint' ? '画笔' : '选择'}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
