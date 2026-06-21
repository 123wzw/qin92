export interface Vec3 { x: number; y: number; z: number; }

export interface Vec4 { x: number; y: number; z: number; w: number; }

export interface CameraInfo {
  width: number;
  height: number;
  position: number[];
}

export interface BoundingBox {
  min: number[];
  max: number[];
}

export interface Material {
  enabled: boolean;
  base_color: number[];
  roughness: number;
  metallic: number;
  specular: number;
}

export interface SceneObject {
  id: number;
  name: string;
  bounding_box: BoundingBox;
  transform: number[][];
  material: Material;
}

export interface LightSource {
  id: number;
  type: string;
  position: number[];
  intensity: number;
  color: number[];
  radius: number;
}

export interface TrainingMetrics {
  training: boolean;
  step: number;
  loss: number;
  psnr: number;
  psnr_ema: number;
  lr: number;
  it_per_sec: number;
  history?: { step: number; loss: number; psnr: number }[];
}

export interface SFMStatus {
  status: string;
  num_images?: number;
  cameras?: CameraInfo[];
  aabb?: number[][];
  progress?: number;
  error?: string;
}

export interface AppState {
  projectDir: string;
  projectName: string;
  phase: 'idle' | 'upload' | 'sfm' | 'training' | 'editing';
  cameras: CameraInfo[];
  objects: SceneObject[];
  lights: LightSource[];
  selectedObjectId: number | null;
  selectedLightId: number | null;
  selectedTool: 'select' | 'move' | 'rotate' | 'scale' | 'paint';
  metrics: TrainingMetrics;
  sfmStatus: SFMStatus | null;
  renderStreamUrl: string;
  undoStackSize: number;
  redoStackSize: number;
}

export type AppAction =
  | { type: 'SET_PROJECT'; dir: string; name: string }
  | { type: 'SET_PHASE'; phase: AppState['phase'] }
  | { type: 'SET_CAMERAS'; cameras: CameraInfo[] }
  | { type: 'SET_OBJECTS'; objects: SceneObject[] }
  | { type: 'ADD_OBJECT'; object: SceneObject }
  | { type: 'UPDATE_OBJECT'; id: number; patch: Partial<SceneObject> }
  | { type: 'DELETE_OBJECT'; id: number }
  | { type: 'SELECT_OBJECT'; id: number | null }
  | { type: 'SET_LIGHTS'; lights: LightSource[] }
  | { type: 'ADD_LIGHT'; light: LightSource }
  | { type: 'UPDATE_LIGHT'; id: number; patch: Partial<LightSource> }
  | { type: 'DELETE_LIGHT'; id: number }
  | { type: 'SELECT_LIGHT'; id: number | null }
  | { type: 'SET_TOOL'; tool: AppState['selectedTool'] }
  | { type: 'SET_METRICS'; metrics: TrainingMetrics }
  | { type: 'SET_SFM'; status: SFMStatus }
  | { type: 'SET_STREAM'; url: string }
  | { type: 'SET_HISTORY_SIZES'; undo: number; redo: number };
