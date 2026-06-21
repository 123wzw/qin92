import { create } from 'zustand';
import type { AppState, AppAction, SceneObject, LightSource, TrainingMetrics, SFMStatus, CameraInfo } from './types';

const initialState: AppState = {
  projectDir: '',
  projectName: '',
  phase: 'idle',
  cameras: [],
  objects: [],
  lights: [],
  selectedObjectId: null,
  selectedLightId: null,
  selectedTool: 'select',
  metrics: { training: false, step: 0, loss: 0, psnr: 0, psnr_ema: 0, lr: 0, it_per_sec: 0 },
  sfmStatus: null,
  renderStreamUrl: '',
  undoStackSize: 0,
  redoStackSize: 0,
};

function reducer(state: AppState, action: AppAction): AppState {
  switch (action.type) {
    case 'SET_PROJECT':
      return { ...state, projectDir: action.dir, projectName: action.name };
    case 'SET_PHASE':
      return { ...state, phase: action.phase };
    case 'SET_CAMERAS':
      return { ...state, cameras: action.cameras };
    case 'SET_OBJECTS':
      return { ...state, objects: action.objects };
    case 'ADD_OBJECT':
      return { ...state, objects: [...state.objects, action.object], selectedObjectId: action.object.id };
    case 'UPDATE_OBJECT':
      return {
        ...state,
        objects: state.objects.map(o => o.id === action.id ? { ...o, ...action.patch } : o),
      };
    case 'DELETE_OBJECT':
      return {
        ...state,
        objects: state.objects.filter(o => o.id !== action.id),
        selectedObjectId: state.selectedObjectId === action.id ? null : state.selectedObjectId,
      };
    case 'SELECT_OBJECT':
      return { ...state, selectedObjectId: action.id, selectedLightId: null };
    case 'SET_LIGHTS':
      return { ...state, lights: action.lights };
    case 'ADD_LIGHT':
      return { ...state, lights: [...state.lights, action.light], selectedLightId: action.light.id };
    case 'UPDATE_LIGHT':
      return {
        ...state,
        lights: state.lights.map(l => l.id === action.id ? { ...l, ...action.patch } : l),
      };
    case 'DELETE_LIGHT':
      return {
        ...state,
        lights: state.lights.filter(l => l.id !== action.id),
        selectedLightId: state.selectedLightId === action.id ? null : state.selectedLightId,
      };
    case 'SELECT_LIGHT':
      return { ...state, selectedLightId: action.id, selectedObjectId: null };
    case 'SET_TOOL':
      return { ...state, selectedTool: action.tool };
    case 'SET_METRICS':
      return { ...state, metrics: action.metrics };
    case 'SET_SFM':
      return { ...state, sfmStatus: action.status };
    case 'SET_STREAM':
      return { ...state, renderStreamUrl: action.url };
    case 'SET_HISTORY_SIZES':
      return { ...state, undoStackSize: action.undo, redoStackSize: action.redo };
    default:
      return state;
  }
}

interface Store extends AppState {
  dispatch: (action: AppAction) => void;
}

export const useStore = create<Store>((set, get) => ({
  ...initialState,
  dispatch: (action) => set((s) => reducer(s, action)),
}));

export async function apiFetch<T = any>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  });
  if (!res.ok) {
    const err = await res.text();
    throw new Error(`HTTP ${res.status}: ${err}`);
  }
  const ct = res.headers.get('content-type') || '';
  if (ct.includes('application/json')) {
    return res.json();
  }
  return res as any;
}

export { initialState };
