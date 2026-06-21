import { useEffect, useRef, useState } from 'react';
import { useStore, apiFetch } from './store';
import MenuBar from './components/MenuBar';
import RenderViewport from './components/RenderViewport';
import Toolbar from './components/Toolbar';
import TrainingPanel from './components/TrainingPanel';
import ObjectsPanel from './components/ObjectsPanel';
import PropertyEditor from './components/PropertyEditor';
import LightingPanel from './components/LightingPanel';
import TimelinePanel from './components/TimelinePanel';
import TimeWeatherPanel from './components/TimeWeatherPanel';
import ModelLibrary from './components/ModelLibrary';
import WelcomeScreen from './components/WelcomeScreen';
import WebSocketManager from './lib/ws';

export default function App() {
  const dispatch = useStore(s => s.dispatch);
  const phase = useStore(s => s.phase);
  const projectName = useStore(s => s.projectName);

  const wsRef = useRef<WebSocketManager | null>(null);

  useEffect(() => {
    wsRef.current = new WebSocketManager();
    wsRef.current.onMessage = (msg: any) => handleWS(msg);
    wsRef.current.connect();
    return () => wsRef.current?.close();
  }, []);

  function handleWS(msg: any) {
    switch (msg.event) {
      case 'training_progress':
        dispatch({
          type: 'SET_METRICS',
          metrics: { ...msg.payload, training: useStore.getState().metrics.training },
        });
        break;
      case 'sfm_status': {
        dispatch({ type: 'SET_SFM', status: msg.payload });
        if (msg.payload.status === 'done') {
          dispatch({ type: 'SET_CAMERAS', cameras: msg.payload.cameras || [] });
          dispatch({ type: 'SET_PHASE', phase: 'training' });
        }
        break;
      }
      case 'object_added':
        break;
      case 'object_updated':
        refreshObjects();
        break;
      case 'object_deleted':
        refreshObjects();
        break;
      case 'light_added':
      case 'light_updated':
      case 'light_deleted':
        refreshLights();
        break;
      case 'time_changed':
      case 'season_changed':
      case 'weather_changed':
        break;
    }
  }

  async function refreshObjects() {
    try {
      const objs = await apiFetch('/api/objects/list');
      dispatch({ type: 'SET_OBJECTS', objects: objs });
    } catch {}
  }

  async function refreshLights() {
    try {
      const lights = await apiFetch('/api/lights/list');
      dispatch({ type: 'SET_LIGHTS', lights });
    } catch {}
  }

  if (phase === 'idle') {
    return <WelcomeScreen />;
  }

  return (
    <div className="flex flex-col h-full bg-panel">
      <MenuBar />
      <Toolbar />
      <div className="flex flex-1 min-h-0">
        <div className="flex flex-col w-72 border-r border-border">
          <TrainingPanel />
          <ObjectsPanel />
        </div>
        <div className="flex-1 flex flex-col min-w-0">
          <RenderViewport />
          <TimelinePanel />
        </div>
        <div className="flex flex-col w-80 border-l border-border">
          <PropertyEditor />
          <TimeWeatherPanel />
          <LightingPanel />
          <ModelLibrary />
        </div>
      </div>
      <footer className="px-3 py-1 text-xs text-subtext border-t border-border flex justify-between">
        <div>{projectName || '未命名项目'}</div>
        <div>
          {phase === 'upload' && '待上传图像'}
          {phase === 'sfm' && 'SfM 重建中'}
          {phase === 'training' && '训练中'}
          {phase === 'editing' && '编辑模式'}
        </div>
      </footer>
    </div>
  );
}
