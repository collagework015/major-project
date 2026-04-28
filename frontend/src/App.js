import React, { useState, useEffect, useRef, useCallback } from 'react';
import TopBar from './components/TopBar';
import MeshNetwork from './components/MeshNetwork';
import LiveFeed from './components/LiveFeed';
import ExplorationMap from './components/ExplorationMap';
import SensorPanel from './components/SensorPanel';
import './styles.css';

const WS_URL   = process.env.REACT_APP_WS_URL || 'ws://localhost:8000/ws';
const DRONE_IDS  = ['D0', 'D1', 'D2', 'D3', 'D4'];

const initDroneData = () =>
  Object.fromEntries(
    DRONE_IDS.map(id => [id, {
      rgb_frame:     null,
      thermal_frame: null,
      person_count:  0,
      bboxes:        [],
      last_update:   null,
    }])
  );

export default function App() {
  const [droneData,       setDroneData]       = useState(initDroneData);
  const [socketConnected, setSocketConnected] = useState(false);

  const socketRef = useRef(null);

  const handleDroneUpdate = useCallback((data) => {
    const { drone_id, rgb_frame, thermal_frame, person_count, bboxes } = data;
    if (!DRONE_IDS.includes(drone_id)) return;

    setDroneData(prev => ({
      ...prev,
      [drone_id]: {
        rgb_frame,
        thermal_frame,
        person_count: person_count ?? 0,
        bboxes:       bboxes ?? [],
        last_update:  Date.now(),
      },
    }));
  }, []);

  useEffect(() => {
    const socket = new WebSocket(WS_URL);
    socketRef.current = socket;

    socket.onopen = () => {
      console.log("✅ WebSocket connected");
      setSocketConnected(true);
    };

    socket.onclose = () => {
      console.log("❌ WebSocket disconnected");
      setSocketConnected(false);
    };

    socket.onerror = (err) => {
      console.error("WebSocket error:", err);
    };

    socket.onmessage = (event) => {
      const data = JSON.parse(event.data);

      if (data.drones) {
        data.drones.forEach(d => {
          handleDroneUpdate({
            drone_id:      d.id,
            rgb_frame:     d.rgb_frame     ?? null,
            thermal_frame: d.thermal_frame ?? null,
            person_count:  d.person_count  ?? 0,
            bboxes:        d.bboxes        ?? [],
          });
        });
      }
    };

    return () => socket.close();
  }, [handleDroneUpdate]);

  return (
    <div className="app-container">
      <TopBar
        socketConnected={socketConnected}
        droneData={droneData}
        droneIds={DRONE_IDS}
      />

      <div className="main-layout">
        {/* LEFT */}
        <div className="left-panel">
          <MeshNetwork droneData={droneData} droneIds={DRONE_IDS} />
          <LiveFeed    droneData={droneData} droneIds={DRONE_IDS} />
        </div>

        {/* RIGHT */}
        <div className="right-panel">
          <ExplorationMap droneData={droneData} droneIds={DRONE_IDS} />
          <SensorPanel droneIds={DRONE_IDS} />
        </div>
      </div>
    </div>
  );
}