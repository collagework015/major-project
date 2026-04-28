import React, { useState, useRef, useEffect } from 'react';

export default function LiveFeed({ droneData, droneIds }) {
  const [selectedDrone, setSelectedDrone] = useState(droneIds[0]);
  const prevCountRef = useRef(0);
  const [countPulse, setCountPulse] = useState(false);

  const data = droneData[selectedDrone] ?? {};
  const { rgb_frame, thermal_frame, person_count = 0 } = data;

  // Pulse animation when person count changes
  useEffect(() => {
    if (person_count !== prevCountRef.current) {
      prevCountRef.current = person_count;
      setCountPulse(true);
      const t = setTimeout(() => setCountPulse(false), 700);
      return () => clearTimeout(t);
    }
  }, [person_count]);

  const rgbSrc     = rgb_frame     ? `data:image/jpeg;base64,${rgb_frame}`     : null;
  const thermalSrc = thermal_frame ? `data:image/jpeg;base64,${thermal_frame}` : null;

  return (
    <div className="livefeed-container">
      {/* Drone selector */}
      <div className="panel-card" style={{ padding: '8px', flexShrink: 0 }}>
        <div className="panel-title" style={{ marginBottom: 6 }}>Live Feed — Select Drone</div>
        <div className="drone-selector">
          {droneIds.map(id => {
            const d = droneData[id];
            const alive = !!(d?.last_update && Date.now() - d.last_update < 5000);
            return (
              <button
                key={id}
                className={`drone-btn ${selectedDrone === id ? 'selected' : ''}`}
                onClick={() => setSelectedDrone(id)}
              >
                {id}
                {alive && (
                  <span style={{
                    marginLeft: 4,
                    fontSize: 7,
                    color: 'var(--ok)',
                    verticalAlign: 'middle',
                  }}>●</span>
                )}
              </button>
            );
          })}
        </div>
      </div>

      {/* Person count */}
      <div className="person-count-bar">
        <span className="person-count-label">PERSONS DETECTED</span>
        <span className={`person-count-val ${countPulse || person_count > 0 ? 'detected' : ''}`}>
          {person_count}
        </span>
        <span style={{ fontSize: 10, color: 'var(--text-dim)', marginLeft: 4 }}>
          {person_count === 1 ? 'person' : 'persons'}
        </span>
        <span className="drone-id-tag">{selectedDrone}</span>
      </div>

      {/* Feed panels */}
      <div className="feed-grid">
        {/* RGB feed */}
        <div className="feed-slot">
          <div className="feed-label">RGB · Scene</div>
          <div className="feed-img-wrapper">
            {rgbSrc ? (
              <img src={rgbSrc} alt={`${selectedDrone} RGB`} />
            ) : (
              <div className="feed-no-signal">
                NO SIGNAL<br />
                <span style={{ fontSize: 9, opacity: 0.5 }}>{selectedDrone}</span>
              </div>
            )}
          </div>
        </div>

        {/* Thermal feed */}
        <div className="feed-slot">
          <div className="feed-label thermal-label">THERMAL · Infrared</div>
          <div className="feed-img-wrapper">
            {thermalSrc ? (
              <img src={thermalSrc} alt={`${selectedDrone} Thermal`} />
            ) : (
              <div className="feed-no-signal">
                NO SIGNAL<br />
                <span style={{ fontSize: 9, opacity: 0.5 }}>{selectedDrone}</span>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Detection metadata */}
      {data.bboxes && data.bboxes.length > 0 && (
        <div style={{
          background: 'var(--bg-card)',
          border: '1px solid var(--border)',
          borderRadius: 4,
          padding: '5px 8px',
          flexShrink: 0,
        }}>
          <div style={{ fontSize: 9, color: 'var(--text-dim)', marginBottom: 3, letterSpacing: 1 }}>
            DETECTIONS
          </div>
          {data.bboxes.slice(0, 4).map((bb, i) => (
            <div key={i} style={{ fontSize: 9, color: 'var(--ok)', fontFamily: 'monospace' }}>
              #{i + 1} &nbsp;
              [{bb.x1},{bb.y1}]→[{bb.x2},{bb.y2}]&nbsp;
              conf:{(bb.confidence * 100).toFixed(0)}%
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
