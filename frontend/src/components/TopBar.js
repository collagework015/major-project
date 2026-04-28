import React, { useState, useEffect } from 'react';

const NOW_INTERVAL = 1000; // update clock every second

export default function TopBar({ socketConnected, droneData, droneIds }) {
  const [now, setNow] = useState(new Date());

  useEffect(() => {
    const id = setInterval(() => setNow(new Date()), NOW_INTERVAL);
    return () => clearInterval(id);
  }, []);

  const timeStr = now.toTimeString().slice(0, 8);
  const dateStr = now.toISOString().slice(0, 10);

  const activeDrones = droneIds.filter(id => {
    const d = droneData[id];
    return d?.last_update && Date.now() - d.last_update < 5000;
  });

  const totalPersons = droneIds.reduce(
    (sum, id) => sum + (droneData[id]?.person_count ?? 0), 0
  );

  const connDot = socketConnected ? 'ok' : 'danger';
  const connLabel = socketConnected ? 'CONNECTED' : 'OFFLINE';

  return (
    <header className="topbar">
      {/* Logo */}
      <div className="topbar-logo">
        UAV <span>·</span> DISASTER RESPONSE
      </div>

      <div className="topbar-sep" />

      {/* Server connection */}
      <div className="topbar-stat">
        <span className={`status-dot ${connDot}`} />
        SERVER&nbsp;
        <span className="topbar-stat-val">{connLabel}</span>
      </div>

      <div className="topbar-sep" />

      {/* Active drones */}
      <div className="topbar-stat">
        DRONES ONLINE&nbsp;
        <span className="topbar-stat-val">{activeDrones.length}/{droneIds.length}</span>
      </div>

      <div className="topbar-sep" />

      {/* Total persons detected */}
      <div className="topbar-stat">
        PERSONS DETECTED&nbsp;
        <span className="topbar-stat-val" style={{
          color: totalPersons > 0 ? 'var(--warn)' : undefined,
          textShadow: totalPersons > 0 ? '0 0 10px var(--warn)' : undefined,
        }}>
          {totalPersons}
        </span>
      </div>

      {/* Right side */}
      <div className="topbar-right">
        {/* Per-drone status badges */}
        <div className="drone-badges">
          {droneIds.map(id => {
            const d = droneData[id];
            const alive = d?.last_update && Date.now() - d.last_update < 5000;
            return (
              <div key={id} className={`drone-badge ${alive ? 'active' : ''}`}>
                {id}
              </div>
            );
          })}
        </div>

        <div className="topbar-sep" />

        {/* Mission clock */}
        <div className="topbar-time">{dateStr}&nbsp;&nbsp;{timeStr}</div>
      </div>
    </header>
  );
}
