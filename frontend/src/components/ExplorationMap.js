import React, {
  useRef, useEffect, useCallback, useMemo, useState,
} from 'react';

// ── Grid dimensions ────────────────────────────────────────────────
const ROWS = 20;
const COLS = 30;

// ── Cell types ─────────────────────────────────────────────────────
const T = { UNEXPLORED: 0, EXPLORED: 1, SIGNAL: 2, CO2: 3, PRIORITY: 4 };

// ── Canvas cell pixel size ─────────────────────────────────────────
const CW = 22;   // cell width  (px)
const CH = 20;   // cell height (px)
const CANVAS_W = COLS * CW;
const CANVAS_H = ROWS * CH;

// ── Drone zone assignments (column ranges, inclusive) ──────────────
const ZONES = {
  D0: [0,  5],
  D1: [6,  11],
  D2: [12, 17],
  D3: [18, 23],
  D4: [24, 29],
};

// Starting positions (centre of each zone, row 0)
const INIT_POS = {
  D0: { r: 0, c: 2  },
  D1: { r: 0, c: 8  },
  D2: { r: 0, c: 14 },
  D3: { r: 0, c: 20 },
  D4: { r: 0, c: 26 },
};

// ── Colours ────────────────────────────────────────────────────────
const COLORS = {
  [T.UNEXPLORED]: null,                        // use dark grid bg
  [T.EXPLORED]:   [30,  160, 50],
  [T.SIGNAL]:     [30,  100, 220],
  [T.CO2]:        [220, 40,  40],
  [T.PRIORITY]:   [220, 200, 0],
};
const BG          = '#0a0a12';
const GRID_LINE   = '#141428';
const ZONE_LINE   = '#0a2a4a';
const DRONE_COLOR = '#00d4ff';

// ── Helper: valid neighbours within drone zone ─────────────────────
function neighbours(r, c, droneId) {
  const [cMin, cMax] = ZONES[droneId];
  return [
    { r: r - 1, c },
    { r: r + 1, c },
    { r, c: c - 1 },
    { r, c: c + 1 },
  ].filter(p => p.r >= 0 && p.r < ROWS && p.c >= cMin && p.c <= cMax);
}

// ── Seeded CO₂ hotspots ────────────────────────────────────────────
function makeCO2Hotspots() {
  // Deterministic placement spread across the grid
  return [
    { r: 4,  c: 3  },
    { r: 14, c: 9  },
    { r: 7,  c: 16 },
    { r: 17, c: 22 },
    { r: 3,  c: 27 },
  ];
}

// ── Build fresh grid ───────────────────────────────────────────────
function makeGrid() {
  return Array.from({ length: ROWS }, () =>
    Array.from({ length: COLS }, () => ({
      type:       T.UNEXPLORED,
      probability: 0,
      visitCount:  0,
      signal:      false,
      co2:         false,
    }))
  );
}

// ── Move selection: prefer unexplored, else least-visited ──────────
function pickNext(r, c, droneId, grid) {
  const ns = neighbours(r, c, droneId);
  if (ns.length === 0) return { r, c };

  const unexp = ns.filter(p => grid[p.r][p.c].type === T.UNEXPLORED);
  if (unexp.length > 0) {
    return unexp[Math.floor(Math.random() * unexp.length)];
  }
  // least visited
  ns.sort((a, b) => grid[a.r][a.c].visitCount - grid[b.r][b.c].visitCount);
  // break ties randomly
  const minV = grid[ns[0].r][ns[0].c].visitCount;
  const tied = ns.filter(p => grid[p.r][p.c].visitCount === minV);
  return tied[Math.floor(Math.random() * tied.length)];
}

// ── Near CO₂ hotspot? ──────────────────────────────────────────────
function nearCO2(r, c, hotspots) {
  return hotspots.some(h => Math.abs(h.r - r) <= 2 && Math.abs(h.c - c) <= 2);
}

// ── Spread probability to surrounding cells ────────────────────────
function spreadProb(grid, r, c, droneId, amount) {
  neighbours(r, c, droneId).forEach(p => {
    const cell = grid[p.r][p.c];
    cell.probability = Math.min(1, cell.probability + amount);
    if (!cell.signal && Math.random() < 0.25) {
      cell.signal = true;
    }
  });
}

// ── Recompute cell type from flags ─────────────────────────────────
function refreshType(cell) {
  if (cell.visitCount === 0)      cell.type = T.UNEXPLORED;
  else if (cell.signal && cell.co2) cell.type = T.PRIORITY;
  else if (cell.co2)              cell.type = T.CO2;
  else if (cell.signal)           cell.type = T.SIGNAL;
  else                            cell.type = T.EXPLORED;
}

// ── Canvas renderer ────────────────────────────────────────────────
function renderCanvas(ctx, grid, positions) {
  ctx.fillStyle = BG;
  ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);

  // Grid lines
  ctx.strokeStyle = GRID_LINE;
  ctx.lineWidth = 0.5;
  for (let r = 0; r <= ROWS; r++) {
    ctx.beginPath();
    ctx.moveTo(0, r * CH); ctx.lineTo(CANVAS_W, r * CH);
    ctx.stroke();
  }
  for (let c = 0; c <= COLS; c++) {
    ctx.beginPath();
    ctx.moveTo(c * CW, 0); ctx.lineTo(c * CW, CANVAS_H);
    ctx.stroke();
  }

  // Zone dividers
  ctx.strokeStyle = ZONE_LINE;
  ctx.lineWidth = 1.2;
  [6, 12, 18, 24].forEach(col => {
    ctx.beginPath();
    ctx.moveTo(col * CW, 0); ctx.lineTo(col * CW, CANVAS_H);
    ctx.stroke();
  });

  // Cells
  const droneSet = new Set(
    Object.values(positions).map(p => `${p.r},${p.c}`)
  );

  for (let r = 0; r < ROWS; r++) {
    for (let c = 0; c < COLS; c++) {
      const cell = grid[r][c];
      if (droneSet.has(`${r},${c}`)) continue; // drawn later

      if (cell.type === T.UNEXPLORED) continue; // leave as dark bg

      const base = COLORS[cell.type];
      const alpha = 0.25 + cell.probability * 0.65;
      // Fade visited cells slightly
      const fadeAlpha = cell.visitCount > 1
        ? alpha * (0.6 + 0.4 / cell.visitCount)
        : alpha;

      ctx.fillStyle = `rgba(${base[0]},${base[1]},${base[2]},${fadeAlpha.toFixed(2)})`;
      ctx.fillRect(c * CW + 1, r * CH + 1, CW - 2, CH - 2);
    }
  }

  // Drone scan trail highlights (glow on current row)
  Object.entries(positions).forEach(([, pos]) => {
    const x = pos.c * CW;
    const y = pos.r * CH;
    ctx.fillStyle = 'rgba(0,212,255,0.06)';
    ctx.fillRect(x - CW, y, CW * 3, CH);
  });

  // Drone icons
  Object.entries(positions).forEach(([droneId, pos]) => {
    const cx = pos.c * CW + CW / 2;
    const cy = pos.r * CH + CH / 2;
    const rOuter = Math.min(CW, CH) * 0.38;

    // Glow
    ctx.shadowBlur  = 10;
    ctx.shadowColor = DRONE_COLOR;

    ctx.fillStyle = DRONE_COLOR;
    ctx.beginPath();
    ctx.arc(cx, cy, rOuter, 0, Math.PI * 2);
    ctx.fill();

    ctx.shadowBlur = 0;

    // Drone index label
    ctx.fillStyle = '#000d14';
    ctx.font = `bold ${Math.floor(rOuter * 1.15)}px Courier New`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(droneId[1], cx, cy + 0.5);
  });
}

// ── Component ──────────────────────────────────────────────────────
const MOVE_INTERVAL = 500; // ms per drone step

export default function ExplorationMap({ droneData, droneIds }) {
  const canvasRef = useRef(null);
  const gridRef   = useRef(makeGrid());
  const posRef    = useRef({ ...INIT_POS });
  const hotspots  = useMemo(() => makeCO2Hotspots(), []);

  // Expose render tick so React re-renders the stats row
  const [stats, setStats] = useState({
    explored: 0, signal: 0, co2: 0, priority: 0,
  });

  // ── Movement + grid update loop ──────────────────────────────────
  useEffect(() => {
    const interval = setInterval(() => {
      const grid = gridRef.current;
      const pos  = posRef.current;

      droneIds.forEach(id => {
        const cur = pos[id];
        const next = pickNext(cur.r, cur.c, id, grid);
        pos[id] = next;

        const cell = grid[next.r][next.c];
        cell.visitCount++;

        // CO₂ detection
        if (nearCO2(next.r, next.c, hotspots)) cell.co2 = true;

        // Signal from YOLO person detection
        const count = droneData[id]?.person_count ?? 0;
        if (count > 0) {
          cell.signal      = true;
          cell.probability = Math.min(1, cell.probability + 0.15 * count);
          spreadProb(grid, next.r, next.c, id, 0.06 * count);
        } else {
          cell.probability = Math.min(1, cell.probability + 0.02);
        }

        refreshType(cell);
      });

      // Update per-cell types for neighbour cells that got spread
      for (let r = 0; r < ROWS; r++) {
        for (let c = 0; c < COLS; c++) {
          const cell = grid[r][c];
          if (cell.visitCount > 0) refreshType(cell);
        }
      }

      // Render
      const canvas = canvasRef.current;
      if (canvas) {
        const ctx = canvas.getContext('2d');
        renderCanvas(ctx, grid, pos);
      }

      // Stats
      let explored = 0, signal = 0, co2 = 0, priority = 0;
      for (let r = 0; r < ROWS; r++) {
        for (let c = 0; c < COLS; c++) {
          switch (grid[r][c].type) {
            case T.EXPLORED:  explored++;  break;
            case T.SIGNAL:    signal++;    break;
            case T.CO2:       co2++;       break;
            case T.PRIORITY:  priority++;  break;
            default: break;
          }
        }
      }
      setStats({ explored, signal, co2, priority });

    }, MOVE_INTERVAL);

    return () => clearInterval(interval);
  }, [droneIds, droneData, hotspots]);

  // Canvas initialisation
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    canvas.width  = CANVAS_W;
    canvas.height = CANVAS_H;
    const ctx = canvas.getContext('2d');
    renderCanvas(ctx, gridRef.current, posRef.current);
  }, []);

  const totalCells = ROWS * COLS;
  const explPct = Math.round(
    (stats.explored + stats.signal + stats.co2 + stats.priority) / totalCells * 100
  );

  return (
    <div className="exploration-container">
      <div className="panel-card" style={{ flexShrink: 0 }}>
        <div className="panel-title">
          Exploration Map — {COLS}×{ROWS} Grid &nbsp;|&nbsp; Coverage: {explPct}%
        </div>
      </div>

      {/* Canvas */}
      <div className="map-canvas-wrapper">
        <canvas
          ref={canvasRef}
          style={{ display: 'block', maxWidth: '100%', maxHeight: '100%' }}
        />
      </div>

      {/* Legend */}
      <div className="map-legend">
        {[
          { label: 'Unexplored',      color: '#141428' },
          { label: 'Explored',        color: 'rgba(30,160,50,0.75)' },
          { label: 'Signal (person)', color: 'rgba(30,100,220,0.75)' },
          { label: 'CO₂ / Danger',   color: 'rgba(220,40,40,0.75)' },
          { label: 'Priority',        color: 'rgba(220,200,0,0.80)' },
          { label: 'Drone',           color: '#00d4ff' },
        ].map(({ label, color }) => (
          <div key={label} className="legend-item">
            <div className="legend-swatch" style={{ background: color }} />
            {label}
          </div>
        ))}
      </div>

      {/* Stats */}
      <div className="map-stats">
        <div className="map-stat">Explored <span>{stats.explored}</span></div>
        <div className="map-stat">Signal   <span style={{ color: 'var(--zone-signal)' === '#0a2a6a' ? '#4a90d9' : '#4a90d9' }}>{stats.signal}</span></div>
        <div className="map-stat">CO₂      <span style={{ color: '#e05050' }}>{stats.co2}</span></div>
        <div className="map-stat">Priority <span style={{ color: 'var(--warn)' }}>{stats.priority}</span></div>
        <div className="map-stat" style={{ marginLeft: 'auto' }}>
          Total cells <span>{totalCells}</span>
        </div>
      </div>
    </div>
  );
}
