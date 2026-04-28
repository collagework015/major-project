import React, { useRef, useEffect, useCallback } from 'react';

// SVG canvas dimensions
const W = 358;
const H = 160;

// 5 drone node positions arranged in a W/arc shape
const NODE_POSITIONS = {
  D0: { x: 40,  y: 120 },
  D1: { x: 110, y: 50  },
  D2: { x: 179, y: 130 },
  D3: { x: 248, y: 50  },
  D4: { x: 318, y: 120 },
};

// Mesh edges (full mesh between 5 nodes)
const EDGES = [
  ['D0','D1'],['D0','D2'],['D0','D3'],['D0','D4'],
  ['D1','D2'],['D1','D3'],['D1','D4'],
  ['D2','D3'],['D2','D4'],
  ['D3','D4'],
];

const ACCENT     = '#00d4ff';
const ACCENT_DIM = '#0a4a6a';
const NODE_R     = 16;

export default function MeshNetwork({ droneData, droneIds }) {
  const canvasRef = useRef(null);
  const animFrameRef = useRef(null);
  const phaseRef = useRef(0);   // animation phase for pulse rings

  const isDroneAlive = useCallback((id) => {
    const d = droneData[id];
    return !!(d?.last_update && Date.now() - d.last_update < 5000);
  }, [droneData]);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const dpr = window.devicePixelRatio || 1;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const scale = canvas.width / (W * dpr);
    ctx.save();
    ctx.scale(dpr * scale, dpr * scale);

    phaseRef.current = (phaseRef.current + 0.025) % (Math.PI * 2);

    // ── Draw edges ────────────────────────────────────────────
    EDGES.forEach(([a, b]) => {
      const pa = NODE_POSITIONS[a];
      const pb = NODE_POSITIONS[b];
      const aliveA = isDroneAlive(a);
      const aliveB = isDroneAlive(b);
      const active = aliveA && aliveB;

      ctx.beginPath();
      ctx.moveTo(pa.x, pa.y);
      ctx.lineTo(pb.x, pb.y);
      ctx.strokeStyle = active ? ACCENT_DIM : '#1a2a3a';
      ctx.lineWidth = active ? 1 : 0.5;
      ctx.setLineDash(active ? [] : [3, 4]);
      ctx.stroke();
      ctx.setLineDash([]);

      // Animated packet dot moving along active edges
      if (active) {
        const t = (Math.sin(phaseRef.current + pa.x * 0.05) + 1) / 2;
        const dx = pa.x + (pb.x - pa.x) * t;
        const dy = pa.y + (pb.y - pa.y) * t;
        ctx.beginPath();
        ctx.arc(dx, dy, 2.5, 0, Math.PI * 2);
        ctx.fillStyle = ACCENT;
        ctx.globalAlpha = 0.6;
        ctx.fill();
        ctx.globalAlpha = 1;
      }
    });

    // ── Draw nodes ────────────────────────────────────────────
    droneIds.forEach(id => {
      const pos = NODE_POSITIONS[id];
      const alive = isDroneAlive(id);
      const d = droneData[id];
      const hasPersons = (d?.person_count ?? 0) > 0;

      // Pulse ring for drones detecting persons
      if (alive && hasPersons) {
        const pulseR = NODE_R + 6 + Math.sin(phaseRef.current * 2) * 4;
        ctx.beginPath();
        ctx.arc(pos.x, pos.y, pulseR, 0, Math.PI * 2);
        ctx.strokeStyle = 'rgba(255, 214, 0, 0.4)';
        ctx.lineWidth = 2;
        ctx.stroke();
      }

      // Outer glow
      if (alive) {
        const grad = ctx.createRadialGradient(
          pos.x, pos.y, NODE_R * 0.4,
          pos.x, pos.y, NODE_R * 1.6
        );
        grad.addColorStop(0, 'rgba(0,212,255,0.25)');
        grad.addColorStop(1, 'rgba(0,212,255,0)');
        ctx.beginPath();
        ctx.arc(pos.x, pos.y, NODE_R * 1.6, 0, Math.PI * 2);
        ctx.fillStyle = grad;
        ctx.fill();
      }

      // Node circle
      ctx.beginPath();
      ctx.arc(pos.x, pos.y, NODE_R, 0, Math.PI * 2);
      ctx.fillStyle = alive ? '#0d1a2a' : '#0a0a14';
      ctx.fill();
      ctx.strokeStyle = alive ? ACCENT : '#2a3a4a';
      ctx.lineWidth = alive ? 1.5 : 0.8;
      ctx.stroke();

      // Icon — tiny drone shape (cross)
      if (alive) {
        ctx.strokeStyle = ACCENT;
        ctx.lineWidth = 1.5;
        ctx.lineCap = 'round';
        // Horizontal arm
        ctx.beginPath();
        ctx.moveTo(pos.x - 7, pos.y);
        ctx.lineTo(pos.x + 7, pos.y);
        ctx.stroke();
        // Vertical arm
        ctx.beginPath();
        ctx.moveTo(pos.x, pos.y - 7);
        ctx.lineTo(pos.x, pos.y + 7);
        ctx.stroke();
        // 4 rotor dots
        [[-6,-6],[6,-6],[-6,6],[6,6]].forEach(([dx,dy]) => {
          ctx.beginPath();
          ctx.arc(pos.x + dx, pos.y + dy, 2.5, 0, Math.PI * 2);
          ctx.fillStyle = ACCENT;
          ctx.fill();
        });
        ctx.lineCap = 'butt';
      } else {
        // Offline X
        ctx.strokeStyle = '#3a5a6a';
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(pos.x - 5, pos.y - 5); ctx.lineTo(pos.x + 5, pos.y + 5);
        ctx.moveTo(pos.x + 5, pos.y - 5); ctx.lineTo(pos.x - 5, pos.y + 5);
        ctx.stroke();
      }

      // Person count badge
      const count = d?.person_count ?? 0;
      if (alive && count > 0) {
        ctx.beginPath();
        ctx.arc(pos.x + 11, pos.y - 11, 8, 0, Math.PI * 2);
        ctx.fillStyle = '#ffd600';
        ctx.fill();
        ctx.fillStyle = '#000';
        ctx.font = 'bold 8px Courier New';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(count, pos.x + 11, pos.y - 11);
      }

      // Label below node
      ctx.font = `bold 10px Courier New`;
      ctx.fillStyle = alive ? ACCENT : '#3a5a6a';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(id, pos.x, pos.y + NODE_R + 4);
    });

    ctx.restore();
  }, [droneData, droneIds, isDroneAlive]);

  // Animation loop
  useEffect(() => {
    let running = true;
    const loop = () => {
      if (!running) return;
      draw();
      animFrameRef.current = requestAnimationFrame(loop);
    };
    animFrameRef.current = requestAnimationFrame(loop);
    return () => {
      running = false;
      cancelAnimationFrame(animFrameRef.current);
    };
  }, [draw]);

  // HiDPI canvas sizing
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width  = W * dpr;
    canvas.height = H * dpr;
    canvas.style.width  = `${W}px`;
    canvas.style.height = `${H}px`;
  }, []);

  return (
    <div className="mesh-container">
      <div className="panel-card">
        <div className="panel-title">Mesh Network — 5 Drones</div>
        <div className="mesh-svg-wrapper" style={{ height: H }}>
          <canvas ref={canvasRef} style={{ display: 'block' }} />
        </div>
      </div>
    </div>
  );
}
