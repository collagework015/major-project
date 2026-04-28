/**
 * SensorPanel.js
 *
 * Synthetic real-time sensor telemetry per drone.
 * CO₂ concentration (ppm) + RF signal strength (dBm) — both
 * use a smooth random-walk with mean-reversion, occasional spikes,
 * and threshold-crossing event alerts.
 *
 * All data is generated in the frontend; no backend calls needed.
 */

import React, { useState, useEffect, useRef, useCallback } from 'react';

// ── Update cadence ─────────────────────────────────────────────────
const UPDATE_MS   = 850;   // sensor tick
const HISTORY_LEN = 28;    // sparkline data points

// ── CO₂ profiles per drone (ppm) ──────────────────────────────────
// Grounded in a real disaster scenario:
//   D0 – structural collapse + smouldering debris → elevated
//   D1 – residential gas leak → mildly elevated, but rising
//   D2 – active fire hotspot → CRITICAL
//   D3 – open staging area → near-normal atmospheric
//   D4 – dense rubble field, possible trapped survivors → elevated
const CO2_PROFILES = {
  D0: { base: 1840, volatility: 55, label: 'Collapse Zone'  },
  D1: { base:  622, volatility: 38, label: 'Residential'    },
  D2: { base: 2975, volatility: 140, label: 'Fire Hotspot'  },
  D3: { base:  418, volatility: 18, label: 'Staging Area'   },
  D4: { base: 1215, volatility: 70, label: 'Rubble Field'   },
};

// ── RF signal profiles per drone (dBm) ────────────────────────────
// Based on simulated survivor beacon / device proximity:
//   D0 – thick concrete walls attenuate signal
//   D1 – survivor phone Wi-Fi in range → strong lock
//   D2 – smoke / metallic debris → moderate
//   D3 – clear LoRa beacon → good
//   D4 – buried BLE tag → very weak
const SIG_PROFILES = {
  D0: { base: -76, volatility: 4.5, band: '868 MHz', proto: 'LoRa'    },
  D1: { base: -44, volatility: 2.5, band: '2.4 GHz', proto: 'Wi-Fi'   },
  D2: { base: -61, volatility: 6.0, band: '2.4 GHz', proto: 'Wi-Fi'   },
  D3: { base: -51, volatility: 3.2, band: '915 MHz', proto: 'LoRaWAN' },
  D4: { base: -87, volatility: 5.0, band: 'BLE 5.0', proto: 'BLE'     },
};

// ── CO₂ thresholds (ppm) ──────────────────────────────────────────
const CO2_NORMAL   =  600;
const CO2_ELEVATED = 1500;
const CO2_DANGER   = 2500;

// ── Signal thresholds (dBm) ───────────────────────────────────────
const SIG_STRONG = -50;
const SIG_GOOD   = -65;
const SIG_FAIR   = -78;
const SIG_WEAK   = -88;

// ── Helpers ────────────────────────────────────────────────────────

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

/** Smooth random walk toward base, with occasional spikes */
function stepCO2(curr, profile) {
  const { base, volatility } = profile;
  const noise      = (Math.random() - 0.5) * volatility;
  const revert     = (base - curr) * 0.035;
  const spikeRoll  = Math.random();
  const spike      = spikeRoll < 0.02
    ? (Math.random() > 0.4 ? volatility * 3.5 : -volatility * 1.8)
    : 0;
  return clamp(Math.round(curr + noise + revert + spike), 350, 5200);
}

function stepSignal(curr, profile) {
  const { base, volatility } = profile;
  const noise  = (Math.random() - 0.5) * volatility;
  const revert = (base - curr) * 0.055;
  const fade   = Math.random() < 0.015 ? -(volatility * 3) : 0; // multipath fade
  return clamp(parseFloat((curr + noise + revert + fade).toFixed(1)), -95, -18);
}

function co2Info(ppm) {
  if (ppm > CO2_DANGER)   return { label: 'CRITICAL', color: '#ff1744', dot: 'danger' };
  if (ppm > CO2_ELEVATED) return { label: 'WARNING',  color: '#ff6d00', dot: 'warn'   };
  if (ppm > CO2_NORMAL)   return { label: 'ELEVATED', color: '#ffd600', dot: 'warn'   };
  return                         { label: 'NORMAL',   color: '#00c853', dot: 'ok'     };
}

function sigInfo(dBm) {
  if (dBm >= SIG_STRONG) return { label: 'STRONG',   bars: 4, color: '#00c853', pct: dBmPct(dBm) };
  if (dBm >= SIG_GOOD)   return { label: 'GOOD',     bars: 3, color: '#69f0ae', pct: dBmPct(dBm) };
  if (dBm >= SIG_FAIR)   return { label: 'FAIR',     bars: 2, color: '#ffd600', pct: dBmPct(dBm) };
  if (dBm > SIG_WEAK)    return { label: 'WEAK',     bars: 1, color: '#ff6d00', pct: dBmPct(dBm) };
  return                        { label: 'NO SIGNAL', bars: 0, color: '#ff1744', pct: 0           };
}

function dBmPct(dBm) {
  // linear map  -95 → 0%,  -18 → 100%
  return clamp(Math.round((dBm + 95) / 77 * 100), 0, 100);
}

function trendSymbol(curr, prev, deadband) {
  const d = curr - prev;
  if (Math.abs(d) < deadband) return { sym: '─', color: '#4a6a8a' };
  if (d > 0)                  return { sym: '▲', color: '#ff6d00' };
  return                             { sym: '▼', color: '#00c853' };
}

/** Draw a tiny sparkline on a canvas (8 × 24 px effective) */
function drawSparkline(canvas, history, color, minVal, maxVal) {
  if (!canvas || history.length < 2) return;
  const ctx  = canvas.getContext('2d');
  const W    = canvas.width;
  const H    = canvas.height;
  const span = maxVal - minVal || 1;
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = color;
  ctx.lineWidth   = 1.2;
  ctx.lineJoin    = 'round';
  ctx.shadowBlur  = 3;
  ctx.shadowColor = color;
  ctx.beginPath();
  history.forEach((v, i) => {
    const x = (i / (history.length - 1)) * W;
    const y = H - ((v - minVal) / span) * (H - 2) - 1;
    i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.shadowBlur = 0;
}

// ── Sparkline canvas sub-component ────────────────────────────────
function Sparkline({ history, color, minVal, maxVal }) {
  const ref = useRef(null);
  useEffect(() => {
    drawSparkline(ref.current, history, color, minVal, maxVal);
  }, [history, color, minVal, maxVal]);
  return (
    <canvas
      ref={ref}
      width={60}
      height={22}
      style={{ display: 'block', opacity: 0.75 }}
    />
  );
}

// ── Signal bars sub-component ──────────────────────────────────────
function SignalBars({ bars, color }) {
  return (
    <div className="sp-signal-bars">
      {[1, 2, 3, 4].map(i => (
        <div
          key={i}
          className="sp-signal-bar"
          style={{
            height: `${35 + i * 16}%`,
            background: i <= bars ? color : '#1a2a3a',
            boxShadow: i <= bars ? `0 0 4px ${color}88` : 'none',
          }}
        />
      ))}
    </div>
  );
}

// ── Main component ─────────────────────────────────────────────────
export default function SensorPanel({ droneIds = ['D0','D1','D2','D3','D4'] }) {
  // ── State initialisation ──
  const initState = useCallback(() => {
    const co2  = {};
    const sig  = {};
    const co2H = {};
    const sigH = {};
    droneIds.forEach(id => {
      const cb = CO2_PROFILES[id]?.base ?? 450;
      const sb = SIG_PROFILES[id]?.base  ?? -70;
      co2[id]  = { curr: cb, prev: cb };
      sig[id]  = { curr: sb, prev: sb };
      co2H[id] = Array(HISTORY_LEN).fill(cb);
      sigH[id] = Array(HISTORY_LEN).fill(sb);
    });
    return { co2, sig, co2H, sigH };
  }, [droneIds]);

  const [co2,  setCo2]  = useState(() => initState().co2);
  const [sig,  setSig]  = useState(() => initState().sig);
  const [co2H, setCo2H] = useState(() => initState().co2H);
  const [sigH, setSigH] = useState(() => initState().sigH);
  const [alerts, setAlerts] = useState([]);

  const alertIdRef = useRef(0);

  const pushAlert = useCallback((msg, level) => {
    const id = ++alertIdRef.current;
    setAlerts(prev => [{ id, msg, level, ts: new Date().toTimeString().slice(0, 8) },
                        ...prev].slice(0, 5));
  }, []);

  // ── Tick ──
  useEffect(() => {
    const interval = setInterval(() => {
      setCo2(prev => {
        const next = {};
        droneIds.forEach(id => {
          const p  = CO2_PROFILES[id];
          if (!p) return;
          const newV = stepCO2(prev[id]?.curr ?? p.base, p);
          const oldV = prev[id]?.curr ?? p.base;
          // Threshold crossing alerts
          if (oldV < CO2_DANGER   && newV >= CO2_DANGER)
            pushAlert(`CRITICAL CO₂ at ${id} — ${newV.toLocaleString()} ppm`, 'danger');
          else if (oldV < CO2_ELEVATED && newV >= CO2_ELEVATED)
            pushAlert(`Elevated CO₂ at ${id} — ${newV.toLocaleString()} ppm`, 'warn');
          else if (oldV >= CO2_DANGER && newV < CO2_DANGER)
            pushAlert(`CO₂ dropping at ${id} — ${newV.toLocaleString()} ppm`, 'ok');
          next[id] = { curr: newV, prev: oldV };
        });
        return next;
      });

      setSig(prev => {
        const next = {};
        droneIds.forEach(id => {
          const p  = SIG_PROFILES[id];
          if (!p) return;
          const newV = stepSignal(prev[id]?.curr ?? p.base, p);
          const oldV = prev[id]?.curr ?? p.base;
          if (oldV < SIG_STRONG && newV >= SIG_STRONG)
            pushAlert(`Signal lock — ${id} @ ${newV} dBm [${p.proto}]`, 'ok');
          else if (oldV >= SIG_GOOD && newV < SIG_WEAK)
            pushAlert(`Signal lost — ${id} faded to ${newV} dBm`, 'danger');
          next[id] = { curr: newV, prev: oldV };
        });
        return next;
      });

      // Update history buffers
      setCo2H(prev => {
        const next = { ...prev };
        droneIds.forEach(id => {
          next[id] = [...(prev[id] ?? []), 0].slice(-HISTORY_LEN);
        });
        return next;
      });
      setSigH(prev => {
        const next = { ...prev };
        droneIds.forEach(id => {
          next[id] = [...(prev[id] ?? []), 0].slice(-HISTORY_LEN);
        });
        return next;
      });

    }, UPDATE_MS);

    return () => clearInterval(interval);
  }, [droneIds, pushAlert]);

  // Sync history with current values
  useEffect(() => {
    setCo2H(prev => {
      const next = { ...prev };
      droneIds.forEach(id => {
        const val = co2[id]?.curr;
        if (val !== undefined && next[id]) {
          next[id] = [...next[id].slice(1), val];
        }
      });
      return next;
    });
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [co2]);

  useEffect(() => {
    setSigH(prev => {
      const next = { ...prev };
      droneIds.forEach(id => {
        const val = sig[id]?.curr;
        if (val !== undefined && next[id]) {
          next[id] = [...next[id].slice(1), val];
        }
      });
      return next;
    });
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sig]);

  // ── Render ──
  return (
    <div className="sp-root panel-card">
      <div className="panel-title" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <span>Sensor Telemetry</span>
        <span style={{ color: '#3a5a7a', fontSize: 9, letterSpacing: 1 }}>
          ● LIVE · {UPDATE_MS} ms
        </span>
      </div>

      <div className="sp-body">

        {/* ── CO₂ section ── */}
        <div className="sp-section">
          <div className="sp-section-header">
            <span className="sp-section-icon" style={{ background: '#3a1010' }}>CO₂</span>
            CO₂ Concentration
            <span className="sp-section-unit">ppm</span>
          </div>

          {droneIds.map(id => {
            const v   = co2[id]  ?? { curr: 0, prev: 0 };
            const p   = CO2_PROFILES[id] ?? { base: 400, volatility: 20 };
            const inf = co2Info(v.curr);
            const tr  = trendSymbol(v.curr, v.prev, 12);
            const pct = clamp(Math.round(v.curr / 5000 * 100), 0, 100);
            const hist= co2H[id] ?? [];
            const minH= Math.max(0,   Math.min(...hist) - 50);
            const maxH= Math.min(5200, Math.max(...hist) + 50);

            return (
              <div key={id} className="sp-row">
                {/* ID */}
                <span className="sp-drone-id">{id}</span>

                {/* Sparkline */}
                <div className="sp-spark">
                  <Sparkline history={hist} color={inf.color} minVal={minH} maxVal={maxH} />
                </div>

                {/* Bar */}
                <div className="sp-bar-wrap">
                  <div className="sp-bar-track">
                    <div
                      className="sp-bar-fill"
                      style={{
                        width: `${pct}%`,
                        background: `linear-gradient(90deg, ${inf.color}aa, ${inf.color})`,
                        boxShadow: `0 0 6px ${inf.color}66`,
                      }}
                    />
                    {/* Threshold markers */}
                    <div className="sp-threshold" style={{ left: `${CO2_NORMAL   / 5000 * 100}%` }} />
                    <div className="sp-threshold" style={{ left: `${CO2_ELEVATED / 5000 * 100}%` }} />
                    <div className="sp-threshold" style={{ left: `${CO2_DANGER   / 5000 * 100}%` }} />
                  </div>
                </div>

                {/* Numeric */}
                <span className="sp-val" style={{ color: inf.color }}>
                  {v.curr.toLocaleString()}
                </span>
                <span className="sp-unit">ppm</span>

                {/* Trend */}
                <span className="sp-trend" style={{ color: tr.color }}>{tr.sym}</span>

                {/* Status badge */}
                <span className="sp-badge"
                  style={{ color: inf.color, borderColor: `${inf.color}55` }}>
                  {inf.label}
                </span>

                {/* Zone label */}
                <span className="sp-zone">{p.label}</span>
              </div>
            );
          })}
        </div>

        {/* ── RF Signal section ── */}
        <div className="sp-section">
          <div className="sp-section-header">
            <span className="sp-section-icon" style={{ background: '#0a2a4a' }}>RF</span>
            Signal Strength
            <span className="sp-section-unit">dBm</span>
          </div>

          {droneIds.map(id => {
            const v   = sig[id]  ?? { curr: -90, prev: -90 };
            const p   = SIG_PROFILES[id] ?? { band: '?', proto: '?' };
            const inf = sigInfo(v.curr);
            const tr  = trendSymbol(v.curr, v.prev, 1.5);
            const hist= sigH[id] ?? [];
            const minH= -96;
            const maxH= -18;

            return (
              <div key={id} className="sp-row">
                {/* ID */}
                <span className="sp-drone-id">{id}</span>

                {/* Sparkline */}
                <div className="sp-spark">
                  <Sparkline history={hist} color={inf.color} minVal={minH} maxVal={maxH} />
                </div>

                {/* Signal bars */}
                <SignalBars bars={inf.bars} color={inf.color} />

                {/* Numeric */}
                <span className="sp-val" style={{ color: inf.color }}>
                  {v.curr.toFixed(0)}
                </span>
                <span className="sp-unit">dBm</span>

                {/* Trend */}
                <span className="sp-trend" style={{ color: tr.color }}>{tr.sym}</span>

                {/* Percentage */}
                <span className="sp-pct" style={{ color: inf.color }}>
                  {inf.pct}%
                </span>

                {/* Protocol + band */}
                <span className="sp-band">{p.proto} · {p.band}</span>

                {/* Status badge */}
                <span className="sp-badge"
                  style={{ color: inf.color, borderColor: `${inf.color}55` }}>
                  {inf.label}
                </span>
              </div>
            );
          })}
        </div>
      </div>

      {/* ── Alert log ── */}
      {alerts.length > 0 && (
        <div className="sp-alerts">
          {alerts.map(a => (
            <div key={a.id} className={`sp-alert sp-alert-${a.level}`}>
              <span className="sp-alert-ts">{a.ts}</span>
              <span className="sp-alert-dot" />
              <span className="sp-alert-msg">{a.msg}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
