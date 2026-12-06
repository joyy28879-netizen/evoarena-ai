/**
 * EvoArena AI — HiDPI 2D Canvas Visualizers
 *   1. Arena Physics & 8-Ray Lidar Renderer (60 FPS)
 *   2. Neural Network Topology & Activation Visualizer (12 -> 14 -> 8 -> 3)
 *   3. Multi-Generation Fitness & Species Diversity Chart
 *   4. Unshielded vs. CBF Safety-Shielded Violation Comparison Chart
 */

import { ARENA_WIDTH, ARENA_HEIGHT } from '../sim/environment.js';
import { INPUT_LABELS, OUTPUT_LABELS } from '../ml/network.js';

/**
 * Configure a canvas cleanly for devicePixelRatio scaling.
 */
export function fitHiDpiCanvas(canvas, logicalW, logicalH) {
  const dpr = Math.min(2, typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1);
  const targetW = Math.round(logicalW * dpr);
  const targetH = Math.round(logicalH * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

/**
 * Render the Live 2D Physics Simulation Canvas (800x480 logical space).
 */
export function renderArenaCanvas(canvas, sim, options = {}) {
  const ctx = fitHiDpiCanvas(canvas, ARENA_WIDTH, ARENA_HEIGHT);
  const selectedIdx = options.selectedAgentIndex ?? 0;
  const toolMode = options.toolMode || 'inspect';
  const envId = sim.envId;
  const cfg = sim.config;
  const time = sim.time;

  // 1. Deep Obsidian Tactical Background
  const bgGrad = ctx.createRadialGradient(
    ARENA_WIDTH * 0.5,
    ARENA_HEIGHT * 0.5,
    30,
    ARENA_WIDTH * 0.5,
    ARENA_HEIGHT * 0.5,
    520
  );
  bgGrad.addColorStop(0, '#0F172A');
  bgGrad.addColorStop(1, '#070B14');
  ctx.fillStyle = bgGrad;
  ctx.fillRect(0, 0, ARENA_WIDTH, ARENA_HEIGHT);

  // Subtle tactical coordinate grid
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.06)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = 40; x < ARENA_WIDTH; x += 40) {
    ctx.moveTo(x, 16);
    ctx.lineTo(x, ARENA_HEIGHT - 16);
  }
  for (let y = 40; y < ARENA_HEIGHT; y += 40) {
    ctx.moveTo(16, y);
    ctx.lineTo(ARENA_WIDTH - 16, y);
  }
  ctx.stroke();

  // Environment-specific road/aisle markings
  if (envId === 'traffic') {
    // Road asphalt corridors
    ctx.fillStyle = 'rgba(30, 41, 59, 0.72)';
    ctx.fillRect(16, 148, ARENA_WIDTH - 32, 184);
    ctx.fillRect(282, 16, 236, ARENA_HEIGHT - 32);

    // Intersection crosswalk & lane dividers
    ctx.save();
    ctx.strokeStyle = 'rgba(245, 158, 11, 0.45)';
    ctx.setLineDash([12, 10]);
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(16, 240);
    ctx.lineTo(282, 240);
    ctx.moveTo(518, 240);
    ctx.lineTo(ARENA_WIDTH - 16, 240);
    ctx.moveTo(400, 16);
    ctx.lineTo(400, 148);
    ctx.moveTo(400, 332);
    ctx.lineTo(400, ARENA_HEIGHT - 16);
    ctx.stroke();

    // Intersection box highlight
    ctx.setLineDash([5, 5]);
    ctx.strokeStyle = 'rgba(139, 92, 246, 0.35)';
    ctx.strokeRect(282, 148, 236, 184);
    ctx.restore();
  } else if (envId === 'warehouse') {
    // Floor aisle guide tracks
    ctx.save();
    ctx.strokeStyle = 'rgba(6, 182, 212, 0.14)';
    ctx.setLineDash([8, 8]);
    ctx.lineWidth = 1.5;
    for (const y of [54, 174, 308, 428]) {
      ctx.beginPath();
      ctx.moveTo(40, y);
      ctx.lineTo(665, y);
      ctx.stroke();
    }
    ctx.restore();
  }

  // Arena outer boundary frame
  ctx.strokeStyle = 'rgba(6, 182, 212, 0.35)';
  ctx.lineWidth = 2;
  ctx.strokeRect(16, 16, ARENA_WIDTH - 32, ARENA_HEIGHT - 32);

  // 2. Extraction Zone / Dispatch Dock
  if (cfg.extractionZone) {
    const ez = cfg.extractionZone;
    const pulse = 1 + Math.sin(time * 3.5) * 0.08;
    const ezGrad = ctx.createRadialGradient(ez.x, ez.y, 4, ez.x, ez.y, ez.r * 1.25);
    ezGrad.addColorStop(0, 'rgba(6, 182, 212, 0.38)');
    ezGrad.addColorStop(0.7, 'rgba(6, 182, 212, 0.12)');
    ezGrad.addColorStop(1, 'rgba(6, 182, 212, 0)');
    ctx.fillStyle = ezGrad;
    ctx.beginPath();
    ctx.arc(ez.x, ez.y, ez.r * 1.25, 0, Math.PI * 2);
    ctx.fill();

    ctx.strokeStyle = '#06B6D4';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(ez.x, ez.y, ez.r * pulse, 0, Math.PI * 2);
    ctx.stroke();

    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = 'rgba(16, 185, 129, 0.65)';
    ctx.beginPath();
    ctx.arc(ez.x, ez.y, ez.r * 0.65, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = '#67E8F9';
    ctx.font = '700 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'center';
    ctx.fillText(ez.label, ez.x, ez.y + ez.r + 14);
  }

  // 3. Static Structural Blocks (Firebreaks, Shelving Racks, Urban Buildings)
  for (const blk of sim.blocks) {
    const grad = ctx.createLinearGradient(blk.x, blk.y, blk.x + blk.w, blk.y + blk.h);
    grad.addColorStop(0, '#1E293B');
    grad.addColorStop(1, '#111827');
    ctx.fillStyle = grad;
    ctx.fillRect(blk.x, blk.y, blk.w, blk.h);

    ctx.strokeStyle =
      envId === 'wildfire'
        ? 'rgba(148, 163, 184, 0.45)'
        : envId === 'warehouse'
          ? 'rgba(56, 189, 248, 0.42)'
          : 'rgba(139, 92, 246, 0.35)';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(blk.x, blk.y, blk.w, blk.h);

    if (blk.label && blk.w >= 48) {
      ctx.fillStyle = 'rgba(148, 163, 184, 0.65)';
      ctx.font = '600 10px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.textAlign = 'center';
      ctx.fillText(blk.label.toUpperCase(), blk.x + blk.w / 2, blk.y + blk.h / 2 + 3.5);
    }
  }

  // 4. Mission Targets (Stranded Civilians / Priority Orders / Exit Waypoints)
  const allTargets = [...sim.targetPool, ...sim.customTargets];
  for (const t of allTargets) {
    const isCustom = Boolean(t.id && t.id.startsWith('custom-'));
    const pulse = 1 + Math.sin(time * 4.5 + t.x * 0.05) * 0.2;
    ctx.strokeStyle = isCustom ? 'rgba(245, 158, 11, 0.7)' : 'rgba(16, 185, 129, 0.42)';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.arc(t.x, t.y, t.r * pulse, 0, Math.PI * 2);
    ctx.stroke();

    ctx.fillStyle = isCustom ? '#F59E0B' : cfg.targetColor;
    ctx.beginPath();
    ctx.arc(t.x, t.y, 5.2, 0, Math.PI * 2);
    ctx.fill();

    if (isCustom) {
      ctx.fillStyle = '#FDE68A';
      ctx.font = '700 9px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.textAlign = 'center';
      ctx.fillText(t.label, t.x, t.y - 12);
    }
  }

  // 5. Dynamic Hazards (Wildfire Plumes, Moving Forklifts, Cross-Traffic)
  const allHazards = [...sim.hazards, ...sim.customHazards];
  for (const h of allHazards) {
    if (h.kind === 'fire') {
      const fireGrad = ctx.createRadialGradient(h.x, h.y, 2, h.x, h.y, h.r * 1.35);
      fireGrad.addColorStop(0, 'rgba(254, 240, 138, 0.92)');
      fireGrad.addColorStop(0.4, 'rgba(249, 115, 22, 0.78)');
      fireGrad.addColorStop(0.78, 'rgba(220, 38, 38, 0.35)');
      fireGrad.addColorStop(1, 'rgba(220, 38, 38, 0)');
      ctx.fillStyle = fireGrad;
      ctx.beginPath();
      ctx.arc(h.x, h.y, h.r * 1.35, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = h.custom ? 'rgba(253, 224, 71, 0.85)' : 'rgba(249, 115, 22, 0.72)';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.arc(h.x, h.y, h.r, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    } else {
      const hazGrad = ctx.createRadialGradient(h.x, h.y, 2, h.x, h.y, h.r * 1.3);
      hazGrad.addColorStop(0, 'rgba(244, 63, 94, 0.85)');
      hazGrad.addColorStop(0.65, 'rgba(244, 63, 94, 0.3)');
      hazGrad.addColorStop(1, 'rgba(244, 63, 94, 0)');
      ctx.fillStyle = hazGrad;
      ctx.beginPath();
      ctx.arc(h.x, h.y, h.r * 1.3, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = '#FB7185';
      ctx.strokeStyle = '#FFE4E6';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(h.x, h.y, h.r * 0.75, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }

  // 6. Priority Emergency Responders (Traffic)
  for (const em of sim.emergencies) {
    const strobe = Math.sin(time * 16) > 0;
    const waveR = em.r + 12 + ((time * 42) % 24);
    ctx.strokeStyle = strobe ? 'rgba(244, 63, 94, 0.55)' : 'rgba(6, 182, 212, 0.55)';
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.arc(em.x, em.y, waveR, 0, Math.PI * 2);
    ctx.stroke();

    ctx.fillStyle = strobe ? '#F43F5E' : '#06B6D4';
    ctx.strokeStyle = '#FFFFFF';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(em.x, em.y, em.r * 0.82, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = '#FFFFFF';
    ctx.font = '800 8.5px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'center';
    ctx.fillText(em.label || 'EMS', em.x, em.y - em.r - 4);
  }

  // 7. Selected Agent's 8-Ray Lidar Fan + Target Vector Tether
  const selAgent = sim.agents[selectedIdx];
  if (selAgent) {
    // Target tether dashed line
    const tgt = sim.getActiveTarget(selAgent);
    if (tgt) {
      ctx.save();
      ctx.strokeStyle = selAgent.carrying ? 'rgba(6, 182, 212, 0.55)' : 'rgba(16, 185, 129, 0.48)';
      ctx.setLineDash([5, 5]);
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(selAgent.x, selAgent.y);
      ctx.lineTo(tgt.x, tgt.y);
      ctx.stroke();
      ctx.restore();
    }

    // 8 Lidar Rays
    for (const ray of selAgent.lastRays || []) {
      const isDanger = ray.hitType === 'hazard' || ray.hitType === 'emergency';
      const isWall = ray.hitType === 'wall' && ray.normDist > 0.35;
      ctx.strokeStyle = isDanger
        ? 'rgba(244, 63, 94, 0.78)'
        : isWall
          ? 'rgba(245, 158, 11, 0.65)'
          : 'rgba(6, 182, 212, 0.32)';
      ctx.lineWidth = isDanger ? 2.0 : 1.3;
      ctx.beginPath();
      ctx.moveTo(selAgent.x, selAgent.y);
      ctx.lineTo(ray.hitX, ray.hitY);
      ctx.stroke();

      if (ray.hitType !== 'none') {
        ctx.fillStyle = isDanger ? '#F43F5E' : '#F59E0B';
        ctx.beginPath();
        ctx.arc(ray.hitX, ray.hitY, 3, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  // 8. Autonomous Swarm Agents + Trails + CBF Safety Shield Halos
  for (let i = 0; i < sim.agents.length; i++) {
    const a = sim.agents[i];
    const isSel = i === selectedIdx;

    // Bioluminescent motion trail
    if (a.trail.length > 1) {
      ctx.beginPath();
      ctx.moveTo(a.trail[0].x, a.trail[0].y);
      for (let t = 1; t < a.trail.length; t++) {
        ctx.lineTo(a.trail[t].x, a.trail[t].y);
      }
      ctx.strokeStyle = a.humanControlled
        ? 'rgba(245, 158, 11, 0.65)'
        : isSel
          ? 'rgba(6, 182, 212, 0.65)'
          : a.carrying
            ? 'rgba(16, 185, 129, 0.4)'
            : 'rgba(139, 92, 246, 0.28)';
      ctx.lineWidth = isSel ? 2.4 : 1.4;
      ctx.stroke();
    }

    // Active CBF Shield Halo on intervention
    if (a.shieldFlash > 0 && sim.shieldEnabled) {
      ctx.strokeStyle = `rgba(6, 182, 212, ${Math.min(1, a.shieldFlash * 2.5)})`;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      ctx.arc(a.x, a.y, a.radius + 7, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Violation hit flash
    if (a.hitFlash > 0) {
      ctx.fillStyle = `rgba(244, 63, 94, ${Math.min(0.65, a.hitFlash * 1.4)})`;
      ctx.beginPath();
      ctx.arc(a.x, a.y, a.radius + 9, 0, Math.PI * 2);
      ctx.fill();
    }

    // Selection ring
    if (isSel) {
      ctx.strokeStyle = '#38BDF8';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(a.x, a.y, a.radius + 5.5, 0, Math.PI * 2);
      ctx.stroke();
    }

    // Agent directional drone/robot hull
    ctx.save();
    ctx.translate(a.x, a.y);
    ctx.rotate(a.theta);

    const bodyColor = a.humanControlled
      ? '#F59E0B'
      : a.carrying
        ? '#10B981'
        : isSel
          ? '#06B6D4'
          : i === 0
            ? '#A78BFA'
            : '#8B5CF6';

    ctx.fillStyle = bodyColor;
    ctx.strokeStyle = '#F8FAFC';
    ctx.lineWidth = isSel ? 1.8 : 1.1;

    ctx.beginPath();
    ctx.moveTo(a.radius + 3, 0);
    ctx.lineTo(-a.radius + 1, -a.radius * 0.78);
    ctx.lineTo(-a.radius * 0.45, 0);
    ctx.lineTo(-a.radius + 1, a.radius * 0.78);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    // Carrying beacon dot
    if (a.carrying) {
      ctx.fillStyle = '#ECFDF5';
      ctx.beginPath();
      ctx.arc(-1, 0, 2.8, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();

    // Label for selected agent or human pilot
    if (isSel || a.humanControlled) {
      ctx.fillStyle = a.humanControlled ? '#FDE68A' : '#E0F2FE';
      ctx.font = '700 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.textAlign = 'center';
      ctx.fillText(a.humanControlled ? 'YOU (WASD)' : a.name, a.x, a.y - a.radius - 8);
    }
  }

  // 9. Top-Right Mode Badge inside canvas
  const modeText =
    toolMode === 'hazard'
      ? 'GOD-MODE: CLICK/DRAG TO PAINT HAZARD'
      : toolMode === 'target'
        ? 'GOD-MODE: CLICK TO SPAWN SOS TARGET'
        : 'INSPECT MODE: CLICK ANY AGENT FOR XAI';
  ctx.fillStyle = 'rgba(9, 13, 22, 0.78)';
  ctx.strokeStyle =
    toolMode === 'inspect' ? 'rgba(6, 182, 212, 0.45)' : 'rgba(245, 158, 11, 0.75)';
  ctx.lineWidth = 1;
  const badgeW = 264;
  ctx.beginPath();
  ctx.roundRect(ARENA_WIDTH - badgeW - 24, 24, badgeW, 24, 6);
  ctx.fill();
  ctx.stroke();

  ctx.fillStyle = toolMode === 'inspect' ? '#67E8F9' : '#FDE68A';
  ctx.font = '700 10px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.textAlign = 'center';
  ctx.fillText(modeText, ARENA_WIDTH - badgeW / 2 - 24, 39.5);
}

/**
 * Render the Live Neural Network Topology Visualizer (12 -> 14 -> 8 -> 3).
 */
export function renderNeuralTopologyCanvas(canvas, network, activations, saliency = null) {
  const W = 660;
  const H = 438;
  const ctx = fitHiDpiCanvas(canvas, W, H);

  ctx.fillStyle = '#0B1120';
  ctx.fillRect(0, 0, W, H);

  // Subtle background glow
  const glow = ctx.createRadialGradient(W * 0.5, H * 0.5, 20, W * 0.5, H * 0.5, 340);
  glow.addColorStop(0, 'rgba(139, 92, 246, 0.11)');
  glow.addColorStop(1, 'rgba(9, 13, 22, 0)');
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, W, H);

  const topology = network.topology;
  const layerXs = [132, 294, 444, 560];
  const layerTitles = ['12 SENSORS', '14 HIDDEN (TANH)', '8 HIDDEN (TANH)', '3 OUTPUTS'];

  // Compute node coordinates
  const coords = topology.map((count, lIdx) => {
    const x = layerXs[lIdx];
    const topPad = 42;
    const bottomPad = 44;
    const availH = H - topPad - bottomPad;
    const step = count > 1 ? availH / (count - 1) : 0;
    return Array.from({ length: count }, (_, i) => ({
      x,
      y: count > 1 ? topPad + i * step : topPad + availH / 2
    }));
  });

  // Layer headers
  ctx.font = '700 10px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.textAlign = 'center';
  ctx.fillStyle = '#94A3B8';
  for (let l = 0; l < layerTitles.length; l++) {
    ctx.fillText(layerTitles[l], layerXs[l], 22);
  }

  // Draw Synaptic Edges
  for (let l = 0; l < topology.length - 1; l++) {
    const { inSize, outSize, weights } = network.getLayerParams(l);
    const srcCoords = coords[l];
    const dstCoords = coords[l + 1];
    const srcActs = activations?.[l];

    for (let o = 0; o < outSize; o++) {
      for (let i = 0; i < inSize; i++) {
        const w = weights[o * inSize + i];
        const act = srcActs ? srcActs[i] : 0.5;
        const signal = w * act;
        const mag = Math.abs(signal);
        if (mag < 0.08 && Math.abs(w) < 0.35) continue;

        const alpha = Math.min(0.85, 0.08 + mag * 0.65);
        ctx.strokeStyle =
          signal >= 0
            ? `rgba(6, 182, 212, ${alpha.toFixed(3)})`
            : `rgba(244, 63, 94, ${alpha.toFixed(3)})`;
        ctx.lineWidth = Math.min(2.6, 0.55 + mag * 1.65);
        ctx.beginPath();
        ctx.moveTo(srcCoords[i].x, srcCoords[i].y);
        ctx.lineTo(dstCoords[o].x, dstCoords[o].y);
        ctx.stroke();
      }
    }
  }

  // Draw Neurons & Labels
  const topDriverSet = new Set((saliency?.topDrivers || []).map((d) => d.index));

  for (let l = 0; l < topology.length; l++) {
    const acts = activations?.[l] || new Float64Array(topology[l]);
    const nodes = coords[l];
    const radius = l === 3 ? 11 : l === 0 ? 7.5 : 6.8;

    for (let i = 0; i < nodes.length; i++) {
      const { x, y } = nodes[i];
      const val = acts[i] ?? 0;
      const absV = Math.min(1, Math.abs(val));

      // Outer glow for strong activations
      if (absV > 0.35) {
        ctx.fillStyle =
          val >= 0
            ? `rgba(6, 182, 212, ${(absV * 0.34).toFixed(2)})`
            : `rgba(244, 63, 94, ${(absV * 0.34).toFixed(2)})`;
        ctx.beginPath();
        ctx.arc(x, y, radius + 5, 0, Math.PI * 2);
        ctx.fill();
      }

      // Neuron body
      ctx.fillStyle =
        val >= 0
          ? `rgb(${Math.round(15 + 15 * absV)}, ${Math.round(45 + 145 * absV)}, ${Math.round(70 + 165 * absV)})`
          : `rgb(${Math.round(55 + 185 * absV)}, ${Math.round(25 + 45 * absV)}, ${Math.round(55 + 45 * absV)})`;
      ctx.strokeStyle =
        l === 0 && topDriverSet.has(i)
          ? '#F59E0B'
          : val >= 0
            ? 'rgba(103, 232, 249, 0.85)'
            : 'rgba(251, 113, 133, 0.85)';
      ctx.lineWidth = l === 0 && topDriverSet.has(i) ? 2.2 : 1.3;
      ctx.beginPath();
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      // Input labels on left
      if (l === 0) {
        const meta = INPUT_LABELS[i];
        ctx.fillStyle = topDriverSet.has(i) ? '#FDE68A' : '#CBD5E1';
        ctx.font = topDriverSet.has(i)
          ? '700 10px ui-monospace, SFMono-Regular, Menlo, monospace'
          : '500 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.textAlign = 'right';
        ctx.fillText(`${meta.short} ${val >= 0 ? '+' : ''}${val.toFixed(2)}`, x - 13, y + 3.5);
      }

      // Output labels + bar on right
      if (l === 3) {
        const outMeta = OUTPUT_LABELS[i];
        ctx.fillStyle = '#F8FAFC';
        ctx.font = '700 11px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.textAlign = 'left';
        ctx.fillText(outMeta.short, x + 17, y - 3);
        ctx.fillStyle = val >= 0 ? '#67E8F9' : '#FDA4AF';
        ctx.font = '700 10.5px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.fillText(`${val >= 0 ? '+' : ''}${val.toFixed(2)}`, x + 17, y + 11);
      }
    }
  }

  // Legend footer inside canvas
  ctx.fillStyle = 'rgba(15, 23, 42, 0.9)';
  ctx.fillRect(14, H - 22, 370, 16);
  ctx.font = '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.textAlign = 'left';
  ctx.fillStyle = '#06B6D4';
  ctx.fillText('● Excitatory (+)', 18, H - 10);
  ctx.fillStyle = '#F43F5E';
  ctx.fillText('● Inhibitory (-)', 124, H - 10);
  ctx.fillStyle = '#F59E0B';
  ctx.fillText('◉ Top-3 XAI Driver', 232, H - 10);
}

/**
 * Render Multi-Generation Fitness Progression + Species Diversity Ribbon Chart.
 */
export function renderFitnessChart(canvas, history) {
  const W = 590;
  const H = 262;
  const ctx = fitHiDpiCanvas(canvas, W, H);

  ctx.fillStyle = '#0B1120';
  ctx.fillRect(0, 0, W, H);

  const pad = { top: 28, right: 20, bottom: 32, left: 54 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  if (!history || history.length === 0) {
    ctx.fillStyle = '#64748B';
    ctx.font = '600 12px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Run Neuroevolution to populate fitness curve', W / 2, H / 2);
    return;
  }

  let minV = Infinity;
  let maxV = -Infinity;
  for (const h of history) {
    minV = Math.min(minV, h.meanFitness, h.top25Fitness, h.bestFitness);
    maxV = Math.max(maxV, h.meanFitness, h.top25Fitness, h.bestFitness);
  }
  if (Math.abs(maxV - minV) < 10) {
    maxV += 25;
    minV -= 25;
  }
  const margin = (maxV - minV) * 0.12;
  minV -= margin;
  maxV += margin;

  const xOf = (i) =>
    history.length === 1 ? pad.left + plotW / 2 : pad.left + (i / (history.length - 1)) * plotW;
  const yOf = (v) => pad.top + plotH - ((v - minV) / (maxV - minV)) * plotH;

  // Grid & Y labels
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)';
  ctx.lineWidth = 1;
  ctx.font = '600 10px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.fillStyle = '#94A3B8';
  ctx.textAlign = 'right';
  const yTicks = 4;
  for (let t = 0; t <= yTicks; t++) {
    const val = minV + ((maxV - minV) * t) / yTicks;
    const y = yOf(val);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(W - pad.right, y);
    ctx.stroke();
    ctx.fillText(Math.round(val).toString(), pad.left - 8, y + 3.5);
  }

  // Zero reference line if visible
  if (minV < 0 && maxV > 0) {
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(pad.left, yOf(0));
    ctx.lineTo(W - pad.right, yOf(0));
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Diversity Ribbon along bottom band
  ctx.fillStyle = 'rgba(139, 92, 246, 0.15)';
  ctx.beginPath();
  ctx.moveTo(xOf(0), pad.top + plotH);
  for (let i = 0; i < history.length; i++) {
    const dNorm = Math.min(1, (history[i].diversity || 0) / 0.55);
    ctx.lineTo(xOf(i), pad.top + plotH - dNorm * 42);
  }
  ctx.lineTo(xOf(history.length - 1), pad.top + plotH);
  ctx.closePath();
  ctx.fill();

  const drawLine = (accessor, color, width = 2, dash = []) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dash);
    ctx.beginPath();
    for (let i = 0; i < history.length; i++) {
      const x = xOf(i);
      const y = yOf(accessor(history[i]));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();
  };

  // Fill under Best Fitness curve
  const areaGrad = ctx.createLinearGradient(0, pad.top, 0, pad.top + plotH);
  areaGrad.addColorStop(0, 'rgba(6, 182, 212, 0.22)');
  areaGrad.addColorStop(1, 'rgba(6, 182, 212, 0.01)');
  ctx.fillStyle = areaGrad;
  ctx.beginPath();
  ctx.moveTo(xOf(0), pad.top + plotH);
  for (let i = 0; i < history.length; i++) {
    ctx.lineTo(xOf(i), yOf(history[i].bestFitness));
  }
  ctx.lineTo(xOf(history.length - 1), pad.top + plotH);
  ctx.closePath();
  ctx.fill();

  drawLine((h) => h.meanFitness, '#F59E0B', 1.7, [5, 4]);
  drawLine((h) => h.top25Fitness, '#8B5CF6', 2.0);
  drawLine((h) => h.bestFitness, '#06B6D4', 2.6);

  // Highlight last peak dot
  const last = history[history.length - 1];
  const lx = xOf(history.length - 1);
  const ly = yOf(last.bestFitness);
  ctx.fillStyle = '#06B6D4';
  ctx.beginPath();
  ctx.arc(lx, ly, 4.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = '#FFFFFF';
  ctx.lineWidth = 1.5;
  ctx.stroke();

  // X Axis Generation Ticks
  ctx.fillStyle = '#94A3B8';
  ctx.font = '600 10px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.textAlign = 'center';
  const xStep = Math.max(1, Math.floor((history.length - 1) / 5));
  for (let i = 0; i < history.length; i += xStep) {
    if (i < history.length - 1 && lx - xOf(i) < 38) continue;
    ctx.fillText(`G${history[i].generation}`, xOf(i), H - 11);
  }
  if ((history.length - 1) % xStep !== 0) {
    ctx.fillText(`G${last.generation}`, lx, H - 11);
  }

  // Inline legend top
  ctx.font = '700 10px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.textAlign = 'left';
  ctx.fillStyle = '#06B6D4';
  ctx.fillText('━ Best Fitness', pad.left, 15);
  ctx.fillStyle = '#A78BFA';
  ctx.fillText('━ Top-25%', pad.left + 118, 15);
  ctx.fillStyle = '#F59E0B';
  ctx.fillText('┄ Mean', pad.left + 204, 15);
  ctx.fillStyle = '#C4B5FD';
  ctx.fillText('▓ Diversity', pad.left + 272, 15);
}

/**
 * Render Responsible AI Safety Violation Comparison Chart (Unshielded vs. CBF Shielded).
 */
export function renderSafetyChart(canvas, history) {
  const W = 590;
  const H = 262;
  const ctx = fitHiDpiCanvas(canvas, W, H);

  ctx.fillStyle = '#0B1120';
  ctx.fillRect(0, 0, W, H);

  const pad = { top: 28, right: 20, bottom: 32, left: 48 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  if (!history || history.length === 0) return;

  // Sample up to 16 evenly spaced generations for crisp grouped bars
  const maxBars = 16;
  const step = Math.max(1, Math.ceil(history.length / maxBars));
  const sampled = [];
  for (let i = 0; i < history.length; i += step) sampled.push(history[i]);
  if (sampled[sampled.length - 1] !== history[history.length - 1]) {
    sampled.push(history[history.length - 1]);
  }

  let maxViol = 10;
  for (const h of sampled) {
    maxViol = Math.max(maxViol, h.unshieldedViolations || 0, h.shieldedViolations || 0);
  }
  maxViol = Math.ceil(maxViol * 1.15);

  // Horizontal grid
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)';
  ctx.lineWidth = 1;
  ctx.font = '600 10px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.fillStyle = '#94A3B8';
  ctx.textAlign = 'right';
  for (let t = 0; t <= 4; t++) {
    const v = Math.round((maxViol * t) / 4);
    const y = pad.top + plotH - (t / 4) * plotH;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(W - pad.right, y);
    ctx.stroke();
    ctx.fillText(v.toString(), pad.left - 8, y + 3.5);
  }

  const groupW = plotW / sampled.length;
  const barW = Math.max(5, Math.min(14, groupW * 0.34));

  for (let i = 0; i < sampled.length; i++) {
    const h = sampled[i];
    const gx = pad.left + i * groupW + groupW / 2;

    const uH = ((h.unshieldedViolations || 0) / maxViol) * plotH;
    const sH = ((h.shieldedViolations || 0) / maxViol) * plotH;

    // Unshielded bar (Rose)
    ctx.fillStyle = 'rgba(244, 63, 94, 0.85)';
    ctx.fillRect(gx - barW - 1.5, pad.top + plotH - uH, barW, Math.max(2, uH));

    // Shielded bar (Emerald)
    ctx.fillStyle = '#10B981';
    ctx.fillRect(gx + 1.5, pad.top + plotH - sH, barW, Math.max(2, sH));

    // Generation tick label
    if (i % 2 === 0 || i === sampled.length - 1) {
      ctx.fillStyle = '#94A3B8';
      ctx.textAlign = 'center';
      ctx.fillText(`G${h.generation}`, gx, H - 11);
    }
  }

  // Inline legend
  ctx.font = '700 10px ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.textAlign = 'left';
  ctx.fillStyle = '#FB7185';
  ctx.fillText('■ Unshielded Violations', pad.left, 15);
  ctx.fillStyle = '#10B981';
  ctx.fillText('■ CBF Shielded Violations', pad.left + 178, 15);
}
