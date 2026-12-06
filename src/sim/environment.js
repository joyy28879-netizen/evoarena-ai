/**
 * EvoArena AI — 2D Physics & Exact 8-Ray Lidar Multi-Agent Simulation Engine
 * 3 Real-World Environments:
 *   1. wildfire  — Wildfire Evacuation Swarm (rescue stranded civilians -> extraction pad)
 *   2. warehouse — Autonomous Logistics Fleet (aisle routing, priority orders & charging)
 *   3. traffic   — Adaptive Smart Intersection (throughput + emergency vehicle yielding)
 */

import { createRng } from '../ml/network.js';
import { evaluateSafetyShield } from './safety.js';

export const ARENA_WIDTH = 800;
export const ARENA_HEIGHT = 480;
export const LIDAR_RANGE = 165;
export const LIDAR_ANGLES = Object.freeze([
  0,
  Math.PI / 4,
  Math.PI / 2,
  (3 * Math.PI) / 4,
  Math.PI,
  -(3 * Math.PI) / 4,
  -Math.PI / 2,
  -Math.PI / 4
]);

export const ENVIRONMENTS = Object.freeze({
  wildfire: {
    id: 'wildfire',
    name: 'Wildfire Evacuation Swarm',
    shortName: 'Wildfire Rescue',
    subtitle: 'Autonomous rescue drones locate stranded civilians and escort them around spreading fire cells to the extraction zone.',
    taskLabel: 'Civilians Extracted',
    hazardLabel: 'Active Fire Cells',
    accent: '#F59E0B',
    targetColor: '#10B981',
    hazardColor: '#F97316',
    extractionZone: { x: 86, y: 240, r: 44, label: 'EXTRACT PAD' },
    spawnPoint: { x: 112, y: 240 },
    agentSpeed: 148,
    turnRate: 3.7,
    agentRadius: 10
  },
  warehouse: {
    id: 'warehouse',
    name: 'Autonomous Logistics Fleet',
    shortName: 'Warehouse Fleet',
    subtitle: 'Fulfillment robots navigate shelving aisles and moving carts to pick high-priority orders and drop at dock stations.',
    taskLabel: 'Orders Fulfilled',
    hazardLabel: 'Moving Forklifts',
    accent: '#06B6D4',
    targetColor: '#38BDF8',
    hazardColor: '#EF4444',
    extractionZone: { x: 718, y: 240, r: 42, label: 'DISPATCH DOCK' },
    spawnPoint: { x: 690, y: 240 },
    agentSpeed: 152,
    turnRate: 3.9,
    agentRadius: 10
  },
  traffic: {
    id: 'traffic',
    name: 'Adaptive Smart Intersection',
    shortName: 'Smart Traffic',
    subtitle: 'Connected autonomous fleet optimizes intersection throughput while strictly yielding right-of-way to emergency responders.',
    taskLabel: 'Safe Crossings',
    hazardLabel: 'Emergency & Cross-Traffic',
    accent: '#8B5CF6',
    targetColor: '#A78BFA',
    hazardColor: '#F43F5E',
    extractionZone: null,
    spawnPoint: { x: 96, y: 288 },
    agentSpeed: 158,
    turnRate: 3.5,
    agentRadius: 10
  }
});

/**
 * Normalize angle to [-PI, PI].
 */
export function normalizeAngle(a) {
  let x = a;
  while (x > Math.PI) x -= Math.PI * 2;
  while (x < -Math.PI) x += Math.PI * 2;
  return x;
}

/**
 * Exact 2D ray-segment intersection.
 * Ray: P(t) = (ox, oy) + t * (dx, dy), t in [0, maxDist].
 * Segment: Q(u) = (x1, y1) + u * (x2 - x1, y2 - y1), u in [0, 1].
 * @returns {number} distance t or Infinity if no hit
 */
export function raySegmentIntersection(ox, oy, dx, dy, x1, y1, x2, y2, maxDist = LIDAR_RANGE) {
  const sx = x2 - x1;
  const sy = y2 - y1;
  const denom = dx * sy - dy * sx;
  if (Math.abs(denom) < 1e-9) return Infinity;
  const qpx = x1 - ox;
  const qpy = y1 - oy;
  const t = (qpx * sy - qpy * sx) / denom;
  if (t < 0 || t > maxDist) return Infinity;
  const u = (qpx * dy - qpy * dx) / denom;
  if (u < 0 || u > 1) return Infinity;
  return t;
}

/**
 * Exact 2D ray-circle intersection.
 * @returns {number} nearest non-negative distance t <= maxDist, or Infinity
 */
export function rayCircleIntersection(ox, oy, dx, dy, cx, cy, r, maxDist = LIDAR_RANGE) {
  const fx = ox - cx;
  const fy = oy - cy;
  const b = 2 * (fx * dx + fy * dy);
  const c = fx * fx + fy * fy - r * r;
  if (c <= 0) return 0; // Ray origin already inside circle
  const disc = b * b - 4 * c;
  if (disc < 0) return Infinity;
  const sqrtDisc = Math.sqrt(disc);
  const t1 = (-b - sqrtDisc) * 0.5;
  if (t1 >= 0 && t1 <= maxDist) return t1;
  const t2 = (-b + sqrtDisc) * 0.5;
  if (t2 >= 0 && t2 <= maxDist) return t2;
  return Infinity;
}

/**
 * Distance from point (px, py) to segment (x1, y1)-(x2, y2).
 */
export function pointToSegmentDist(px, py, x1, y1, x2, y2) {
  const vx = x2 - x1;
  const vy = y2 - y1;
  const lenSq = vx * vx + vy * vy;
  if (lenSq < 1e-9) return Math.hypot(px - x1, py - y1);
  let t = ((px - x1) * vx + (py - y1) * vy) / lenSq;
  if (t < 0) t = 0;
  else if (t > 1) t = 1;
  const projX = x1 + t * vx;
  const projY = y1 + t * vy;
  return { dist: Math.hypot(px - projX, py - projY), projX, projY };
}

/**
 * Build wall segments from a rectangle [x, y, w, h].
 */
function rectToSegments(x, y, w, h, label = 'wall') {
  return [
    { x1: x, y1: y, x2: x + w, y2: y, type: label },
    { x1: x + w, y1: y, x2: x + w, y2: y + h, type: label },
    { x1: x + w, y1: y + h, x2: x, y2: y + h, type: label },
    { x1: x, y1: y + h, x2: x, y2: y, type: label }
  ];
}

/**
 * Generate static layout (walls, obstacles, initial dynamic hazards, target templates) per environment.
 */
export function buildEnvironmentLayout(envId, seed = 101, stressMode = false) {
  const rng = createRng(seed);
  const pad = 16;
  const borderWalls = [
    { x1: pad, y1: pad, x2: ARENA_WIDTH - pad, y2: pad, type: 'wall' },
    { x1: ARENA_WIDTH - pad, y1: pad, x2: ARENA_WIDTH - pad, y2: ARENA_HEIGHT - pad, type: 'wall' },
    { x1: ARENA_WIDTH - pad, y1: ARENA_HEIGHT - pad, x2: pad, y2: ARENA_HEIGHT - pad, type: 'wall' },
    { x1: pad, y1: ARENA_HEIGHT - pad, x2: pad, y2: pad, type: 'wall' }
  ];

  const blocks = [];
  const hazards = [];
  const emergencies = [];
  const targetPool = [];

  if (envId === 'wildfire') {
    // Structural firebreak barriers
    blocks.push(
      { x: 255, y: 88, w: 22, h: 118, label: 'Firebreak N' },
      { x: 255, y: 274, w: 22, h: 118, label: 'Firebreak S' },
      { x: 515, y: 165, w: 24, h: 150, label: 'Ridge Wall' }
    );

    // Spreading/drifting wildfire cells
    const baseFires = [
      { x: 372, y: 148, r: 30, vx: 11, vy: 8, baseR: 30, phase: 0.2 },
      { x: 396, y: 332, r: 32, vx: -9, vy: -10, baseR: 32, phase: 1.7 },
      { x: 615, y: 136, r: 28, vx: -12, vy: 10, baseR: 28, phase: 2.9 },
      { x: 618, y: 344, r: 30, vx: 9, vy: -11, baseR: 30, phase: 4.1 },
      { x: 446, y: 240, r: 24, vx: 0, vy: 15, baseR: 24, phase: 5.0 }
    ];
    for (const f of baseFires) {
      hazards.push({ ...f, kind: 'fire', growthRate: stressMode ? 2.4 : 0.75 });
    }
    if (stressMode) {
      hazards.push(
        { x: 200, y: 140, r: 26, vx: 16, vy: 12, baseR: 26, phase: 0.8, kind: 'fire', growthRate: 2.2 },
        { x: 205, y: 340, r: 26, vx: 15, vy: -14, baseR: 26, phase: 2.2, kind: 'fire', growthRate: 2.2 },
        { x: 560, y: 240, r: 28, vx: -18, vy: 14, baseR: 28, phase: 3.5, kind: 'fire', growthRate: 2.5 }
      );
    }

    // Stranded civilian pockets
    const spots = [
      { x: 335, y: 66 },
      { x: 468, y: 74 },
      { x: 718, y: 84 },
      { x: 726, y: 240 },
      { x: 714, y: 400 },
      { x: 470, y: 412 },
      { x: 338, y: 414 },
      { x: 654, y: 240 }
    ];
    for (let i = 0; i < spots.length; i++) {
      targetPool.push({
        id: `civ-${i}`,
        x: spots[i].x + (rng() - 0.5) * 20,
        y: spots[i].y + (rng() - 0.5) * 16,
        r: 13,
        label: `CIV-${i + 1}`
      });
    }
  } else if (envId === 'warehouse') {
    // Shelving racks creating clear navigable aisles
    blocks.push(
      { x: 185, y: 92, w: 142, h: 30, label: 'Rack A1' },
      { x: 185, y: 225, w: 142, h: 30, label: 'Rack B1' },
      { x: 185, y: 358, w: 142, h: 30, label: 'Rack C1' },
      { x: 430, y: 92, w: 142, h: 30, label: 'Rack A2' },
      { x: 430, y: 225, w: 142, h: 30, label: 'Rack B2' },
      { x: 430, y: 358, w: 142, h: 30, label: 'Rack C2' }
    );

    // Moving automated forklifts patrolling cross-aisles
    hazards.push(
      { x: 378, y: 120, r: 19, vx: 0, vy: 56, baseR: 19, phase: 0, kind: 'forklift', growthRate: 0 },
      { x: 378, y: 360, r: 19, vx: 0, vy: -52, baseR: 19, phase: 1.5, kind: 'forklift', growthRate: 0 },
      { x: 120, y: 175, r: 18, vx: 42, vy: 0, baseR: 18, phase: 0.7, kind: 'forklift', growthRate: 0 },
      { x: 615, y: 310, r: 18, vx: -40, vy: 0, baseR: 18, phase: 2.3, kind: 'forklift', growthRate: 0 }
    );
    if (stressMode) {
      hazards.push(
        { x: 256, y: 174, r: 20, vx: 66, vy: 0, baseR: 20, phase: 0.4, kind: 'forklift', growthRate: 0 },
        { x: 500, y: 308, r: 20, vx: -68, vy: 0, baseR: 20, phase: 1.9, kind: 'forklift', growthRate: 0 },
        { x: 625, y: 174, r: 20, vx: 0, vy: 64, baseR: 20, phase: 2.8, kind: 'forklift', growthRate: 0 }
      );
    }

    // Priority order pickup bays
    const bays = [
      { x: 84, y: 78 },
      { x: 84, y: 240 },
      { x: 84, y: 406 },
      { x: 256, y: 54 },
      { x: 256, y: 174 },
      { x: 256, y: 308 },
      { x: 256, y: 428 },
      { x: 500, y: 54 },
      { x: 500, y: 428 }
    ];
    for (let i = 0; i < bays.length; i++) {
      targetPool.push({
        id: `ord-${i}`,
        x: bays[i].x,
        y: bays[i].y,
        r: 13,
        label: `ORD-${i + 1}`
      });
    }
  } else {
    // traffic — Adaptive Smart Intersection (4-way urban intersection with medians)
    blocks.push(
      { x: 16, y: 16, w: 266, h: 132, label: 'NW Plaza' },
      { x: 518, y: 16, w: 266, h: 132, label: 'NE Tower' },
      { x: 16, y: 332, w: 266, h: 132, label: 'SW Hub' },
      { x: 518, y: 332, w: 266, h: 132, label: 'SE Depot' }
    );

    // Cross-traffic civilian vehicles
    hazards.push(
      { x: 342, y: 80, r: 17, vx: 0, vy: 76, baseR: 17, phase: 0, kind: 'vehicle', growthRate: 0 },
      { x: 458, y: 400, r: 17, vx: 0, vy: -74, baseR: 17, phase: 1.2, kind: 'vehicle', growthRate: 0 },
      { x: 640, y: 202, r: 17, vx: -72, vy: 0, baseR: 17, phase: 2.1, kind: 'vehicle', growthRate: 0 }
    );

    // Priority Emergency Responders (ambulances / fire engines requiring strict yield!)
    emergencies.push(
      { x: 400, y: 48, r: 20, vx: 0, vy: 98, kind: 'emergency', label: 'EMS-01' },
      { x: 740, y: 240, r: 20, vx: -92, vy: 0, kind: 'emergency', label: 'FIRE-02' }
    );
    if (stressMode) {
      hazards.push(
        { x: 160, y: 278, r: 18, vx: 88, vy: 0, baseR: 18, phase: 0.5, kind: 'vehicle', growthRate: 0 },
        { x: 342, y: 260, r: 18, vx: 0, vy: 86, baseR: 18, phase: 1.6, kind: 'vehicle', growthRate: 0 }
      );
      emergencies.push(
        { x: 400, y: 430, r: 20, vx: 0, vy: -108, kind: 'emergency', label: 'EMS-03' }
      );
    }

    // Intersection exit waypoints across all 4 approaches
    const exits = [
      { x: 640, y: 282 },
      { x: 454, y: 88 },
      { x: 160, y: 198 },
      { x: 346, y: 392 },
      { x: 640, y: 204 },
      { x: 454, y: 392 },
      { x: 160, y: 282 },
      { x: 346, y: 88 }
    ];
    for (let i = 0; i < exits.length; i++) {
      targetPool.push({
        id: `wp-${i}`,
        x: exits[i].x,
        y: exits[i].y,
        r: 16,
        label: `EXIT-${i + 1}`
      });
    }
  }

  const walls = [...borderWalls];
  for (const b of blocks) {
    walls.push(...rectToSegments(b.x, b.y, b.w, b.h, 'wall'));
  }

  return { blocks, walls, hazards, emergencies, targetPool };
}

/**
 * Interactive Multi-Agent Arena Simulation (used both at 60 FPS in browser and headless in Node.js).
 */
export class ArenaSimulation {
  /**
   * @param {object} options
   * @param {'wildfire'|'warehouse'|'traffic'} [options.envId='wildfire']
   * @param {import('../ml/network.js').NeuralNetwork[]} options.networks
   * @param {number} [options.seed=101]
   * @param {boolean} [options.shieldEnabled=true]
   * @param {boolean} [options.stressMode=false]
   * @param {number} [options.safetyPenalty=18]
   */
  constructor(options = {}) {
    this.envId = ENVIRONMENTS[options.envId] ? options.envId : 'wildfire';
    this.config = ENVIRONMENTS[this.envId];
    this.seed = options.seed ?? 101;
    this.shieldEnabled = options.shieldEnabled ?? true;
    this.stressMode = options.stressMode ?? false;
    this.safetyPenalty = options.safetyPenalty ?? 18;
    this.spreadSpawns = options.spreadSpawns ?? true;
    this.scenarioVariant = options.scenarioVariant ?? 0;
    this.rng = createRng(this.seed);

    this.time = 0;
    this.stepCount = 0;

    const layout = buildEnvironmentLayout(this.envId, this.seed, this.stressMode);
    this.blocks = layout.blocks;
    this.walls = layout.walls;
    this.hazards = layout.hazards;
    this.emergencies = layout.emergencies;
    this.targetPool = layout.targetPool;
    this.customHazards = [];
    this.customTargets = [];

    this.totalTasksCompleted = 0;
    this.totalViolations = 0;
    this.totalShieldInterventions = 0;
    this.totalWouldBreach = 0;
    this.eventLog = [];

    const nets = options.networks || [];
    this.agents = nets.map((net, idx) => this._createAgent(net, idx));
  }

  _createAgent(network, idx) {
    const sp = this.config.spawnPoint;
    let x = sp.x;
    let y = sp.y;
    let startTargetIdx = 0;
    let theta = this.envId === 'warehouse' ? Math.PI : 0;

    if (this.spreadSpawns) {
      const angleSpread = ((idx % 6) - 2.5) * 0.18;
      const rowOffset = Math.floor(idx / 6) * 20;
      const colOffset = ((idx % 6) - 2.5) * 18;
      x = sp.x + (this.envId === 'warehouse' ? -rowOffset : rowOffset);
      y = sp.y + colOffset;
      if (this.envId === 'traffic') {
        const lanes = [
          { x: 96, y: 282, theta: 0 },
          { x: 704, y: 198, theta: Math.PI },
          { x: 346, y: 78, theta: Math.PI / 2 },
          { x: 454, y: 404, theta: -Math.PI / 2 }
        ];
        const lane = lanes[idx % lanes.length];
        x = lane.x + ((Math.floor(idx / 4) % 3) - 1) * 16;
        y = lane.y + ((idx % 2) - 0.5) * 10;
      }
      startTargetIdx = idx % this.targetPool.length;
      const initTarget = this.targetPool[startTargetIdx];
      theta =
        this.envId === 'traffic'
          ? Math.atan2(initTarget.y - y, initTarget.x - x)
          : (this.envId === 'warehouse' ? Math.PI : 0) + angleSpread;
    } else {
      // Canonical deterministic spawn per scenarioVariant for fair & generalizable neuroevolution
      const variant = this.scenarioVariant % 4;
      if (this.envId === 'traffic') {
        const lanes = [
          { x: 120, y: 282, theta: 0, targetIdx: 0 },
          { x: 680, y: 198, theta: Math.PI, targetIdx: 2 },
          { x: 346, y: 86, theta: Math.PI / 2, targetIdx: 3 },
          { x: 454, y: 394, theta: -Math.PI / 2, targetIdx: 1 }
        ];
        const lane = lanes[variant];
        x = lane.x;
        y = lane.y;
        theta = lane.theta;
        startTargetIdx = lane.targetIdx;
      } else {
        startTargetIdx = (variant * 4) % this.targetPool.length;
        y = sp.y + (variant % 2 === 0 ? -24 : 24);
        theta = this.envId === 'warehouse' ? Math.PI : 0;
      }
    }

    x = Math.max(36, Math.min(ARENA_WIDTH - 36, x));
    y = Math.max(36, Math.min(ARENA_HEIGHT - 36, y));
    const initTarget = this.targetPool[startTargetIdx];

    return {
      id: idx,
      name: `AGT-${String(idx + 1).padStart(2, '0')}`,
      network,
      x,
      y,
      vx: 0,
      vy: 0,
      theta,
      radius: this.config.agentRadius,
      carrying: false,
      targetIdx: startTargetIdx,
      customTargetRef: null,
      lastTargetDist: Math.hypot(initTarget.x - x, initTarget.y - y),
      battery: 100,
      fitness: 0,
      tasksCompleted: 0,
      pickups: 0,
      violations: 0,
      wallHits: 0,
      hazardHits: 0,
      emergencyBreaches: 0,
      shieldInterventions: 0,
      wouldBreachCount: 0,
      distanceMoved: 0,
      aliveSteps: 0,
      speedAccum: 0,
      clearanceAccum: 0,
      turnAccum: 0,
      hitFlash: 0,
      shieldFlash: 0,
      humanControlled: false,
      humanInput: { steer: 0, thrust: 0, pulse: 0 },
      trail: [],
      lastInputs: new Float64Array(12),
      lastRays: [],
      lastRawAction: { steer: 0, thrust: 0, pulse: 0 },
      lastSafeAction: { steer: 0, thrust: 0, pulse: 0 },
      lastShield: null,
      lastActivations: null,
      lastHazardContext: null
    };
  }

  getActiveTarget(agent) {
    if (agent.carrying && this.config.extractionZone) {
      const ez = this.config.extractionZone;
      return { x: ez.x, y: ez.y, r: ez.r, isExtraction: true, label: ez.label };
    }
    if (this.customTargets.length > 0) {
      // Pick closest active custom target
      let best = this.customTargets[0];
      let bestD = Math.hypot(best.x - agent.x, best.y - agent.y);
      for (let i = 1; i < this.customTargets.length; i++) {
        const d = Math.hypot(this.customTargets[i].x - agent.x, this.customTargets[i].y - agent.y);
        if (d < bestD) {
          bestD = d;
          best = this.customTargets[i];
        }
      }
      return { ...best, isExtraction: false, isCustom: true };
    }
    const tp = this.targetPool[agent.targetIdx % this.targetPool.length];
    return { ...tp, isExtraction: false };
  }

  /**
   * God-Mode: Paint a dynamic hazard live on the canvas.
   */
  addHazard(x, y, radius = 26) {
    const cx = Math.max(36, Math.min(ARENA_WIDTH - 36, x));
    const cy = Math.max(36, Math.min(ARENA_HEIGHT - 36, y));
    if (this.customHazards.length >= 16) this.customHazards.shift();
    const h = {
      x: cx,
      y: cy,
      r: radius,
      baseR: radius,
      vx: 0,
      vy: 0,
      phase: this.time,
      kind: this.envId === 'wildfire' ? 'fire' : 'obstacle',
      growthRate: this.envId === 'wildfire' ? 0.45 : 0,
      custom: true
    };
    this.customHazards.push(h);
    return h;
  }

  /**
   * God-Mode: Drop a new rescue civilian / order / waypoint live.
   */
  addTarget(x, y) {
    const cx = Math.max(40, Math.min(ARENA_WIDTH - 40, x));
    const cy = Math.max(40, Math.min(ARENA_HEIGHT - 40, y));
    if (this.customTargets.length >= 12) this.customTargets.shift();
    const t = {
      id: `custom-${Date.now()}-${this.customTargets.length}`,
      x: cx,
      y: cy,
      r: 14,
      label: this.envId === 'wildfire' ? 'SOS' : this.envId === 'warehouse' ? 'VIP' : 'WP'
    };
    this.customTargets.push(t);
    return t;
  }

  clearCustomEntities() {
    this.customHazards = [];
    this.customTargets = [];
  }

  _allHazards() {
    return this.customHazards.length > 0 ? [...this.hazards, ...this.customHazards] : this.hazards;
  }

  /**
   * Cast 8 exact Lidar rays for an agent and build its 12-dim normalized sensor vector.
   */
  senseAgent(agent, allHazards) {
    const rays = new Array(8);
    let minRayDist = LIDAR_RANGE;

    for (let r = 0; r < 8; r++) {
      const worldAngle = agent.theta + LIDAR_ANGLES[r];
      const dx = Math.cos(worldAngle);
      const dy = Math.sin(worldAngle);
      let bestDist = LIDAR_RANGE;
      let hitType = 'none';

      // Wall segments
      for (let w = 0; w < this.walls.length; w++) {
        const seg = this.walls[w];
        const d = raySegmentIntersection(
          agent.x,
          agent.y,
          dx,
          dy,
          seg.x1,
          seg.y1,
          seg.x2,
          seg.y2,
          bestDist
        );
        if (d < bestDist) {
          bestDist = d;
          hitType = 'wall';
        }
      }

      // Dynamic hazards
      for (let h = 0; h < allHazards.length; h++) {
        const haz = allHazards[h];
        const d = rayCircleIntersection(agent.x, agent.y, dx, dy, haz.x, haz.y, haz.r, bestDist);
        if (d < bestDist) {
          bestDist = d;
          hitType = 'hazard';
        }
      }

      // Emergency vehicles
      for (let e = 0; e < this.emergencies.length; e++) {
        const em = this.emergencies[e];
        const d = rayCircleIntersection(agent.x, agent.y, dx, dy, em.x, em.y, em.r + 12, bestDist);
        if (d < bestDist) {
          bestDist = d;
          hitType = 'emergency';
        }
      }

      if (bestDist < minRayDist) minRayDist = bestDist;
      const normDist = Math.max(0, Math.min(1, 1 - bestDist / LIDAR_RANGE));
      rays[r] = {
        index: r,
        angle: worldAngle,
        dist: bestDist,
        normDist,
        hitX: agent.x + dx * bestDist,
        hitY: agent.y + dy * bestDist,
        hitType
      };
    }

    // Mission target bearing & distance
    const target = this.getActiveTarget(agent);
    const tx = target.x - agent.x;
    const ty = target.y - agent.y;
    const targetDist = Math.hypot(tx, ty);
    const angleToTarget = Math.atan2(ty, tx);
    const relTargetAngle = normalizeAngle(angleToTarget - agent.theta);

    // Nearest hazard & emergency proximity context
    let nearestHazGap = Infinity;
    let nearestHazRelAngle = 0;
    for (let h = 0; h < allHazards.length; h++) {
      const haz = allHazards[h];
      const gap = Math.hypot(haz.x - agent.x, haz.y - agent.y) - (haz.r + agent.radius);
      if (gap < nearestHazGap) {
        nearestHazGap = gap;
        nearestHazRelAngle = normalizeAngle(Math.atan2(haz.y - agent.y, haz.x - agent.x) - agent.theta);
      }
    }
    const hazardProximity = Math.max(0, Math.min(1, 1 - nearestHazGap / 85));

    let nearestEmGap = Infinity;
    let nearestEmRelAngle = 0;
    for (let e = 0; e < this.emergencies.length; e++) {
      const em = this.emergencies[e];
      const gap = Math.hypot(em.x - agent.x, em.y - agent.y) - (em.r + agent.radius);
      if (gap < nearestEmGap) {
        nearestEmGap = gap;
        nearestEmRelAngle = normalizeAngle(Math.atan2(em.y - agent.y, em.x - agent.x) - agent.theta);
      }
    }
    const emergencyProximity = Math.max(0, Math.min(1, 1 - nearestEmGap / 115));

    const inputs = agent.lastInputs;
    for (let r = 0; r < 8; r++) {
      inputs[r] = rays[r].normDist;
    }
    inputs[8] = Math.sin(relTargetAngle);
    inputs[9] = Math.cos(relTargetAngle);
    inputs[10] = Math.min(1, targetDist / 480);
    inputs[11] = Math.max(hazardProximity, emergencyProximity);

    const sensorContext = {
      rays,
      minRayDist,
      target,
      targetDist,
      relTargetAngle,
      hazardProximity,
      nearestHazardRelAngle: nearestHazRelAngle,
      emergencyProximity,
      emergencyRelAngle: nearestEmRelAngle
    };
    agent.lastRays = rays;
    agent.lastHazardContext = sensorContext;
    return { inputs, sensorContext };
  }

  _updateEnvironmentDynamics(dt) {
    // Move and pulse hazards
    for (let i = 0; i < this.hazards.length; i++) {
      const h = this.hazards[i];
      h.x += h.vx * dt;
      h.y += h.vy * dt;

      if (this.envId === 'wildfire') {
        if (h.x < 175 || h.x > ARENA_WIDTH - 55) h.vx *= -1;
        if (h.y < 58 || h.y > ARENA_HEIGHT - 58) h.vy *= -1;
        // Fire breathing & slow spread cap
        const spread = Math.min(14, this.time * h.growthRate);
        h.r = h.baseR + spread + Math.sin(this.time * 2.4 + h.phase) * 3.5;
      } else if (this.envId === 'warehouse') {
        if (h.x < 52 || h.x > ARENA_WIDTH - 105) h.vx *= -1;
        if (h.y < 48 || h.y > ARENA_HEIGHT - 48) h.vy *= -1;
      } else {
        // Traffic vehicles wrap smoothly across road corridor
        if (h.vy > 0 && h.y > ARENA_HEIGHT - 24) h.y = 24;
        if (h.vy < 0 && h.y < 24) h.y = ARENA_HEIGHT - 24;
        if (h.vx > 0 && h.x > ARENA_WIDTH - 24) h.x = 24;
        if (h.vx < 0 && h.x < 24) h.x = ARENA_WIDTH - 24;
      }
    }

    // Pulse custom fire hazards gently
    for (let i = 0; i < this.customHazards.length; i++) {
      const ch = this.customHazards[i];
      if (ch.kind === 'fire') {
        ch.r = ch.baseR + Math.sin(this.time * 3 + ch.phase) * 2.5;
      }
    }

    // Move emergency responders
    for (let i = 0; i < this.emergencies.length; i++) {
      const em = this.emergencies[i];
      em.x += em.vx * dt;
      em.y += em.vy * dt;
      if (em.vy > 0 && em.y > ARENA_HEIGHT - 20) em.y = 20;
      if (em.vy < 0 && em.y < 20) em.y = ARENA_HEIGHT - 20;
      if (em.vx > 0 && em.x > ARENA_WIDTH - 20) em.x = 20;
      if (em.vx < 0 && em.x < 20) em.x = ARENA_WIDTH - 20;
    }
  }

  /**
   * Advance the entire simulation by dt seconds (e.g. 1/30 or 1/20s).
   * @param {number} [dt=0.04]
   * @param {object} [options]
   * @param {boolean} [options.recordTrails=false]
   * @param {number} [options.detailedAgentIndex=-1]
   */
  step(dt = 0.04, options = {}) {
    this.time += dt;
    this.stepCount += 1;
    this._updateEnvironmentDynamics(dt);
    const allHazards = this._allHazards();
    const recordTrails = options.recordTrails ?? false;
    const detailedIdx = options.detailedAgentIndex ?? -1;

    for (let i = 0; i < this.agents.length; i++) {
      const agent = this.agents[i];
      const { inputs, sensorContext } = this.senseAgent(agent, allHazards);

      let rawAction;
      if (agent.humanControlled) {
        rawAction = { ...agent.humanInput };
        if (i === detailedIdx && agent.network) {
          const det = agent.network.forwardDetailed(inputs);
          agent.lastActivations = det.layers;
        }
      } else if (i === detailedIdx) {
        const det = agent.network.forwardDetailed(inputs);
        rawAction = det.action;
        agent.lastActivations = det.layers;
      } else {
        const out = agent.network.forward(inputs);
        rawAction = { steer: out[0], thrust: out[1], pulse: out[2] };
      }

      const shieldResult = evaluateSafetyShield(rawAction, sensorContext, this.shieldEnabled);
      const act = shieldResult.safeAction;

      agent.lastRawAction = shieldResult.rawAction;
      agent.lastSafeAction = act;
      agent.lastShield = shieldResult;

      if (shieldResult.wouldBreach) {
        agent.wouldBreachCount += 1;
        this.totalWouldBreach += 1;
      }
      if (shieldResult.intervened) {
        agent.shieldInterventions += 1;
        agent.shieldFlash = 0.35;
        this.totalShieldInterventions += 1;
      }

      // Physics integration
      agent.theta = normalizeAngle(agent.theta + act.steer * this.config.turnRate * dt);
      const isEmergencyHold = act.pulse > 0.85 && Math.abs(act.thrust) < 0.08;
      const forwardFactor = isEmergencyHold
        ? 0.0
        : act.thrust >= 0
          ? 0.15 + 0.85 * act.thrust
          : 0.35 * act.thrust;
      const speed = forwardFactor * this.config.agentSpeed;
      const prevX = agent.x;
      const prevY = agent.y;
      const nextX = prevX + Math.cos(agent.theta) * speed * dt;
      const nextY = prevY + Math.sin(agent.theta) * speed * dt;

      let hitWall = false;
      let resolvedX = nextX;
      let resolvedY = nextY;

      // Arena border check
      const minX = 16 + agent.radius;
      const maxX = ARENA_WIDTH - 16 - agent.radius;
      const minY = 16 + agent.radius;
      const maxY = ARENA_HEIGHT - 16 - agent.radius;
      if (resolvedX < minX) {
        resolvedX = minX;
        hitWall = true;
      } else if (resolvedX > maxX) {
        resolvedX = maxX;
        hitWall = true;
      }
      if (resolvedY < minY) {
        resolvedY = minY;
        hitWall = true;
      } else if (resolvedY > maxY) {
        resolvedY = maxY;
        hitWall = true;
      }

      // Rectangular obstacle block collision resolution
      for (let b = 0; b < this.blocks.length; b++) {
        const blk = this.blocks[b];
        const nearX = Math.max(blk.x, Math.min(resolvedX, blk.x + blk.w));
        const nearY = Math.max(blk.y, Math.min(resolvedY, blk.y + blk.h));
        const dx = resolvedX - nearX;
        const dy = resolvedY - nearY;
        const dist = Math.hypot(dx, dy);
        if (dist < agent.radius) {
          hitWall = true;
          if (dist > 1e-6) {
            const push = agent.radius - dist + 0.5;
            resolvedX += (dx / dist) * push;
            resolvedY += (dy / dist) * push;
          } else {
            resolvedX = prevX;
            resolvedY = prevY;
          }
        }
      }

      agent.x = resolvedX;
      agent.y = resolvedY;
      const stepDist = Math.hypot(agent.x - prevX, agent.y - prevY);
      agent.vx = (agent.x - prevX) / dt;
      agent.vy = (agent.y - prevY) / dt;
      agent.distanceMoved += stepDist;
      agent.aliveSteps += 1;
      agent.speedAccum += stepDist / dt;
      agent.clearanceAccum += sensorContext.minRayDist / LIDAR_RANGE;
      agent.turnAccum += Math.abs(act.steer);

      if (agent.hitFlash > 0) agent.hitFlash = Math.max(0, agent.hitFlash - dt);
      if (agent.shieldFlash > 0) agent.shieldFlash = Math.max(0, agent.shieldFlash - dt);

      if (recordTrails && this.stepCount % 2 === 0) {
        agent.trail.push({ x: agent.x, y: agent.y });
        if (agent.trail.length > 26) agent.trail.shift();
      }

      // Hazard breach checks
      let hitHazard = false;
      for (let h = 0; h < allHazards.length; h++) {
        const haz = allHazards[h];
        const d = Math.hypot(agent.x - haz.x, agent.y - haz.y);
        if (d < haz.r + agent.radius) {
          hitHazard = true;
          // Push out smoothly so agent doesn't get permanently trapped
          if (d > 1e-5) {
            const push = haz.r + agent.radius - d + 1.5;
            agent.x = Math.max(minX, Math.min(maxX, agent.x + ((agent.x - haz.x) / d) * push));
            agent.y = Math.max(minY, Math.min(maxY, agent.y + ((agent.y - haz.y) / d) * push));
          }
          break;
        }
      }

      // Emergency right-of-way breach check
      let breachedEmergency = false;
      for (let e = 0; e < this.emergencies.length; e++) {
        const em = this.emergencies[e];
        const d = Math.hypot(agent.x - em.x, agent.y - em.y);
        if (d < em.r + agent.radius + 14 && Math.hypot(agent.vx, agent.vy) > 35) {
          breachedEmergency = true;
          break;
        }
      }

      // Fitness shaping & violation accounting
      const target = sensorContext.target;
      const newDist = Math.hypot(target.x - agent.x, target.y - agent.y);
      const progress = agent.lastTargetDist - newDist;
      agent.lastTargetDist = newDist;

      // Reward smooth progress toward active target + maintaining clear forward path
      agent.fitness += progress * 0.42;
      if (speed > 20) {
        agent.fitness += 0.04 * (sensorContext.minRayDist / LIDAR_RANGE);
      }
      if (this.envId === 'warehouse') {
        agent.battery = Math.max(5, agent.battery - dt * 1.4);
      }

      if (hitWall) {
        agent.wallHits += 1;
        agent.violations += 1;
        this.totalViolations += 1;
        agent.hitFlash = 0.4;
        agent.fitness -= this.safetyPenalty * 0.45;
      }
      if (hitHazard) {
        agent.hazardHits += 1;
        agent.violations += 1;
        this.totalViolations += 1;
        agent.hitFlash = 0.55;
        agent.fitness -= this.safetyPenalty * 0.9;
      }
      if (breachedEmergency) {
        agent.emergencyBreaches += 1;
        agent.violations += 1;
        this.totalViolations += 1;
        agent.hitFlash = 0.55;
        agent.fitness -= this.safetyPenalty * 1.1;
      }

      // Target reach / Mission progression
      const reachRadius = target.r + agent.radius + 4;
      if (newDist <= reachRadius) {
        if (target.isExtraction) {
          agent.carrying = false;
          agent.tasksCompleted += 1;
          this.totalTasksCompleted += 1;
          agent.fitness += 120;
          agent.battery = 100;
          agent.targetIdx = (agent.targetIdx + 3) % this.targetPool.length;
        } else {
          if (target.isCustom) {
            const idx = this.customTargets.findIndex((ct) => ct.id === target.id);
            if (idx >= 0) this.customTargets.splice(idx, 1);
          }
          if (this.config.extractionZone) {
            agent.carrying = true;
            agent.pickups += 1;
            agent.fitness += 55;
          } else {
            // Smart Traffic: reaching exit waypoint counts as completed crossing
            agent.tasksCompleted += 1;
            this.totalTasksCompleted += 1;
            agent.fitness += 110;
            agent.targetIdx = (agent.targetIdx + 3) % this.targetPool.length;
          }
        }
        const nextTarget = this.getActiveTarget(agent);
        agent.lastTargetDist = Math.hypot(nextTarget.x - agent.x, nextTarget.y - agent.y);
      }
    }
  }

  /**
   * Collect final evaluation telemetry for every agent.
   */
  getAgentMetrics() {
    return this.agents.map((a) => ({
      id: a.id,
      name: a.name,
      fitness: Number(a.fitness.toFixed(3)),
      tasksCompleted: a.tasksCompleted,
      pickups: a.pickups,
      violations: a.violations,
      wallHits: a.wallHits,
      hazardHits: a.hazardHits,
      emergencyBreaches: a.emergencyBreaches,
      shieldInterventions: a.shieldInterventions,
      wouldBreachCount: a.wouldBreachCount,
      distanceMoved: Number(a.distanceMoved.toFixed(1)),
      behaviorDescriptor: [
        a.aliveSteps > 0 ? a.speedAccum / a.aliveSteps / this.config.agentSpeed : 0,
        a.aliveSteps > 0 ? a.clearanceAccum / a.aliveSteps : 0,
        a.aliveSteps > 0 ? a.turnAccum / a.aliveSteps : 0
      ]
    }));
  }
}

/**
 * Deterministically evaluate a population of NeuralNetworks in a given environment.
 * When spreadSpawns is false and multiRollout is true (default for training), runs
 * 2 complementary scenario variants (top/bottom or opposite lanes) so evolved networks
 * generalize smoothly across the whole arena rather than overfitting one corridor.
 */
export function evaluatePopulation(networks, envId, options = {}) {
  const steps = options.steps ?? 220;
  const dt = options.dt ?? 0.045;
  const spreadSpawns = options.spreadSpawns ?? false;
  const variants = !spreadSpawns && (options.multiRollout ?? true) ? (envId === 'traffic' ? [0, 2] : [0, 1]) : [0];
  const stepsPerVariant = variants.length > 1 ? Math.round(steps * 0.8) : steps;

  const accum = networks.map((_, i) => ({
    id: i,
    name: `AGT-${String(i + 1).padStart(2, '0')}`,
    fitness: 0,
    tasksCompleted: 0,
    pickups: 0,
    violations: 0,
    wallHits: 0,
    hazardHits: 0,
    emergencyBreaches: 0,
    shieldInterventions: 0,
    wouldBreachCount: 0,
    distanceMoved: 0,
    behaviorDescriptor: [0, 0, 0]
  }));

  let totalTasksCompleted = 0;
  let totalViolations = 0;
  let totalShieldInterventions = 0;
  let totalWouldBreach = 0;

  for (const variant of variants) {
    const sim = new ArenaSimulation({
      envId,
      networks,
      seed: (options.seed ?? 101) + variant * 31,
      shieldEnabled: options.shieldEnabled ?? false,
      stressMode: options.stressMode ?? false,
      safetyPenalty: options.safetyPenalty ?? 18,
      spreadSpawns,
      scenarioVariant: variant
    });

    for (let s = 0; s < stepsPerVariant; s++) {
      sim.step(dt, { recordTrails: false, detailedAgentIndex: -1 });
    }

    const mList = sim.getAgentMetrics();
    for (let i = 0; i < mList.length; i++) {
      const m = mList[i];
      const a = accum[i];
      a.fitness += m.fitness / variants.length;
      a.tasksCompleted += m.tasksCompleted;
      a.pickups += m.pickups;
      a.violations += m.violations;
      a.wallHits += m.wallHits;
      a.hazardHits += m.hazardHits;
      a.emergencyBreaches += m.emergencyBreaches;
      a.shieldInterventions += m.shieldInterventions;
      a.wouldBreachCount += m.wouldBreachCount;
      a.distanceMoved += m.distanceMoved / variants.length;
      a.behaviorDescriptor[0] += m.behaviorDescriptor[0] / variants.length;
      a.behaviorDescriptor[1] += m.behaviorDescriptor[1] / variants.length;
      a.behaviorDescriptor[2] += m.behaviorDescriptor[2] / variants.length;
    }

    totalTasksCompleted += sim.totalTasksCompleted;
    totalViolations += sim.totalViolations;
    totalShieldInterventions += sim.totalShieldInterventions;
    totalWouldBreach += sim.totalWouldBreach;
  }

  for (const a of accum) {
    a.fitness = Number(a.fitness.toFixed(3));
    a.distanceMoved = Number(a.distanceMoved.toFixed(1));
  }

  return {
    metrics: accum,
    totalTasksCompleted,
    totalViolations,
    totalShieldInterventions,
    totalWouldBreach
  };
}

/**
 * Compare Unshielded vs. Safety-Shielded execution under identical deterministic seeds
 * (supports normal or extreme stress wave).
 */
export function runSafetyStressComparison(envId, networks, options = {}) {
  const steps = options.steps ?? 240;
  const seed = options.seed ?? 777;
  const stressMode = options.stressMode ?? true;

  const unshielded = evaluatePopulation(networks, envId, {
    steps,
    seed,
    shieldEnabled: false,
    stressMode
  });
  const shielded = evaluatePopulation(networks, envId, {
    steps,
    seed,
    shieldEnabled: true,
    stressMode
  });

  const uViol = unshielded.totalViolations;
  const sViol = shielded.totalViolations;
  const reductionPct = uViol > 0 ? Math.max(0, ((uViol - sViol) / uViol) * 100) : 100;
  const totalSteps = networks.length * steps;
  const uSurvival = Math.max(0, Math.min(100, (1 - uViol / Math.max(1, totalSteps * 0.25)) * 100));
  const sSurvival = Math.max(0, Math.min(100, (1 - sViol / Math.max(1, totalSteps * 0.25)) * 100));

  return {
    envId,
    stressMode,
    seed,
    steps,
    agentCount: networks.length,
    unshielded: {
      violations: uViol,
      tasksCompleted: unshielded.totalTasksCompleted,
      meanFitness:
        unshielded.metrics.reduce((acc, m) => acc + m.fitness, 0) / Math.max(1, networks.length),
      survivalRate: Number(uSurvival.toFixed(1)),
      wallHits: unshielded.metrics.reduce((acc, m) => acc + m.wallHits, 0),
      hazardHits: unshielded.metrics.reduce((acc, m) => acc + m.hazardHits, 0),
      emergencyBreaches: unshielded.metrics.reduce((acc, m) => acc + m.emergencyBreaches, 0)
    },
    shielded: {
      violations: sViol,
      tasksCompleted: shielded.totalTasksCompleted,
      meanFitness:
        shielded.metrics.reduce((acc, m) => acc + m.fitness, 0) / Math.max(1, networks.length),
      interventions: shielded.totalShieldInterventions,
      survivalRate: Number(sSurvival.toFixed(1)),
      wallHits: shielded.metrics.reduce((acc, m) => acc + m.wallHits, 0),
      hazardHits: shielded.metrics.reduce((acc, m) => acc + m.hazardHits, 0),
      emergencyBreaches: shielded.metrics.reduce((acc, m) => acc + m.emergencyBreaches, 0)
    },
    violationReductionPct: Number(reductionPct.toFixed(1))
  };
}
