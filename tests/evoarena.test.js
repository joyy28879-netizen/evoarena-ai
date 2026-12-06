/**
 * EvoArena AI — Comprehensive Automated Verification Suite (node --test)
 * Tests NeuralNetwork, Neuroevolution Operators, Exact 8-Ray Lidar Geometry,
 * Multi-Generation Learning Proof (all 3 envs), Pre-Evolved Champions,
 * Control-Barrier Safety Shield, XAI Saliency & Counterfactuals, CLI, and UI Hygiene.
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

import {
  NeuralNetwork,
  NETWORK_TOPOLOGY,
  INPUT_LABELS,
  OUTPUT_LABELS,
  createRng,
  genomeDistance
} from '../src/ml/network.js';
import {
  EvolutionEngine,
  trainGenerations,
  tournamentSelect,
  crossoverGenomes,
  mutateGenome,
  analyzeSpeciation
} from '../src/ml/evolution.js';
import { computeInputSaliency, evaluateCounterfactual } from '../src/ml/xai.js';
import {
  ArenaSimulation,
  ENVIRONMENTS,
  LIDAR_RANGE,
  raySegmentIntersection,
  rayCircleIntersection,
  evaluatePopulation,
  runSafetyStressComparison
} from '../src/sim/environment.js';
import { evaluateSafetyShield, SAFETY_INVARIANTS } from '../src/sim/safety.js';
import { PRE_EVOLVED_CHAMPIONS, loadChampionNetwork } from '../src/data/champions.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');

// ─── 1. Neural Network Architecture & Determinism ───

test('01 NeuralNetwork enforces [12, 14, 8, 3] topology and 329 Float64 parameters', () => {
  const net = new NeuralNetwork({ seed: 42 });
  assert.deepEqual(net.topology, [12, 14, 8, 3]);
  assert.equal(net.paramCount, 12 * 14 + 14 + 14 * 8 + 8 + 8 * 3 + 3);
  assert.equal(net.paramCount, 329);
  assert.ok(net.genome instanceof Float64Array);
  assert.equal(INPUT_LABELS.length, 12);
  assert.equal(OUTPUT_LABELS.length, 3);
});

test('02 Seeded Xavier initialization is 100% deterministic for identical seeds', () => {
  const a = new NeuralNetwork({ seed: 1337 });
  const b = new NeuralNetwork({ seed: 1337 });
  const c = new NeuralNetwork({ seed: 1338 });
  assert.deepEqual(Array.from(a.genome), Array.from(b.genome));
  assert.notDeepEqual(Array.from(a.genome), Array.from(c.genome));
});

test('03 Forward pass produces strictly bounded [-1, 1] outputs and survives NaN/extreme inputs', () => {
  const net = new NeuralNetwork({ seed: 7 });
  const normal = net.forward([0.5, -0.2, 0.9, 0, 0.1, 0.4, 0.2, 0.8, -0.6, 0.8, 0.5, 0.9]);
  assert.equal(normal.length, 3);
  for (const v of normal) {
    assert.ok(Number.isFinite(v) && v >= -1 && v <= 1);
  }
  const hostile = net.forward([NaN, Infinity, -Infinity, 999, -999, 0, 1, -1, 50, -50, NaN, 2]);
  for (const v of hostile) {
    assert.ok(Number.isFinite(v) && v >= -1 && v <= 1);
  }
});

test('04 forwardDetailed exposes all 4 layer activation vectors for live XAI visualization', () => {
  const net = new NeuralNetwork({ seed: 99 });
  const res = net.forwardDetailed(new Float64Array(12).fill(0.35));
  assert.equal(res.layers.length, 4);
  assert.equal(res.layers[0].length, 12);
  assert.equal(res.layers[1].length, 14);
  assert.equal(res.layers[2].length, 8);
  assert.equal(res.layers[3].length, 3);
  assert.equal(res.action.steer, res.outputs[0]);
  assert.equal(res.action.thrust, res.outputs[1]);
  assert.equal(res.action.pulse, res.outputs[2]);
});

test('05 Exact JSON genome serialize/deserialize round-trip preserves identical forward outputs', () => {
  const net = new NeuralNetwork({ seed: 2026 });
  const jsonStr = JSON.stringify(net.toJSON());
  const restored = NeuralNetwork.fromJSON(jsonStr);
  assert.deepEqual(restored.topology, NETWORK_TOPOLOGY);
  assert.deepEqual(Array.from(restored.genome), Array.from(net.genome));

  const sampleIn = [0.2, 0.5, 0.1, 0, 0.3, 0.1, 0.4, 0.6, -0.4, 0.9, 0.3, 0.7];
  assert.deepEqual(Array.from(restored.forward(sampleIn)), Array.from(net.forward(sampleIn)));
});

test('06 Genome distance metric satisfies identity, symmetry, and positivity', () => {
  const a = new NeuralNetwork({ seed: 11 });
  const b = new NeuralNetwork({ seed: 22 });
  assert.equal(genomeDistance(a.genome, a.genome), 0);
  const dAB = genomeDistance(a.genome, b.genome);
  const dBA = genomeDistance(b.genome, a.genome);
  assert.ok(dAB > 0);
  assert.ok(Math.abs(dAB - dBA) < 1e-12);
});

// ─── 2. Neuroevolution Operators ───

test('07 Tournament selection consistently favors higher selectionScore candidates', () => {
  const rng = createRng(55);
  const scored = Array.from({ length: 12 }, (_, i) => ({ id: i, selectionScore: i * 10 }));
  let highWins = 0;
  for (let t = 0; t < 200; t++) {
    const pick = tournamentSelect(scored, 4, rng);
    if (pick.id >= 6) highWins += 1;
  }
  assert.ok(highWins > 165, `Expected high-fitness picks to dominate, got ${highWins}/200`);
});

test('08 BLX-alpha and Uniform crossover produce valid parameter vectors', () => {
  const rng = createRng(88);
  const pA = new NeuralNetwork({ seed: 1 }).genome;
  const pB = new NeuralNetwork({ seed: 2 }).genome;

  const childBlx = crossoverGenomes(pA, pB, rng, 'blx', 0.25);
  const childUni = crossoverGenomes(pA, pB, rng, 'uniform');
  assert.equal(childBlx.length, pA.length);
  assert.equal(childUni.length, pA.length);

  for (let i = 0; i < pA.length; i++) {
    assert.ok(childUni[i] === pA[i] || childUni[i] === pB[i]);
    const lo = Math.min(pA[i], pB[i]);
    const hi = Math.max(pA[i], pB[i]);
    const span = hi - lo;
    assert.ok(childBlx[i] >= lo - 0.25 * span - 1e-9);
    assert.ok(childBlx[i] <= hi + 0.25 * span + 1e-9);
  }
});

test('09 Gaussian mutation alters weights while enforcing [-5, 5] clamp bounds', () => {
  const rng = createRng(303);
  const net = new NeuralNetwork({ seed: 303 });
  const before = Float64Array.from(net.genome);
  const count = mutateGenome(net.genome, 0.3, 0.4, rng);
  assert.ok(count > 30, `Expected >30 mutated weights, got ${count}`);
  let diffs = 0;
  for (let i = 0; i < net.genome.length; i++) {
    assert.ok(net.genome[i] >= -5 && net.genome[i] <= 5);
    if (net.genome[i] !== before[i]) diffs += 1;
  }
  assert.equal(diffs, count);
});

test('10 Speciation clusters identical clones into 1 species and diverse nets into multiple species', () => {
  const base = new NeuralNetwork({ seed: 5 });
  const clones = Array.from({ length: 8 }, () => base.clone());
  const cloneSpec = analyzeSpeciation(clones, 0.27);
  assert.equal(cloneSpec.speciesCount, 1);
  assert.equal(cloneSpec.diversity, 0);

  const rng = createRng(77);
  const diverse = Array.from({ length: 12 }, () => new NeuralNetwork({ rng }));
  const divSpec = analyzeSpeciation(diverse, 0.27);
  assert.ok(divSpec.speciesCount >= 2, `Expected >=2 species, got ${divSpec.speciesCount}`);
  assert.ok(divSpec.diversity > 0.15);
});

test('11 Elitism strictly preserves best-ever fitness monotonically across generations', () => {
  const engine = new EvolutionEngine({
    envId: 'wildfire',
    populationSize: 14,
    eliteCount: 3,
    evalSteps: 140,
    seed: 111
  });
  const run = engine.train(6);
  for (let i = 1; i < run.history.length; i++) {
    assert.ok(
      run.history[i].bestFitness >= run.history[i - 1].bestFitness - 1e-6,
      `Elitism regression at gen ${i}: ${run.history[i].bestFitness} < ${run.history[i - 1].bestFitness}`
    );
  }
});

// ─── 3. Exact 8-Ray Lidar Geometry & Physics Environments ───

test('12 Exact ray-segment intersection computes accurate hits and respects maxDist', () => {
  // Ray along +X from (0, 0) hitting vertical wall at x = 50
  const hit = raySegmentIntersection(0, 0, 1, 0, 50, -20, 50, 20, 100);
  assert.ok(Math.abs(hit - 50) < 1e-9);

  // Miss when segment is outside ray line
  const miss = raySegmentIntersection(0, 0, 1, 0, 50, 10, 50, 40, 100);
  assert.equal(miss, Infinity);

  // Clamped when beyond maxDist
  const tooFar = raySegmentIntersection(0, 0, 1, 0, 150, -20, 150, 20, 100);
  assert.equal(tooFar, Infinity);
});

test('13 Exact ray-circle intersection handles direct hit, interior origin, and miss', () => {
  // Circle at (60, 0) radius 10 => hit at x = 50
  const hit = rayCircleIntersection(0, 0, 1, 0, 60, 0, 10, LIDAR_RANGE);
  assert.ok(Math.abs(hit - 50) < 1e-9);

  // Origin inside circle => distance 0
  const inside = rayCircleIntersection(62, 2, 1, 0, 60, 0, 10, LIDAR_RANGE);
  assert.equal(inside, 0);

  // Ray misses circle above
  const miss = rayCircleIntersection(0, 25, 1, 0, 60, 0, 10, LIDAR_RANGE);
  assert.equal(miss, Infinity);
});

test('14 All 3 environments initialize and step 8-ray Lidar cleanly with zero NaNs', () => {
  for (const envId of Object.keys(ENVIRONMENTS)) {
    const nets = [new NeuralNetwork({ seed: 10 }), new NeuralNetwork({ seed: 20 })];
    const sim = new ArenaSimulation({ envId, networks: nets, seed: 42, shieldEnabled: true });
    for (let s = 0; s < 30; s++) {
      sim.step(0.04, { recordTrails: true, detailedAgentIndex: 0 });
    }
    const a0 = sim.agents[0];
    assert.equal(a0.lastRays.length, 8);
    assert.ok(Number.isFinite(a0.x) && Number.isFinite(a0.y) && Number.isFinite(a0.fitness));
    assert.ok(a0.trail.length > 0);
    assert.ok(a0.lastActivations && a0.lastActivations.length === 4);
  }
});

test('15 God-Mode API dynamically paints hazards, spawns SOS targets, and clears custom entities', () => {
  const sim = new ArenaSimulation({
    envId: 'wildfire',
    networks: [new NeuralNetwork({ seed: 1 })],
    seed: 10
  });
  sim.addHazard(400, 240, 28);
  sim.addTarget(300, 180);
  assert.equal(sim.customHazards.length, 1);
  assert.equal(sim.customTargets.length, 1);
  sim.step(0.04);
  const activeTarget = sim.getActiveTarget(sim.agents[0]);
  assert.equal(activeTarget.isCustom, true);
  sim.clearCustomEntities();
  assert.equal(sim.customHazards.length, 0);
  assert.equal(sim.customTargets.length, 0);
});

test('16 Human Override routes manual WASD controls exclusively to the overridden agent', () => {
  const sim = new ArenaSimulation({
    envId: 'wildfire',
    networks: [new NeuralNetwork({ seed: 1 }), new NeuralNetwork({ seed: 2 })],
    shieldEnabled: false
  });
  sim.agents[0].humanControlled = true;
  sim.agents[0].humanInput = { steer: 0.75, thrust: 1.0, pulse: 0 };
  sim.step(0.04);
  assert.equal(sim.agents[0].lastRawAction.steer, 0.75);
  assert.equal(sim.agents[0].lastRawAction.thrust, 1.0);
  assert.equal(sim.agents[1].humanControlled, false);
});

// ─── 4. Real Multi-Generation Learning Proof (All 3 Environments) ───

test('17 Real Learning Proof — Wildfire: Gen 10+ best fitness strictly beats Gen 0', () => {
  const run = trainGenerations('wildfire', {
    generations: 12,
    populationSize: 20,
    evalSteps: 200,
    seed: 2026
  });
  assert.ok(
    run.bestEverFitness > run.initialRecord.bestFitness + 15,
    `Wildfire failed to learn: Gen0=${run.initialRecord.bestFitness}, Final=${run.bestEverFitness}`
  );
});

test('18 Real Learning Proof — Warehouse: Gen 10+ best fitness strictly beats Gen 0', () => {
  const run = trainGenerations('warehouse', {
    generations: 12,
    populationSize: 20,
    evalSteps: 200,
    seed: 3037
  });
  assert.ok(
    run.bestEverFitness > run.initialRecord.bestFitness + 15,
    `Warehouse failed to learn: Gen0=${run.initialRecord.bestFitness}, Final=${run.bestEverFitness}`
  );
});

test('19 Real Learning Proof — Smart Traffic: Gen 10+ best fitness strictly beats Gen 0', () => {
  const run = trainGenerations('traffic', {
    generations: 12,
    populationSize: 20,
    evalSteps: 200,
    seed: 4049
  });
  assert.ok(
    run.bestEverFitness > run.initialRecord.bestFitness + 25,
    `Traffic failed to learn: Gen0=${run.initialRecord.bestFitness}, Final=${run.bestEverFitness}`
  );
});

// ─── 5. Pre-Evolved Champions Verification ───

test('20 Pre-evolved Wildfire champion outperforms random Gen-0 swarm', () => {
  const champ = loadChampionNetwork('wildfire');
  const rng = createRng(9001);
  const randSwarm = Array.from({ length: 8 }, () => new NeuralNetwork({ rng }));
  const champSwarm = Array.from({ length: 8 }, () => champ.clone());

  const rEval = evaluatePopulation(randSwarm, 'wildfire', { steps: 250, seed: 2081, spreadSpawns: true });
  const cEval = evaluatePopulation(champSwarm, 'wildfire', { steps: 250, seed: 2081, spreadSpawns: true });
  const rMean = rEval.metrics.reduce((s, m) => s + m.fitness, 0) / rEval.metrics.length;
  const cMean = cEval.metrics.reduce((s, m) => s + m.fitness, 0) / cEval.metrics.length;
  assert.ok(cMean > rMean + 100, `Wildfire champ (${cMean}) should beat random (${rMean})`);
});

test('21 Pre-evolved Warehouse champion outperforms random Gen-0 swarm', () => {
  const champ = loadChampionNetwork('warehouse');
  const rng = createRng(9002);
  const randSwarm = Array.from({ length: 8 }, () => new NeuralNetwork({ rng }));
  const champSwarm = Array.from({ length: 8 }, () => champ.clone());

  const rEval = evaluatePopulation(randSwarm, 'warehouse', { steps: 250, seed: 3092, spreadSpawns: true });
  const cEval = evaluatePopulation(champSwarm, 'warehouse', { steps: 250, seed: 3092, spreadSpawns: true });
  const rMean = rEval.metrics.reduce((s, m) => s + m.fitness, 0) / rEval.metrics.length;
  const cMean = cEval.metrics.reduce((s, m) => s + m.fitness, 0) / cEval.metrics.length;
  assert.ok(cMean > rMean + 100, `Warehouse champ (${cMean}) should beat random (${rMean})`);
});

test('22 Pre-evolved Traffic champion outperforms random Gen-0 swarm', () => {
  const champ = loadChampionNetwork('traffic');
  const rng = createRng(9003);
  const randSwarm = Array.from({ length: 8 }, () => new NeuralNetwork({ rng }));
  const champSwarm = Array.from({ length: 8 }, () => champ.clone());

  const rEval = evaluatePopulation(randSwarm, 'traffic', { steps: 250, seed: 4104, spreadSpawns: true });
  const cEval = evaluatePopulation(champSwarm, 'traffic', { steps: 250, seed: 4104, spreadSpawns: true });
  const rMean = rEval.metrics.reduce((s, m) => s + m.fitness, 0) / rEval.metrics.length;
  const cMean = cEval.metrics.reduce((s, m) => s + m.fitness, 0) / cEval.metrics.length;
  assert.ok(cMean > rMean + 200, `Traffic champ (${cMean}) should beat random (${rMean})`);
  assert.ok(cEval.totalTasksCompleted > rEval.totalTasksCompleted);
});

test('23 PRE_EVOLVED_CHAMPIONS metadata contains real non-empty histories for all 3 envs', () => {
  for (const envId of ['wildfire', 'warehouse', 'traffic']) {
    const entry = PRE_EVOLVED_CHAMPIONS[envId];
    assert.ok(entry);
    assert.ok(entry.history.length >= 20);
    assert.ok(entry.championFitness > entry.gen0BestFitness);
    assert.equal(entry.genome.genome.length, 329);
  }
});

// ─── 6. Control-Barrier Function (CBF) Safety Shield ───

test('24 CBF Safety Shield enforces WALL_CBF barrier when approaching structural wall', () => {
  assert.equal(SAFETY_INVARIANTS.length, 4);
  const ctx = {
    rays: [
      { normDist: 0.86, hitType: 'wall' },
      { normDist: 0.72, hitType: 'wall' },
      { normDist: 0.65, hitType: 'wall' },
      { normDist: 0, hitType: 'none' },
      { normDist: 0.1, hitType: 'none' },
      { normDist: 0, hitType: 'none' },
      { normDist: 0.1, hitType: 'none' },
      { normDist: 0.2, hitType: 'none' }
    ],
    hazardProximity: 0,
    nearestHazardRelAngle: 0,
    emergencyProximity: 0
  };
  const res = evaluateSafetyShield({ steer: 0.0, thrust: 1.0, pulse: 0 }, ctx, true);
  assert.equal(res.intervened, true);
  assert.ok(res.reasons.includes('WALL_CBF'));
  assert.ok(res.safeAction.thrust < 0.2, `Expected dampened thrust, got ${res.safeAction.thrust}`);
  assert.ok(res.safeAction.steer < -0.4, `Expected left turn away from right wall, got ${res.safeAction.steer}`);
});

test('25 CBF Safety Shield enforces HAZARD_BARRIER repulsion before thermal breach', () => {
  const ctx = {
    rays: Array.from({ length: 8 }, (_, i) => ({
      normDist: i === 0 ? 0.75 : 0.1,
      hitType: i === 0 ? 'hazard' : 'none'
    })),
    hazardProximity: 0.78,
    nearestHazardRelAngle: 0.15,
    emergencyProximity: 0
  };
  const res = evaluateSafetyShield({ steer: 0.1, thrust: 0.9, pulse: 0 }, ctx, true);
  assert.equal(res.intervened, true);
  assert.ok(res.reasons.includes('HAZARD_BARRIER'));
  assert.ok(res.safeAction.thrust <= 0, `Expected brake/reverse before fire, got ${res.safeAction.thrust}`);
});

test('26 CBF Safety Shield engages full in-lane hold-brake on EMERGENCY_YIELD', () => {
  const ctx = {
    rays: Array.from({ length: 8 }, () => ({ normDist: 0.1, hitType: 'none' })),
    hazardProximity: 0,
    nearestHazardRelAngle: 0,
    emergencyProximity: 0.68
  };
  const res = evaluateSafetyShield({ steer: 0.4, thrust: 0.95, pulse: 0 }, ctx, true);
  assert.equal(res.intervened, true);
  assert.ok(res.reasons.includes('EMERGENCY_YIELD'));
  assert.equal(res.safeAction.thrust, 0);
  assert.equal(res.safeAction.steer, 0);
  assert.equal(res.safeAction.pulse, 1.0);
});

test('27 CBF Safety Shield sanitizes NaN and out-of-range actuation via BOUNDED_ACTUATION', () => {
  const ctx = { rays: [], hazardProximity: 0, emergencyProximity: 0 };
  const res = evaluateSafetyShield({ steer: NaN, thrust: 42, pulse: -99 }, ctx, true);
  assert.ok(res.reasons.includes('BOUNDED_ACTUATION'));
  assert.ok(Number.isFinite(res.safeAction.steer));
  assert.ok(res.safeAction.thrust >= -1 && res.safeAction.thrust <= 1);
  assert.ok(res.safeAction.pulse >= -1 && res.safeAction.pulse <= 1);
});

test('28 Safety Stress Test strictly reduces violations on Wildfire (shielded <= unshielded)', () => {
  const swarm = Array.from({ length: 8 }, () => loadChampionNetwork('wildfire'));
  const comp = runSafetyStressComparison('wildfire', swarm, { steps: 200, seed: 501, stressMode: true });
  assert.ok(comp.shielded.violations <= comp.unshielded.violations);
  assert.ok(comp.violationReductionPct >= 50, `Expected >=50% reduction, got ${comp.violationReductionPct}%`);
});

test('29 Safety Stress Test strictly reduces violations on Warehouse (shielded <= unshielded)', () => {
  const swarm = Array.from({ length: 8 }, () => loadChampionNetwork('warehouse'));
  const comp = runSafetyStressComparison('warehouse', swarm, { steps: 200, seed: 502, stressMode: true });
  assert.ok(comp.shielded.violations <= comp.unshielded.violations);
  assert.ok(comp.violationReductionPct >= 50, `Expected >=50% reduction, got ${comp.violationReductionPct}%`);
});

test('30 Safety Stress Test strictly reduces violations on Traffic (shielded <= unshielded)', () => {
  const swarm = Array.from({ length: 8 }, () => loadChampionNetwork('traffic'));
  const comp = runSafetyStressComparison('traffic', swarm, { steps: 200, seed: 503, stressMode: true });
  assert.ok(comp.shielded.violations <= comp.unshielded.violations);
  assert.ok(comp.violationReductionPct >= 40, `Expected >=40% reduction, got ${comp.violationReductionPct}%`);
});

// ─── 7. Explainable AI (XAI) Saliency & Counterfactual Probing ───

test('31 XAI perturbation saliency returns 12 finite scores summing to 1.0 with ranked top drivers', () => {
  const net = loadChampionNetwork('wildfire');
  const probe = [0.65, 0.35, 0.1, 0, 0, 0, 0.12, 0.48, 0.6, 0.8, 0.45, 0.72];
  const xai = computeInputSaliency(net, probe);
  assert.equal(xai.attributions.length, 12);
  assert.equal(xai.ranked.length, 12);
  assert.equal(xai.topDrivers.length, 3);

  let sumNorm = 0;
  for (const attr of xai.attributions) {
    assert.ok(Number.isFinite(attr.normalized) && attr.normalized >= 0);
    sumNorm += attr.normalized;
  }
  assert.ok(Math.abs(sumNorm - 1.0) < 1e-6, `Expected normalized sum 1.0, got ${sumNorm}`);
  assert.ok(xai.ranked[0].normalized >= xai.ranked[11].normalized);
  assert.ok(xai.explanation.length > 25);
});

test('32 XAI counterfactual probing alters neural outputs and previews Safety Shield intervention', () => {
  const net = loadChampionNetwork('wildfire');
  const safeBase = [0.05, 0.05, 0, 0, 0, 0, 0.05, 0.05, 0.2, 0.98, 0.4, 0.05];
  const cf = evaluateCounterfactual(net, safeBase, { 0: 0.92, 8: -0.85, 11: 0.88 }, true);

  const deltaMag = Math.abs(cf.delta.steer) + Math.abs(cf.delta.thrust) + Math.abs(cf.delta.pulse);
  assert.ok(deltaMag > 0.01, `Counterfactual perturbation must alter outputs (deltaMag=${deltaMag})`);
  assert.equal(cf.counterfactualShield.intervened, true);
  assert.ok(cf.counterfactualShield.reasons.length > 0);
});

// ─── 8. CLI Benchmark Verification ───

test('33 CLI executes cleanly with --env wildfire --gens 5 --json and outputs valid metrics', () => {
  const out = execFileSync(
    process.execPath,
    [path.join(ROOT, 'src/cli.js'), '--env', 'wildfire', '--gens', '5', '--pop', '16', '--json'],
    { encoding: 'utf8' }
  );
  const parsed = JSON.parse(out);
  assert.equal(parsed.tool, 'evoarena-ai');
  assert.equal(parsed.envId, 'wildfire');
  assert.equal(parsed.generations, 5);
  assert.equal(parsed.history.length, 5);
  assert.ok(parsed.progression.finalBestFitness >= parsed.progression.gen0BestFitness);
  assert.ok(parsed.safetyAudit.shieldedViolations <= parsed.safetyAudit.unshieldedViolations);
  assert.equal(parsed.xaiTopDrivers.length, 3);
});

test('34 CLI --help exits cleanly with usage instructions', () => {
  const out = execFileSync(process.execPath, [path.join(ROOT, 'src/cli.js'), '--help'], {
    encoding: 'utf8'
  });
  assert.ok(out.includes('EvoArena AI CLI'));
  assert.ok(out.includes('--all'));
});

// ─── 9. Zero-Dependency & Static UI Hygiene ───

test('35 package.json enforces zero runtime dependencies and ES modules', () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(ROOT, 'package.json'), 'utf8'));
  assert.equal(pkg.type, 'module');
  assert.equal(pkg.dependencies, undefined);
  assert.equal(pkg.devDependencies, undefined);
});

test('36 index.html has zero external CDNs and exposes all 4 hash routes (#arena, #brain, #analytics, #safety)', () => {
  const html = fs.readFileSync(path.join(ROOT, 'index.html'), 'utf8');
  assert.ok(!/https?:\/\/(cdn\.|unpkg\.|fonts\.googleapis|cdnjs\.)/i.test(html), 'Found forbidden external CDN');
  for (const hash of ['#arena', '#brain', '#analytics', '#safety']) {
    assert.ok(html.includes(`href="${hash}"`), `Missing nav hash route ${hash}`);
  }
  for (const id of ['view-arena', 'view-brain', 'view-analytics', 'view-safety']) {
    assert.ok(html.includes(`id="${id}"`), `Missing view panel ${id}`);
  }
});

test('37 styles.css enforces strict [hidden] { display: none !important; } rule', () => {
  const css = fs.readFileSync(path.join(ROOT, 'styles.css'), 'utf8');
  assert.ok(/\[hidden\]\s*\{[^}]*display\s*:\s*none\s*!important/i.test(css));
});

test('38 All core source modules exist at clean zero-build root layout for GitHub Pages', () => {
  const required = [
    'index.html',
    'styles.css',
    'package.json',
    'src/app.js',
    'src/cli.js',
    'src/ml/network.js',
    'src/ml/evolution.js',
    'src/ml/xai.js',
    'src/sim/environment.js',
    'src/sim/safety.js',
    'src/data/champions.js',
    'src/ui/charts.js'
  ];
  for (const rel of required) {
    assert.ok(fs.existsSync(path.join(ROOT, rel)), `Missing required file: ${rel}`);
  }
});
