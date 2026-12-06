/**
 * EvoArena AI — Explainable AI (XAI) Attribution & Counterfactual Engine
 * Computes exact perturbation-based sensitivity saliency across all 12 sensor inputs
 * and supports interactive counterfactual "What-If" probing with Safety Shield preview.
 */

import { INPUT_LABELS, OUTPUT_LABELS } from './network.js';
import { evaluateSafetyShield } from '../sim/safety.js';

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Compute perturbation-based input saliency across all 12 sensor inputs.
 * Uses symmetric centered finite differences clamped to [-1, 1] so boundary
 * sensor inputs (0 or 1) still produce accurate attribution gradients.
 *
 * @param {import('./network.js').NeuralNetwork} network
 * @param {ArrayLike<number>} inputs
 * @param {number} [delta=0.18]
 */
export function computeInputSaliency(network, inputs, delta = 0.18) {
  const baseVec = Float64Array.from(inputs);
  const baseOut = network.forward(baseVec);
  const attributions = [];
  let totalScore = 0;

  for (let i = 0; i < baseVec.length; i++) {
    const orig = baseVec[i];
    const upVal = clamp(orig + delta, -1, 1);
    const downVal = clamp(orig - delta, -1, 1);
    const span = Math.max(1e-6, upVal - downVal);

    baseVec[i] = upVal;
    const outUp = network.forward(baseVec);

    baseVec[i] = downVal;
    const outDown = network.forward(baseVec);

    // Restore original value
    baseVec[i] = orig;

    const dSteer = (outUp[0] - outDown[0]) / span;
    const dThrust = (outUp[1] - outDown[1]) / span;
    const dPulse = (outUp[2] - outDown[2]) / span;

    // Combine sensitivity magnitude with active input magnitude (Input x Gradient inspired)
    const gradNorm = Math.sqrt(dSteer * dSteer + dThrust * dThrust + dPulse * dPulse);
    const salience = gradNorm * (0.35 + 0.65 * Math.abs(orig));
    totalScore += salience;

    const meta = INPUT_LABELS[i] || { index: i, name: `Input ${i}`, short: `In ${i}`, category: 'sensor' };
    attributions.push({
      index: i,
      name: meta.name,
      short: meta.short,
      category: meta.category,
      inputValue: Number(orig.toFixed(4)),
      rawSensitivity: Number(gradNorm.toFixed(4)),
      score: salience,
      normalized: 0,
      dSteer: Number(dSteer.toFixed(4)),
      dThrust: Number(dThrust.toFixed(4)),
      dPulse: Number(dPulse.toFixed(4)),
      dominantOutput:
        Math.abs(dSteer) >= Math.abs(dThrust) && Math.abs(dSteer) >= Math.abs(dPulse)
          ? OUTPUT_LABELS[0].short
          : Math.abs(dThrust) >= Math.abs(dPulse)
            ? OUTPUT_LABELS[1].short
            : OUTPUT_LABELS[2].short
    });
  }

  for (let i = 0; i < attributions.length; i++) {
    attributions[i].normalized = totalScore > 1e-9 ? attributions[i].score / totalScore : 1 / attributions.length;
    attributions[i].percent = Number((attributions[i].normalized * 100).toFixed(1));
  }

  const ranked = [...attributions].sort((a, b) => b.normalized - a.normalized);
  const top1 = ranked[0];
  const top2 = ranked[1];

  const steerWord =
    baseOut[0] > 0.18 ? 'turning right' : baseOut[0] < -0.18 ? 'turning left' : 'holding heading';
  const thrustWord =
    baseOut[1] > 0.2 ? 'accelerating' : baseOut[1] < -0.15 ? 'braking/reversing' : 'cruising';

  const explanation =
    top1 && top2
      ? `Agent is ${steerWord} (${baseOut[0].toFixed(2)}) and ${thrustWord} (${baseOut[1].toFixed(2)}), primarily driven by ${top1.name} (${top1.percent}%) and ${top2.name} (${top2.percent}%).`
      : 'Agent telemetry stabilized.';

  return {
    baseOutputs: {
      steer: Number(baseOut[0].toFixed(4)),
      thrust: Number(baseOut[1].toFixed(4)),
      pulse: Number(baseOut[2].toFixed(4))
    },
    attributions,
    ranked,
    topDrivers: ranked.slice(0, 3),
    explanation
  };
}

/**
 * Evaluate a counterfactual "What-If" perturbation on specific sensor channels,
 * returning neural output delta, hidden activations, and live Safety Shield projection.
 *
 * @param {import('./network.js').NeuralNetwork} network
 * @param {ArrayLike<number>} baseInputs
 * @param {Record<number, number>} overrides Map of inputIndex -> newValue in [-1, 1]
 * @param {boolean} [shieldEnabled=true]
 */
export function evaluateCounterfactual(network, baseInputs, overrides = {}, shieldEnabled = true) {
  const baselineVec = Float64Array.from(baseInputs);
  const cfVec = Float64Array.from(baseInputs);

  for (const [key, val] of Object.entries(overrides)) {
    const idx = Number(key);
    if (Number.isInteger(idx) && idx >= 0 && idx < cfVec.length && Number.isFinite(val)) {
      cfVec[idx] = clamp(val, -1, 1);
    }
  }

  const baseDetailed = network.forwardDetailed(baselineVec);
  const cfDetailed = network.forwardDetailed(cfVec);

  // Construct synthetic sensor context from counterfactual inputs for shield preview
  const makeContext = (vec) => ({
    rays: Array.from({ length: 8 }, (_, r) => ({
      index: r,
      normDist: clamp(vec[r], 0, 1),
      hitType: vec[r] > 0.58 && vec[11] > 0.5 ? 'hazard' : vec[r] > 0.5 ? 'wall' : 'none'
    })),
    hazardProximity: clamp(vec[11], 0, 1),
    nearestHazardRelAngle: vec[1] > vec[7] ? 0.45 : vec[7] > vec[1] ? -0.45 : 0.1,
    emergencyProximity: vec[11] > 0.78 ? clamp(vec[11], 0, 1) : 0,
    emergencyRelAngle: 0.2
  });

  const baseShield = evaluateSafetyShield(baseDetailed.action, makeContext(baselineVec), shieldEnabled);
  const cfShield = evaluateSafetyShield(cfDetailed.action, makeContext(cfVec), shieldEnabled);

  return {
    baselineInputs: Array.from(baselineVec),
    counterfactualInputs: Array.from(cfVec),
    baselineAction: baseDetailed.action,
    counterfactualAction: cfDetailed.action,
    delta: {
      steer: Number((cfDetailed.action.steer - baseDetailed.action.steer).toFixed(4)),
      thrust: Number((cfDetailed.action.thrust - baseDetailed.action.thrust).toFixed(4)),
      pulse: Number((cfDetailed.action.pulse - baseDetailed.action.pulse).toFixed(4))
    },
    baselineShield: baseShield,
    counterfactualShield: cfShield,
    layers: cfDetailed.layers
  };
}
