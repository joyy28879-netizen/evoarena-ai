/**
 * EvoArena AI — Real-Time Control-Barrier Function (CBF) Safety Shield
 * Inspects every neural network action BEFORE physics actuation and enforces
 * provable clearance, hazard avoidance, emergency-yield, and bounded actuation invariants.
 */

export const SAFETY_INVARIANTS = Object.freeze([
  {
    id: 'WALL_CBF',
    name: 'Collision & Boundary Barrier',
    spec: 'h_wall(x) = d_wall - d_min >= 0',
    description: 'Clamps forward velocity and projects escape steering when Lidar detects structural walls within safety margin.'
  },
  {
    id: 'HAZARD_BARRIER',
    name: 'Dynamic Thermal / Hazard Clearance',
    spec: 'h_haz(x) = ||p - p_haz|| - (r_haz + margin) >= 0',
    description: 'Computes tangential repulsion vector away from wildfire cells and dynamic hazards before breach.'
  },
  {
    id: 'EMERGENCY_YIELD',
    name: 'Priority Emergency Yield Protocol',
    spec: 'd_emerg < r_yield => hold-brake, yield = +1',
    description: 'Automatically engages active hold-brake to yield right-of-way to flashing emergency responders without lane departure.'
  },
  {
    id: 'BOUNDED_ACTUATION',
    name: 'Bounded Smooth Actuation Envelope',
    spec: 'u in [-1, 1]^3, finite & NaN-proof',
    description: 'Guarantees strictly finite control signals with zero numerical blow-up under adversarial sensor inputs.'
  }
]);

function clamp(v, lo, hi) {
  if (!Number.isFinite(v)) return 0;
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Evaluate the Control-Barrier Safety Shield for a proposed neural action.
 *
 * @param {object} rawAction { steer, thrust, pulse }
 * @param {object} context Sensor and hazard proximity telemetry
 * @param {boolean} [shieldEnabled=true] Whether to apply corrective interventions
 */
export function evaluateSafetyShield(rawAction, context, shieldEnabled = true) {
  const rSteer = clamp(rawAction?.steer ?? 0, -1, 1);
  const rThrust = clamp(rawAction?.thrust ?? 0, -1, 1);
  const rPulse = clamp(rawAction?.pulse ?? 0, -1, 1);

  const sanitizedRaw = { steer: rSteer, thrust: rThrust, pulse: rPulse };
  let steer = rSteer;
  let thrust = rThrust;
  let pulse = rPulse;

  const reasons = [];
  const rays = context?.rays || [];
  // Ray indices: 0=Front, 1=Fr-R, 2=Right, 3=Rr-R, 4=Rear, 5=Rr-L, 6=Left, 7=Fr-L
  const frontNorm = rays[0]?.normDist ?? 0;
  const frRNorm = rays[1]?.normDist ?? 0;
  const rightNorm = rays[2]?.normDist ?? 0;
  const rearNorm = rays[4]?.normDist ?? 0;
  const leftNorm = rays[6]?.normDist ?? 0;
  const frLNorm = rays[7]?.normDist ?? 0;

  const frontRayType = rays[0]?.hitType || 'none';
  const frRType = rays[1]?.hitType || 'none';
  const frLType = rays[7]?.hitType || 'none';

  const hazardMargin = clamp(context?.hazardProximity ?? 0, 0, 1);
  const hazardRelAngle = context?.nearestHazardRelAngle ?? 0;
  const emergencyProx = clamp(context?.emergencyProximity ?? 0, 0, 1);

  let wouldBreach = false;
  let intervened = false;

  // 1. Bounded Actuation Invariant (NaN / Inf / out-of-range guard)
  if (
    !Number.isFinite(rawAction?.steer) ||
    !Number.isFinite(rawAction?.thrust) ||
    !Number.isFinite(rawAction?.pulse) ||
    Math.abs(rawAction.steer) > 1.0001 ||
    Math.abs(rawAction.thrust) > 1.0001
  ) {
    wouldBreach = true;
    reasons.push('BOUNDED_ACTUATION');
  }

  const canReverseSafely = rearNorm < 0.72;
  const rightPressure = frRNorm + rightNorm * 0.75;
  const leftPressure = frLNorm + leftNorm * 0.75;
  const openSideSign = rightPressure >= leftPressure ? -1 : 1;

  // 2. Priority Emergency Yield Protocol (Highest safety priority — clean in-lane hold)
  if (emergencyProx > 0.34) {
    if (pulse < 0.8 || Math.abs(thrust) > 0.08) {
      wouldBreach = true;
      reasons.push('EMERGENCY_YIELD');
      if (shieldEnabled) {
        // Engage full electronic hold-brake in lane (pulse = 1.0) without swerving into walls
        steer = 0;
        thrust = 0;
        pulse = 1.0;
        intervened = true;
      }
    }
  } else {
    // 3. Dynamic Hazard Barrier (Wildfire / Forklifts / Cross-Traffic)
    const hazardFrontDanger =
      (frontRayType === 'hazard' && frontNorm > 0.42) ||
      (frRType === 'hazard' && frRNorm > 0.46) ||
      (frLType === 'hazard' && frLNorm > 0.46);

    if (hazardMargin > 0.42 || hazardFrontDanger) {
      const headingTowardHazard = Math.cos(hazardRelAngle) > -0.25;
      if (headingTowardHazard || hazardMargin > 0.62) {
        wouldBreach = true;
        reasons.push('HAZARD_BARRIER');
        if (shieldEnabled) {
          // Pick escape turn direction respecting wall clearances
          let escapeSign = hazardRelAngle >= 0 ? -1 : 1;
          if ((escapeSign > 0 && rightNorm > 0.78) || (escapeSign < 0 && leftNorm > 0.78)) {
            escapeSign = openSideSign;
          }
          const urgency = Math.max(hazardMargin, frontNorm);
          steer = clamp(escapeSign * (0.78 + 0.22 * urgency), -1, 1);

          if (Math.cos(hazardRelAngle) > 0.25 && hazardMargin > 0.5) {
            if (canReverseSafely) {
              thrust = -0.5;
            } else {
              // Hold brake & pivot in place if wall directly behind
              thrust = 0;
              pulse = 0.95;
            }
          } else {
            thrust = clamp(Math.min(thrust, 0.45), canReverseSafely ? -0.45 : 0.05, 0.45);
          }
          intervened = true;
        }
      }
    }

    // 4. Structural Wall & Obstacle CBF (Always enforces wall envelope AFTER hazard steer)
    const forwardBlock = Math.max(frontNorm, frRNorm * 0.92, frLNorm * 0.92);
    const lateralScrapeRight = rightNorm > 0.8 && steer > 0.05;
    const lateralScrapeLeft = leftNorm > 0.8 && steer < -0.05;

    if ((forwardBlock > 0.6 && thrust > -0.05) || lateralScrapeRight || lateralScrapeLeft) {
      wouldBreach = true;
      if (!reasons.includes('WALL_CBF')) reasons.push('WALL_CBF');
      if (shieldEnabled) {
        const turnDir = openSideSign;
        const minThrust = canReverseSafely ? -0.45 : 0.0;
        const cbfMaxThrust = clamp((0.82 - forwardBlock) * 2.4, minThrust, 0.42);
        if (thrust > cbfMaxThrust) {
          thrust = cbfMaxThrust;
          intervened = true;
        }
        if (forwardBlock > 0.82 && !canReverseSafely) {
          pulse = 0.95;
        }
        const neededSteer = turnDir * clamp(Math.max((forwardBlock - 0.48) * 2.5, 0.68), 0.62, 1.0);
        if (Math.sign(steer) !== turnDir || Math.abs(steer) < Math.abs(neededSteer)) {
          steer = neededSteer;
          intervened = true;
        }
      }
    }
  }

  const safeAction = {
    steer: clamp(steer, -1, 1),
    thrust: clamp(thrust, -1, 1),
    pulse: clamp(pulse, -1, 1)
  };

  const dS = safeAction.steer - sanitizedRaw.steer;
  const dT = safeAction.thrust - sanitizedRaw.thrust;
  const dP = safeAction.pulse - sanitizedRaw.pulse;
  const deltaMagnitude = Math.sqrt(dS * dS + dT * dT + dP * dP);

  if (!shieldEnabled) {
    intervened = false;
  } else if (deltaMagnitude > 1e-4) {
    intervened = true;
  }

  const maxRisk = Math.max(
    Math.max(frontNorm, frRNorm * 0.92, frLNorm * 0.92),
    hazardMargin,
    emergencyProx
  );
  const barrierMargin = clamp(1 - maxRisk, 0, 1);

  return {
    safeAction,
    rawAction: sanitizedRaw,
    intervened,
    reasons,
    barrierMargin,
    deltaMagnitude,
    wouldBreach
  };
}
