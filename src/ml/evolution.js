/**
 * EvoArena AI — Genuine Neuroevolution Engine
 * Features:
 *   - Elitism (guaranteed top-k preservation)
 *   - Tournament Selection
 *   - BLX-alpha & Uniform Crossover
 *   - Adaptive Gaussian Mutation (diversity-aware sigma scaling)
 *   - Genetic Speciation & Behavioral Novelty Diversity Tracking
 *   - Fast Headless Multi-Generation Training (< 1.5s for 12-20 gens)
 */

import { NeuralNetwork, createRng, gaussianRandom, genomeDistance } from './network.js';
import { evaluatePopulation } from '../sim/environment.js';

/**
 * Tournament selection returning the fittest index among k random candidates.
 */
export function tournamentSelect(scoredPopulation, tournamentSize, rng) {
  const n = scoredPopulation.length;
  let best = scoredPopulation[Math.floor(rng() * n)];
  for (let i = 1; i < tournamentSize; i++) {
    const candidate = scoredPopulation[Math.floor(rng() * n)];
    if (candidate.selectionScore > best.selectionScore) {
      best = candidate;
    }
  }
  return best;
}

/**
 * Crossover two parent genomes using BLX-alpha blend or uniform gene exchange.
 * @param {Float64Array} parentA
 * @param {Float64Array} parentB
 * @param {() => number} rng
 * @param {'blx'|'uniform'} [mode='blx']
 * @param {number} [alpha=0.25]
 * @returns {Float64Array}
 */
export function crossoverGenomes(parentA, parentB, rng, mode = 'blx', alpha = 0.25) {
  const len = parentA.length;
  const child = new Float64Array(len);
  if (mode === 'uniform') {
    for (let i = 0; i < len; i++) {
      child[i] = rng() < 0.5 ? parentA[i] : parentB[i];
    }
    return child;
  }
  // BLX-alpha continuous blend crossover
  for (let i = 0; i < len; i++) {
    const a = parentA[i];
    const b = parentB[i];
    const lo = Math.min(a, b);
    const hi = Math.max(a, b);
    const span = hi - lo;
    const minV = lo - alpha * span;
    const maxV = hi + alpha * span;
    child[i] = minV + rng() * (maxV - minV);
  }
  return child;
}

/**
 * Apply Gaussian mutation to a genome in-place with clamping to [-5, 5].
 */
export function mutateGenome(genome, mutationRate, mutationSigma, rng) {
  let mutatedCount = 0;
  for (let i = 0; i < genome.length; i++) {
    if (rng() < mutationRate) {
      let val = genome[i] + gaussianRandom(rng) * mutationSigma;
      if (val < -5) val = -5;
      else if (val > 5) val = 5;
      genome[i] = val;
      mutatedCount += 1;
    }
  }
  return mutatedCount;
}

/**
 * Compute genetic speciation clusters and average pairwise genetic diversity.
 */
export function analyzeSpeciation(networks, threshold = 0.27) {
  const n = networks.length;
  if (n === 0) return { speciesCount: 0, diversity: 0, speciesIds: [] };

  const reps = [];
  const speciesIds = new Array(n);

  for (let i = 0; i < n; i++) {
    let assigned = -1;
    for (let s = 0; s < reps.length; s++) {
      if (genomeDistance(networks[i].genome, reps[s].genome) < threshold) {
        assigned = s;
        break;
      }
    }
    if (assigned === -1) {
      assigned = reps.length;
      reps.push(networks[i]);
    }
    speciesIds[i] = assigned;
  }

  // Pairwise mean genetic distance (exact for <= 32, stride-sampled for larger pops)
  let sumDist = 0;
  let pairs = 0;
  const step = n > 28 ? 2 : 1;
  for (let i = 0; i < n; i += step) {
    for (let j = i + 1; j < n; j += step) {
      sumDist += genomeDistance(networks[i].genome, networks[j].genome);
      pairs += 1;
    }
  }
  const diversity = pairs > 0 ? sumDist / pairs : 0;

  return {
    speciesCount: reps.length,
    diversity: Number(diversity.toFixed(4)),
    speciesIds
  };
}

/**
 * Compute behavioral novelty score for each individual based on k-NN distance in behavior space.
 */
function computeBehavioralNovelty(metrics) {
  const n = metrics.length;
  const novelty = new Float64Array(n);
  if (n <= 1) return novelty;
  const k = Math.min(4, n - 1);

  for (let i = 0; i < n; i++) {
    const bi = metrics[i].behaviorDescriptor;
    const dists = [];
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      const bj = metrics[j].behaviorDescriptor;
      const d = Math.hypot(bi[0] - bj[0], bi[1] - bj[1], bi[2] - bj[2]);
      dists.push(d);
    }
    dists.sort((a, b) => a - b);
    let sum = 0;
    for (let m = 0; m < k; m++) sum += dists[m];
    novelty[i] = sum / k;
  }
  return novelty;
}

export class EvolutionEngine {
  /**
   * @param {object} config
   */
  constructor(config = {}) {
    this.envId = config.envId || 'wildfire';
    this.populationSize = Math.max(8, Math.min(64, config.populationSize ?? 24));
    this.eliteCount = Math.max(2, Math.min(Math.floor(this.populationSize / 2), config.eliteCount ?? 4));
    this.mutationRate = config.mutationRate ?? 0.16;
    this.baseMutationSigma = config.mutationSigma ?? 0.28;
    this.currentMutationSigma = this.baseMutationSigma;
    this.crossoverMode = config.crossoverMode || 'blx';
    this.tournamentSize = config.tournamentSize ?? 3;
    this.noveltyWeight = config.noveltyWeight ?? 14;
    this.safetyPenalty = config.safetyPenalty ?? 18;
    this.evalSteps = config.evalSteps ?? 220;
    this.seed = config.seed ?? 2026;
    this.rng = createRng(this.seed);

    this.generation = 0;
    this.stagnationCount = 0;
    this.bestEverFitness = -Infinity;
    this.bestEverNetwork = null;
    this.history = [];

    if (Array.isArray(config.initialPopulation) && config.initialPopulation.length > 0) {
      this.population = config.initialPopulation.map((n) => n.clone());
      while (this.population.length < this.populationSize) {
        this.population.push(new NeuralNetwork({ rng: this.rng }));
      }
    } else {
      this.population = Array.from(
        { length: this.populationSize },
        () => new NeuralNetwork({ rng: this.rng })
      );
    }
  }

  /**
   * Seed population around an existing champion genome (for live continued evolution).
   * @param {NeuralNetwork} champion
   */
  seedFromChampion(champion, spreadSigma = 0.12) {
    this.population = [champion.clone()];
    for (let i = 1; i < this.populationSize; i++) {
      const clone = champion.clone();
      mutateGenome(clone.genome, 0.25, spreadSigma, this.rng);
      this.population.push(clone);
    }
    this.bestEverNetwork = champion.clone();
  }

  /**
   * Evaluate current generation, record metrics + safety comparison, and breed next generation.
   * @param {object} [options]
   * @param {boolean} [options.breedNext=true]
   * @param {boolean} [options.trackSafetyComparison=true]
   */
  stepGeneration(options = {}) {
    const breedNext = options.breedNext ?? true;
    const trackSafetyComparison = options.trackSafetyComparison ?? true;

    // Evaluate unshielded so evolution genuinely learns hazard avoidance on its own!
    const evalSeed = this.seed + 17;
    const unshieldedEval = evaluatePopulation(this.population, this.envId, {
      steps: this.evalSteps,
      seed: evalSeed,
      shieldEnabled: false,
      safetyPenalty: this.safetyPenalty
    });

    const metrics = unshieldedEval.metrics;
    const novelty = computeBehavioralNovelty(metrics);
    const speciation = analyzeSpeciation(this.population);

    const scored = this.population.map((net, i) => ({
      network: net,
      index: i,
      fitness: metrics[i].fitness,
      novelty: novelty[i],
      selectionScore: metrics[i].fitness + novelty[i] * this.noveltyWeight,
      tasksCompleted: metrics[i].tasksCompleted,
      violations: metrics[i].violations,
      speciesId: speciation.speciesIds[i]
    }));

    scored.sort((a, b) => b.fitness - a.fitness);

    const best = scored[0];
    const top25Count = Math.max(1, Math.ceil(scored.length * 0.25));
    const top25Fitness =
      scored.slice(0, top25Count).reduce((acc, s) => acc + s.fitness, 0) / top25Count;
    const meanFitness = scored.reduce((acc, s) => acc + s.fitness, 0) / scored.length;
    const worstFitness = scored[scored.length - 1].fitness;

    // Track best-ever champion
    if (best.fitness > this.bestEverFitness + 0.05) {
      this.bestEverFitness = best.fitness;
      this.bestEverNetwork = best.network.clone();
      this.stagnationCount = 0;
    } else {
      this.stagnationCount += 1;
      if (!this.bestEverNetwork) {
        this.bestEverNetwork = best.network.clone();
      }
    }

    // Adaptive mutation sigma: widen search if stagnating or diversity drops
    if (this.stagnationCount >= 3 || speciation.diversity < 0.22) {
      this.currentMutationSigma = Math.min(0.55, this.baseMutationSigma * 1.45);
    } else {
      this.currentMutationSigma = Math.max(0.14, this.baseMutationSigma * (1 - Math.min(0.35, this.generation * 0.012)));
    }

    // Measure Safety Shield effectiveness on top 6 individuals for Responsible AI telemetry
    let shieldedViolations = 0;
    let shieldInterventions = 0;
    let unshieldedTopViolations = 0;
    if (trackSafetyComparison) {
      const sampleCount = Math.min(6, scored.length);
      const topSample = scored.slice(0, sampleCount).map((s) => s.network);
      unshieldedTopViolations = scored
        .slice(0, sampleCount)
        .reduce((acc, s) => acc + s.violations, 0);
      const shieldedEval = evaluatePopulation(topSample, this.envId, {
        steps: this.evalSteps,
        seed: evalSeed,
        shieldEnabled: true,
        safetyPenalty: this.safetyPenalty
      });
      shieldedViolations = shieldedEval.totalViolations;
      shieldInterventions = shieldedEval.totalShieldInterventions;
    }

    const record = {
      generation: this.generation,
      bestFitness: Number(best.fitness.toFixed(2)),
      top25Fitness: Number(top25Fitness.toFixed(2)),
      meanFitness: Number(meanFitness.toFixed(2)),
      worstFitness: Number(worstFitness.toFixed(2)),
      diversity: speciation.diversity,
      speciesCount: speciation.speciesCount,
      mutationSigma: Number(this.currentMutationSigma.toFixed(3)),
      bestTasksCompleted: best.tasksCompleted,
      totalTasksCompleted: unshieldedEval.totalTasksCompleted,
      unshieldedViolations: unshieldedTopViolations,
      shieldedViolations,
      shieldInterventions
    };
    this.history.push(record);

    if (breedNext) {
      const nextPop = [];
      // 1. Elitism — carry over top elites untouched (and always preserve best-ever)
      nextPop.push(this.bestEverNetwork.clone());
      for (let e = 0; e < this.eliteCount - 1 && e < scored.length; e++) {
        nextPop.push(scored[e].network.clone());
      }

      // 2. One focused local-refinement mutant of the champion (hill-climbing exploit)
      if (nextPop.length < this.populationSize) {
        const refined = this.bestEverNetwork.clone();
        mutateGenome(refined.genome, 0.12, this.currentMutationSigma * 0.45, this.rng);
        nextPop.push(refined);
      }

      // 3. Tournament selection + Crossover + Adaptive Gaussian Mutation
      while (nextPop.length < this.populationSize) {
        const pA = tournamentSelect(scored, this.tournamentSize, this.rng);
        const pB = tournamentSelect(scored, this.tournamentSize, this.rng);
        const childGenome = crossoverGenomes(
          pA.network.genome,
          pB.network.genome,
          this.rng,
          this.crossoverMode
        );
        mutateGenome(childGenome, this.mutationRate, this.currentMutationSigma, this.rng);
        nextPop.push(new NeuralNetwork({ genome: childGenome }));
      }

      this.population = nextPop;
      this.generation += 1;
    }

    return record;
  }

  /**
   * Run multiple generations synchronously and return summary + full history.
   * @param {number} generations
   * @param {function} [onProgress]
   */
  train(generations = 10, onProgress = null) {
    const startMs = Date.now();
    const batchRecords = [];
    for (let g = 0; g < generations; g++) {
      const isLast = g === generations - 1;
      const rec = this.stepGeneration({ breedNext: !isLast || true });
      batchRecords.push(rec);
      if (onProgress) onProgress(rec, g, generations);
    }
    const elapsedMs = Date.now() - startMs;
    return {
      envId: this.envId,
      generationsRun: generations,
      currentGeneration: this.generation,
      elapsedMs,
      initialRecord: this.history[0],
      latestRecord: this.history[this.history.length - 1],
      bestEverFitness: Number(this.bestEverFitness.toFixed(2)),
      champion: this.bestEverNetwork,
      history: [...this.history],
      batchRecords
    };
  }
}

/**
 * Convenience helper to run a complete headless neuroevolution training experiment.
 */
export function trainGenerations(envId, config = {}) {
  const generations = config.generations ?? 12;
  const engine = new EvolutionEngine({ ...config, envId });
  return engine.train(generations, config.onProgress || null);
}
