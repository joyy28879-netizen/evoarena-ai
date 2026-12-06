#!/usr/bin/env node
/**
 * EvoArena AI — Zero-Dependency Neuroevolution & Responsible AI Benchmark CLI
 *
 * Usage:
 *   node src/cli.js --env wildfire --gens 12 --json
 *   node src/cli.js --all --gens 12 --json
 *   node src/cli.js --env traffic --gens 10 --pop 24 --seed 2026
 */

import { trainGenerations } from './ml/evolution.js';
import { ENVIRONMENTS, runSafetyStressComparison } from './sim/environment.js';
import { computeInputSaliency } from './ml/xai.js';

export function parseCliArgs(argv) {
  const opts = {
    env: 'wildfire',
    all: false,
    gens: 12,
    pop: 24,
    seed: 2026,
    steps: 220,
    json: false,
    help: false
  };

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '--help' || arg === '-h') opts.help = true;
    else if (arg === '--json') opts.json = true;
    else if (arg === '--all') opts.all = true;
    else if (arg === '--env' && argv[i + 1]) opts.env = argv[++i];
    else if (arg === '--gens' && argv[i + 1]) opts.gens = Math.max(1, Math.min(100, parseInt(argv[++i], 10) || 12));
    else if (arg === '--pop' && argv[i + 1]) opts.pop = Math.max(8, Math.min(64, parseInt(argv[++i], 10) || 24));
    else if (arg === '--seed' && argv[i + 1]) opts.seed = parseInt(argv[++i], 10) || 2026;
    else if (arg === '--steps' && argv[i + 1]) opts.steps = Math.max(60, Math.min(500, parseInt(argv[++i], 10) || 220));
  }
  return opts;
}

export function runBenchmarkForEnv(envId, opts) {
  if (!ENVIRONMENTS[envId]) {
    throw new Error(`Invalid environment "${envId}". Valid values: ${Object.keys(ENVIRONMENTS).join(', ')}`);
  }

  const run = trainGenerations(envId, {
    generations: opts.gens,
    populationSize: opts.pop,
    seed: opts.seed,
    evalSteps: opts.steps
  });

  // Stress test evolved champion swarm (8 clones) with Unshielded vs Shielded comparison
  const swarm = Array.from({ length: 8 }, () => run.champion.clone());
  const safetyAudit = runSafetyStressComparison(envId, swarm, {
    steps: opts.steps,
    seed: opts.seed + 77,
    stressMode: true
  });

  // Sample XAI saliency on a realistic active hazard encounter vector
  const probeInputs = new Float64Array([0.62, 0.45, 0.12, 0.0, 0.0, 0.0, 0.18, 0.35, 0.55, 0.83, 0.48, 0.68]);
  const xai = computeInputSaliency(run.champion, probeInputs);

  const gen0 = run.initialRecord;
  const genEnd = run.latestRecord;

  return {
    envId,
    environmentName: ENVIRONMENTS[envId].name,
    seed: opts.seed,
    populationSize: opts.pop,
    generations: opts.gens,
    elapsedMs: run.elapsedMs,
    progression: {
      gen0BestFitness: gen0.bestFitness,
      gen0MeanFitness: gen0.meanFitness,
      finalBestFitness: run.bestEverFitness,
      finalMeanFitness: genEnd.meanFitness,
      fitnessGain: Number((run.bestEverFitness - gen0.bestFitness).toFixed(2)),
      gen0Tasks: gen0.bestTasksCompleted,
      finalTasks: genEnd.bestTasksCompleted,
      finalDiversity: genEnd.diversity,
      finalSpeciesCount: genEnd.speciesCount
    },
    safetyAudit: {
      stressMode: true,
      unshieldedViolations: safetyAudit.unshielded.violations,
      shieldedViolations: safetyAudit.shielded.violations,
      shieldInterventions: safetyAudit.shielded.interventions,
      violationReductionPct: safetyAudit.violationReductionPct,
      unshieldedSurvivalRate: safetyAudit.unshielded.survivalRate,
      shieldedSurvivalRate: safetyAudit.shielded.survivalRate
    },
    xaiTopDrivers: xai.topDrivers.map((d) => ({
      sensor: d.name,
      attributionPct: d.percent,
      dominantOutput: d.dominantOutput
    })),
    history: run.history
  };
}

function formatTable(reportList) {
  const lines = [];
  lines.push('================================================================================');
  lines.push('  EvoArena AI — Neuroevolution & Control-Barrier Safety Shield Benchmark CLI');
  lines.push('================================================================================');
  for (const r of reportList) {
    lines.push(`\n[${r.envId.toUpperCase()}] ${r.environmentName}`);
    lines.push(`  Config     : pop=${r.populationSize} | gens=${r.generations} | seed=${r.seed} | elapsed=${r.elapsedMs}ms`);
    lines.push(
      `  Fitness    : Gen 0 Best=${r.progression.gen0BestFitness} -> Gen ${r.generations - 1} Best=${r.progression.finalBestFitness} (Gain: +${r.progression.fitnessGain})`
    );
    lines.push(
      `  Population : Mean=${r.progression.gen0MeanFitness} -> ${r.progression.finalMeanFitness} | Diversity=${r.progression.finalDiversity} | Species=${r.progression.finalSpeciesCount}`
    );
    lines.push(
      `  Safety CBF : Unshielded Viol=${r.safetyAudit.unshieldedViolations} -> Shielded Viol=${r.safetyAudit.shieldedViolations} (-${r.safetyAudit.violationReductionPct}%, ${r.safetyAudit.shieldInterventions} interventions)`
    );
    const drivers = r.xaiTopDrivers.map((d) => `${d.sensor} (${d.attributionPct}%)`).join(', ');
    lines.push(`  XAI Drivers: ${drivers}`);
  }
  lines.push('================================================================================');
  return lines.join('\n');
}

function main() {
  const opts = parseCliArgs(process.argv.slice(2));
  if (opts.help) {
    console.log(
      [
        'EvoArena AI CLI — Deterministic Neuroevolution & Responsible AI Benchmark',
        '',
        'Usage:',
        '  node src/cli.js --env <wildfire|warehouse|traffic> [--gens 12] [--pop 24] [--seed 2026] [--json]',
        '  node src/cli.js --all [--gens 12] [--pop 24] [--json]'
      ].join('\n')
    );
    return;
  }

  const envIds = opts.all ? Object.keys(ENVIRONMENTS) : [opts.env];
  const reports = envIds.map((id, idx) =>
    runBenchmarkForEnv(id, { ...opts, seed: opts.seed + idx * 101 })
  );

  if (opts.json) {
    const payload = opts.all
      ? { tool: 'evoarena-ai', version: '1.0.0', environments: reports }
      : { tool: 'evoarena-ai', version: '1.0.0', ...reports[0] };
    console.log(JSON.stringify(payload, null, 2));
  } else {
    console.log(formatTable(reports));
  }
}

// Run when invoked directly
if (process.argv[1] && process.argv[1].endsWith('cli.js')) {
  main();
}
