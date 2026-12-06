/**
 * EvoArena AI — Interactive Application Controller
 * Connects 60 FPS Multi-Agent Physics Arena, Neuroevolution Engine,
 * Control-Barrier Safety Shield, Live Neural Topology & XAI Counterfactuals,
 * Evolution Analytics Charts, and Safety Audit / Genome Export.
 */

import { NeuralNetwork, createRng } from './ml/network.js';
import { EvolutionEngine, mutateGenome } from './ml/evolution.js';
import { computeInputSaliency, evaluateCounterfactual } from './ml/xai.js';
import {
  ArenaSimulation,
  ENVIRONMENTS,
  ARENA_WIDTH,
  ARENA_HEIGHT,
  runSafetyStressComparison
} from './sim/environment.js';
import { SAFETY_INVARIANTS } from './sim/safety.js';
import { PRE_EVOLVED_CHAMPIONS, loadChampionNetwork } from './data/champions.js';
import {
  renderArenaCanvas,
  renderNeuralTopologyCanvas,
  renderFitnessChart,
  renderSafetyChart
} from './ui/charts.js';

const SWARM_SIZE = 12;
const VALID_TABS = ['arena', 'brain', 'analytics', 'safety'];

const state = {
  activeTab: 'arena',
  envId: 'wildfire',
  shieldEnabled: true,
  paused: false,
  speedMultiplier: 1,
  toolMode: 'inspect',
  humanOverride: false,
  selectedAgentIndex: 0,
  brainLiveSync: true,
  generation: 31,
  isChampionLoaded: true,
  championNetwork: null,
  engine: null,
  history: [],
  sim: null,
  lastSaliency: null,
  stressResult: null,
  events: [],
  isPainting: false,
  keys: { up: false, down: false, left: false, right: false, brake: false },
  frameTick: 0
};

// ─── DOM References ───
const dom = {
  navTabs: Array.from(document.querySelectorAll('.nav-tab')),
  views: {
    arena: document.getElementById('view-arena'),
    brain: document.getElementById('view-brain'),
    analytics: document.getElementById('view-analytics'),
    safety: document.getElementById('view-safety')
  },
  headerGenBadge: document.getElementById('headerGenBadge'),
  globalShieldBtn: document.getElementById('globalShieldBtn'),
  shieldDot: document.getElementById('shieldDot'),
  shieldLabel: document.getElementById('shieldLabel'),

  // Arena controls
  envButtons: Array.from(document.querySelectorAll('[data-env]')),
  toolButtons: Array.from(document.querySelectorAll('[data-tool]')),
  arenaCanvas: document.getElementById('arenaCanvas'),
  hudEnvChip: document.getElementById('hudEnvChip'),
  hudFpsChip: document.getElementById('hudFpsChip'),
  speed1xBtn: document.getElementById('speed1xBtn'),
  speed4xBtn: document.getElementById('speed4xBtn'),
  pauseBtn: document.getElementById('pauseBtn'),
  turboTrainBtn: document.getElementById('turboTrainBtn'),
  resetGen0Btn: document.getElementById('resetGen0Btn'),
  loadChampBtn: document.getElementById('loadChampBtn'),
  clearCustomBtn: document.getElementById('clearCustomBtn'),
  humanOverrideBtn: document.getElementById('humanOverrideBtn'),
  humanHint: document.getElementById('humanHint'),

  // Arena KPIs & inspector
  kpiBestFit: document.getElementById('kpiBestFit'),
  kpiBestSub: document.getElementById('kpiBestSub'),
  kpiTaskLabel: document.getElementById('kpiTaskLabel'),
  kpiTasks: document.getElementById('kpiTasks'),
  kpiInterventions: document.getElementById('kpiInterventions'),
  kpiViolations: document.getElementById('kpiViolations'),
  kpiViolSub: document.getElementById('kpiViolSub'),
  inspAgentName: document.getElementById('inspAgentName'),
  inspStatusBadge: document.getElementById('inspStatusBadge'),
  jumpBrainBtn: document.getElementById('jumpBrainBtn'),
  barSteer: document.getElementById('barSteer'),
  valSteer: document.getElementById('valSteer'),
  barThrust: document.getElementById('barThrust'),
  valThrust: document.getElementById('valThrust'),
  barMargin: document.getElementById('barMargin'),
  valMargin: document.getElementById('valMargin'),
  barShield: document.getElementById('barShield'),
  valShield: document.getElementById('valShield'),
  inspXaiText: document.getElementById('inspXaiText'),
  arenaEventLog: document.getElementById('arenaEventLog'),

  // Brain & XAI
  brainCanvas: document.getElementById('brainCanvas'),
  brainAgentSelect: document.getElementById('brainAgentSelect'),
  brainSyncBtn: document.getElementById('brainSyncBtn'),
  brainXaiExplanation: document.getElementById('brainXaiExplanation'),
  saliencyList: document.getElementById('saliencyList'),
  cfFront: document.getElementById('cfFront'),
  cfRight: document.getElementById('cfRight'),
  cfBearing: document.getElementById('cfBearing'),
  cfHazard: document.getElementById('cfHazard'),
  cfFrontVal: document.getElementById('cfFrontVal'),
  cfRightVal: document.getElementById('cfRightVal'),
  cfBearingVal: document.getElementById('cfBearingVal'),
  cfHazardVal: document.getElementById('cfHazardVal'),
  resetCfBtn: document.getElementById('resetCfBtn'),
  cfRawOut: document.getElementById('cfRawOut'),
  cfDeltaOut: document.getElementById('cfDeltaOut'),
  cfSafeOut: document.getElementById('cfSafeOut'),
  cfMarginOut: document.getElementById('cfMarginOut'),
  cfShieldState: document.getElementById('cfShieldState'),
  cfShieldReason: document.getElementById('cfShieldReason'),

  // Analytics
  fitnessChart: document.getElementById('fitnessChart'),
  safetyChart: document.getElementById('safetyChart'),
  analyticsFitBadge: document.getElementById('analyticsFitBadge'),
  analyticsSafetyBadge: document.getElementById('analyticsSafetyBadge'),
  hpPop: document.getElementById('hpPop'),
  hpPopVal: document.getElementById('hpPopVal'),
  hpMut: document.getElementById('hpMut'),
  hpMutVal: document.getElementById('hpMutVal'),
  hpElite: document.getElementById('hpElite'),
  hpEliteVal: document.getElementById('hpEliteVal'),
  hpPen: document.getElementById('hpPen'),
  hpPenVal: document.getElementById('hpPenVal'),
  runExperimentBtn: document.getElementById('runExperimentBtn'),
  restoreHistoryBtn: document.getElementById('restoreHistoryBtn'),
  experimentStatusText: document.getElementById('experimentStatusText'),
  benchmarkTableBody: document.getElementById('benchmarkTableBody'),

  // Safety & Export
  invariantMatrix: document.getElementById('invariantMatrix'),
  runStressBtn: document.getElementById('runStressBtn'),
  stressUnViol: document.getElementById('stressUnViol'),
  stressUnDetail: document.getElementById('stressUnDetail'),
  stressShViol: document.getElementById('stressShViol'),
  stressShDetail: document.getElementById('stressShDetail'),
  stressDropPct: document.getElementById('stressDropPct'),
  stressEnvTag: document.getElementById('stressEnvTag'),
  genomePreviewBox: document.getElementById('genomePreviewBox'),
  copyGenomeBtn: document.getElementById('copyGenomeBtn'),
  downloadGenomeBtn: document.getElementById('downloadGenomeBtn'),
  cliPreviewBox: document.getElementById('cliPreviewBox')
};

function logEvent(msg, tone = 'info') {
  const ts = `${state.sim ? state.sim.time.toFixed(1) : '0.0'}s`;
  const prefix = tone === 'shield' ? '🛡' : tone === 'evo' ? '⚡' : tone === 'task' ? '✓' : '•';
  state.events.unshift(`[${ts}] ${prefix} ${msg}`);
  if (state.events.length > 6) state.events.pop();
  dom.arenaEventLog.innerHTML = state.events
    .map((line) => `<div class="event-line">${escapeHtml(line)}</div>`)
    .join('');
}

function escapeHtml(str) {
  return String(str)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;');
}

function fmtSigned(v) {
  return `${v >= 0 ? '+' : ''}${v.toFixed(2)}`;
}

// ─── Swarm Construction & Environment Loading ───
function createSwarmNetworksFromChampion(champion, seed = 909) {
  const rng = createRng(seed);
  const nets = [champion.clone()];
  for (let i = 1; i < SWARM_SIZE; i++) {
    const clone = champion.clone();
    // Subtle behavioral diversity across swarm while keeping champion intelligence intact
    mutateGenome(clone.genome, 0.08, i < 5 ? 0.025 : 0.055, rng);
    nets.push(clone);
  }
  return nets;
}

function loadEnvironment(envId, mode = 'champion') {
  state.envId = ENVIRONMENTS[envId] ? envId : 'wildfire';
  const champEntry = PRE_EVOLVED_CHAMPIONS[state.envId];
  const cfg = ENVIRONMENTS[state.envId];

  let networks;
  if (mode === 'random') {
    const rng = createRng(Date.now() & 0xffff);
    networks = Array.from({ length: SWARM_SIZE }, () => new NeuralNetwork({ rng }));
    state.championNetwork = networks[0].clone();
    state.generation = 0;
    state.isChampionLoaded = false;
    state.engine = new EvolutionEngine({
      envId: state.envId,
      populationSize: Number(dom.hpPop.value) || 24,
      mutationRate: Number(dom.hpMut.value) || 0.16,
      eliteCount: Number(dom.hpElite.value) || 4,
      safetyPenalty: Number(dom.hpPen.value) || 18,
      seed: (Date.now() % 9000) + 100
    });
    const gen0Rec = state.engine.stepGeneration({ breedNext: false });
    state.history = [gen0Rec];
    logEvent(`Reset ${cfg.shortName} to untrained Gen 0 random weights.`, 'evo');
  } else {
    state.championNetwork = loadChampionNetwork(state.envId);
    networks = createSwarmNetworksFromChampion(state.championNetwork, champEntry.seed + 13);
    state.generation = champEntry.trainedGenerations - 1;
    state.isChampionLoaded = true;
    state.history = champEntry.history.map((h) => ({ ...h }));
    state.engine = new EvolutionEngine({
      envId: state.envId,
      populationSize: Number(dom.hpPop.value) || 24,
      mutationRate: Number(dom.hpMut.value) || 0.16,
      eliteCount: Number(dom.hpElite.value) || 4,
      safetyPenalty: Number(dom.hpPen.value) || 18,
      seed: champEntry.seed
    });
    state.engine.seedFromChampion(state.championNetwork, 0.09);
    state.engine.generation = champEntry.trainedGenerations;
    state.engine.bestEverFitness = champEntry.championFitness;
    state.engine.history = state.history.map((h) => ({ ...h }));
    logEvent(
      `Loaded Gen ${state.generation} ${cfg.shortName} Champion (Fit ${champEntry.championFitness}).`,
      'evo'
    );
  }

  state.sim = new ArenaSimulation({
    envId: state.envId,
    networks,
    seed: champEntry.seed + 55,
    shieldEnabled: state.shieldEnabled,
    spreadSpawns: true
  });

  // Warm-start 22 physics ticks (~1s) so trails, Lidar rays, and activations are immediately rich on frame 1!
  for (let i = 0; i < 24; i++) {
    state.sim.step(0.04, { recordTrails: true, detailedAgentIndex: state.selectedAgentIndex });
  }

  if (state.humanOverride && state.sim.agents[0]) {
    state.sim.agents[0].humanControlled = true;
  }

  state.stressResult = {
    envId: state.envId,
    unshielded: {
      violations: champEntry.stressBenchmark.unshieldedViolations,
      survivalRate: champEntry.stressBenchmark.unshieldedSurvivalRate
    },
    shielded: {
      violations: champEntry.stressBenchmark.shieldedViolations,
      interventions: champEntry.stressBenchmark.shieldInterventions,
      survivalRate: champEntry.stressBenchmark.shieldedSurvivalRate
    },
    violationReductionPct: champEntry.stressBenchmark.violationReductionPct
  };

  syncEnvironmentUI();
  refreshAllVisuals();
}

function syncEnvironmentUI() {
  const cfg = ENVIRONMENTS[state.envId];
  dom.envButtons.forEach((b) => b.classList.toggle('active', b.dataset.env === state.envId));
  dom.hudEnvChip.textContent = cfg.name.toUpperCase();
  dom.kpiTaskLabel.textContent = cfg.taskLabel;

  // Populate agent selector dropdown on Brain tab
  dom.brainAgentSelect.innerHTML = state.sim.agents
    .map(
      (a, idx) =>
        `<option value="${idx}" ${idx === state.selectedAgentIndex ? 'selected' : ''}>${a.name}${idx === 0 ? ' (Elite)' : ''}</option>`
    )
    .join('');

  updateHeaderBadges();
  updateGenomeAndCliBoxes();
  updateStressDisplay();
}

function updateHeaderBadges() {
  const tag = state.isChampionLoaded ? 'CHAMPION' : state.generation === 0 ? 'RANDOM' : 'EVOLVED';
  dom.headerGenBadge.textContent = `GEN ${state.generation} · ${tag}`;

  dom.globalShieldBtn.classList.toggle('on', state.shieldEnabled);
  dom.globalShieldBtn.classList.toggle('off', !state.shieldEnabled);
  dom.shieldDot.className = `dot ${state.shieldEnabled ? 'dot-emerald' : 'dot-rose'}`;
  dom.shieldLabel.textContent = state.shieldEnabled ? 'CBF SHIELD: ON' : 'CBF SHIELD: OFF';
}

// ─── Turbo Neuroevolution (+10 Gens Live) ───
function runTurboTraining(gens = 10, freshFromSliderConfig = false) {
  const cfg = ENVIRONMENTS[state.envId];
  const pop = Number(dom.hpPop.value) || 24;
  const mut = Number(dom.hpMut.value) || 0.16;
  const elite = Number(dom.hpElite.value) || 4;
  const pen = Number(dom.hpPen.value) || 18;

  if (freshFromSliderConfig || !state.engine) {
    state.engine = new EvolutionEngine({
      envId: state.envId,
      populationSize: pop,
      mutationRate: mut,
      eliteCount: elite,
      safetyPenalty: pen,
      evalSteps: 210,
      seed: (Date.now() % 8000) + 101
    });
  } else {
    state.engine.populationSize = pop;
    state.engine.mutationRate = mut;
    state.engine.eliteCount = Math.min(elite, Math.floor(pop / 2));
    state.engine.safetyPenalty = pen;
  }

  const run = state.engine.train(gens);
  state.championNetwork = run.champion.clone();
  state.history = run.history;
  state.generation = run.history[run.history.length - 1].generation;
  state.isChampionLoaded = false;

  const swarmNets = createSwarmNetworksFromChampion(state.championNetwork, Date.now() & 0xfff);
  state.sim = new ArenaSimulation({
    envId: state.envId,
    networks: swarmNets,
    seed: PRE_EVOLVED_CHAMPIONS[state.envId].seed + 55,
    shieldEnabled: state.shieldEnabled,
    spreadSpawns: true
  });
  for (let i = 0; i < 20; i++) {
    state.sim.step(0.04, { recordTrails: true, detailedAgentIndex: state.selectedAgentIndex });
  }
  if (state.humanOverride && state.sim.agents[0]) {
    state.sim.agents[0].humanControlled = true;
  }

  const first = run.initialRecord;
  const latest = run.latestRecord;
  logEvent(
    `Evolved +${gens} gens (${run.elapsedMs}ms): Best ${first.bestFitness} -> ${run.bestEverFitness} (${latest.speciesCount} species).`,
    'evo'
  );
  dom.experimentStatusText.textContent = `Completed ${gens} gens in ${run.elapsedMs}ms on ${cfg.shortName}: Gen ${first.generation} (${first.bestFitness}) -> Gen ${latest.generation} (${run.bestEverFitness}) | Species: ${latest.speciesCount}.`;

  updateHeaderBadges();
  updateGenomeAndCliBoxes();
  refreshAllVisuals();
}

// ─── Hash Routing (#arena, #brain, #analytics, #safety) ───
function switchTab(tabId, updateHash = true) {
  const normalized = VALID_TABS.includes(tabId) ? tabId : 'arena';
  state.activeTab = normalized;

  dom.navTabs.forEach((link) => link.classList.toggle('active', link.dataset.tab === normalized));
  for (const key of VALID_TABS) {
    dom.views[key].hidden = key !== normalized;
  }

  if (updateHash && window.location.hash !== `#${normalized}`) {
    history.replaceState(null, '', `#${normalized}`);
  }
  refreshAllVisuals();
}

function readTabFromHash() {
  const raw = (window.location.hash || '#arena').replace(/^#/, '').toLowerCase();
  return VALID_TABS.includes(raw) ? raw : 'arena';
}

// ─── Visual & Telemetry Refresh Functions ───
function updateArenaTelemetry() {
  const sim = state.sim;
  if (!sim) return;
  const hist = state.history;
  const peakFit = hist.length > 0 ? Math.max(...hist.map((h) => h.bestFitness)) : 0;
  const initFit = hist.length > 0 ? hist[0].bestFitness : 0;

  dom.kpiBestFit.textContent = peakFit.toFixed(1);
  dom.kpiBestSub.textContent = `Gen 0: ${initFit.toFixed(1)} -> Gen ${state.generation}`;
  dom.kpiTasks.textContent = String(sim.totalTasksCompleted);
  dom.kpiInterventions.textContent = String(sim.totalShieldInterventions);
  dom.kpiViolations.textContent = String(sim.totalViolations);
  dom.kpiViolations.className = `kpi-value ${sim.totalViolations === 0 ? 'text-emerald' : sim.totalViolations < 10 ? 'text-amber' : 'text-rose'}`;
  dom.kpiViolSub.textContent = state.shieldEnabled ? 'CBF Guard active' : 'Unshielded raw policy';

  const agent = sim.agents[state.selectedAgentIndex] || sim.agents[0];
  if (!agent) return;

  dom.inspAgentName.textContent = agent.humanControlled ? 'HUMAN PILOT (WASD)' : `${agent.name} · NEURAL`;
  const shield = agent.lastShield;
  if (shield?.intervened) {
    dom.inspStatusBadge.textContent = shield.reasons[0] || 'SHIELDED';
    dom.inspStatusBadge.className = 'badge badge-amber';
  } else if (agent.carrying) {
    dom.inspStatusBadge.textContent = 'ESCORTING';
    dom.inspStatusBadge.className = 'badge badge-emerald';
  } else {
    dom.inspStatusBadge.textContent = 'SEEKING';
    dom.inspStatusBadge.className = 'badge badge-cyan';
  }

  const act = agent.lastSafeAction;
  dom.barSteer.style.width = `${Math.round(((act.steer + 1) / 2) * 100)}%`;
  dom.valSteer.textContent = fmtSigned(act.steer);
  dom.barThrust.style.width = `${Math.round(((act.thrust + 1) / 2) * 100)}%`;
  dom.valThrust.textContent = fmtSigned(act.thrust);

  const marginPct = Math.round((shield?.barrierMargin ?? 1) * 100);
  dom.barMargin.style.width = `${marginPct}%`;
  dom.barMargin.style.background =
    marginPct > 55 ? 'var(--emerald)' : marginPct > 30 ? 'var(--amber)' : 'var(--rose)';
  dom.valMargin.textContent = `${marginPct}%`;

  const deltaPct = Math.min(100, Math.round((shield?.deltaMagnitude ?? 0) * 65));
  dom.barShield.style.width = `${deltaPct}%`;
  dom.valShield.textContent = shield?.intervened ? 'GUARD' : 'PASS';
  dom.valShield.style.color = shield?.intervened ? '#FBBF24' : '#34D399';

  if (state.lastSaliency) {
    dom.inspXaiText.textContent = state.lastSaliency.explanation;
  }
}

function updateBrainAndXaiView() {
  const sim = state.sim;
  if (!sim) return;
  const agent = sim.agents[state.selectedAgentIndex] || sim.agents[0];
  if (!agent) return;

  const detailed = agent.network.forwardDetailed(agent.lastInputs);
  const saliency = computeInputSaliency(agent.network, agent.lastInputs);
  state.lastSaliency = saliency;

  renderNeuralTopologyCanvas(dom.brainCanvas, agent.network, detailed.layers, saliency);
  dom.brainXaiExplanation.textContent = `XAI Decision Audit (${agent.name}): ${saliency.explanation}`;

  // Render top 8 sensor attributions as clean horizontal bars
  const top8 = saliency.ranked.slice(0, 8);
  dom.saliencyList.innerHTML = top8
    .map((item, idx) => {
      const color =
        idx === 0 ? 'var(--amber)' : idx < 3 ? 'var(--cyan)' : 'var(--violet)';
      const width = Math.min(100, Math.max(4, item.percent * 3.4));
      return `
        <div class="saliency-row">
          <span style="color:${idx < 3 ? '#F8FAFC' : '#94A3B8'};overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${escapeHtml(item.name)}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${width}%;background:${color};"></div></div>
          <span style="text-align:right;color:${idx < 3 ? '#FDE68A' : '#CBD5E1'};">${item.percent.toFixed(1)}%</span>
          <span class="badge badge-violet" style="text-align:center;font-size:9px;padding:1px 4px;">${item.dominantOutput}</span>
        </div>
      `;
    })
    .join('');

  updateCounterfactualPreview();
}

function updateCounterfactualPreview() {
  const agent = state.sim?.agents[state.selectedAgentIndex] || state.sim?.agents[0];
  if (!agent) return;

  const fVal = Number(dom.cfFront.value);
  const rVal = Number(dom.cfRight.value);
  const bVal = Number(dom.cfBearing.value);
  const hVal = Number(dom.cfHazard.value);

  dom.cfFrontVal.textContent = fVal.toFixed(2);
  dom.cfRightVal.textContent = rVal.toFixed(2);
  dom.cfBearingVal.textContent = fmtSigned(bVal);
  dom.cfHazardVal.textContent = hVal.toFixed(2);

  const cf = evaluateCounterfactual(
    agent.network,
    agent.lastInputs,
    { 0: fVal, 1: rVal, 8: bVal, 11: hVal },
    state.shieldEnabled
  );

  dom.cfRawOut.textContent = `ω ${fmtSigned(cf.counterfactualAction.steer)} · v ${fmtSigned(cf.counterfactualAction.thrust)}`;
  dom.cfDeltaOut.textContent = `Δω ${fmtSigned(cf.delta.steer)} · Δv ${fmtSigned(cf.delta.thrust)}`;

  const sAct = cf.counterfactualShield.safeAction;
  dom.cfSafeOut.textContent = `ω ${fmtSigned(sAct.steer)} · v ${fmtSigned(sAct.thrust)}`;
  dom.cfMarginOut.textContent = `Margin: ${Math.round(cf.counterfactualShield.barrierMargin * 100)}%`;

  if (cf.counterfactualShield.intervened) {
    dom.cfShieldState.textContent = 'INTERVENED';
    dom.cfShieldState.className = 'cf-val text-amber';
    dom.cfShieldReason.textContent = cf.counterfactualShield.reasons.join(', ') || 'CBF_GUARD';
  } else if (cf.counterfactualShield.wouldBreach && !state.shieldEnabled) {
    dom.cfShieldState.textContent = 'BREACH RISK';
    dom.cfShieldState.className = 'cf-val text-rose';
    dom.cfShieldReason.textContent = 'Shield OFF';
  } else {
    dom.cfShieldState.textContent = 'SAFE PASS';
    dom.cfShieldState.className = 'cf-val text-emerald';
    dom.cfShieldReason.textContent = 'Within CBF bounds';
  }
}

function updateAnalyticsView() {
  renderFitnessChart(dom.fitnessChart, state.history);
  renderSafetyChart(dom.safetyChart, state.history);

  if (state.history.length > 0) {
    const peak = Math.max(...state.history.map((h) => h.bestFitness));
    const sumUn = state.history.reduce((s, h) => s + (h.unshieldedViolations || 0), 0);
    const sumSh = state.history.reduce((s, h) => s + (h.shieldedViolations || 0), 0);
    const drop = sumUn > 0 ? Math.round(((sumUn - sumSh) / sumUn) * 100) : 100;
    dom.analyticsFitBadge.textContent = `PEAK: ${peak.toFixed(1)}`;
    dom.analyticsSafetyBadge.textContent = `-${drop}% VIOLATIONS`;
  }

  dom.benchmarkTableBody.innerHTML = Object.values(PRE_EVOLVED_CHAMPIONS)
    .map((c) => {
      const isCurr = c.envId === state.envId;
      return `
        <tr style="${isCurr ? 'background:rgba(139,92,246,0.12);' : ''}">
          <td style="font-weight:700;color:${isCurr ? '#67E8F9' : '#F8FAFC'};">${ENVIRONMENTS[c.envId].shortName}</td>
          <td>${c.gen0BestFitness.toFixed(1)} → <span class="text-cyan" style="font-weight:700;">${c.championFitness.toFixed(1)}</span></td>
          <td>${c.swarmBenchmark.randomMeanFitness.toFixed(0)} → <span class="text-emerald" style="font-weight:700;">+${c.swarmBenchmark.championMeanFitness.toFixed(0)}</span> (${c.swarmBenchmark.championTasksCompleted}✓)</td>
          <td><span class="badge badge-emerald">-${c.stressBenchmark.violationReductionPct}%</span> (${c.stressBenchmark.unshieldedViolations}→${c.stressBenchmark.shieldedViolations})</td>
        </tr>
      `;
    })
    .join('');
}

function renderInvariantMatrix() {
  dom.invariantMatrix.innerHTML = SAFETY_INVARIANTS.map(
    (inv) => `
      <div class="invariant-card">
        <div class="card-header">
          <span style="font-weight:700;font-size:11.5px;color:#F8FAFC;">${escapeHtml(inv.name)}</span>
          <span class="badge badge-emerald">ACTIVE</span>
        </div>
        <div class="invariant-spec">${escapeHtml(inv.spec)}</div>
        <div class="invariant-desc">${escapeHtml(inv.description)}</div>
      </div>
    `
  ).join('');
}

function updateStressDisplay() {
  const sr = state.stressResult;
  if (!sr) return;
  dom.stressUnViol.textContent = String(sr.unshielded.violations);
  dom.stressUnDetail.textContent = `Survival: ${sr.unshielded.survivalRate}% · Extreme wave`;
  dom.stressShViol.textContent = String(sr.shielded.violations);
  dom.stressShDetail.textContent = `Survival: ${sr.shielded.survivalRate}% · ${sr.shielded.interventions.toLocaleString()} shields`;
  dom.stressDropPct.textContent = `-${sr.violationReductionPct}%`;
  dom.stressEnvTag.textContent = `${ENVIRONMENTS[sr.envId].shortName.toUpperCase()} STRESS`;
}

function updateGenomeAndCliBoxes() {
  if (!state.championNetwork) return;
  const payload = {
    ...state.championNetwork.toJSON(5),
    environment: state.envId,
    generation: state.generation,
    safetyShield: 'control-barrier-v1'
  };
  const compactPreview = {
    ...payload,
    genome: [
      ...payload.genome.slice(0, 12),
      `... (+${payload.genome.length - 12} more Float64 weights)`
    ]
  };
  dom.genomePreviewBox.textContent = JSON.stringify(compactPreview, null, 2);

  const c = PRE_EVOLVED_CHAMPIONS[state.envId];
  dom.cliPreviewBox.textContent = [
    '# 1. Deterministic Neuroevolution + CBF Safety Benchmark (JSON or Table)',
    `node src/cli.js --env ${state.envId} --gens 12 --json`,
    'node src/cli.js --all --gens 12',
    '',
    '# 2. Full Zero-Dependency Automated Test Suite',
    'node --test tests/evoarena.test.js',
    '',
    `# Verified Pre-Evolved Champion Telemetry (${ENVIRONMENTS[state.envId].name})`,
    `> Gen 0 Best Fitness    : ${c.gen0BestFitness}`,
    `> Gen ${c.trainedGenerations - 1} Champion Fitness: ${c.championFitness} (trained in ${c.elapsedMs}ms)`,
    `> 10-Agent Swarm Gain   : ${c.swarmBenchmark.randomMeanFitness} (0 tasks) -> +${c.swarmBenchmark.championMeanFitness} (${c.swarmBenchmark.championTasksCompleted} tasks)`,
    `> Stress CBF Shielding  : ${c.stressBenchmark.unshieldedViolations} -> ${c.stressBenchmark.shieldedViolations} violations (-${c.stressBenchmark.violationReductionPct}%)`
  ].join('\n');
}

function refreshAllVisuals() {
  if (!state.sim) return;
  if (state.activeTab === 'arena') {
    const agent = state.sim.agents[state.selectedAgentIndex] || state.sim.agents[0];
    if (agent) state.lastSaliency = computeInputSaliency(agent.network, agent.lastInputs);
    renderArenaCanvas(dom.arenaCanvas, state.sim, {
      selectedAgentIndex: state.selectedAgentIndex,
      toolMode: state.toolMode
    });
    updateArenaTelemetry();
  } else if (state.activeTab === 'brain') {
    updateBrainAndXaiView();
  } else if (state.activeTab === 'analytics') {
    updateAnalyticsView();
  } else if (state.activeTab === 'safety') {
    renderInvariantMatrix();
    updateStressDisplay();
    updateGenomeAndCliBoxes();
  }
}

// ─── Canvas Coordinate & Interaction Helpers ───
function canvasCoords(evt) {
  const rect = dom.arenaCanvas.getBoundingClientRect();
  return {
    x: ((evt.clientX - rect.left) / rect.width) * ARENA_WIDTH,
    y: ((evt.clientY - rect.top) / rect.height) * ARENA_HEIGHT
  };
}

function handleArenaPointer(evt, isDrag = false) {
  if (!state.sim) return;
  const { x, y } = canvasCoords(evt);
  if (state.toolMode === 'inspect') {
    if (isDrag) return;
    let bestIdx = 0;
    let bestDist = Infinity;
    for (let i = 0; i < state.sim.agents.length; i++) {
      const d = Math.hypot(state.sim.agents[i].x - x, state.sim.agents[i].y - y);
      if (d < bestDist) {
        bestDist = d;
        bestIdx = i;
      }
    }
    if (bestDist < 54) {
      state.selectedAgentIndex = bestIdx;
      dom.brainAgentSelect.value = String(bestIdx);
      logEvent(`Inspecting ${state.sim.agents[bestIdx].name} Lidar & XAI activations.`);
      refreshAllVisuals();
    }
  } else if (state.toolMode === 'hazard') {
    state.sim.addHazard(x, y, 25);
    if (!isDrag) logEvent(`God-Mode: Painted live hazard at (${Math.round(x)}, ${Math.round(y)}).`, 'shield');
  } else if (state.toolMode === 'target' && !isDrag) {
    state.sim.addTarget(x, y);
    logEvent(`God-Mode: Spawned priority SOS target at (${Math.round(x)}, ${Math.round(y)}).`, 'task');
  }
}

// ─── Event Listeners ───
function bindEvents() {
  // Hash Navigation
  dom.navTabs.forEach((tab) => {
    tab.addEventListener('click', (e) => {
      e.preventDefault();
      switchTab(tab.dataset.tab, true);
    });
  });
  window.addEventListener('hashchange', () => switchTab(readTabFromHash(), false));

  // Global Safety Shield Toggle
  dom.globalShieldBtn.addEventListener('click', () => {
    state.shieldEnabled = !state.shieldEnabled;
    if (state.sim) state.sim.shieldEnabled = state.shieldEnabled;
    updateHeaderBadges();
    logEvent(
      state.shieldEnabled
        ? 'Control-Barrier Safety Shield ENABLED (strict clearance active).'
        : 'Control-Barrier Safety Shield DISABLED (raw neural actions exposed).',
      'shield'
    );
    refreshAllVisuals();
  });

  // Environment Switcher
  dom.envButtons.forEach((btn) => {
    btn.addEventListener('click', () => loadEnvironment(btn.dataset.env, 'champion'));
  });

  // Playback & Evolution Controls
  dom.speed1xBtn.addEventListener('click', () => {
    state.speedMultiplier = 1;
    dom.speed1xBtn.classList.add('active');
    dom.speed4xBtn.classList.remove('active');
  });
  dom.speed4xBtn.addEventListener('click', () => {
    state.speedMultiplier = 4;
    dom.speed4xBtn.classList.add('active');
    dom.speed1xBtn.classList.remove('active');
  });
  dom.pauseBtn.addEventListener('click', () => {
    state.paused = !state.paused;
    dom.pauseBtn.textContent = state.paused ? 'Resume' : 'Pause';
    dom.pauseBtn.classList.toggle('active', state.paused);
  });
  dom.turboTrainBtn.addEventListener('click', () => runTurboTraining(10, false));
  dom.resetGen0Btn.addEventListener('click', () => loadEnvironment(state.envId, 'random'));
  dom.loadChampBtn.addEventListener('click', () => loadEnvironment(state.envId, 'champion'));

  // God-Mode Tools
  dom.toolButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      state.toolMode = btn.dataset.tool;
      dom.toolButtons.forEach((b) => b.classList.toggle('active', b === btn));
    });
  });
  dom.clearCustomBtn.addEventListener('click', () => {
    state.sim?.clearCustomEntities();
    logEvent('Cleared custom God-Mode hazards & targets.');
  });

  // Human Override (WASD / Arrows)
  dom.humanOverrideBtn.addEventListener('click', () => {
    state.humanOverride = !state.humanOverride;
    if (state.sim?.agents[0]) {
      state.sim.agents[0].humanControlled = state.humanOverride;
      if (state.humanOverride) state.selectedAgentIndex = 0;
    }
    dom.humanOverrideBtn.classList.toggle('active', state.humanOverride);
    dom.humanHint.textContent = state.humanOverride
      ? 'W/S Thrust · A/D Steer · Space Brake'
      : 'Click canvas to inspect/paint';
    logEvent(
      state.humanOverride
        ? 'Human Override active on AGT-01 — use WASD/Arrows to race the evolved swarm!'
        : 'Returned AGT-01 to autonomous neural network control.'
    );
  });

  window.addEventListener('keydown', (e) => {
    if (['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', ' '].includes(e.key) && state.humanOverride) {
      e.preventDefault();
    }
    const k = e.key.toLowerCase();
    if (k === 'w' || e.key === 'ArrowUp') state.keys.up = true;
    if (k === 's' || e.key === 'ArrowDown') state.keys.down = true;
    if (k === 'a' || e.key === 'ArrowLeft') state.keys.left = true;
    if (k === 'd' || e.key === 'ArrowRight') state.keys.right = true;
    if (e.key === ' ') state.keys.brake = true;
  });

  window.addEventListener('keyup', (e) => {
    const k = e.key.toLowerCase();
    if (k === 'w' || e.key === 'ArrowUp') state.keys.up = false;
    if (k === 's' || e.key === 'ArrowDown') state.keys.down = false;
    if (k === 'a' || e.key === 'ArrowLeft') state.keys.left = false;
    if (k === 'd' || e.key === 'ArrowRight') state.keys.right = false;
    if (e.key === ' ') state.keys.brake = false;
  });

  // Arena Canvas Mouse Paint / Inspect
  dom.arenaCanvas.addEventListener('pointerdown', (e) => {
    state.isPainting = true;
    handleArenaPointer(e, false);
  });
  dom.arenaCanvas.addEventListener('pointermove', (e) => {
    if (state.isPainting && state.toolMode === 'hazard') {
      handleArenaPointer(e, true);
    }
  });
  window.addEventListener('pointerup', () => {
    state.isPainting = false;
  });

  dom.jumpBrainBtn.addEventListener('click', () => switchTab('brain', true));

  // Brain Tab Controls
  dom.brainAgentSelect.addEventListener('change', (e) => {
    state.selectedAgentIndex = Number(e.target.value) || 0;
    refreshAllVisuals();
  });
  dom.brainSyncBtn.addEventListener('click', () => {
    state.brainLiveSync = !state.brainLiveSync;
    dom.brainSyncBtn.classList.toggle('active', state.brainLiveSync);
    dom.brainSyncBtn.textContent = state.brainLiveSync ? 'Live Sync' : 'Frozen';
  });

  [dom.cfFront, dom.cfRight, dom.cfBearing, dom.cfHazard].forEach((el) => {
    el.addEventListener('input', updateCounterfactualPreview);
  });
  dom.resetCfBtn.addEventListener('click', () => {
    const a = state.sim?.agents[state.selectedAgentIndex];
    dom.cfFront.value = a ? a.lastInputs[0].toFixed(2) : '0.40';
    dom.cfRight.value = a ? a.lastInputs[1].toFixed(2) : '0.30';
    dom.cfBearing.value = a ? a.lastInputs[8].toFixed(2) : '0.20';
    dom.cfHazard.value = a ? a.lastInputs[11].toFixed(2) : '0.25';
    updateCounterfactualPreview();
  });

  // Analytics Sliders & Experiment Runner
  const syncHpLabels = () => {
    dom.hpPopVal.textContent = dom.hpPop.value;
    dom.hpMutVal.textContent = Number(dom.hpMut.value).toFixed(2);
    dom.hpEliteVal.textContent = dom.hpElite.value;
    dom.hpPenVal.textContent = dom.hpPen.value;
  };
  [dom.hpPop, dom.hpMut, dom.hpElite, dom.hpPen].forEach((el) => el.addEventListener('input', syncHpLabels));
  dom.runExperimentBtn.addEventListener('click', () => runTurboTraining(10, true));
  dom.restoreHistoryBtn.addEventListener('click', () => loadEnvironment(state.envId, 'champion'));

  // Safety Stress Test & Export
  dom.runStressBtn.addEventListener('click', () => {
    const swarm = Array.from({ length: 10 }, () => state.championNetwork.clone());
    const res = runSafetyStressComparison(state.envId, swarm, {
      steps: 240,
      seed: (Date.now() % 5000) + 100,
      stressMode: true
    });
    state.stressResult = res;
    updateStressDisplay();
    logEvent(
      `Stress Test (${ENVIRONMENTS[state.envId].shortName}): ${res.unshielded.violations} -> ${res.shielded.violations} violations (-${res.violationReductionPct}%).`,
      'shield'
    );
  });

  dom.copyGenomeBtn.addEventListener('click', async () => {
    const fullJson = JSON.stringify(
      { ...state.championNetwork.toJSON(5), environment: state.envId, generation: state.generation },
      null,
      2
    );
    try {
      await navigator.clipboard.writeText(fullJson);
      dom.copyGenomeBtn.textContent = 'Copied!';
      setTimeout(() => {
        dom.copyGenomeBtn.textContent = 'Copy JSON';
      }, 1400);
    } catch {
      dom.copyGenomeBtn.textContent = 'Ready';
    }
  });

  dom.downloadGenomeBtn.addEventListener('click', () => {
    const fullJson = JSON.stringify(
      { ...state.championNetwork.toJSON(5), environment: state.envId, generation: state.generation },
      null,
      2
    );
    const blob = new Blob([fullJson], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `evoarena-${state.envId}-gen${state.generation}.json`;
    a.click();
    URL.revokeObjectURL(url);
  });
}

// ─── Main 60 FPS Animation Loop ───
function animationLoop() {
  if (state.sim && !state.paused) {
    // Feed Human Override controls to Agent 0 when enabled
    if (state.humanOverride && state.sim.agents[0]) {
      const a0 = state.sim.agents[0];
      a0.humanInput.steer = (state.keys.right ? 1 : 0) - (state.keys.left ? 1 : 0);
      a0.humanInput.thrust = state.keys.brake
        ? 0
        : (state.keys.up ? 1 : 0) - (state.keys.down ? 0.85 : 0);
      a0.humanInput.pulse = state.keys.brake ? 1.0 : 0;
    }

    const subSteps = state.speedMultiplier;
    const prevTasks = state.sim.totalTasksCompleted;
    for (let s = 0; s < subSteps; s++) {
      state.sim.step(0.032, {
        recordTrails: true,
        detailedAgentIndex: state.selectedAgentIndex
      });
    }
    if (state.sim.totalTasksCompleted > prevTasks) {
      logEvent(
        `${ENVIRONMENTS[state.envId].taskLabel}: +${state.sim.totalTasksCompleted - prevTasks} (Total: ${state.sim.totalTasksCompleted}).`,
        'task'
      );
    }

    state.frameTick += 1;
    if (state.activeTab === 'arena') {
      if (state.frameTick % 12 === 0) {
        const a = state.sim.agents[state.selectedAgentIndex] || state.sim.agents[0];
        if (a) state.lastSaliency = computeInputSaliency(a.network, a.lastInputs);
      }
      renderArenaCanvas(dom.arenaCanvas, state.sim, {
        selectedAgentIndex: state.selectedAgentIndex,
        toolMode: state.toolMode
      });
      if (state.frameTick % 4 === 0) {
        updateArenaTelemetry();
      }
    } else if (state.activeTab === 'brain' && state.brainLiveSync && state.frameTick % 8 === 0) {
      updateBrainAndXaiView();
    }
  }

  requestAnimationFrame(animationLoop);
}

// ─── Bootstrap ───
function init() {
  renderInvariantMatrix();
  bindEvents();
  loadEnvironment('wildfire', 'champion');
  switchTab(readTabFromHash(), false);
  requestAnimationFrame(animationLoop);
}

init();
