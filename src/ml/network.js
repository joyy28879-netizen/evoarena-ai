/**
 * EvoArena AI — Zero-Dependency Float64Array Feed-Forward Neural Network
 * Topology: 12 inputs -> 14 hidden (tanh) -> 8 hidden (tanh) -> 3 outputs (tanh)
 * Supports deterministic seeded Xavier init, full layer activation capture for XAI,
 * flat Float64Array genome access, and exact JSON serialization/deserialization.
 */

export const NETWORK_TOPOLOGY = Object.freeze([12, 14, 8, 3]);

export const INPUT_LABELS = Object.freeze([
  { index: 0, name: 'Lidar 0° (Front)', short: 'L0 Front', category: 'lidar' },
  { index: 1, name: 'Lidar +45° (Front-R)', short: 'L1 Fr-R', category: 'lidar' },
  { index: 2, name: 'Lidar +90° (Right)', short: 'L2 Right', category: 'lidar' },
  { index: 3, name: 'Lidar +135° (Rear-R)', short: 'L3 Rr-R', category: 'lidar' },
  { index: 4, name: 'Lidar 180° (Rear)', short: 'L4 Rear', category: 'lidar' },
  { index: 5, name: 'Lidar -135° (Rear-L)', short: 'L5 Rr-L', category: 'lidar' },
  { index: 6, name: 'Lidar -90° (Left)', short: 'L6 Left', category: 'lidar' },
  { index: 7, name: 'Lidar -45° (Front-L)', short: 'L7 Fr-L', category: 'lidar' },
  { index: 8, name: 'Target Bearing (sin)', short: 'Tgt sin', category: 'mission' },
  { index: 9, name: 'Target Align (cos)', short: 'Tgt cos', category: 'mission' },
  { index: 10, name: 'Target Distance', short: 'Tgt Dist', category: 'mission' },
  { index: 11, name: 'Hazard / Priority', short: 'Haz Prox', category: 'safety' }
]);

export const OUTPUT_LABELS = Object.freeze([
  { index: 0, name: 'Steer (ω)', short: 'Steer' },
  { index: 1, name: 'Thrust (v)', short: 'Thrust' },
  { index: 2, name: 'Shield / Yield', short: 'Yield' }
]);

/**
 * Deterministic 32-bit PRNG (Mulberry32).
 * @param {number} seed
 * @returns {() => number}
 */
export function createRng(seed = 1337) {
  let state = (seed >>> 0) || 1;
  return function next() {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Box-Muller standard normal sample N(0, 1).
 * @param {() => number} rng
 * @returns {number}
 */
export function gaussianRandom(rng) {
  let u1 = rng();
  let u2 = rng();
  if (u1 < 1e-12) u1 = 1e-12;
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

/**
 * Compute flat parameter count and layer offsets for a given topology.
 * @param {readonly number[]} topology
 */
export function computeTopologyLayout(topology = NETWORK_TOPOLOGY) {
  const layers = [];
  let offset = 0;
  for (let l = 0; l < topology.length - 1; l++) {
    const inSize = topology[l];
    const outSize = topology[l + 1];
    const weightCount = inSize * outSize;
    const biasCount = outSize;
    layers.push({
      index: l,
      inSize,
      outSize,
      weightOffset: offset,
      weightCount,
      biasOffset: offset + weightCount,
      biasCount
    });
    offset += weightCount + biasCount;
  }
  return { topology: [...topology], layers, totalParams: offset };
}

export const DEFAULT_LAYOUT = computeTopologyLayout(NETWORK_TOPOLOGY);

export class NeuralNetwork {
  /**
   * @param {object} [options]
   * @param {readonly number[]} [options.topology]
   * @param {Float64Array|number[]} [options.genome]
   * @param {number} [options.seed]
   * @param {() => number} [options.rng]
   */
  constructor(options = {}) {
    const topology = options.topology ? [...options.topology] : [...NETWORK_TOPOLOGY];
    this.layout = computeTopologyLayout(topology);
    this.topology = this.layout.topology;
    this.paramCount = this.layout.totalParams;

    if (options.genome) {
      if (options.genome.length !== this.paramCount) {
        throw new Error(
          `Genome length mismatch: expected ${this.paramCount}, received ${options.genome.length}`
        );
      }
      this.genome = new Float64Array(options.genome);
    } else {
      this.genome = new Float64Array(this.paramCount);
      const rng = options.rng || createRng(options.seed ?? 42);
      this.initXavier(rng);
    }

    // Pre-allocated activation buffers to avoid GC pressure at 60 FPS / headless eval
    this.activations = this.topology.map((size) => new Float64Array(size));
  }

  /**
   * Xavier / Glorot uniform initialization with slight bias diversity.
   * @param {() => number} rng
   */
  initXavier(rng) {
    for (const layer of this.layout.layers) {
      const limit = Math.sqrt(6.0 / (layer.inSize + layer.outSize));
      for (let i = 0; i < layer.weightCount; i++) {
        this.genome[layer.weightOffset + i] = (rng() * 2 - 1) * limit;
      }
      for (let b = 0; b < layer.biasCount; b++) {
        this.genome[layer.biasOffset + b] = (rng() * 2 - 1) * 0.15;
      }
    }
  }

  /**
   * Execute forward pass and update internal layer activation buffers.
   * Returns a Float64Array copy of the 3 continuous outputs in [-1, 1].
   * @param {ArrayLike<number>} inputs
   * @returns {Float64Array}
   */
  forward(inputs) {
    const inBuf = this.activations[0];
    const inLen = this.topology[0];
    for (let i = 0; i < inLen; i++) {
      const v = Number.isFinite(inputs[i]) ? inputs[i] : 0;
      inBuf[i] = v < -1 ? -1 : v > 1 ? 1 : v;
    }

    const g = this.genome;
    for (let l = 0; l < this.layout.layers.length; l++) {
      const layer = this.layout.layers[l];
      const prev = this.activations[l];
      const next = this.activations[l + 1];
      const wOff = layer.weightOffset;
      const bOff = layer.biasOffset;
      const inSize = layer.inSize;
      const outSize = layer.outSize;

      for (let o = 0; o < outSize; o++) {
        let sum = g[bOff + o];
        const rowOffset = wOff + o * inSize;
        for (let i = 0; i < inSize; i++) {
          sum += g[rowOffset + i] * prev[i];
        }
        next[o] = Math.tanh(sum);
      }
    }

    const outLayer = this.activations[this.activations.length - 1];
    return new Float64Array(outLayer);
  }

  /**
   * Execute forward pass and return a snapshot of every layer's activations & outputs.
   * @param {ArrayLike<number>} inputs
   */
  forwardDetailed(inputs) {
    const outputs = this.forward(inputs);
    return {
      outputs,
      action: {
        steer: outputs[0],
        thrust: outputs[1],
        pulse: outputs[2]
      },
      layers: this.activations.map((buf) => new Float64Array(buf))
    };
  }

  /**
   * Retrieve the weight matrix [outSize][inSize] and bias vector for a given layer index.
   * @param {number} layerIndex
   */
  getLayerParams(layerIndex) {
    const layer = this.layout.layers[layerIndex];
    if (!layer) throw new Error(`Invalid layer index: ${layerIndex}`);
    const weights = this.genome.subarray(layer.weightOffset, layer.weightOffset + layer.weightCount);
    const biases = this.genome.subarray(layer.biasOffset, layer.biasOffset + layer.biasCount);
    return {
      inSize: layer.inSize,
      outSize: layer.outSize,
      weights,
      biases
    };
  }

  /**
   * Deep clone this network.
   * @returns {NeuralNetwork}
   */
  clone() {
    return new NeuralNetwork({
      topology: this.topology,
      genome: new Float64Array(this.genome)
    });
  }

  /**
   * Exact JSON serialization preserving topology and weights.
   * @param {number} [precision] Optional decimal digits for compact export; omit for full float64 precision.
   */
  toJSON(precision = null) {
    const weights = new Array(this.genome.length);
    if (typeof precision === 'number' && precision >= 0) {
      const factor = Math.pow(10, precision);
      for (let i = 0; i < this.genome.length; i++) {
        weights[i] = Math.round(this.genome[i] * factor) / factor;
      }
    } else {
      for (let i = 0; i < this.genome.length; i++) {
        weights[i] = this.genome[i];
      }
    }
    return {
      format: 'evoarena-genome-v1',
      topology: [...this.topology],
      paramCount: this.paramCount,
      genome: weights
    };
  }

  /**
   * Deserialize from JSON object or JSON string.
   * @param {object|string} data
   * @returns {NeuralNetwork}
   */
  static fromJSON(data) {
    const obj = typeof data === 'string' ? JSON.parse(data) : data;
    if (!obj || !Array.isArray(obj.topology) || !Array.isArray(obj.genome)) {
      throw new Error('Invalid EvoArena genome JSON payload');
    }
    return new NeuralNetwork({
      topology: obj.topology,
      genome: Float64Array.from(obj.genome)
    });
  }
}

/**
 * Euclidean L2 distance normalized by sqrt(length) between two genomes.
 * @param {Float64Array} a
 * @param {Float64Array} b
 * @returns {number}
 */
export function genomeDistance(a, b) {
  const len = Math.min(a.length, b.length);
  if (len === 0) return 0;
  let sumSq = 0;
  for (let i = 0; i < len; i++) {
    const d = a[i] - b[i];
    sumSq += d * d;
  }
  return Math.sqrt(sumSq / len);
}
