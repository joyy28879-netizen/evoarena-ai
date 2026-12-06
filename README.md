# EvoArena AI — Browser-Native Neuroevolution, XAI Inspector & CBF Safety Lab

> **SLAY HACKS 2026 Submission** · Zero External Dependencies · Zero API Keys Required · Live 60 FPS Multi-Agent Neuroevolution in Browser + Reproducible Node.js Benchmark CLI

- **Live Interactive App**: https://joyy28879-netizen.github.io/evoarena-ai/
- **Walkthrough Video**: `demo.mp4` (`1280×720` H.264)
- **Automated Verification**: `38 / 38` unit, ML learning, CBF safety-shield, XAI, CLI & UI tests passing (`node --test tests/evoarena.test.js`)

---

## Why EvoArena AI?

Autonomous agent policies are usually treated as opaque black boxes running behind brittle cloud demos. **EvoArena AI** brings real **neuroevolution (`12 -> 14 -> 8 -> 3` `Float64Array` neural policies, 329 parameters)**, **exact 8-ray Lidar 2D physics**, **real-time perturbation-based Explainable AI (XAI)**, and **formal Control-Barrier Function (CBF) Responsible AI safety shields** straight into a zero-dependency browser workstation and reproducible CLI.

Judges and students can watch pre-evolved champion swarms operate at **60 FPS**, paint dynamic fires/hazards in **God-Mode**, race head-to-head against Generation 31 AI in **Human vs. AI (`WASD`) mode**, train `+10` new generations live in `< 0.5s`, click any agent to inspect its glowing neurons & saliency drivers, and stress-test **Unshielded vs. CBF Safety-Shielded** violation drop rates.

---

## Architecture

```mermaid
flowchart LR
    ENV["2D Lidar Physics Arena\n(Wildfire / Warehouse / Traffic)"] -->|12 Normalized Sensors| NET["Float64Array MLP Policy\n12 -> 14 tanh -> 8 tanh -> 3"]
    NET -->|Raw Action (steer, thrust, yield)| CBF["CBF Safety Shield\n(Wall / Hazard / Emergency Yield / Bounded)"]
    CBF -->|Safe Actuation| ENV
    NET -->|Layer Activations| XAI["XAI Perturbation Saliency\n& Counterfactual Prober"]
    ENV -->|Episode Fitness & Violations| EVO["Neuroevolution Engine\n(Elitism · Tournament · BLX-α · Speciation)"]
    EVO -->|Next-Gen Genomes| NET
```

---

## Live Application Previews

### 01 Live Arena & God-Mode (`#arena`)
![Live Arena](docs/screenshot-arena.png)

### 02 Neural Brain & XAI Inspector (`#brain`)
![Neural Brain & XAI](docs/screenshot-brain.png)

### 03 Evolution Analytics & Verified Benchmarks (`#analytics`)
![Evolution Analytics](docs/screenshot-analytics.png)

### 04 CBF Safety Guardrails & Genome Export (`#safety`)
![CBF Safety Guardrails](docs/screenshot-safety.png)

---

## Verified Pre-Evolved Learning & Responsible AI Benchmarks

All pre-evolved champion genomes in `src/data/champions.js` were trained using our own deterministic `EvolutionEngine` (`scripts/train-champions.js`, zero external libraries):

| Environment | Gen 0 → Champion Fitness | 10-Agent Swarm Gain (Tasks) | Extreme Stress CBF Safety Shield |
| :--- | :--- | :--- | :--- |
| **Wildfire Rescue** | `57.7 → 442.7` | `-160 → +415` (`5` extractions) | **`-100%` violations** (`130 → 0`) |
| **Warehouse Fleet** | `122.5 → 461.8` | `-273 → +104` (`8` orders) | **`-97.6%` violations** (`820 → 20`) |
| **Smart Traffic** | `-51.4 → 751.8` | `-874 → +251` (`36` crossings) | **`-70.4%` violations** (`710 → 210`) |

---

## Quickstart & Verification

```bash
# 1. Run all 38 automated tests (unit, ML learning proof, CBF safety, XAI, CLI & UI)
node --test tests/evoarena.test.js

# 2. Run reproducible headless neuroevolution + CBF safety benchmark CLI
node src/cli.js --env wildfire --gens 12 --json
node src/cli.js --all --gens 10

# 3. Serve the zero-build web application locally
python3 -m http.server 8080
# Open http://localhost:8080
```

## License

MIT — see [LICENSE](LICENSE).
