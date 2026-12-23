// PULSTAR simulator engine: the trained networks, reactor kinetics and a simple heat model. No drawing here.
// Works in the browser (window.Engine) and in node (module.exports) for testing.
//
// What happens each step, in plain words:
//  1. The four blades move toward where you set them (motor speed), or fall in if the reactor trips (scram).
//  2. The reactivity network (trained on 2,542 OpenMC runs of the whole core) says how far from critical the core
//     is, from the blade heights and the fuel and water temperatures. That is the only physics the AI supplies.
//  3. Point kinetics turns reactivity into power over time: neutrons multiply each generation (28.5 µs here), but
//     0.78 % of them are born seconds late from decaying fission products ("delayed neutrons", six groups), and
//     those late ones are what make a reactor slow enough for people and machines to control.
//  4. A two-node heat model: fission heats the fuel; the fuel heats the water around it; the cooling system carries
//     heat away to the pool. Hotter fuel and water feed back into step 2 (both make the core less reactive).
(function (root) {
  "use strict";

  // ---------- small dense networks (PyTorch Linear layers: y = W x + b, SiLU between) ----------
  function makeNet(params) {
    const layers = [];
    for (let i = 0; i < params.length; i += 2) {
      const W = params[i], b = params[i + 1];
      layers.push({ W: W.map((r) => Float64Array.from(r)), b: Float64Array.from(b) });
    }
    return layers;
  }
  const silu = (x) => x / (1 + Math.exp(-x));
  function runNet(layers, x) {
    let a = x;
    for (let l = 0; l < layers.length; l++) {
      const { W, b } = layers[l], out = new Float64Array(b.length);
      for (let i = 0; i < b.length; i++) {
        let s = b[i]; const w = W[i];
        for (let j = 0; j < a.length; j++) s += w[j] * a[j];
        out[i] = l < layers.length - 1 ? silu(s) : s;
      }
      a = out;
    }
    return a;
  }

  function Brain(data) {
    const nets = data.nets.map(makeNet), lo = data.lo, hi = data.hi;
    // x: [safety1, regulating, safety2, shim (cm withdrawn), fuel_K, water_K] -> reactivity in pcm (+ spread)
    this.inputs = data.inputs; this.lo = lo; this.hi = hi;
    this.eval = function (x) {
      const xs = x.map((v, i) => (Math.min(hi[i], Math.max(lo[i], v)) - lo[i]) / (hi[i] - lo[i]));
      let s = 0, s2 = 0;
      for (const n of nets) {
        const y = runNet(n, xs)[0] * data.y_sd + data.y_mean;
        s += y; s2 += y * y;
      }
      const m = s / nets.length;
      return { rho: m, spread: Math.sqrt(Math.max(0, s2 / nets.length - m * m)),
               outside: x.some((v, i) => v < lo[i] - 1e-6 || v > hi[i] + 1e-6) };
    };
  }

  function PowerShape(data) {
    const net = makeNet(data.nets[0]), K = data.K, lo = data.lo, hi = data.hi;
    const mean = Float64Array.from(data.pca_mean), comps = data.pca_components.map((r) => Float64Array.from(r));
    // -> { pins: 625 pin powers relative to the core average, axial: 12 slices bottom to top, relative }
    this.eval = function (x) {
      const xs = x.map((v, i) => (Math.min(hi[i], Math.max(lo[i], v)) - lo[i]) / (hi[i] - lo[i]));
      const y = runNet(net, xs).map((v, i) => v * data.sd[i] + data.mu[i]);
      const pins = Float64Array.from(mean);
      for (let k = 0; k < K; k++) { const c = comps[k], z = y[k]; for (let p = 0; p < pins.length; p++) pins[p] += z * c[p]; }
      let s = 0; for (const v of pins) s += v;
      const f = pins.length / s; for (let p = 0; p < pins.length; p++) pins[p] = Math.max(0, pins[p] * f);
      return { pins, axial: Array.from(y.slice(K)) };
    };
  }

  // ---------- the reactor ----------
  // Delayed neutron groups: relative yields and decay constants for U-235 thermal fission (Keepin's six groups),
  // scaled to the model's own beta-effective. The groups' split is textbook data, not from our OpenMC runs.
  const GROUP_A = [0.033, 0.219, 0.196, 0.395, 0.115, 0.042];
  const GROUP_L = [0.0124, 0.0305, 0.111, 0.301, 1.14, 3.01];   // 1/s

  // Heat model (ASSUMED, lumped; tuned so 1 MW lands on the state the checks used: fuel 418.2 K, water 313.7 K):
  const UO2_KG = 625 * Math.PI * 0.5371 ** 2 * 60.96 * 10.4 / 1000;   // 359 kg of fuel
  const HEAT = {
    Cf: UO2_KG * 1000 * 0.25,          // J/K   fuel heat capacity (UO2 ~0.25 J/g/K near room temperature)
    H: 1e6 / (418.2 - 313.7),          // W/K   fuel -> water (so 1 MW puts the fuel 104.5 K above the water)
    Cw: 2.0e5,                         // J/K   the water in and around the core (~48 litres)
    G: 1e6 / (313.7 - 294.15),         // W/K   cooling: 1 MW puts the core water 19.55 K above the pool
  };
  const SETTINGS = {
    driveSpeed: 0.5,        // cm/s blade motor speed (ASSUMED: ~2 minutes for the full 61 cm)
    scramDelay: 0.05,       // s before the blades start to fall
    scramTime: 0.6,         // s to fall the full 61 cm (ASSUMED)
    tripPower: 1.15e6,      // W  simulator trip on high power (illustrative, not NC State's setpoint)
    tripPeriod: 5.0,        // s  simulator trip on a short positive period (illustrative)
    source: 4.0,            // W/s startup neutron source strength (gives ~1 mW with all blades in)
    h: 1e-3,                // s  kinetics time step
    rhoEvery: 0.02,         // s  how often the network is asked during a step
  };
  const NAMES = ["safety1", "regulating", "safety2", "shim"];

  function Reactor(SIM) {
    this.brain = new Brain(SIM.brain);
    this.shape = new PowerShape(SIM.power);
    this.beta = SIM.facts.beta; this.Lambda = SIM.facts.Lambda;
    this.bi = GROUP_A.map((a) => a * this.beta);
    this.S = Object.assign({}, SETTINGS);
    this.travel = SIM.geo.travel;
    this.reset();
  }
  const R = Reactor.prototype;

  R.x = function (b, Tf, Tw) { return [b.safety1, b.regulating, b.safety2, b.shim, Tf, Tw]; };

  R.reset = function () {
    this.t = 0; this.Tpool = 294.15;
    this.blades = { safety1: 0, regulating: 0, safety2: 0, shim: 0 };
    this.target = Object.assign({}, this.blades);
    this.Tf = this.Tpool; this.Tw = this.Tpool;
    this.tripped = false; this.tripWhy = ""; this.scramAt = null;
    this.r = this.brain.eval(this.x(this.blades, this.Tf, this.Tw));
    // start at the source-driven level for this subcriticality, precursors in balance
    const rho = this.r.rho * 1e-5;
    this.P = rho < 0 ? this.S.source * this.Lambda / -rho : 1e-3;
    this.C = this.bi.map((b, i) => b * this.P / (this.Lambda * GROUP_L[i]));
    this.period = Infinity; this.bias = 0;
  };

  // put the core exactly critical at power P (W) with all four blades level, everything in balance
  R.setSteady = function (P) {
    this.tripped = false; this.tripWhy = ""; this.scramAt = null;
    this.Tw = this.Tpool + P / HEAT.G; this.Tf = this.Tw + P / HEAT.H;
    let lo = 0, hi = this.travel;
    for (let it = 0; it < 40; it++) {
      const m = (lo + hi) / 2, b = { safety1: m, regulating: m, safety2: m, shim: m };
      if (this.brain.eval(this.x(b, this.Tf, this.Tw)).rho > 0) hi = m; else lo = m;
    }
    const h = (lo + hi) / 2;
    this.blades = { safety1: h, regulating: h, safety2: h, shim: h };
    this.target = Object.assign({}, this.blades);
    this.P = P;
    this.C = this.bi.map((b, i) => b * P / (this.Lambda * GROUP_L[i]));
    this.r = this.brain.eval(this.x(this.blades, this.Tf, this.Tw));
    this.bias = -this.r.rho;   // tiny leftover so it sits exactly critical (shown in the About panel)
    this.period = Infinity;
    return h;
  };

  R.scram = function (why) {
    if (!this.tripped) { this.tripped = true; this.tripWhy = why; this.scramAt = this.t; }
  };
  R.clearTrip = function () {
    if (this.blades.safety1 + this.blades.regulating + this.blades.safety2 + this.blades.shim < 1e-6) {
      this.tripped = false; this.tripWhy = ""; this.scramAt = null;
      this.target = { safety1: 0, regulating: 0, safety2: 0, shim: 0 }; return true;
    }
    return false;
  };

  R.moveBlades = function (dt) {
    for (const n of NAMES) {
      if (this.tripped) {
        if (this.t - this.scramAt > this.S.scramDelay)
          this.blades[n] = Math.max(0, this.blades[n] - this.travel / this.S.scramTime * dt);
        this.target[n] = 0;
      } else {
        const d = this.target[n] - this.blades[n], m = this.S.driveSpeed * dt;
        this.blades[n] += Math.abs(d) <= m ? d : Math.sign(d) * m;
      }
    }
  };

  // advance the simulation by dt seconds
  R.step = function (dt) {
    const h = this.S.h, Lam = this.Lambda, beta = this.beta;
    let left = dt, sinceRho = this.S.rhoEvery;
    const P0 = this.P;
    while (left > 1e-12) {
      const k = Math.min(h, left); left -= k;
      this.t += k;
      this.moveBlades(k);
      sinceRho += k;
      if (sinceRho >= this.S.rhoEvery) {
        this.r = this.brain.eval(this.x(this.blades, this.Tf, this.Tw)); sinceRho = 0;
      }
      const rho = (this.r.rho + (this.bias || 0)) * 1e-5;
      // implicit (backward Euler) step of the kinetics equations: stable at any step size
      let num = this.P + k * this.S.source, den = 1 - k * (rho - beta) / Lam;
      const Cn = [];
      for (let i = 0; i < 6; i++) {
        const l = GROUP_L[i], f = 1 / (1 + l * k);
        num += k * l * this.C[i] * f;
        den -= k * l * f * k * this.bi[i] / Lam;
        Cn.push(f);
      }
      const Pn = Math.max(1e-9, num / den);
      for (let i = 0; i < 6; i++) this.C[i] = Cn[i] * (this.C[i] + k * this.bi[i] / Lam * Pn);
      this.P = Pn;
      // heat: fuel <- fission, fuel -> water, water -> pool (implicit in the same way)
      const q = HEAT.H * (this.Tf - this.Tw);
      this.Tf += k * (this.P - q) / HEAT.Cf;
      this.Tw += k * (q - HEAT.G * (this.Tw - this.Tpool)) / HEAT.Cw;
      if (!this.tripped) {
        if (this.P > this.S.tripPower) this.scram("high power");
      }
    }
    // reactor period: the time for power to grow by a factor e (shown as infinite when steady)
    const g = Math.log(this.P / P0) / dt;
    const inst = Math.abs(g) < 1e-6 ? Infinity : 1 / g;
    this.period = !isFinite(this.period) || !isFinite(inst) ? inst : 0.8 * this.period + 0.2 * inst;
    if (!this.tripped && this.period > 0 && this.period < this.S.tripPeriod && this.P > 1) this.scram("short period");
  };

  R.dollars = function () { return (this.r.rho + (this.bias || 0)) * 1e-5 / this.beta; };
  R.shapeNow = function () { return this.shape.eval(this.x(this.blades, this.Tf, this.Tw)); };

  const api = { Brain, PowerShape, Reactor, HEAT, SETTINGS, GROUP_A, GROUP_L, NAMES };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.Engine = api;
})(typeof window !== "undefined" ? window : globalThis);
