# PULSTAR 1972 core: OpenMC model, neural surrogate and real-time simulator

Vincent Land

A pin-by-pin [OpenMC](https://openmc.org) model of NC State University's PULSTAR research reactor in its original
1972 Standard Core, validated against published measurements. 2,542 full-core Monte Carlo runs train a neural-network
surrogate that a browser simulator uses for reactivity and the pin-power map, coupled to point kinetics and a
two-node thermal model.

![Simulator](docs/simulator.png)

**Simulator:** [vincent-land.github.io/pulstar-openmc/sim](https://vincent-land.github.io/pulstar-openmc/sim/), or open `sim/index.html` locally. No server or build step is needed.

## Results

### Model vs. measurement

| Quantity | OpenMC (this work) | Measured | Reference model | Source |
|---|---|---|---|---|
| Fuel temperature coefficient, 21→145 °C | −2.87 ± 0.11 pcm/°C | −2.88 pcm/°C | MCNP −2.95 | S4 |
| Moderator temperature coefficient, at 41 °C | −3.8 pcm/°C | −4.12 pcm/°C | MCNP −4.05 | S4 |
| Effective delayed neutron fraction β<sub>eff</sub> | 0.00779 ± 0.00003 | 0.0073 | MCNP 0.00745 | S2, S4 |
| Neutron generation time Λ | 28.49 ± 0.02 µs | 26.8 µs (1973) | MCNP 30 | S2 |
| Peak-to-average power, at critical blade height | 2.54 | 2.80 | | S2 |
| Shutdown margin, all blades in | 12,186 pcm | ≥ 400 pcm (limit) | | S2 |

Also predicted, with no published measurement to compare against:
- Excess reactivity, cold, all blades out: +2,299 ± 10 pcm.
- Individual blade worths: Safety 1 4,500, Safety 2 2,813, Regulating 2,687, Shim 1,781 pcm.
- Cold critical bank height: 40.8 cm withdrawn.
- Safety 1 integral worth curve.

Full tables and figures: [`results/checks.md`](results/checks.md).

The moderator coefficient depends strongly on temperature: about 0 at 21 °C, −3.8 at 41 °C and −5.9 pcm/°C at 51 °C.
The table gives the value at the pool's operating temperature.

### Nuclear data validation: 382 ICSBEP benchmarks

![ICSBEP C/E](benchmarks/icsbep_ce.png)

OpenMC 0.16 with ENDF/B-VIII.0 on 382 critical experiments from the International Criticality Safety Benchmark
Evaluation Project. The models come from [mit-crpg/benchmarks](https://github.com/mit-crpg/benchmarks); natural carbon
was split into C-12/C-13, which ENDF/B-VIII.0 requires.

| | Cases | Mean C−E | RMS C−E | Within 2σ |
|---|---|---|---|---|
| All | 382 | +10 pcm | 455 pcm | 85 % |
| LEU thermal (closest to PULSTAR) | 38 | +119 pcm | 359 pcm | 71 % |

Per-category results: [`benchmarks/summary.md`](benchmarks/summary.md). Per-case results: [`benchmarks/icsbep_ce.csv`](benchmarks/icsbep_ce.csv).

### Surrogate

| Method | Test RMSE (256 unseen runs) | Probe RMSE (78 high-precision runs) |
|---|---|---|
| **Neural network ensemble (10 × 6-64-64-64-1)** | **46.8 pcm** | **22.3 pcm** |
| Gaussian process (RBF + white noise) | 46.6 pcm | 22.3 pcm |
| Cubic polynomial | 125.2 pcm | 79.2 pcm |
| OpenMC statistical noise in the test runs | 38.4 pcm | |

Reactivity spans −12,500 to +2,300 pcm over the input space. The network answers in about 0.3 ms, against 1–3 minutes
for one OpenMC run.

Slopes along the probe sweeps (pcm per cm, or per K):

| | Safety 1 | Regulating | Safety 2 | Shim | Fuel | Coolant |
|---|---|---|---|---|---|---|
| OpenMC | 92.7 | 55.0 | 58.5 | 35.7 | −2.70 | −3.27 |
| Network | 92.2 | 54.6 | 57.9 | 36.0 | −2.63 | −3.71 |

Figures: [parity](docs/parity.png), [learning curve](docs/learning.png), [probe sweeps](docs/probes.png).

## Method

**Model** (`pulstar_model.py`):
- **Fuel:** 25 bundles of 25 UO₂ pins (4.026 % U-235, 10.4 g/cm³) in Zircaloy-2, on a 1.331 × 1.539 cm rectangular
  lattice inside Zircaloy boxes.
- **Blades:** four Ag-In-Cd blades in aluminium guides, sitting in the water gaps between bundle columns 2|3 and 4|5.
- **Surroundings:** 40 cm of water around the core, vacuum boundary.
- **Data:** ENDF/B-VIII.0, temperatures interpolated between library points.
- **Sources:** every dimension carries a source tag, and the assumptions are listed by `assumptions()`.
- **Sensitivity checks:** raising the UO₂ density to 10.6 g/cm³ adds 157 ± 24 pcm. Using the SAR's absorber
  thickness changes the Safety 1 worth by 1 %.

**Kinetics and power distribution:**
- Iterated fission probability (IFP) tallies give β<sub>eff</sub> and Λ.
- A 625 pin × 12 axial slice fission-energy tally gives the power distribution.

**Training data** (`prep_brain.py`, `prep_brain_feedback.py`):
- **Inputs:** four blade heights (0–61 cm), fuel temperature (294–700 K) and coolant temperature (294–333 K).
- **Training points:** 2,048 scrambled-Sobol points, plus 160 extra points near the operating region aimed at the
  temperature effects (2× neutrons).
- **Test set:** 256 random points, never trained on.
- **Probes:** six 13-point one-at-a-time sweeps through the cold critical state, run with 4× neutrons.
- **Run size:** 40,000 neutrons × 300 batches (100 inactive) per run, on two CPU machines.

**Surrogate** (`training/train.py`):
- Ten MLPs predict reactivity, weighted by 1/σ² from each run's statistical uncertainty, with early stopping. The
  ensemble spread is shown as the uncertainty.
- Pin powers use a 16-component PCA with an MLP (`sim/train_power.py`): 1.2 % RMS error per pin.

**Simulator** (`sim/engine.js`):
- **Point kinetics:** six delayed groups (Keepin U-235 yields scaled to the model's β<sub>eff</sub>), backward Euler
  at 1 ms steps.
- **Thermal model:** two nodes (fuel and coolant), fit so that 1 MW gives the OpenMC full-power state (fuel 145 °C,
  coolant 40.6 °C).
- **Check:** +129 pcm (0.17 $) gives a stable period of 49 s, consistent with the inhour equation.

## Limitations

- **Assumed in the simulator:**
  - blade drive speed 0.5 cm/s and scram time 0.6 s;
  - startup source;
  - trip setpoints (115 % power, 5 s period). These are illustrative, not NC State's.
- **Not modelled:** xenon, burnup, the beryllium and graphite reflectors, and core changes after 1972.
- **Simplified geometry:** pin end hardware, grid plate and nozzles are simplified or omitted (see `assumptions()`).
- **Measured comparisons:** some come from a later core (Core 8, S4). The sources disagree on the historical moderator
  coefficient (S2: ≈ −7 pcm/°C).

## Layout

```
pulstar_model.py        OpenMC model of the core (geometry, materials, settings, tallies)
pin.py                  single-pin k-infinity study
prep_checks.py          the 30 validation runs; analyze_checks.py -> results/checks.md
prep_brain*.py          surrogate training campaign (2,542 runs)
training/               collect.py (statepoint -> JSON), make_dataset.py, train.py
benchmarks/             ICSBEP C/E analysis, figure, per-case CSV
sim/                    simulator: index.html, engine.js, data.js (generated by build.py), pin-power network
data/                   check results (JSON) and every surrogate run (pulstarbrain_k.csv)
paths.py                where campaign data lives (PULSTAR_CAMPAIGNS)
```

## Reproducing

1. **Set up OpenMC.** Install OpenMC 0.16 (`conda install -c conda-forge openmc=0.16`). Download the ENDF/B-VIII.0
   HDF5 library from openmc.org and set `OPENMC_CROSS_SECTIONS` to it.
2. **Make the run inputs.** `python prep_checks.py` writes the run inputs to `campaigns/core/jobs/`.
3. **Run and collect.** In each job folder, run `openmc`, then `python training/collect.py <job folder> <machine> <start time>`.
   Put the JSON in `campaigns/core/results/`.
4. **Analyse.** `python analyze_checks.py`.
5. **Train the surrogate.**
   - `python prep_brain.py`, then run the jobs as in step 3.
   - `python training/make_dataset.py dataset.npz`, then `python training/train.py dataset.npz out/`.
   - `python sim/build.py` rebuilds `sim/data.js`.

Steps 3 and 5 are the expensive part: about 100 CPU-hours of OpenMC in total.

## References

- **S1** NC State NRP, *Safety Analysis for Assessing 2 MW Power Upgrade for the NCSU PULSTAR Reactor*, Docket 50-297, 2019. NRC ADAMS ML19046A033.
- **S2** NC State, *Response to Request for Additional Information, Technical Specification Amendment 19, Use of 6% Enriched Fuel*, 2015, with updated SAR pages. NRC ADAMS ML15355A442.
- **S3** A. I. Hawari, *PULSTAR Reactor Power Upgrade from 1- to 2-MWth*, IGORR 2013.
- **S4** A. I. Hawari, J. L. Wormald, *Investigation of Mixed Enrichment Core Loadings for the PULSTAR Reactor*, IGORR 2014.
- **S5** A. C. Antunes Acosta Fernandes, *High-Fidelity Monte Carlo based Multi-physics Transient Modeling and Simulation*, PhD dissertation, NC State University, 2024.
- P. K. Romano et al., *OpenMC: A state-of-the-art Monte Carlo code for research and development*, Ann. Nucl. Energy 82 (2015) 90–97.
- D. A. Brown et al., *ENDF/B-VIII.0*, Nucl. Data Sheets 148 (2018) 1–142.
- NEA, *International Handbook of Evaluated Criticality Safety Benchmark Experiments* (ICSBEP).
- G. R. Keepin, *Physics of Nuclear Kinetics*, Addison-Wesley, 1965.

## Notes

This is an independent student project. It is not affiliated with or endorsed by NC State's Nuclear Reactor Program,
and it is not for operational use. The code was written with the help of Claude (Anthropic), an AI assistant.

Licence: MIT (code). Measurements quoted from public NRC filings, conference papers and a dissertation, as cited.
