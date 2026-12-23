# PULSTAR 1972 Standard Core in OpenMC: checks against NC State's measurements

OpenMC 0.16.0, ENDF/B-VIII.0. 30 of 21 check runs finished. Model: `pulstar_model.py`.

## Reactivity

| Quantity | OpenMC | NC State (measured or published) |
|---|---|---|
| k, all blades out, 21 °C | 1.02353 ± 0.00010 | design calculation 1.0178 (S2, 1960s, not a measurement) |
| Excess reactivity (all out) | +2299 ± 10 pcm | limit ≤ 3970 pcm (S2); Core 8 measured ~2600 (later, burned fuel + beryllium, not directly comparable) |
| All four blades in | -12186 ± 23 pcm | shutdown margin must be ≥ 400 pcm (S2) |
| safety1 blade worth (alone) | +4500 ± 21 pcm | |
| safety2 blade worth (alone) | +2813 ± 20 pcm | |
| regulating blade worth (alone) | +2687 ± 20 pcm | |
| shim blade worth (alone) | +1781 ± 20 pcm | |
| All four blades together | +14485 ± 25 pcm | |
| Same reference, other seed, std precision | -29 ± 20 pcm difference | should be 0 within the ± |

## Temperature feedback

| Quantity | OpenMC | Measured | Source |
|---|---|---|---|
| Fuel (Doppler) coefficient, 21→145 °C | -2.87 ± 0.11 pcm/°C | −2.88 pcm/°C (MCNP −2.95) | S4 |
| Fuel 21→327 °C, total | -858 ± 14 pcm | (Doppler weakens as T rises: ~√T) | |
| Moderator coefficient, 21→41 °C | -0.86 ± 0.69 pcm/°C | −4.12 pcm/°C (S4); SAR historical ≈ −7.0 pcm/°C (S2): sources disagree | S4, S2 |
| Moderator coefficient, 21→57 °C | -3.29 ± 0.38 pcm/°C | −4.12 pcm/°C (S4); SAR historical ≈ −7.0 pcm/°C (S2): sources disagree | S4, S2 |
| Moderator coefficient from a curve through all water runs | 21 °C: +0.43, 31 °C: -1.69, 41 °C: -3.81, 51 °C: -5.93, 71 °C: -10.17 pcm/°C | −4.12 pcm/°C (S4) | the effect grows as the water warms |
| Cold → 1 MW state (fuel 145 °C, water 40.5 °C) | -348 ± 13 pcm | budget: moderator 140 + power defect 330 = 470 pcm (S2 Table 3-2) | S2 |

## Kinetics and power shape

| Quantity | OpenMC | Measured | Source |
|---|---|---|---|
| β-effective (delayed neutron fraction) | 0.00779 ± 0.00003 | 0.0073 (SAR); MCNP 0.00745 ± 0.0005 | S2, S4 |
| Neutron generation time | 28.49 ± 0.02 µs | 26.8 µs measured 15 Mar 1973 (MCNP 30) | S2 |
| Peak-to-average power (hottest of 625 pins) | 1.74 | 2.80 (lucite wand, Standard Core) | S2 |
| Hottest bundle / average | 1.35 ± 0.00 (C3) | (Core 8 map only, S4) | |

![bundle map](bundle_map.png) (white lines: the blade channels)

## Safety #1 worth curve

| Withdrawn (cm) | Reactivity released |
|---|---|
| 0.0 | 0.0 % |
| 7.6 | 4.6 % |
| 15.2 | 14.9 % |
| 22.9 | 33.7 % |
| 30.5 | 53.9 % |
| 38.1 | 72.4 % |
| 45.7 | 86.6 % |
| 53.3 | 96.1 % |
| 61.0 | 100.0 % |

![S-curve](s_curve.png)

## All four blades together: the critical height

| Blades withdrawn (cm) | Reactivity | Hottest pin / average | Hottest spot / average (pin x 5 cm slice) |
|---|---|---|---|
| 15.0 | -9102 ± 22 pcm | 2.12 | 2.77 |
| 20.0 | -6953 ± 21 pcm | 2.01 | 2.80 |
| 25.0 | -4794 ± 22 pcm | 1.89 | 2.74 |
| 30.0 | -2955 ± 19 pcm | 1.81 | 2.64 |
| 35.0 | -1441 ± 21 pcm | 1.76 | 2.64 |
| 40.0 | -203 ± 19 pcm | 1.72 | 2.54 |

Exactly critical (cold, clean, all four blades level) at **40.8 cm withdrawn** (blades 248 pcm per cm there). Peaking at that height: hottest pin 1.72, hottest spot 2.54 vs NC State's measured **2.80**. Our spot is a 5 cm slice of a pin, an average over its length, so it reads a little lower than a point measurement.

![bank curve](bank_curve.png)

## How much the main assumptions matter

| Change | Effect |
|---|---|
| UO2 density 10.4 → 10.6 g/cm³ | +157 ± 24 pcm on k |
| Absorber 0.4752 → 0.457 cm (SAR) | Safety #1 worth +4445 ± 21 pcm vs +4500 ± 21 pcm |

## Assumptions in the model

- Fuel: UO2 at 10.4 g/cm3 (matches the published fuel mass; the SAR's 10.5-10.76 is the alternative)
- Pin ends: 0.5 in Zircaloy plug at each end, 1 in helium plenum above the fuel
- Bundle box walls from z = -15.0 to 80.0 cm; nozzles, grid plate and spacers left out
- Blades: thesis dimensions (absorber 0.4752 cm thick); tin-nickel coating left out; fully in = absorber bottom level with the fuel bottom
- Blade guides: thin aluminium 6061 walls (0.162 cm) all round
- Pool: 40 cm of water around, below and above the core; beam tubes, exposure ports and plugs left out
- Water at 0.16 MPa; all non-fuel materials at the water temperature
- Nuclear data: ENDF/B-VIII.0 (NC State's MCNP models used ENDF/B-VII.1)
