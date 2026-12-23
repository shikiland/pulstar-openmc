"""One PULSTAR fuel pin, alone, in an endless grid of identical pins: the first building block, and the first
"change and predict" study.

Run it:  python pin.py        (about 4 minutes on a laptop CPU)

The setup: a single pin in its rectangle of water (1.33096 x 1.53924 cm, PULSTAR's real spacing), with MIRROR
walls on all four sides. A neutron leaving through a wall comes back in, as if from a neighbour, so nothing leaks
away. OpenMC's k is then "k-infinity": the chain reaction's growth per generation in an endless reactor. A real
core leaks neutrons out of its edges, so its k is lower; that is why k-infinity of one pin comes out well above 1.

The four runs, and what to predict before looking:
  1. the cold pin, as built (21 C, 4.026 % enriched)
  2. enrichment 4 -> 6 %:   more U-235 to split.                          Prediction: k goes UP
  3. water 21 -> 41 C:      warmer water is less dense, so fewer hydrogen  Prediction: k goes DOWN a little
                            atoms slow the neutrons (PULSTAR's pins sit
                            in an "under-moderated" spot, so less water
                            hurts)
  4. fuel 21 -> 145 C:      the Doppler effect: U-238's absorption peaks   Prediction: k goes DOWN
                            get wider as the fuel's atoms jiggle faster,
                            so more neutrons are swallowed on the way down
                            in energy. This is the reactor's fastest
                            safety brake (it acts within milliseconds).
"""
import openmc
import pulstar_model as P

def pin_model(enrichment=P.ENRICHMENT, fuel_K=P.COLD_K, water_K=P.COLD_K, seed=1):
    m = P.make_materials(fuel_K=fuel_K, water_K=water_K, enrichment=enrichment)
    pellet = openmc.ZCylinder(r=P.PELLET_R)
    clad_in = openmc.ZCylinder(r=P.CLAD_IR)
    clad_out = openmc.ZCylinder(r=P.CLAD_OR)
    walls = openmc.model.RectangularPrism(P.PITCH_X, P.PITCH_Y, boundary_type="reflective")   # mirrors
    cells = [openmc.Cell(fill=m["fuel"], region=-pellet),
             openmc.Cell(fill=m["helium"], region=+pellet & -clad_in),
             openmc.Cell(fill=m["zircaloy"], region=+clad_in & -clad_out),
             openmc.Cell(fill=m["water"], region=+clad_out & -walls)]
    s = openmc.Settings()
    s.particles, s.batches, s.inactive, s.seed = 40000, 250, 50, seed
    s.temperature = {"method": "interpolation"}
    s.source = openmc.IndependentSource(space=openmc.stats.Box((-0.5, -0.5, -1), (0.5, 0.5, 1)),
                                        constraints={"fissionable": True})
    return openmc.Model(geometry=openmc.Geometry(cells), materials=openmc.Materials([*m.values()]), settings=s)


def k_of(model, folder):
    import os
    os.makedirs(folder, exist_ok=True)
    with openmc.StatePoint(model.run(cwd=folder, output=False)) as sp:
        return sp.keff


if __name__ == "__main__":
    runs = [("1 cold, as built", {}),
            ("2 enrichment 6 %", {"enrichment": 6.0}),
            ("3 water 41 C", {"water_K": 314.15}),
            ("4 fuel 145 C", {"fuel_K": 418.15})]
    base = None
    for i, (label, change) in enumerate(runs):
        k = k_of(pin_model(seed=11 + i, **change), f"runs/pin/{i + 1}")
        rho = (k - 1) / k * 1e5                       # reactivity in pcm
        if base is None:
            base = rho
            print(f"{label:22s} k-inf = {k.nominal_value:.5f} +/- {k.std_dev:.5f}")
        else:
            d = rho - base
            print(f"{label:22s} k-inf = {k.nominal_value:.5f} +/- {k.std_dev:.5f}   change: "
                  f"{d.nominal_value:+.0f} +/- {d.std_dev:.0f} pcm")
