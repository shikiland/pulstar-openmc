"""NC State's PULSTAR research reactor in OpenMC: the 1972 "Standard Core".

Every number below carries its source tag; the sources (S1-S5) are listed under References in README.md.

What PULSTAR is, in one paragraph
---------------------------------
A 1 MW pool-type research reactor: 25 square fuel bundles (5 x 5) sitting at the bottom of a pool of ordinary
water. Each bundle is a Zircaloy box holding 25 fuel pins (5 x 5). A pin is a Zircaloy-2 tube filled with
uranium-dioxide pellets, 4 % of the uranium being the fissile kind (U-235). The water does two jobs: it carries the
heat away, and it slows the fast neutrons born in fission down to "thermal" speed, where U-235 is far more likely to
split. Four flat control blades of silver-indium-cadmium (strong neutron absorbers) slide up and down in water
channels between bundle columns; pulling them out lets the chain reaction grow.

The 1972 Standard Core is used because it was all FRESH fuel at a lab-measured 4.026 % (S4): no burnup history to
guess. Fuel in grid positions A1-E5, no reflector blocks, water all round (S5 Fig 35).

Coordinates (cm): x across the grid columns 1..5 (left to right), y across the rows A..E (A at the top, +y),
z up, with z = 0 at the bottom of the fuel. The core is centred on x = y = 0.

The parts that are ASSUMED (not published) are marked "ASSUMED" and listed in assumptions(); each one can be
tested by changing it and rerunning (the "change and predict" habit).
"""
import numpy as np
import openmc

# =====================================================================================================================
# Dimensions, cm. Inches are converted with 2.54 exactly.
# =====================================================================================================================
# --- fuel pin (S2 SAR Table 1-1, S5) ---
PELLET_R = 1.0742 / 2           # pellet diameter 0.423 in
GAP = 0.02159 / 2               # diametral helium gap 0.0085 in -> radial gap
CLAD_IR = PELLET_R + GAP        # inside of the cladding tube
CLAD_OR = 1.20015 / 2           # pin outside diameter 0.4725 in; wall 0.0205 in (S5) = CLAD_OR - CLAD_IR
FUEL_H = 60.96                  # active (fuel) length 24 in
PIN_H = 66.04                   # whole pin 26 in
END_PLUG = 1.27                 # ASSUMED: 0.5 in solid Zircaloy plug at each end ...
PLENUM = PIN_H - FUEL_H - 2 * END_PLUG   # ... and the rest (2.54 cm) a helium space above the pellets

# --- pin lattice inside a bundle: rectangular, not square (S2, S5) ---
PITCH_X = 1.33096               # 0.524 in  (along a bundle's short side)
PITCH_Y = 1.53924               # 0.606 in  (along its long side)

# --- bundle box (S2, S5): 5 x PITCH fills the inside exactly ---
BOX_IN_X = 6.6548               # 2.620 in = 5 x PITCH_X
BOX_IN_Y = 7.6962               # 3.030 in = 5 x PITCH_Y
BOX_WALL = 0.1524               # 0.060 in
BOX_OUT_X = BOX_IN_X + 2 * BOX_WALL
BOX_OUT_Y = BOX_IN_Y + 2 * BOX_WALL
BOX_GAP = 0.1016                # 0.040 in of water between neighbouring boxes
BOX_Z = (-15.0, 80.0)           # ASSUMED: the box walls run from 15 cm below to ~19 cm above the fuel (a bundle is
                                # about 38 in long, S2; exactly where the fuel sits in it is not published)

# --- control blades and their aluminium guides (S2 SAR vs S5 thesis: the thesis numbers are used) ---
GUIDE_T = 1.1176                # guide (shroud) thickness 0.44 in  (SAR: 0.43 in)
GUIDE_W = 16.1036               # guide width 6.34 in: spans two bundles plus the gap between them
GUIDE_GAP = 0.1524              # 0.060 in of water between a bundle box and a blade guide
ABS_T = 0.4752                  # absorber thickness (thesis table; thesis text says 0.46, SAR 0.18 in = 0.457)
ABS_W = 12.3190                 # absorber width 4.85 in
ABS_H = 61.0                    # absorber length, the same as the fuel (S5)
ABS_CLEAR = 0.15875             # absorber-to-guide clearance (thesis; the SAR's 0.00625 in is 10x smaller)
GUIDE_WALL = (GUIDE_T - ABS_T - 2 * ABS_CLEAR) / 2   # ASSUMED from the above: 0.162 cm aluminium walls
BLADE_TRAVEL = 61.0             # 0 = fully in (absorber bottom at the fuel bottom, ASSUMED), 61 = fully out

# --- the core grid. Columns 1-5 along x; the two blade channels are between columns 2|3 and 4|5 (S5 Figs 35-36).
#     A normal gap between boxes is BOX_GAP; a blade channel is gap + guide + gap. Check: the core comes out
#     37.85 x 40.41 cm = 14.9 x 15.9 in, matching the SAR's 15 x 15 7/8 in (S2).
CHANNEL = 2 * GUIDE_GAP + GUIDE_T
COL_GAPS = [BOX_GAP, CHANNEL, BOX_GAP, CHANNEL]      # between columns 1|2, 2|3, 3|4, 4|5
ROW_GAPS = [BOX_GAP] * 4                             # between rows A|B ... D|E
ROWS = "ABCDE"

# The blades: which channel (between columns c and c+1) and which two rows each one covers (S5 Figs 35-36)
BLADES = {"safety1": (2, "BC"), "regulating": (2, "DE"), "safety2": (4, "BC"), "shim": (4, "DE")}

# --- the pool around the core ---
WATER_SIDE = 40.0               # ASSUMED: 40 cm of water beyond the core on each side. Water is so good at
WATER_BELOW = 40.0              # absorbing neutrons that 30+ cm already looks infinite to the core; the real
WATER_ABOVE = 40.0              # pool is far bigger (6 m of water above the core, S1)

# --- conditions ---
ENRICHMENT = 4.026              # wt% U-235, assayed, 1972 fresh core (S4)
UO2_DENSITY = 10.4              # g/cm3: matches the published 359 kg of UO2 in 625 pins (S5; SAR says 10.5-10.76)
COLD_K = 294.15                 # 21 C, "cold clean" (S4)
POOL_PRESSURE_MPA = 0.16        # ~1 atm + ~6 m of water above the core


def column_centres():
    """x centre of each bundle column, with the core centred on x = 0"""
    edges, x = [], 0.0
    for i in range(5):
        edges.append(x + BOX_OUT_X / 2)
        x += BOX_OUT_X + (COL_GAPS[i] if i < 4 else 0)
    return np.array(edges) - x / 2


def row_centres():
    """y centre of each bundle row, row A at the top (+y)"""
    ys, y = [], 0.0
    for i in range(5):
        ys.append(y + BOX_OUT_Y / 2)
        y += BOX_OUT_Y + (ROW_GAPS[i] if i < 4 else 0)
    return (y / 2) - np.array(ys)


def core_size():
    return (5 * BOX_OUT_X + sum(COL_GAPS), 5 * BOX_OUT_Y + sum(ROW_GAPS))


# =====================================================================================================================
# Materials
# =====================================================================================================================
def make_materials(fuel_K=COLD_K, water_K=COLD_K, enrichment=ENRICHMENT, uo2_density=UO2_DENSITY):
    m = {}
    # Uranium dioxide fuel. add_element with an enrichment also adds the small U-234 and U-236 that always come
    # with enriched uranium (OpenMC's standard correlation), so this is more realistic than U-235 + U-238 alone.
    uo2 = openmc.Material(name="UO2 fuel")
    uo2.add_element("U", 1.0, enrichment=enrichment)
    uo2.add_element("O", 2.0)
    uo2.set_density("g/cm3", uo2_density)
    uo2.temperature = fuel_K
    m["fuel"] = uo2

    he = openmc.Material(name="helium (gap and plenum)")
    he.add_element("He", 1.0)
    he.set_density("g/cm3", 0.00018)      # helium near room conditions
    he.temperature = fuel_K
    m["helium"] = he

    # Zircaloy-2: zirconium with a little tin, iron, chromium and nickel (the standard ASTM B811 recipe, weight %).
    # Zirconium is used for cladding because it barely absorbs neutrons.
    zr2 = openmc.Material(name="Zircaloy-2")
    for el, w in (("Sn", 1.45), ("Fe", 0.135), ("Cr", 0.10), ("Ni", 0.055), ("Zr", 98.26)):
        zr2.add_element(el, w, "wo")
    zr2.set_density("g/cm3", 6.55)
    zr2.temperature = water_K
    m["zircaloy"] = zr2

    # Pool water. Its density follows its temperature (hotter water is thinner: fewer hydrogen atoms to slow
    # neutrons). c_H_in_H2O = how hydrogen bound in a water molecule scatters slow neutrons (it matters a lot).
    water = openmc.Material(name="pool water")
    water.add_element("H", 2.0)
    water.add_element("O", 1.0)
    water.set_density("g/cm3", openmc.data.water_density(water_K, POOL_PRESSURE_MPA))
    water.add_s_alpha_beta("c_H_in_H2O")
    water.temperature = water_K
    m["water"] = water

    # Aluminium 6061 (blade guides): typical composition, weight %. ASSUMED alloy (the sources say "aluminium").
    al = openmc.Material(name="aluminium 6061")
    for el, w in (("Mg", 1.0), ("Si", 0.6), ("Fe", 0.35), ("Cu", 0.28), ("Cr", 0.2), ("Al", 97.57)):
        al.add_element(el, w, "wo")
    al.set_density("g/cm3", 2.70)
    al.temperature = water_K
    m["aluminium"] = al

    # Silver-indium-cadmium 80-15-5 (S2, S5): the blades' absorber. All three soak up neutrons at different
    # energies, which is why the mix is used. The thin tin-nickel coating is left out (ASSUMED negligible).
    aic = openmc.Material(name="Ag-In-Cd 80-15-5")
    for el, w in (("Ag", 80.0), ("In", 15.0), ("Cd", 5.0)):
        aic.add_element(el, w, "wo")
    aic.set_density("g/cm3", 10.17)
    aic.temperature = water_K
    m["absorber"] = aic
    return m


# =====================================================================================================================
# Geometry
# =====================================================================================================================
def box(x0, x1, y0, y1, z0=None, z1=None):
    """region inside an axis-aligned box (z limits optional)"""
    r = +openmc.XPlane(x0) & -openmc.XPlane(x1) & +openmc.YPlane(y0) & -openmc.YPlane(y1)
    if z0 is not None:
        r &= +openmc.ZPlane(z0) & -openmc.ZPlane(z1)
    return r


def make_pin(m):
    """one fuel pin, infinite water around it (the bundle lattice cuts it to its square)"""
    pellet = openmc.ZCylinder(r=PELLET_R)
    clad_in = openmc.ZCylinder(r=CLAD_IR)
    clad_out = openmc.ZCylinder(r=CLAD_OR)
    z = [openmc.ZPlane(v) for v in (-END_PLUG, 0.0, FUEL_H, FUEL_H + PLENUM, FUEL_H + PLENUM + END_PLUG)]
    fuel_z = +z[1] & -z[2]
    cells = [
        openmc.Cell(name="fuel", fill=m["fuel"], region=-pellet & fuel_z),
        openmc.Cell(name="gap", fill=m["helium"], region=+pellet & -clad_in & fuel_z),
        openmc.Cell(name="plenum", fill=m["helium"], region=-clad_in & +z[2] & -z[3]),
        openmc.Cell(name="end plugs", fill=m["zircaloy"], region=-clad_in & ((+z[0] & -z[1]) | (+z[3] & -z[4]))),
        openmc.Cell(name="cladding", fill=m["zircaloy"], region=+clad_in & -clad_out & +z[0] & -z[4]),
        openmc.Cell(name="water around pin", fill=m["water"], region=+clad_out | -z[0] | +z[4]),
    ]
    return openmc.Universe(name="fuel pin", cells=cells), cells[0]


def make_bundle(m, pin):
    """a Zircaloy box holding a 5 x 5 lattice of pins; centred on its own origin"""
    water_u = openmc.Universe(cells=[openmc.Cell(fill=m["water"])])
    lat = openmc.RectLattice(name="5x5 pins")
    lat.pitch = (PITCH_X, PITCH_Y)
    lat.lower_left = (-BOX_IN_X / 2, -BOX_IN_Y / 2)
    lat.universes = [[pin] * 5 for _ in range(5)]
    lat.outer = water_u
    inside = box(-BOX_IN_X / 2, BOX_IN_X / 2, -BOX_IN_Y / 2, BOX_IN_Y / 2)
    zwall = +openmc.ZPlane(BOX_Z[0]) & -openmc.ZPlane(BOX_Z[1])
    cells = [
        openmc.Cell(name="pins", fill=lat, region=inside),
        openmc.Cell(name="box wall", fill=m["zircaloy"], region=~inside & zwall),
        openmc.Cell(name="water above/below box", fill=m["water"], region=~inside & ~zwall),
    ]
    return openmc.Universe(name="fuel bundle", cells=cells)


def make_blade(m, withdrawn_cm):
    """one blade in its aluminium guide, centred on its own origin. withdrawn_cm: 0 = fully in, 61 = fully out."""
    w = float(np.clip(withdrawn_cm, 0.0, BLADE_TRAVEL))
    outer = box(-GUIDE_T / 2, GUIDE_T / 2, -GUIDE_W / 2, GUIDE_W / 2)
    inner = box(-GUIDE_T / 2 + GUIDE_WALL, GUIDE_T / 2 - GUIDE_WALL,
                -GUIDE_W / 2 + GUIDE_WALL, GUIDE_W / 2 - GUIDE_WALL)
    absorber = box(-ABS_T / 2, ABS_T / 2, -ABS_W / 2, ABS_W / 2, w, w + ABS_H)
    zguide = +openmc.ZPlane(BOX_Z[0]) & -openmc.ZPlane(BOX_Z[1])
    cells = [
        openmc.Cell(name="blade absorber", fill=m["absorber"], region=absorber),
        openmc.Cell(name="blade guide wall", fill=m["aluminium"], region=outer & ~inner & zguide),
        openmc.Cell(name="water in/around guide", fill=m["water"], region=~absorber & ~(outer & ~inner & zguide)),
    ]
    return openmc.Universe(name=f"blade at {w:.1f} cm out", cells=cells)


def make_geometry(m, blades):
    """the whole core in its pool. blades: dict name -> cm withdrawn"""
    pin, fuel_cell = make_pin(m)
    bundle = make_bundle(m, pin)
    xc, yc = column_centres(), row_centres()
    X, Y = core_size()
    z_lo, z_hi = -WATER_BELOW, FUEL_H + WATER_ABOVE

    # Cut the core box into a 9 x 9 grid of plain rectangles: 5 bundle columns + 4 gaps across, the same down.
    # Each rectangle is a bundle, a blade guide, or water. (Simple boxes keep the neutron tracking fast.)
    xe = sorted(set(round(v, 9) for v in [-X / 2, X / 2] + [x + s * BOX_OUT_X / 2 for x in xc for s in (-1, 1)]))
    ye = sorted(set(round(v, 9) for v in
                    [-Y / 2, Y / 2] + [y + s * BOX_OUT_Y / 2 for y in yc for s in (-1, 1)]), reverse=True)
    cells = []
    blade_rows = {}
    for name, (col, rows) in BLADES.items():
        blade_rows[(col, rows)] = name
    for i in range(len(xe) - 1):          # 9 x-intervals: even = bundle column, odd = gap/channel
        for j in range(len(ye) - 1):      # 9 y-intervals (top to bottom): even = bundle row, odd = gap
            x0, x1, y1, y0 = xe[i], xe[i + 1], ye[j], ye[j + 1]
            region = box(x0, x1, y0, y1)
            if i % 2 == 0 and j % 2 == 0:
                c = openmc.Cell(name=f"bundle {ROWS[j // 2]}{i // 2 + 1}", fill=bundle, region=region)
                c.translation = (xc[i // 2], yc[j // 2], 0.0)
                cells.append(c)
            elif i % 2 == 1 and COL_GAPS[i // 2] == CHANNEL and j in (2, 6):
                # a blade guide spans two rows and the gap between them: rows B-C (y-intervals 2..4) or D-E (6..8)
                col, rows = i // 2 + 1, "BC" if j == 2 else "DE"
                name = blade_rows[(col, rows)]
                yb0, yb1 = ye[j + 3], ye[j]
                c = openmc.Cell(name=f"blade {name}", fill=make_blade(m, blades[name]), region=box(x0, x1, yb0, yb1))
                c.translation = ((x0 + x1) / 2, (yb0 + yb1) / 2, 0.0)
                cells.append(c)
            elif i % 2 == 1 and COL_GAPS[i // 2] == CHANNEL and j in (3, 4, 7, 8):
                continue                  # inside a blade guide's rectangle, already made
            else:
                cells.append(openmc.Cell(name="water gap", fill=m["water"], region=region))

    core_region = box(-X / 2, X / 2, -Y / 2, Y / 2)
    core_u = openmc.Universe(cells=cells)
    world = openmc.model.RectangularParallelepiped(-X / 2 - WATER_SIDE, X / 2 + WATER_SIDE,
                                                   -Y / 2 - WATER_SIDE, Y / 2 + WATER_SIDE,
                                                   z_lo, z_hi, boundary_type="vacuum")
    root = [openmc.Cell(name="core", fill=core_u, region=core_region & -world),
            openmc.Cell(name="pool water", fill=m["water"], region=~core_region & -world)]
    bundles = [c for c in cells if c.name.startswith("bundle ")]
    return openmc.Geometry(root), fuel_cell, bundles


def all_out():
    return {b: BLADE_TRAVEL for b in BLADES}


def all_in():
    return {b: 0.0 for b in BLADES}


def bank(h):
    """all four blades at the same height (cm withdrawn): how an operator usually holds the core critical"""
    return {b: h for b in BLADES}


def build(blades=None, fuel_K=COLD_K, water_K=COLD_K, particles=20000, batches=150, inactive=50, seed=1,
          kinetics=False, power_map=False, **material_changes):
    """The complete OpenMC model. blades: dict of cm withdrawn per blade (missing ones fully out).
    kinetics=True adds the IFP tallies for beta-effective and the neutron generation time.
    power_map=True tallies fission energy in every one of the 625 fuel pins."""
    b = all_out()
    b.update(blades or {})
    m = make_materials(fuel_K, water_K, **material_changes)
    geometry, fuel_cell, bundle_cells = make_geometry(m, b)
    s = openmc.Settings()
    s.particles, s.batches, s.inactive, s.seed = particles, batches, inactive, seed
    X, Y = core_size()
    # first guess of where fission neutrons start: anywhere in the fuel (OpenMC then lets it settle in the
    # inactive batches, which are thrown away)
    s.source = openmc.IndependentSource(space=openmc.stats.Box((-X / 2, -Y / 2, 0), (X / 2, Y / 2, FUEL_H)),
                                        constraints={"fissionable": True})
    s.temperature = {"method": "interpolation"}
    # Shannon entropy of the source on a coarse mesh: it should go flat during the inactive batches; if it is
    # still drifting, the answer is not trustworthy yet ("source convergence")
    em = openmc.RegularMesh()
    em.lower_left, em.upper_right, em.dimension = (-X / 2, -Y / 2, 0), (X / 2, Y / 2, FUEL_H), (10, 10, 6)
    s.entropy_mesh = em
    tallies = openmc.Tallies()
    if kinetics:
        s.ifp_n_generation = 10       # how many generations back a neutron's "ancestry" is followed (IFP method)
        t = openmc.Tally(name="kinetics")
        t.scores = ["ifp-time-numerator", "ifp-beta-numerator", "ifp-denominator"]
        tallies.append(t)
    if power_map:
        # every one of the 625 pins, in 12 slices up the fuel height: the measured peak-to-average (2.80) is the
        # hottest SPOT, which includes the power's bulge in the middle of the core's height, not just the
        # hottest pin on average
        zm = openmc.RegularMesh()
        zm.lower_left, zm.upper_right, zm.dimension = (-X / 2, -Y / 2, 0.0), (X / 2, Y / 2, FUEL_H), (1, 1, 12)
        t = openmc.Tally(name="pin power")
        t.filters = [openmc.DistribcellFilter(fuel_cell), openmc.MeshFilter(zm)]
        t.scores = ["kappa-fission"]          # energy released by fission
        tallies.append(t)
        t = openmc.Tally(name="bundle power")  # each of the 25 bundles: the measured map is per bundle (S4)
        t.filters = [openmc.CellFilter(bundle_cells)]
        t.scores = ["kappa-fission"]
        tallies.append(t)
    return openmc.Model(geometry=geometry, materials=openmc.Materials(geometry.get_all_materials().values()),
                        settings=s, tallies=tallies or None)


def assumptions():
    return [
        "Fuel: UO2 at 10.4 g/cm3 (matches the published fuel mass; the SAR's 10.5-10.76 is the alternative)",
        "Pin ends: 0.5 in Zircaloy plug at each end, 1 in helium plenum above the fuel",
        f"Bundle box walls from z = {BOX_Z[0]} to {BOX_Z[1]} cm; nozzles, grid plate and spacers left out",
        "Blades: thesis dimensions (absorber 0.4752 cm thick); tin-nickel coating left out; "
        "fully in = absorber bottom level with the fuel bottom",
        "Blade guides: thin aluminium 6061 walls (0.162 cm) all round",
        "Pool: 40 cm of water around, below and above the core; beam tubes, exposure ports and plugs left out",
        "Water at 0.16 MPa; all non-fuel materials at the water temperature",
        "Nuclear data: ENDF/B-VIII.0 (NC State's MCNP models used ENDF/B-VII.1)",
    ]
