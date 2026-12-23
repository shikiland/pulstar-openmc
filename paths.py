"""Where the run data lives. Set PULSTAR_CAMPAIGNS to the folder holding the campaign folders (core, icsbep,
pulstarbrain): each has campaign.json, jobs/ (OpenMC inputs) and results/ (one JSON per finished run).
Default: ./campaigns next to this file."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
CAMPAIGNS = os.environ.get("PULSTAR_CAMPAIGNS", os.path.join(HERE, "campaigns"))
