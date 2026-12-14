"""Read a config/*.yaml: the net, its POI file and start/goal (SUMO x, y or, with `coords: latlon`, [lat, lon])."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    """(cfg, net path, poi path, data dir). Paths in the config are relative to the repo root; the POI file defaults to
    huachiew.poi.xml beside the net, the data dir (demand/, runs/) to data/."""
    cfg = yaml.safe_load(Path(path).read_text())
    net_path = (ROOT / cfg["net"]).resolve()
    poi = (ROOT / cfg["poi"]).resolve() if "poi" in cfg else net_path.parent / "huachiew.poi.xml"
    return cfg, net_path, poi, ROOT / cfg.get("data", "data")


def point_xy(net, cfg, key):
    """cfg['start'] or cfg['goal'] as SUMO x, y."""
    a, b = cfg[key]
    if cfg.get("coords") == "latlon":
        return net.convertLonLat2XY(b, a)
    return a, b
