"""Numbers for the dashboard's week page: rain effect on car traffic (cars, buses, trucks), split by day type.

Same model as src/cctv/analysis_traffic.py (FE-OLS: congestion4 ~ wet + camera + hour + date FE, SE clustered by
camera), run on all days, weekdays only and weekends only, for rush hours and the rest of the day.
Needs statsmodels, so it runs outside the dashboard environment:

    python dashboard/build_rain_effect.py        ->  dashboard/rain_effect.json
"""
import json
from pathlib import Path

import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
OUT = Path(__file__).with_name("rain_effect.json")
PEAK_AM, PEAK_PM = (7, 9), (16, 19)          # as in analysis_traffic.py
DAYTYPES = {"all": None, "weekday": False, "weekend": True}


def effect(g: pd.DataFrame) -> dict:
    """Wet-road effect as % of the dry mean, with its 95% interval."""
    m = smf.ols("congestion4 ~ wet + C(camera_id) + C(hour) + C(date)", data=g).fit(
        cov_type="cluster", cov_kwds={"groups": g["camera_id"]})
    dry = g[g.wet == 0].congestion4.mean()
    return dict(pct=round(100 * float(m.params["wet"]) / dry, 1), ci=round(196 * float(m.bse["wet"]) / dry, 1),
                p=round(float(m.pvalues["wet"]), 3), n_wet=int(g.wet.sum()), n=int(len(g)))


def main():
    obs = pd.read_parquet(PROCESSED / "obs_10min.parquet")
    d = obs[obs.daylight.fillna(False) & obs.wet.notna()].copy()
    d["wet"] = d.wet.astype(int)
    d["peak"] = d.hour.between(*PEAK_AM) | d.hour.between(*PEAK_PM)
    out = {"peak_hours": [list(PEAK_AM), list(PEAK_PM)], "effect": {}}
    for name, wk in DAYTYPES.items():
        g = d if wk is None else d[d.weekend == wk]
        out["effect"][name] = {"peak": effect(g[g.peak]), "offpeak": effect(g[~g.peak]), "all": effect(g)}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out["effect"], indent=1))


if __name__ == "__main__":
    main()
