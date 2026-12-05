"""Basemaps for the day page's map: Esri raster tiles, no API key needed. Both carry Esri's own place names
(Thai and English), so the map and the satellite view read the same."""
import base64
import json

ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/{}/MapServer/tile/{{z}}/{{y}}/{{x}}"


def raster_style(*tiles: tuple, attribution: str) -> str:
    """A map style made of raster tile layers, bottom first, each given as (Esri service, opacity)."""
    sources = {f"t{i}": {"type": "raster", "tiles": [ESRI.format(name)], "tileSize": 256, "maxzoom": 19}
               for i, (name, _) in enumerate(tiles)}
    sources["t0"]["attribution"] = attribution
    layers = [{"id": f"t{i}", "type": "raster", "source": f"t{i}", "paint": {"raster-opacity": o}}
              for i, (_, o) in enumerate(tiles)]
    style = {"version": 8, "sources": sources, "layers": layers}
    return "data:application/json;base64," + base64.b64encode(json.dumps(style).encode()).decode()


TOPO = raster_style(("World_Topo_Map", 1), attribution="© Esri")
SATELLITE = raster_style(("World_Imagery", 1), ("Reference/World_Transportation", 0.7),
                         ("Reference/World_Boundaries_and_Places", 1),
                         attribution="Imagery © Esri, Maxar, Earthstar Geographics")
