import math
from typing import Any
import pydeck as pdk


def _to_float(val: Any, default: float | None = 0.0) -> float | None:
    try:
        if val is None or isinstance(val, bool):
            return default
        num = float(val)
        if not math.isfinite(num):
            return default
        return num
    except (TypeError, ValueError):
        return default


def _extract_lat_lon(
    row: dict,
    default_lat: float | None = 12.9285,
    default_lon: float | None = 80.1180,
) -> tuple[float | None, float | None]:
    lat = row.get("lat")
    if lat is None:
        lat = row.get("latitude")
    lon = row.get("lon")
    if lon is None:
        lon = row.get("longitude")
    if lon is None:
        lon = row.get("lng")

    lat_f = _to_float(lat, None)
    lon_f = _to_float(lon, None)

    if lat_f is not None and not (-90.0 <= lat_f <= 90.0):
        lat_f = None
    if lon_f is not None and not (-180.0 <= lon_f <= 180.0):
        lon_f = None

    if lat_f is None:
        lat_f = default_lat
    if lon_f is None:
        lon_f = default_lon
    return lat_f, lon_f


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius_km = 6371.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2.0) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(dlon / 2.0) ** 2
    )
    return 2.0 * radius_km * math.asin(min(1.0, math.sqrt(max(0.0, a))))


def _is_active_closure(closure: dict) -> bool:
    status = str(closure.get("status", "")).strip().lower()
    if status == "reopened":
        return False
    if "road_closed" in closure:
        return bool(closure.get("road_closed"))
    return status == "temporarily closed"


def _normalize_precision(row: dict) -> tuple[str, str]:
    status = str(row.get("geocode_status") or "").strip().lower()
    precision = str(row.get("precision") or "").strip().lower()
    if status == "city_fallback" or precision == "approximate":
        return "city_fallback", "approximate"
    if status == "exact" or precision == "exact":
        return "exact", "exact"
    return status or "dispatch_pin", precision or "exact"


def rank_hospitals_for_crash(
    crash_lat: float,
    crash_lon: float,
    hospitals: list[dict],
    closures: list[dict] | None = None,
    avg_speed_kmh: float = 32.0,
) -> list[dict]:
    """
    Rank hospitals dynamically from (crash_lat, crash_lon) using Haversine distance,
    active road-closure proximity penalties, ER status, and ICU availability.
    Skips records without valid finite coordinates (e.g., not_found / out_of_bounds).
    """
    c_lat = _to_float(crash_lat, 12.9285)
    c_lon = _to_float(crash_lon, 80.1180)
    if c_lat is None or c_lon is None:
        c_lat, c_lon = 12.9285, 80.1180

    active_closures = [cl for cl in (closures or []) if _is_active_closure(cl)]
    closure_coords: list[tuple[float, float, float]] = []
    for cl in active_closures:
        cl_lat, cl_lon = _extract_lat_lon(cl, None, None)
        if cl_lat is not None and cl_lon is not None:
            penalty = _to_float(cl.get("eta_penalty_min"), 6.0)
            closure_coords.append((cl_lat, cl_lon, 6.0 if penalty is None else penalty))

    speed_opt = _to_float(avg_speed_kmh, 32.0)
    speed = max(32.0 if speed_opt is None else speed_opt, 10.0)
    ranked: list[dict] = []

    for h in hospitals or []:
        row = dict(h)
        h_lat, h_lon = _extract_lat_lon(row, None, None)
        if h_lat is None or h_lon is None:
            continue

        dist_km = haversine_km(c_lat, c_lon, h_lat, h_lon)
        road_km = dist_km * 1.25
        base_eta_min = (road_km / speed) * 60.0

        closure_penalty_min = 0.0
        for cl_lat, cl_lon, cl_penalty in closure_coords:
            d_crash_cl = haversine_km(c_lat, c_lon, cl_lat, cl_lon)
            d_hosp_cl = haversine_km(h_lat, h_lon, cl_lat, cl_lon)
            if d_crash_cl <= 1.2 or (d_crash_cl + d_hosp_cl) <= dist_km * 1.15 + 0.6:
                closure_penalty_min = min(closure_penalty_min + cl_penalty, 25.0)

        er_status = str(row.get("er_status") or "Ready").strip()
        er_norm = er_status.lower()
        if er_norm in {"divert", "closed"}:
            er_penalty_min = 18.0
        elif er_norm in {"busy", "full"}:
            er_penalty_min = 6.0
        else:
            er_penalty_min = 0.0

        icu_val = _to_float(row.get("icu_beds"), 0.0)
        icu_beds = int(0 if icu_val is None else icu_val)
        icu_bonus_min = -1.5 if icu_beds >= 6 else (-0.5 if icu_beds >= 2 else 2.0)

        geocode_status, precision = _normalize_precision(row)
        fallback_penalty_min = 2.0 if geocode_status == "city_fallback" else 0.0

        effective_eta_min = max(
            1.0,
            base_eta_min + closure_penalty_min + er_penalty_min + icu_bonus_min + fallback_penalty_min,
        )

        row["lat"] = h_lat
        row["lon"] = h_lon
        row["icu_beds"] = icu_beds
        row["er_status"] = er_status
        row["geocode_status"] = geocode_status
        row["precision"] = precision
        row["distance_km"] = round(dist_km, 2)
        row["eta_min"] = round(effective_eta_min, 1)
        row["score"] = round(effective_eta_min, 2)
        ranked.append(row)

    ranked.sort(
        key=lambda item: (
            item["score"],
            item["distance_km"],
            0 if item["precision"] == "exact" else 1,
            -item["icu_beds"],
            str(item.get("name", "")),
        )
    )

    for idx, item in enumerate(ranked, start=1):
        item["rank"] = idx

    return ranked


def _compute_zoom(crash_lat: float, crash_lon: float, hospitals: list[dict]) -> float:
    if not hospitals:
        return 12.5
    max_deg = 0.0
    for h in hospitals:
        h_lat, h_lon = _extract_lat_lon(h, None, None)
        if h_lat is None or h_lon is None:
            continue
        max_deg = max(max_deg, abs(h_lat - crash_lat), abs(h_lon - crash_lon))
    if max_deg < 0.04:
        return 13.5
    if max_deg < 0.12:
        return 12.2
    if max_deg < 0.25:
        return 11.2
    return 10.2


def build_dispatch_deck(
    crash_lat: float,
    crash_lon: float,
    hospitals: list[dict],
    cases: list[dict] | None = None,
    closures: list[dict] | None = None,
    selected_hospital: str | None = None,
    map_style: str = "light",
) -> pdk.Deck:
    c_lat = _to_float(crash_lat, 12.9285)
    c_lon = _to_float(crash_lon, 80.1180)
    if c_lat is None or c_lon is None:
        c_lat, c_lon = 12.9285, 80.1180

    ranked = rank_hospitals_for_crash(c_lat, c_lon, hospitals, closures)
    hosp_by_name = {str(h.get("name", "")): h for h in ranked}

    crash_data = [
        {
            "name": "Crash / eCall Location",
            "lat": c_lat,
            "lon": c_lon,
            "rank": "-",
            "distance_km": 0.0,
            "eta_min": 0.0,
            "icu_beds": "-",
            "er_status": "Active",
            "precision_label": "Crash Pin",
        }
    ]

    hospital_data = []
    for h in ranked:
        is_selected = selected_hospital is not None and str(h.get("name")) == str(selected_hospital)
        is_fallback = h.get("geocode_status") == "city_fallback"
        if is_selected:
            color = [34, 197, 94, 235]
            radius = 260
        elif is_fallback:
            color = [251, 191, 36, 210]
            radius = 175
        else:
            color = [56, 189, 248, 220]
            radius = 190

        hospital_data.append(
            {
                "name": str(h.get("name", "Hospital")),
                "lat": float(h["lat"]),
                "lon": float(h["lon"]),
                "rank": h.get("rank", 0),
                "distance_km": h.get("distance_km", 0.0),
                "eta_min": h.get("eta_min", 0.0),
                "icu_beds": int(h.get("icu_beds", 0)),
                "er_status": str(h.get("er_status") or "Ready"),
                "precision_label": "Approx (city_fallback)" if is_fallback else "Exact / Pin",
                "color": color,
                "radius": radius,
            }
        )

    route_data = []
    target_names = set()
    for case in cases or []:
        h_name = str(case.get("hospital") or "")
        if h_name in hosp_by_name:
            target_names.add(h_name)
            h_row = hosp_by_name[h_name]
            is_green = bool(case.get("green_corridor", False))
            route_data.append(
                {
                    "source": [c_lon, c_lat],
                    "target": [float(h_row["lon"]), float(h_row["lat"])],
                    "color": [34, 197, 94, 230] if is_green else [148, 163, 184, 190],
                    "width": 6 if is_green else 3,
                    "label": f"Case Route -> {h_name}",
                }
            )

    if selected_hospital and selected_hospital in hosp_by_name and selected_hospital not in target_names:
        h_row = hosp_by_name[selected_hospital]
        route_data.append(
            {
                "source": [c_lon, c_lat],
                "target": [float(h_row["lon"]), float(h_row["lat"])],
                "color": [34, 197, 94, 235],
                "width": 6,
                "label": f"Selected Route -> {selected_hospital}",
            }
        )

    closure_data = []
    for cl in closures or []:
        if not _is_active_closure(cl):
            continue
        cl_lat, cl_lon = _extract_lat_lon(cl, None, None)
        if cl_lat is None or cl_lon is None:
            continue
        closure_data.append(
            {
                "name": str(cl.get("road_name") or "Road Hazard"),
                "severity": str(cl.get("severity") or "SEVERE"),
                "lat": cl_lat,
                "lon": cl_lon,
                "rank": "-",
                "distance_km": round(haversine_km(c_lat, c_lon, cl_lat, cl_lon), 2),
                "eta_min": _to_float(cl.get("eta_penalty_min"), 0.0),
                "icu_beds": "-",
                "er_status": str(cl.get("status") or "Closed"),
                "precision_label": "Road Hazard",
            }
        )

    layers = [
        pdk.Layer(
            "LineLayer",
            data=route_data,
            get_source_position="source",
            get_target_position="target",
            get_color="color",
            get_width="width",
            pickable=True,
        ),
        pdk.Layer(
            "ScatterplotLayer",
            data=hospital_data,
            get_position=["lon", "lat"],
            get_fill_color="color",
            get_radius="radius",
            pickable=True,
            stroked=True,
            get_line_color=[255, 255, 255, 255],
            line_width_min_pixels=2,
        ),
        pdk.Layer(
            "ScatterplotLayer",
            data=closure_data,
            get_position=["lon", "lat"],
            get_fill_color=[245, 158, 11, 230],
            get_radius=210,
            pickable=True,
            stroked=True,
            get_line_color=[15, 23, 42, 255],
            line_width_min_pixels=2,
        ),
        pdk.Layer(
            "ScatterplotLayer",
            data=crash_data,
            get_position=["lon", "lat"],
            get_fill_color=[239, 68, 68, 255],
            get_radius=280,
            pickable=True,
            stroked=True,
            get_line_color=[255, 255, 255, 255],
            line_width_min_pixels=3,
        ),
    ]

    style_norm = str(map_style or "light").strip().lower()
    map_provider_style = (
        pdk.map_styles.DARK if style_norm == "dark" else pdk.map_styles.LIGHT
    )

    view_state = pdk.ViewState(
        latitude=c_lat,
        longitude=c_lon,
        zoom=_compute_zoom(c_lat, c_lon, ranked),
        pitch=0,
        bearing=0,
    )

    tooltip = {
        "html": (
            "<b>{name}</b><br/>"
            "Rank: #{rank} | Dist: {distance_km} km | ETA: {eta_min} min<br/>"
            "ICU: {icu_beds} | ER: {er_status} | {precision_label}"
        ),
        "style": {"backgroundColor": "#0f172a", "color": "#f8fafc"},
    }

    return pdk.Deck(
        layers=layers,
        initial_view_state=view_state,
        map_style=map_provider_style,
        tooltip=tooltip,
    )