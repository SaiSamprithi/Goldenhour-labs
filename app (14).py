import io
import json
from pathlib import Path
import pickle
import sqlite3
import textwrap
import time
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import streamlit as st

import database as db
from map_layer import build_dispatch_deck, rank_hospitals_for_crash
from region_pool import REGION_POOLS, scope_hospitals_to_region
from scoring import compute_hazard_score, score_to_severity

st.set_page_config(page_title="GoldenHour Trauma Dispatch", layout="wide")

SEVERITY_ORDER = ("LOW", "MODERATE", "SEVERE")

SEVERITY_POLICY = {
    "LOW": {
        "label": "Watch / Advisory (No Closure)",
        "road_closed": False,
        "eta_penalty_min": 0.0,
        "default_status": "Advisory (Low)",
    },
    "MODERATE": {
        "label": "Lane Caution (+2.5 min ETA)",
        "road_closed": False,
        "eta_penalty_min": 2.5,
        "default_status": "Caution (Moderate)",
    },
    "SEVERE": {
        "label": "Temporary Road Closure",
        "road_closed": True,
        "eta_penalty_min": 999.0,
        "default_status": "Temporarily Closed",
    },
}

CLASS_SEVERITY_WEIGHTS = {
    "severe_pothole": 2.2,
    "pothole_severe": 2.2,
    "road_collapse": 2.5,
    "sinkhole": 2.5,
    "landslide": 2.5,
    "waterlogging": 1.6,
    "flooding": 1.8,
    "pothole": 1.2,
    "alligator_crack": 1.1,
    "crack": 0.6,
    "longitudinal_crack": 0.6,
    "transverse_crack": 0.6,
}

CAPABILITY_OPTIONS = [
    "Trauma L1",
    "Neuro/TBI",
    "Ventilator",
    "Blood Bank",
    "Cath Lab",
    "ER",
    "ICU",
]

ER_STATUS_OPTIONS = ["Ready", "Busy", "Divert"]

EXCLUDED_DEFAULT_HOSPITALS = ("rela",)

CRASH_AREAS = {
    "Tambaram - Chromepet (GST Road)": (12.9285, 80.1180),
    "Guindy - Kathipara Junction": (13.0067, 80.2206),
    "Velachery - Vijaya Nagar": (12.9791, 80.2185),
    "OMR - Sholinganallur": (12.9010, 80.2279),
    "Adyar - Madhya Kailash": (13.0102, 80.2354),
    "Custom Coordinates": None,
}

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)
REGISTRY_PATH = MODELS_DIR / "model_registry.json"
UPLOADS_DIR = BASE_DIR / "hazard_uploads"
UPLOADS_DIR.mkdir(exist_ok=True)


def _safe_float(val, default=0.0):
    try:
        if val is None:
            return float(default)
        return float(val)
    except (TypeError, ValueError):
        return float(default)


def _safe_int(val, default=0):
    try:
        if val is None:
            return int(default)
        return int(float(val))
    except (TypeError, ValueError):
        return int(default)


def _clamp_lat_lon(lat, lon, default_lat=12.9285, default_lon=80.1180):
    lat_f = _safe_float(lat, default_lat)
    lon_f = _safe_float(lon, default_lon)
    if not (-90.0 <= lat_f <= 90.0):
        lat_f = default_lat
    if not (-180.0 <= lon_f <= 180.0):
        lon_f = default_lon
    return round(lat_f, 5), round(lon_f, 5)


def _resolve_severity_policy(severity, force_close=False, manual_override_enabled=False):
    sev = str(severity or "LOW").strip().upper()
    if sev not in SEVERITY_ORDER:
        sev = "LOW"
    override_active = bool(manual_override_enabled)
    if not override_active:
        # Strictly decided by the trained CV/MCV model output (SEVERE -> closed).
        is_closed = (sev == "SEVERE")
        base = SEVERITY_POLICY[sev]
        status = "Temporarily Closed" if is_closed else base["default_status"]
        eta_penalty = 999.0 if is_closed else float(base["eta_penalty_min"])
    else:
        is_closed = bool(force_close or sev == "SEVERE")
        effective_sev = "SEVERE" if is_closed else sev
        base = SEVERITY_POLICY[effective_sev]
        sev = effective_sev
        status = "Temporarily Closed" if is_closed else base["default_status"]
        eta_penalty = 999.0 if is_closed else float(base["eta_penalty_min"])
    return {
        "severity": sev,
        "road_closed": is_closed,
        "eta_penalty_min": eta_penalty,
        "status": status,
        "manual_override_applied": override_active,
    }


def _is_closure_active_block(closure):
    status = str(closure.get("status", ""))
    if status == "Reopened":
        return False
    if "road_closed" in closure:
        return bool(closure.get("road_closed"))
    return status == "Temporarily Closed"




def _auto_load_trained_model():
    """Auto-load a trained CV/MCV model from model_registry.json or MODELS_DIR if none is active."""
    if st.session_state.get("cv_model_obj") is not None:
        return
    registry = _load_model_registry()
    preferred = st.session_state.get("cv_model_path")
    candidates = []
    if preferred:
        candidates.append(Path(preferred))
    for name, entry in registry.items():
        if isinstance(entry, dict) and entry.get("path"):
            candidates.append(Path(entry["path"]))
    for ext in ("*.pt", "*.pth", "*.onnx", "*.pkl", "*.joblib"):
        candidates.extend(sorted(MODELS_DIR.glob(ext)))

    for cand in candidates:
        if cand and cand.is_file():
            msg, obj, kind = _load_model_from_path(cand)
            if obj is not None and kind != "none":
                st.session_state["cv_model_path"] = str(cand)
                st.session_state["cv_model_obj"] = obj
                st.session_state["cv_model_kind"] = kind
                st.session_state["cv_model_status"] = msg
                return

def _init_database():
    db.init_db()


def _reset_database():
    db.reset_demo_db()
    st.session_state.pop("local_cases", None)
    st.session_state.pop("local_closures", None)
    st.session_state.pop("severe_escalations", None)
    st.session_state["drift_active"] = False
    st.session_state["drift_step"] = 0
    st.session_state["_drift_last_tick"] = 0.0


def _compute_effective_facilities(er_status, capabilities):
    status_norm = str(er_status or "").strip().lower()
    caps = [str(c) for c in (capabilities or []) if str(c).strip()] or ["ER", "ICU"]
    if status_norm in {"busy", "full", "divert", "closed"}:
        return "Divert / Limited"
    return ", ".join(caps)


def _load_hospitals(region_key: str | None = None):
    rows = [dict(h) for h in db.get_all_hospitals(region_key=region_key)]
    for h in rows:
        caps = h.get("capabilities") or ["ER", "ICU"]
        h["effective_facilities"] = _compute_effective_facilities(h.get("er_status"), caps)
    return rows


def _goldenhour_nearest_candidates(lat: float, lon: float, k: int, radius_km: float, exact_only: bool = False):
    if not Path(db.DB_PATH).exists():
        return []
    try:
        rows = db.query_goldenhour_nearest(
            lat,
            lon,
            k=k,
            exact_only=exact_only,
            radius_km=float(radius_km),
            strict_radius=True,
        )
        return list(rows or [])
    except Exception:
        return []


def _scoped_nearest_hospitals(
    hospitals: list[dict],
    lat: float,
    lon: float,
    area_label: str,
    closures: list[dict],
    radius_km: float = 55.0,
):
    """Scope hospitals strictly to the active region before nearest-hospital ranking."""
    scoped, region_key, max_km = scope_hospitals_to_region(
        hospitals,
        lat,
        lon,
        area_label=area_label,
        radius_km=radius_km,
        strict=True,
    )
    if not scoped:
        return [], region_key, max_km
    ranked = rank_hospitals_for_crash(lat, lon, scoped, closures)
    return ranked, region_key, max_km


def _evaluate_hospital_accommodation(hospital_row: dict | None, severity_label: str = "Critical (GCS 6)") -> dict:
    """Evaluate whether the selected hospital can accommodate based on its ICU beds and ER status."""
    if not hospital_row:
        return {
            "can_accommodate": False,
            "reason": "No hospital selected.",
            "icu_beds": 0,
            "er_status": "Unknown",
        }
    icu_beds = _safe_int(hospital_row.get("icu_beds"), 0)
    er_status = str(hospital_row.get("er_status") or "Ready").strip()
    sev_norm = str(severity_label or "").lower()
    requires_icu = "critical" in sev_norm or "gcs 6" in sev_norm

    if er_status.lower() in {"divert", "closed", "full"}:
        return {
            "can_accommodate": False,
            "reason": f"ER status is {er_status} (not accepting direct trauma admissions).",
            "icu_beds": icu_beds,
            "er_status": er_status,
        }
    if requires_icu and icu_beds <= 0:
        return {
            "can_accommodate": False,
            "reason": "0 ICU beds available for Critical (GCS 6) eCall.",
            "icu_beds": icu_beds,
            "er_status": er_status,
        }
    if icu_beds <= 0 and er_status.lower() == "busy":
        return {
            "can_accommodate": False,
            "reason": "ER is Busy with 0 ICU beds available.",
            "icu_beds": icu_beds,
            "er_status": er_status,
        }
    return {
        "can_accommodate": True,
        "reason": f"Ready ({icu_beds} ICU beds, ER status: {er_status}).",
        "icu_beds": icu_beds,
        "er_status": er_status,
    }


def _ensure_hospital_in_runtime_db(hosp_row: dict, default_icu_beds: int = 5, default_status: str = "Ready", default_caps: list[str] | None = None) -> dict | None:
    """Ensure a hospital (including one selected from goldenhour.db) exists in runtime DB and return its dict."""
    if not hosp_row:
        return None
    name = str(hosp_row.get("name") or "").strip()
    if not name:
        return None
    existing = [h for h in _load_hospitals() if str(h.get("name", "")).strip().lower() == name.lower()]
    if existing:
        return existing[0]

    lat, lon = _clamp_lat_lon(hosp_row.get("lat"), hosp_row.get("lon"))
    caps = list(default_caps or hosp_row.get("capabilities") or ["ER", "ICU"])
    icu_beds = _safe_int(hosp_row.get("icu_beds"), default_icu_beds)
    er_status = str(hosp_row.get("er_status") or default_status)
    region_key = str(hosp_row.get("region_key") or "chennai")

    try:
        with sqlite3.connect(db.DB_PATH) as conn:
            conn.execute(
                """
                INSERT INTO hospitals (name, lat, lon, icu_beds, er_status, capabilities, region_key)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (name, lat, lon, icu_beds, er_status, ",".join(caps), region_key),
            )
            conn.commit()
    except Exception:
        pass

    refreshed = [h for h in _load_hospitals() if str(h.get("name", "")).strip().lower() == name.lower()]
    return refreshed[0] if refreshed else {**hosp_row, "id": -1, "icu_beds": icu_beds, "er_status": er_status, "capabilities": caps}


def _update_hospital_facilities(hospital_id, icu_beds, er_status, capabilities):
    db.update_hospital_facilities(
        hospital_id=int(hospital_id),
        icu_beds=int(icu_beds),
        er_status=str(er_status),
        capabilities=list(capabilities or []),
    )


def _load_cases():
    return db.get_all_cases()


def _create_case_record(payload):
    db.create_case(payload)


def _update_case_status(case_id, status, diverted_from=None, hospital_name=None, new_hospital=None):
    target_hosp = new_hospital or hospital_name
    if status == "Accepted":
        db.accept_case(int(case_id), target_hosp)
    else:
        db.reroute_or_escalate_case(
            int(case_id),
            diverted_from=diverted_from or "Manual Reroute",
            new_hospital=target_hosp,
        )


def _toggle_corridor(case_id, enabled):
    db.toggle_green_corridor(int(case_id), bool(enabled))


def _load_closures(active_only=False):
    return db.get_road_closures(active_only=active_only)


def _submit_hazard_alert(
    authority,
    road_name,
    lat,
    lon,
    hazard_summary,
    image_name,
    severity="MODERATE",
    force_close=False,
    manual_override_enabled=False,
):
    lat, lon = _clamp_lat_lon(lat, lon)
    policy = _resolve_severity_policy(
        severity,
        force_close=bool(manual_override_enabled and force_close),
        manual_override_enabled=manual_override_enabled,
    )
    db.save_incident_and_update_road(
        authority=authority,
        road_name=road_name,
        lat=lat,
        lon=lon,
        hazard_summary=hazard_summary,
        image_name=image_name,
        severity=policy["severity"],
        force_close=bool(force_close),
        road_closed=policy["road_closed"],
        eta_penalty_min=policy["eta_penalty_min"],
        status=policy["status"],
    )

    if policy["severity"] == "SEVERE" or policy["road_closed"]:
        st.session_state.setdefault("severe_escalations", []).insert(
            0,
            {
                "authority": authority,
                "road_name": road_name,
                "lat": lat,
                "lon": lon,
                "severity": policy["severity"],
                "eta_penalty_min": policy["eta_penalty_min"],
                "hazard_summary": hazard_summary,
                "status": "ESCALATED_108_IMMEDIATE",
            },
        )
        for case in _load_cases():
            cid = case.get("id")
            if cid is None:
                continue
            if case.get("status") == "Waiting":
                hosp_target = case.get("hospital")
                _update_case_status(
                    cid,
                    "Escalated (108)",
                    diverted_from=f"{hosp_target} [SEVERE Hazard: {road_name}]",
                    hospital_name=hosp_target,
                )
            if not case.get("green_corridor"):
                _toggle_corridor(cid, True)

    return policy


def _set_closure_status(closure_id, status):
    db.set_road_closure_status(int(closure_id), str(status))


def _load_escalations():
    rows = db.get_escalation_alerts()
    if rows:
        return rows
    return st.session_state.get("severe_escalations", [])


def _load_model_registry() -> dict:
    registry = {}
    if REGISTRY_PATH.exists():
        try:
            registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        except Exception:
            registry = {}

    for p in sorted(MODELS_DIR.iterdir()):
        if p.is_file() and p.suffix.lower() in {".pt", ".pth", ".onnx", ".pkl", ".joblib"}:
            ext = p.suffix.lower()
            default_kind = (
                "yolo" if ext in {".pt", ".pth"} else ("onnx" if ext == ".onnx" else "sklearn")
            )
            registry.setdefault(
                p.name,
                {
                    "name": p.name,
                    "path": str(p),
                    "kind": default_kind,
                    "status": "Discovered on disk",
                },
            )
    return registry


def _save_model_registry(registry: dict) -> None:
    REGISTRY_PATH.write_text(json.dumps(registry, indent=2), encoding="utf-8")


def _load_model_from_path(model_path: Path):
    ext = model_path.suffix.lower()

    if ext in {".pt", ".pth"}:
        try:
            from ultralytics import YOLO

            return f"YOLO model loaded: {model_path.name}", YOLO(str(model_path)), "yolo"
        except Exception:
            pass
        try:
            import torch

            obj = torch.load(model_path, map_location="cpu")
            return f"PyTorch weights loaded: {model_path.name}", obj, "torch"
        except Exception as exc:
            return f"Kept {model_path.name} ({exc})", None, "none"

    if ext == ".onnx":
        try:
            import onnxruntime as ort

            sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
            return f"ONNX session ready: {model_path.name}", sess, "onnx"
        except Exception as exc:
            return f"Kept {model_path.name} ({exc})", None, "none"

    if ext in {".pkl", ".joblib"}:
        try:
            if ext == ".joblib":
                import joblib

                return f"Model loaded: {model_path.name}", joblib.load(model_path), "sklearn"
            with open(model_path, "rb") as f:
                return f"Model loaded: {model_path.name}", pickle.load(f), "sklearn"
        except Exception as exc:
            return f"Kept {model_path.name} ({exc})", None, "none"

    return f"Kept {model_path.name}", None, "none"


def save_and_load_cv_model(uploaded_model):
    model_path = MODELS_DIR / uploaded_model.name
    model_path.write_bytes(uploaded_model.getbuffer())

    msg, obj, kind = _load_model_from_path(model_path)
    registry = _load_model_registry()
    registry[uploaded_model.name] = {
        "name": uploaded_model.name,
        "path": str(model_path),
        "kind": kind,
        "status": msg,
    }
    _save_model_registry(registry)
    return msg, obj, kind


def predict_hazard_severity(
    uploaded_image,
    severity_override=None,
    force_close=False,
    manual_override_enabled=False,
) -> dict:
    effective_force_close = bool(manual_override_enabled and force_close)
    if uploaded_image is None:
        sev = "SEVERE" if effective_force_close else str(severity_override or "MODERATE").upper()
        default_score = 85.0 if sev == "SEVERE" else (52.0 if sev == "MODERATE" else 15.0)
        return {
            "severity": sev,
            "score": default_score,
            "confidence": 0.0,
            "detections": 0,
            "is_fallback": True,
            "method": "no_image_default",
            "summary": f"FALLBACK ({sev}, score={default_score:.1f}/100): no image uploaded.",
            "source": "fallback",
        }

    uploaded_image.seek(0)
    pil_img = Image.open(uploaded_image).convert("RGB")
    model = st.session_state.get("cv_model_obj")
    kind = st.session_state.get("cv_model_kind", "none")

    detections = 0
    max_conf = 0.0
    area_ratio = 0.0
    labels = []
    weights = []
    source = kind
    is_fallback = False

    if model is not None and kind == "yolo":
        results = model(pil_img, verbose=False)
        res = results[0] if results else None
        boxes = getattr(res, "boxes", None)
        names = getattr(res, "names", {}) or {}
        if boxes is not None and len(boxes) > 0:
            detections = len(boxes)
            confs = boxes.conf.detach().cpu().numpy()
            max_conf = float(np.max(confs))
            img_w, img_h = pil_img.size
            img_area = max(float(img_w * img_h), 1.0)
            xyxy = boxes.xyxy.detach().cpu().numpy()
            areas = np.maximum(0.0, xyxy[:, 2] - xyxy[:, 0]) * np.maximum(
                0.0, xyxy[:, 3] - xyxy[:, 1]
            )
            area_ratio = float(np.sum(areas) / img_area)
            cls_ids = boxes.cls.detach().cpu().numpy().astype(int)
            for c, conf in zip(cls_ids, confs):
                lbl = str(names.get(int(c), c)).strip().lower().replace(" ", "_")
                labels.append(lbl)
                w = CLASS_SEVERITY_WEIGHTS.get(lbl, 1.0)
                weights.append(w * float(conf))

    elif model is not None and kind == "onnx":
        inp = model.get_inputs()[0]
        shape = inp.shape
        h = shape[2] if len(shape) >= 4 and isinstance(shape[2], int) else 224
        w = shape[3] if len(shape) >= 4 and isinstance(shape[3], int) else 224
        arr = np.asarray(pil_img.resize((w, h)), dtype=np.float32) / 255.0
        tensor = np.transpose(arr, (2, 0, 1))[None, ...]
        out = model.run(None, {inp.name: tensor})
        arr_out = np.asarray(out[0], dtype=np.float32).reshape(-1)
        if arr_out.size >= 3:
            probs = (
                1.0 / (1.0 + np.exp(-np.clip(arr_out[:3], -40.0, 40.0)))
                if (arr_out[:3].min() < 0.0 or arr_out[:3].max() > 1.0)
                else arr_out[:3]
            )
            score, method = compute_hazard_score(explicit_probs=list(probs))
            severity = "SEVERE" if force_close else score_to_severity(score)
            max_conf = float(np.max(probs))
            return {
                "severity": severity,
                "score": score,
                "confidence": max_conf,
                "detections": 1 if severity != "LOW" else 0,
                "is_fallback": False,
                "method": method,
                "summary": f"ONNX score={score:.1f}/100 ({severity}, conf={max_conf:.2f})",
                "source": "onnx",
            }
        if arr_out.size > 0:
            max_conf = float(np.clip(np.max(arr_out), 0.0, 1.0))
            area_ratio = max_conf

    elif model is not None and kind == "sklearn":
        # Unwrap common bundle dicts (e.g., {"model": estimator, "scaler": ...})
        estimator = model
        if isinstance(model, dict):
            for k in ("model", "estimator", "clf", "classifier", "pipeline"):
                if k in model and hasattr(model[k], "predict"):
                    estimator = model[k]
                    break
            else:
                # Dict checkpoint/metadata without an estimator -> fall back cleanly to heuristic
                source = "sklearn_dict_fallback"
                is_fallback = True
                gray = np.asarray(pil_img.resize((256, 256)).convert("L"), dtype=np.float32)
                dark_mask = gray < (np.percentile(gray, 50) * 0.55)
                area_ratio = float(np.mean(dark_mask))
                max_conf = min(0.95, max(0.35, area_ratio * 4.0))
                detections = 1 if area_ratio > 0.04 else 0
                score, method = compute_hazard_score(
                    detections=detections,
                    max_conf=max_conf,
                    area_ratio=area_ratio,
                )
                severity = "SEVERE" if force_close else score_to_severity(score)
                return {
                    "severity": severity,
                    "score": score,
                    "confidence": max_conf,
                    "detections": detections,
                    "is_fallback": is_fallback,
                    "method": method,
                    "summary": f"DICT FALLBACK: score={score:.1f}/100 -> {severity} (keys={list(model.keys())[:5]})",
                    "source": source,
                }

        arr = np.asarray(pil_img.resize((64, 64)), dtype=np.float32).reshape(1, -1) / 255.0
        if hasattr(estimator, "predict_proba"):
            probs = np.asarray(estimator.predict_proba(arr)[0], dtype=np.float32)
            classes = [str(c).upper() for c in getattr(estimator, "classes_", [])]
            if len(probs) >= 3 and {"LOW", "MODERATE", "SEVERE"}.issubset(set(classes)):
                ordered = [
                    probs[classes.index("LOW")],
                    probs[classes.index("MODERATE")],
                    probs[classes.index("SEVERE")],
                ]
                score, method = compute_hazard_score(explicit_probs=ordered)
                severity = "SEVERE" if force_close else score_to_severity(score)
                return {
                    "severity": severity,
                    "score": score,
                    "confidence": float(np.max(ordered)),
                    "detections": 1 if severity != "LOW" else 0,
                    "is_fallback": False,
                    "method": method,
                    "summary": f"SKLEARN score={score:.1f}/100 ({severity})",
                    "source": "sklearn",
                }
            idx = int(np.argmax(probs))
            max_conf = float(probs[idx])
            pred = classes[idx] if idx < len(classes) else "MODERATE"
        elif hasattr(estimator, "predict"):
            pred = str(estimator.predict(arr)[0]).upper()
            max_conf = 0.75
        else:
            pred = "MODERATE"
            max_conf = 0.5
        score = 85.0 if "SEV" in pred else (20.0 if "LOW" in pred else 52.0)
        severity = "SEVERE" if force_close else score_to_severity(score)
        return {
            "severity": severity,
            "score": score,
            "confidence": max_conf,
            "detections": 1 if severity != "LOW" else 0,
            "is_fallback": False,
            "method": "sklearn_label",
            "summary": f"SKLEARN score={score:.1f}/100 ({severity}, label={pred})",
            "source": "sklearn",
        }

    else:
        source = "torch_weights_fallback" if kind == "torch" else "heuristic"
        is_fallback = True
        gray = np.asarray(pil_img.resize((256, 256)).convert("L"), dtype=np.float32)
        dark_mask = gray < (np.percentile(gray, 50) * 0.55)
        area_ratio = float(np.mean(dark_mask))
        max_conf = min(0.95, max(0.35, area_ratio * 4.0))
        detections = 1 if area_ratio > 0.04 else 0

    score, method = compute_hazard_score(
        detections=detections,
        max_conf=max_conf,
        area_ratio=area_ratio,
        class_weights=weights or None,
    )
    severity = "SEVERE" if force_close else score_to_severity(score)

    lbl_txt = f" labels={','.join(sorted(set(labels))[:3])}" if labels else ""
    prefix = "HEURISTIC FALLBACK" if is_fallback else source.upper()
    summary = (
        f"{prefix}: score={score:.1f}/100 -> {severity} "
        f"(conf={max_conf:.2f}, boxes={detections}, area={area_ratio * 100:.1f}%, {method}){lbl_txt}"
    )
    return {
        "severity": severity,
        "score": score,
        "confidence": max_conf,
        "detections": detections,
        "is_fallback": is_fallback,
        "method": method,
        "summary": summary,
        "source": source,
    }


def _render_dispatch_map_image(crash_lat, crash_lon, hospitals, cases, closures):
    """Static Matplotlib fallback/export snapshot kept for offline verification."""
    crash_lat, crash_lon = _clamp_lat_lon(crash_lat, crash_lon)

    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")

    hosp_lookup = {h.get("name"): h for h in hospitals}
    lats = [crash_lat]
    lons = [crash_lon]

    for case in cases:
        target = hosp_lookup.get(case.get("hospital"))
        if target:
            h_lat = _safe_float(target.get("lat"), crash_lat)
            h_lon = _safe_float(target.get("lon"), crash_lon)
            is_green = bool(case.get("green_corridor", False))
            ax.plot(
                [crash_lon, h_lon],
                [crash_lat, h_lat],
                linestyle="-" if is_green else "--",
                linewidth=2.6 if is_green else 1.6,
                color="#22c55e" if is_green else "#94a3b8",
                alpha=0.9,
                zorder=2,
            )

    offsets = [
        (10, 10, "left", "bottom"),
        (10, -14, "left", "top"),
        (-10, 10, "right", "bottom"),
        (-10, -14, "right", "top"),
        (12, 0, "left", "center"),
    ]
    for idx, h in enumerate(hospitals):
        h_lat = _safe_float(h.get("lat"), crash_lat)
        h_lon = _safe_float(h.get("lon"), crash_lon)
        lats.append(h_lat)
        lons.append(h_lon)
        ax.scatter(
            h_lon,
            h_lat,
            s=130,
            c="#38bdf8",
            marker="s",
            edgecolors="white",
            linewidths=1.2,
            zorder=4,
        )
        short_name = str(h.get("name", "Hospital")).split("(")[0].strip()
        dx, dy, ha, va = offsets[idx % len(offsets)]
        ax.annotate(
            f"{short_name} ({_safe_int(h.get('icu_beds'), 0)} ICU)",
            (h_lon, h_lat),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=8,
            color="#e2e8f0",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="#0f172a", ec="#334155", alpha=0.85),
            arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.7),
            zorder=5,
        )

    active_closures = [cl for cl in closures if _is_closure_active_block(cl)]
    for idx, cl in enumerate(active_closures):
        c_lat = _safe_float(cl.get("lat"), crash_lat)
        c_lon = _safe_float(cl.get("lon"), crash_lon)
        lats.append(c_lat)
        lons.append(c_lon)
        ax.scatter(
            c_lon,
            c_lat,
            s=155,
            c="#f59e0b",
            marker="X",
            edgecolors="black",
            linewidths=0.8,
            zorder=6,
        )
        road_short = textwrap.shorten(str(cl.get("road_name", "Road")), width=26, placeholder="…")
        ax.annotate(
            f"Closed #{cl.get('id')}: {road_short}",
            (c_lon, c_lat),
            xytext=(12, -22 - (idx % 2) * 14),
            textcoords="offset points",
            ha="left",
            va="top",
            fontsize=7.8,
            color="#fde68a",
            bbox=dict(boxstyle="round,pad=0.2", fc="#451a03", ec="#f59e0b", alpha=0.9),
            arrowprops=dict(arrowstyle="-", color="#f59e0b", lw=0.8),
            zorder=7,
        )

    ax.scatter(
        crash_lon,
        crash_lat,
        s=200,
        c="#ef4444",
        marker="o",
        edgecolors="white",
        linewidths=1.5,
        zorder=8,
    )
    ax.annotate(
        f"Crash ({crash_lat:.4f}, {crash_lon:.4f})",
        (crash_lon, crash_lat),
        xytext=(-12, 16),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=8.5,
        color="#fecaca",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#450a0a", ec="#ef4444", alpha=0.9),
        arrowprops=dict(arrowstyle="-", color="#ef4444", lw=0.9),
        zorder=9,
    )

    lat_min, lat_max = min(lats), max(lats)
    lon_min, lon_max = min(lons), max(lons)
    lat_pad = max((lat_max - lat_min) * 0.22, 0.025)
    lon_pad = max((lon_max - lon_min) * 0.28, 0.035)
    ax.set_ylim(lat_min - lat_pad, lat_max + lat_pad * 0.8)
    ax.set_xlim(lon_min - lon_pad, lon_max + lon_pad)
    ax.set_title("GoldenHour Corridor & Hazard Map Snapshot", color="white", fontsize=11, pad=28)
    ax.grid(True, linestyle=":", color="#475569", alpha=0.6)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


@st.fragment(run_every="3s")
def render_live_dispatch_map(
    hospitals_snapshot: list[dict],
    tab_key: str,
    selected_hospital: str | None = None,
    map_style: str = "light",
    radius_km: float = 55.0,
) -> None:
    ctrl_c1, ctrl_c2, ctrl_c3, ctrl_c4 = st.columns([1.4, 1.1, 1.1, 1.4])
    live_on = ctrl_c1.toggle("Live map updates (3s)", value=True, key=f"live_toggle_{tab_key}")

    drift_label = "Stop Drift" if st.session_state.drift_active else "Start Drift"
    if ctrl_c2.button(drift_label, key=f"drift_toggle_{tab_key}", width="stretch"):
        st.session_state.drift_active = not st.session_state.drift_active
        st.rerun(scope="fragment")

    if ctrl_c3.button("Reset Drift", key=f"drift_reset_{tab_key}", width="stretch"):
        st.session_state.drift_active = False
        st.session_state.drift_step = 0
        st.session_state["_drift_last_tick"] = 0.0
        st.rerun(scope="fragment")

    sess_lat, sess_lon = _clamp_lat_lon(
        st.session_state.get("crash_lat", 12.9285),
        st.session_state.get("crash_lon", 80.1180),
    )
    area_label = str(st.session_state.get("area_label", "Custom Coordinates"))
    updated_at = None

    if st.session_state.drift_active:
        state = db.get_telemetry_state(sess_lat, sess_lon)
        cur_lat, cur_lon = _clamp_lat_lon(
            state.get("crash_lat", sess_lat),
            state.get("crash_lon", sess_lon),
        )
        area_label = str(state.get("area_label") or area_label)
        updated_at = state.get("updated_at")

        now = time.monotonic()
        last_tick = _safe_float(st.session_state.get("_drift_last_tick"), 0.0)
        if live_on and (now - last_tick) >= 1.0:
            st.session_state["_drift_last_tick"] = now
            phase = 1.0 if (st.session_state.drift_step % 16) < 8 else -1.0
            cur_lat = round(cur_lat + phase * _safe_float(st.session_state.drift_dlat, 0.0008), 5)
            cur_lon = round(cur_lon + phase * _safe_float(st.session_state.drift_dlon, 0.0012), 5)
            st.session_state.drift_step += 1
            st.session_state.crash_lat = cur_lat
            st.session_state.crash_lon = cur_lon
            base_area = area_label.split(" [Drift #")[0]
            area_label = f"{base_area} [Drift #{st.session_state.drift_step}]"
            st.session_state.area_label = area_label
            db.set_telemetry_state(cur_lat, cur_lon, area_label)
            state = db.get_telemetry_state(cur_lat, cur_lon)
            updated_at = state.get("updated_at")
    else:
        cur_lat, cur_lon = sess_lat, sess_lon

    ctrl_c4.metric("Drift Steps", int(st.session_state.drift_step))

    hospitals_live = _load_hospitals()
    hospitals_base = [
        h
        for h in hospitals_live
        if not any(tag in str(h.get("name", "")).lower() for tag in EXCLUDED_DEFAULT_HOSPITALS)
    ] or hospitals_snapshot

    ranked, active_region_key, active_radius_km = _scoped_nearest_hospitals(
        hospitals_base,
        cur_lat,
        cur_lon,
        area_label=area_label,
        closures=db.get_road_closures(active_only=False),
        radius_km=radius_km,
    )
    hospitals_filtered = ranked
    cases_live = _load_cases()
    closures_live = _load_closures(active_only=False)
    pinned_name = (
        st.session_state.get("selected_dispatch_hospital")
        or selected_hospital
    )
    if tab_key == "ctrl" and pinned_name and ranked:
        pinned_matches = [
            h for h in ranked
            if str(h.get("name", "")).strip().lower() == str(pinned_name).strip().lower()
        ]
        if not pinned_matches:
            pinned_matches = [
                h for h in ranked
                if str(pinned_name).strip().lower() in str(h.get("name", "")).strip().lower()
            ]
        if pinned_matches:
            pinned_row = pinned_matches[0]
            ranked = [pinned_row] + [h for h in ranked if h is not pinned_row]
            hospitals_filtered = ranked
    nearest = ranked[0] if ranked else None

    st.caption(
        f"Region: {REGION_POOLS[active_region_key]['label']} ({active_radius_km:.0f} km) • "
        f"Area: {area_label} • Pos: ({cur_lat:.5f}, {cur_lon:.5f}) • "
        f"Synced: {updated_at or 'active session'} • Active cases: {len(cases_live)}"
    )
    if nearest:
        st.caption(
            f"Nearest recommended: **{nearest['name']}** ({nearest['distance_km']} km, "
            f"~{nearest['eta_min']} min, {nearest['icu_beds']} ICU beds) • "
            f"Green = Selected route, Red = Crash pin, Amber = Road hazard"
        )
    else:
        st.warning(
            f"No hospitals within {active_radius_km:.0f} km of ({cur_lat:.4f}, {cur_lon:.4f}) "
            f"for {REGION_POOLS[active_region_key]['label']}."
        )

    deck = build_dispatch_deck(
        cur_lat,
        cur_lon,
        hospitals_filtered,
        cases_live,
        closures_live,
        selected_hospital=selected_hospital or (nearest["name"] if nearest else None),
        map_style=map_style,
    )
    map_sig = f"{len(cases_live)}_{sum(1 for c in closures_live if _is_closure_active_block(c))}_{st.session_state.drift_step}_{st.session_state.get('cv_model_kind', 'none')}"
    st.pydeck_chart(
        deck,
        use_container_width=True,
        key=f"dispatch_deck_{tab_key}_{cur_lat:.5f}_{cur_lon:.5f}_{selected_hospital}_{map_style}_{map_sig}",
    )

    if not live_on:
        st.info("Live polling is paused for this map view.")
    elif st.session_state.drift_active:
        st.success("Ambulance drift simulation active — stepping SQLite telemetry every ~3s.")


_init_database()
telemetry = db.get_telemetry_state(12.9285, 80.1180)
init_lat, init_lon = _clamp_lat_lon(
    telemetry.get("crash_lat", 12.9285),
    telemetry.get("crash_lon", 80.1180),
)

st.title("GoldenHour Trauma Dispatch")
st.caption("eCall Crash Telemetry • Road ETA Routing • Live Hospital ER Capacity Sync • Green Corridor & Hazard Control")

st.session_state.setdefault("crash_lat", init_lat)
st.session_state.setdefault("crash_lon", init_lon)
st.session_state.setdefault("area_label", str(telemetry.get("area_label") or "Tambaram - Chromepet (GST Road)"))
st.session_state.setdefault("cv_model_obj", None)
st.session_state.setdefault("cv_model_kind", "none")
st.session_state.setdefault("severe_escalations", [])
st.session_state.setdefault("drift_active", False)
st.session_state.setdefault("drift_step", 0)
st.session_state.setdefault("drift_dlat", 0.0008)
st.session_state.setdefault("drift_dlon", 0.0012)
st.session_state.setdefault("_drift_last_tick", 0.0)
_auto_load_trained_model()

with st.sidebar:
    st.header("CV Model Upload & Registry")
    uploaded_model = st.file_uploader(
        "Upload new or updated CV model",
        type=["pt", "pth", "onnx", "pkl", "joblib"],
        key="cv_model_uploader",
    )
    if uploaded_model is not None:
        msg, obj, kind = save_and_load_cv_model(uploaded_model)
        st.session_state["cv_model_path"] = str(MODELS_DIR / uploaded_model.name)
        st.session_state["cv_model_obj"] = obj
        st.session_state["cv_model_kind"] = kind
        st.session_state["_user_explicitly_cleared_model"] = False
        st.session_state["cv_model_status"] = msg
        st.rerun()

    registry = _load_model_registry()
    model_names = ["None (Heuristic Fallback)"] + list(registry.keys())
    current_name = (
        Path(st.session_state["cv_model_path"]).name
        if st.session_state.get("cv_model_path")
        else "None (Heuristic Fallback)"
    )
    default_idx = model_names.index(current_name) if current_name in model_names else 0

    chosen_model = st.selectbox(
        "Active / Saved Models (kept intact)",
        model_names,
        index=default_idx,
        key="cv_model_selector",
    )
    if chosen_model == "None (Heuristic Fallback)":
        if registry and not st.session_state.get("_user_explicitly_cleared_model"):
            first_name = next(iter(registry.keys()))
            entry = registry[first_name]
            target_path = Path(entry["path"])
            msg, obj, kind = _load_model_from_path(target_path)
            if obj is not None and kind != "none":
                st.session_state["cv_model_path"] = str(target_path)
                st.session_state["cv_model_obj"] = obj
                st.session_state["cv_model_kind"] = kind
                st.caption(f"Auto-loaded trained model: {first_name} ({kind})")
            else:
                st.session_state["cv_model_path"] = None
                st.session_state["cv_model_obj"] = None
                st.session_state["cv_model_kind"] = "none"
        else:
            st.session_state["_user_explicitly_cleared_model"] = True
            st.session_state["cv_model_path"] = None
            st.session_state["cv_model_obj"] = None
            st.session_state["cv_model_kind"] = "none"
    else:
        entry = registry[chosen_model]
        target_path = Path(entry["path"])
        if st.session_state.get("cv_model_path") != str(target_path) or st.session_state.get("cv_model_obj") is None:
            msg, obj, kind = _load_model_from_path(target_path)
            st.session_state["cv_model_path"] = str(target_path)
            st.session_state["cv_model_obj"] = obj
            st.session_state["cv_model_kind"] = kind
        st.caption(f"Active: {chosen_model} ({st.session_state.get('cv_model_kind', 'none')})")

    region_radius_km = st.slider(
        "Nearest Hospital Radius (km)",
        min_value=15,
        max_value=120,
        value=55,
        step=5,
        key="region_radius_km_slider",
    )
    map_theme = st.radio("Map Basemap", ["light", "dark"], index=0, horizontal=True, key="map_theme_radio")

    if st.button("Reset Demo Database", use_container_width=True):
        _reset_database()
        st.session_state["crash_lat"] = 12.9285
        st.session_state["crash_lon"] = 80.1180
        st.session_state["area_label"] = "Tambaram - Chromepet (GST Road)"
        st.session_state.pop("_last_coord_mode_sig", None)
        st.rerun()

tab_amb, tab_hosp, tab_ctrl, tab_hw = st.tabs([
    "Ambulance & eCall Triage",
    "Hospital ER Console",
    "Central Command (108)",
    "Highways & Municipality",
])

hospitals_all = _load_hospitals()
hospitals = [
    h
    for h in hospitals_all
    if not any(tag in str(h.get("name", "")).lower() for tag in EXCLUDED_DEFAULT_HOSPITALS)
] or hospitals_all
EXCLUDED_CONSOLE_HOSPITALS = ("rajahmundry", "rajamundry", "visakhapatnam", "vizag", "rela")

hospitals_console = [
    h
    for h in hospitals
    if not any(tag in str(h.get("name", "")).lower() for tag in EXCLUDED_CONSOLE_HOSPITALS)
] or hospitals
hospital_names = [h.get("name", "Unknown Hospital") for h in hospitals_console]
cases_all = _load_cases()
closures_all = _load_closures(active_only=False)

with tab_amb:
    for cl in [c for c in closures_all if _is_closure_active_block(c)]:
        st.error(f"ROAD CLOSED: {cl.get('road_name')} — {cl.get('hazard_summary', '')}")

    st.subheader("Crash Simulation & Nearest-Hospital Driver Selection")
    sim_c1, sim_c2, sim_c3 = st.columns([2, 1.5, 1.5])
    area_choice = sim_c1.selectbox("Select Crash Area", list(CRASH_AREAS.keys()), key="crash_area_select")
    sim_severity = sim_c2.selectbox(
        "Simulated eCall Severity",
        ["Critical (GCS 6)", "Moderate (GCS 11)", "Minor (GCS 14)"],
        key="sim_sev",
    )
    auto_dispatch_sim = sim_c3.checkbox("Also log eCall case", value=False, key="sim_log_case")

    preset = CRASH_AREAS[area_choice]
    base_lat, base_lon = _clamp_lat_lon(
        st.session_state.get("crash_lat", 12.9285),
        st.session_state.get("crash_lon", 80.1180),
    )

    coord_mode_sig = f"{area_choice}:{preset}"
    if st.session_state.get("_last_coord_mode_sig") != coord_mode_sig:
        st.session_state["_last_coord_mode_sig"] = coord_mode_sig
        st.session_state["crash_lat_input"] = float(preset[0]) if preset else base_lat
        st.session_state["crash_lon_input"] = float(preset[1]) if preset else base_lon

    col_loc1, col_loc2, col_hosp = st.columns([1, 1, 2.2])
    crash_lat = col_loc1.number_input(
        "Crash Latitude",
        min_value=-90.0,
        max_value=90.0,
        step=0.0005,
        format="%.4f",
        disabled=(preset is not None),
        key="crash_lat_input",
    )
    crash_lon = col_loc2.number_input(
        "Crash Longitude",
        min_value=-180.0,
        max_value=180.0,
        step=0.0005,
        format="%.4f",
        disabled=(preset is not None),
        key="crash_lon_input",
    )

    active_lat, active_lon = _clamp_lat_lon(
        preset[0] if preset else crash_lat,
        preset[1] if preset else crash_lon,
    )

    ranked_hospitals, active_region_key, active_radius_km = _scoped_nearest_hospitals(
        hospitals,
        active_lat,
        active_lon,
        area_label=area_choice,
        closures=closures_all,
        radius_km=float(region_radius_km),
    )
    gh_candidates = _goldenhour_nearest_candidates(
        active_lat,
        active_lon,
        k=15,
        radius_km=float(region_radius_km),
        exact_only=bool(st.session_state.get("amb_exact_only", False)),
    )
    dispatch_source = st.radio(
        "Hospital Source for Dispatch",
        ["Runtime Pool", "goldenhour.db (Read-Only)"],
        horizontal=True,
        key="dispatch_hosp_source",
    )

    selected_gh_row = None
    if dispatch_source == "goldenhour.db (Read-Only)" and gh_candidates:
        gh_choices = [
            f"{r.get('name', 'Hospital')} ({r.get('distance_km', '?')} km, ~{r.get('eta_min', '?')}m)"
            for r in gh_candidates
        ]
        selected_gh_label = col_hosp.selectbox(
            "Nearest Hospital from goldenhour.db",
            gh_choices,
            key="amb_target_gh_hosp",
        )
        selected_gh_row = gh_candidates[gh_choices.index(selected_gh_label)]
        selected_hosp_name = str(selected_gh_row.get("name", "Hospital"))
    elif ranked_hospitals:
        driver_choices = [
            f"{h['name']} ({h['distance_km']} km, ~{h['eta_min']}m)" for h in ranked_hospitals
        ]
        selected_driver_label = col_hosp.selectbox(
            "Nearest Hospital Dispatch Target",
            driver_choices,
            key="amb_target_hosp",
        )
        selected_hosp_name = selected_driver_label.split(" (")[0]
    else:
        col_hosp.selectbox(
            "Nearest Hospital Dispatch Target",
            ["No hospitals in selected region"],
            disabled=True,
            key="amb_target_hosp_empty",
        )
        selected_hosp_name = None
        st.warning(
            f"No hospitals found within {active_radius_km:.0f} km of ({active_lat:.4f}, {active_lon:.4f}) "
            f"for {REGION_POOLS[active_region_key]['label']}."
        )

    if st.button("Sync Crash Telemetry & Dispatch", type="primary", use_container_width=True):
        label = area_choice if preset else f"Custom ({active_lat:.4f}, {active_lon:.4f})"
        db.set_telemetry_state(active_lat, active_lon, label)
        st.session_state["crash_lat"] = active_lat
        st.session_state["crash_lon"] = active_lon
        st.session_state["area_label"] = label
        if selected_hosp_name:
            st.session_state["selected_dispatch_hospital"] = selected_hosp_name
            st.session_state["selected_dispatch_source"] = dispatch_source
            if selected_gh_row:
                st.session_state["selected_goldenhour_row"] = selected_gh_row
                _ensure_hospital_in_runtime_db(selected_gh_row)
        if auto_dispatch_sim and selected_hosp_name:
            src_row = selected_gh_row or (ranked_hospitals[0] if ranked_hospitals else {"distance_km": 4.0, "eta_min": 10.0})
            _create_case_record(
                {
                    "hospital": selected_hosp_name,
                    "conditions": f"eCall {sim_severity} — {label}",
                    "vitals": f"Auto-telemetry sync ({dispatch_source})",
                    "eta_min": _safe_float(src_row.get("eta_min"), 10.0),
                    "distance_km": _safe_float(src_row.get("distance_km"), 4.0),
                    "golden_min": 25,
                    "green_corridor": "Critical" in sim_severity,
                    "status": "Waiting",
                    "diverted_from": "None",
                }
            )
        st.rerun()

    render_live_dispatch_map(
        hospitals,
        "amb",
        selected_hospital=selected_hosp_name,
        map_style=map_theme,
        radius_km=float(region_radius_km),
    )

    with st.expander("Master Read-Only Hospital Lookup (goldenhour.db)", expanded=True):
        sel_c1, sel_c2, sel_c3 = st.columns([1.2, 1.4, 1.4])
        exact_only = sel_c1.checkbox("Exact geocodes only", value=False, key="amb_exact_only")
        gh_radius_km = sel_c2.slider(
            "Lookup Radius (km)",
            min_value=5,
            max_value=120,
            value=int(region_radius_km),
            step=5,
            key="gh_radius_slider",
        )
        k_nearest = sel_c3.slider("Nearest hospitals (k)", 3, 25, 8, key="amb_k_nearest")

        if Path(db.DB_PATH).exists():
            try:
                ro_rows = db.query_goldenhour_nearest(
                    active_lat,
                    active_lon,
                    k=k_nearest,
                    exact_only=exact_only,
                    radius_km=float(gh_radius_km),
                    strict_radius=True,
                )
                if any(r.get("geocode_status") == "city_fallback" for r in ro_rows):
                    st.warning(db.CITY_FALLBACK_WARNING)
                st.dataframe(ro_rows, use_container_width=True)

                if ro_rows:
                    ro_labels = [
                        f"{r.get('name', 'Hospital')} ({r.get('distance_km', '?')} km)"
                        for r in ro_rows
                    ]
                    gh_pick_c1, gh_pick_c2 = st.columns([2.6, 1.4])
                    picked_ro = gh_pick_c1.selectbox(
                        "Select Hospital from goldenhour.db",
                        ro_labels,
                        key="ro_hosp_pick",
                    )
                    picked_row = ro_rows[ro_labels.index(picked_ro)]
                    picked_name = str(picked_row.get("name", "Hospital"))
                    corridor_default = "Critical" in sim_severity
                    gh_corridor = gh_pick_c2.checkbox(
                        "Green Corridor",
                        value=corridor_default,
                        key="ro_corridor_chk",
                    )
                    if st.button("Dispatch to Selected goldenhour.db Hospital", key="ro_dispatch_btn", use_container_width=True):
                        synced_h = _ensure_hospital_in_runtime_db(picked_row)
                        st.session_state["selected_dispatch_hospital"] = picked_name
                        st.session_state["selected_dispatch_source"] = "goldenhour.db (Read-Only)"
                        st.session_state["selected_goldenhour_row"] = picked_row
                        _create_case_record(
                            {
                                "hospital": (synced_h or {}).get("name", picked_name),
                                "conditions": f"eCall {sim_severity} — {area_choice}",
                                "vitals": "Selected from goldenhour.db (read-only)",
                                "eta_min": _safe_float(picked_row.get("eta_min"), 10.0),
                                "distance_km": _safe_float(picked_row.get("distance_km"), 4.0),
                                "golden_min": 25,
                                "green_corridor": bool(gh_corridor),
                                "status": "Waiting",
                                "diverted_from": "None",
                            }
                        )
                        st.success(f"Dispatched to {picked_name}")
                        st.rerun()
                else:
                    st.info("No goldenhour.db hospitals matched within the selected radius.")
            except sqlite3.Error as exc:
                st.error(f"Read-only lookup failed: {exc}")
        else:
            st.info(f"goldenhour.db not found at {db.DB_PATH}")
    with st.expander("Export Static Matplotlib Map Snapshot"):
        snap_bytes = _render_dispatch_map_image(active_lat, active_lon, ranked_hospitals or hospitals, cases_all, closures_all)
        st.image(snap_bytes, use_container_width=True)
        st.download_button(
            "Download PNG Snapshot",
            data=snap_bytes,
            file_name="goldenhour_dispatch_snapshot.png",
            mime="image/png",
        )

with tab_hosp:
    st.subheader("Hospital ER Capacity & Incoming Cases")
    area_lat, area_lon = _clamp_lat_lon(
        st.session_state.get("crash_lat", 12.9285),
        st.session_state.get("crash_lon", 80.1180),
    )
    area_name = str(st.session_state.get("area_label") or "Tambaram - Chromepet (GST Road)")
    area_ranked, area_region_key, area_radius_km = _scoped_nearest_hospitals(
        hospitals_console,
        area_lat,
        area_lon,
        area_label=area_name,
        closures=closures_all,
        radius_km=float(region_radius_km),
    )
    area_hospitals = area_ranked or hospitals_console
    area_hospital_names = [h.get("name", "Unknown Hospital") for h in area_hospitals]
    hosp_map = {h["name"]: h for h in area_hospitals}

    st.caption(
        f"Showing hospitals scoped to **{area_name}** "
        f"({REGION_POOLS[area_region_key]['label']}, within {area_radius_km:.0f} km)"
    )

    default_source = (
        "goldenhour.db"
        if st.session_state.get("selected_dispatch_source") == "goldenhour.db (Read-Only)"
        else "App Hospital List"
    )
    hosp_list_source = st.radio(
        "Hospital List Source",
        ["App Hospital List", "goldenhour.db"],
        index=0 if default_source == "App Hospital List" else 1,
        horizontal=True,
        key="hosp_console_source_radio",
    )

    pinned_hosp = st.session_state.get("selected_dispatch_hospital") or selected_hosp_name
    lock_to_selected = st.checkbox(
        "Lock dropdown to selected dispatch hospital only",
        value=bool(pinned_hosp),
        key="lock_hosp_console_to_selected",
    )

    if hosp_list_source == "goldenhour.db" and Path(db.DB_PATH).exists():
        gh_console_rows = _goldenhour_nearest_candidates(
            area_lat,
            area_lon,
            k=25,
            radius_km=float(region_radius_km),
            exact_only=False,
        )
        gh_by_name = {str(r.get("name", "")): r for r in gh_console_rows if r.get("name")}
        if st.session_state.get("selected_goldenhour_row"):
            gh_saved = st.session_state["selected_goldenhour_row"]
            gh_by_name.setdefault(str(gh_saved.get("name", "")), gh_saved)

        if lock_to_selected and pinned_hosp:
            target_gh = gh_by_name.get(pinned_hosp) or next(
                (v for k, v in gh_by_name.items() if str(pinned_hosp).lower() in k.lower()),
                {"name": str(pinned_hosp), "lat": area_lat, "lon": area_lon, "icu_beds": 5, "er_status": "Ready", "capabilities": ["ER", "ICU"]},
            )
            synced_row = _ensure_hospital_in_runtime_db(target_gh) or target_gh
            console_pool = [synced_row]
            st.info(f"Locked to goldenhour.db hospital: **{synced_row['name']}** (synced to runtime ER capacity).")
        else:
            synced_pool = []
            for r in gh_console_rows:
                synced_pool.append(_ensure_hospital_in_runtime_db(r) or r)
            console_pool = synced_pool or area_hospitals
    else:
        if lock_to_selected and pinned_hosp:
            matched = [h for h in hospitals_all if str(h.get("name", "")).lower() == str(pinned_hosp).lower()]
            if not matched:
                matched = [h for h in hospitals_all if str(pinned_hosp).lower() in str(h.get("name", "")).lower()]
            console_pool = matched or [
                {
                    "id": -1,
                    "name": str(pinned_hosp),
                    "icu_beds": 0,
                    "er_status": "Divert",
                    "capabilities": ["ER"],
                }
            ]
            st.info(f"Locked to selected hospital: **{pinned_hosp}** (no other hospitals shown).")
        else:
            console_pool = area_hospitals

    hosp_map = {h["name"]: h for h in console_pool}
    dropdown_names = [h["name"] for h in console_pool]

    sel_h_name = st.selectbox(
        "Hospital",
        dropdown_names or ["No hospitals in selected area"],
        key="hosp_console_sel",
    )
    if sel_h_name in hosp_map:
        h_row = hosp_map[sel_h_name]
        c1, c2, c3 = st.columns(3)
        new_beds = c1.number_input("ICU Beds", min_value=0, max_value=200, value=_safe_int(h_row.get("icu_beds"), 5))
        cur_status = str(h_row.get("er_status") or "Ready")
        status_idx = ER_STATUS_OPTIONS.index(cur_status) if cur_status in ER_STATUS_OPTIONS else 0
        new_status = c2.selectbox("ER Status", ER_STATUS_OPTIONS, index=status_idx)
        cur_caps = [c for c in (h_row.get("capabilities") or ["ER", "ICU"]) if c in CAPABILITY_OPTIONS]
        new_caps = c3.multiselect("Capabilities", CAPABILITY_OPTIONS, default=cur_caps or ["ER", "ICU"])
        if st.button("Update Facility Capacity", key="hosp_save_btn"):
            target_row = h_row
            if _safe_int(h_row.get("id"), -1) <= 0:
                target_row = _ensure_hospital_in_runtime_db(
                    h_row,
                    default_icu_beds=int(new_beds),
                    default_status=str(new_status),
                    default_caps=list(new_caps or ["ER", "ICU"]),
                )
            if target_row and _safe_int(target_row.get("id"), -1) > 0:
                _update_hospital_facilities(target_row["id"], new_beds, new_status, new_caps)
                st.success(f"Updated {target_row['name']}: {new_beds} ICU beds, {new_status}.")
                st.rerun()

        eval_res = _evaluate_hospital_accommodation(
            {**h_row, "icu_beds": new_beds, "er_status": new_status},
            severity_label=str(st.session_state.get("sim_sev", "Critical (GCS 6)")),
        )
        if eval_res["can_accommodate"]:
            st.success(f"Accommodation Decision ({sel_h_name}): CAN ACCOMMODATE — {eval_res['reason']}")
        else:
            st.error(f"Accommodation Decision ({sel_h_name}): CANNOT ACCOMMODATE — {eval_res['reason']}")

    st.dataframe(console_pool, use_container_width=True)
    if cases_all:
        st.subheader("Active Cases")
        for case in cases_all:
            cols = st.columns([3, 2, 1.5, 1.5, 1.5])
            cols[0].write(f"**#{case.get('id')}** {case.get('hospital')} — {case.get('conditions')}")
            cols[1].write(f"Status: `{case.get('status')}` | ETA: {case.get('eta_min')}m")
            if cols[2].button("Accept", key=f"acc_{case['id']}"):
                target_h = sel_h_name if st.session_state.get("lock_hosp_console_to_selected") else case.get("hospital")
                if st.session_state.get("lock_hosp_console_to_selected") and sel_h_name in hosp_map:
                    eval_acc = _evaluate_hospital_accommodation(
                        {**hosp_map[sel_h_name], "icu_beds": new_beds, "er_status": new_status},
                        severity_label=str(st.session_state.get("sim_sev", "Critical (GCS 6)")),
                    )
                    if not eval_acc["can_accommodate"]:
                        st.error(f"{sel_h_name} cannot accept: {eval_acc['reason']}")
                        continue
                _update_case_status(case["id"], "Accepted", hospital_name=target_h)
                st.rerun()
            corr_val = bool(case.get("green_corridor"))
            if cols[3].button("Corridor ON" if not corr_val else "Corridor OFF", key=f"corr_{case['id']}"):
                _toggle_corridor(case["id"], not corr_val)
                st.rerun()
            if cols[4].button("Reroute", key=f"rer_{case['id']}"):
                if st.session_state.get("lock_hosp_console_to_selected") and sel_h_name in hosp_map:
                    eval_lock = _evaluate_hospital_accommodation(
                        {**hosp_map[sel_h_name], "icu_beds": new_beds, "er_status": new_status},
                        severity_label=str(st.session_state.get("sim_sev", "Critical (GCS 6)")),
                    )
                    if not eval_lock["can_accommodate"]:
                        st.warning(f"{sel_h_name} cannot accommodate: {eval_lock['reason']}")
                    else:
                        _update_case_status(case["id"], "Accepted", hospital_name=sel_h_name)
                else:
                    alt = next((n for n in area_hospital_names if n != case.get("hospital")), case.get("hospital"))
                    _update_case_status(case["id"], "Rerouted", diverted_from=case.get("hospital"), new_hospital=alt)
                st.rerun()

with tab_ctrl:
    st.subheader("Central Command (108) — Escalations & Live Map")
    alerts = _load_escalations()
    if alerts:
        st.dataframe(alerts, use_container_width=True)
    else:
        st.info("No active 108 escalations.")
    ctrl_selected_hosp = st.session_state.get("selected_dispatch_hospital") or selected_hosp_name
    render_live_dispatch_map(
        hospitals,
        "ctrl",
        selected_hospital=ctrl_selected_hosp,
        map_style=map_theme,
        radius_km=float(region_radius_km),
    )

with tab_hw:
    try:
        active_cnt = sum(1 for c in closures_all if _is_closure_active_block(c))
        reopened_cnt = len(closures_all) - active_cnt

        hw1, hw2, hw3 = st.columns(3)
        hw1.metric("Active Road Closures", active_cnt)
        hw2.metric("Reopened Roads", reopened_cnt)
        hw3.metric("Total Logged Hazards", len(closures_all))

        with st.expander("Log Field Road Hazard / Closure", expanded=not closures_all):
            hw_auth = st.selectbox(
                "Reporting Authority",
                [
                    "State Highways Dept (NH/SH)",
                    "Greater Chennai Corporation / Municipality",
                    "Traffic Police Engineering Cell",
                ],
                key="hw_auth_sel",
            )
            hw_road = st.text_input("Road / Junction", "GST Road - Chromepet Flyover", key="hw_road_inp")
            cv_model = st.session_state.get("cv_model_obj")
            cv_kind = st.session_state.get("cv_model_kind", "none")
            model_name = (
                Path(st.session_state["cv_model_path"]).name
                if st.session_state.get("cv_model_path")
                else "No trained model loaded"
            )
            if cv_model is None:
                saved_files = [
                    p.name for p in sorted(MODELS_DIR.iterdir())
                    if p.is_file() and p.suffix.lower() in {".pt", ".pth", ".onnx", ".pkl", ".joblib"}
                ] if MODELS_DIR.exists() else []
                if saved_files:
                    st.warning(
                        f"Found model file(s) in `models/` ({', '.join(saved_files)}), "
                        "but none could be loaded into memory. Check dependencies (e.g., `ultralytics`, `onnxruntime`, `torch`) "
                        "or enable Manual override below."
                    )
                else:
                    st.warning(
                        f"No trained CV/MCV model found in `{MODELS_DIR}` or active in the sidebar. "
                        "Upload a `.pt`/`.onnx`/`.pkl` model in the sidebar, or enable Manual override below."
                    )
            else:
                st.info(f"Model-driven mode active: **{model_name}** ({cv_kind}) decides severity & closure.")

            hw_note = st.text_input("Hazard note / location context", "Surface damage / waterlogging", key="hw_note_inp")
            uploaded_road_img = st.file_uploader(
                "Road hazard photo (required for model inference)",
                type=["png", "jpg", "jpeg", "webp"],
                key="hw_img_uploader",
            )

            hw_override_enabled = st.checkbox(
                "Manual override (only use if bypassing trained model)",
                value=False,
                key="hw_override_enabled_chk",
            )
            hw_sev = "LOW"
            hw_force = False
            if hw_override_enabled:
                ov_c1, ov_c2 = st.columns([2, 1])
                hw_sev = ov_c1.selectbox("Override Severity", list(SEVERITY_ORDER), index=1, key="hw_sev_inp")
                hw_force = ov_c2.checkbox("Force Road Closure", value=False, key="hw_force_chk")

            # Show any persisted feedback from the previous submit before rerun
            if st.session_state.get("_hw_last_error"):
                st.error(st.session_state.pop("_hw_last_error"))
            if st.session_state.get("_hw_last_success"):
                st.success(st.session_state.pop("_hw_last_success"))

            if st.button("Record Hazard", key="hw_save_btn", use_container_width=True):
                try:
                    if cv_model is None and not hw_override_enabled:
                        st.session_state["_hw_last_error"] = (
                            "Blocked: load your trained CV/MCV model in the sidebar or enable Manual override."
                        )
                        st.rerun()
                    if uploaded_road_img is None and not hw_override_enabled:
                        st.session_state["_hw_last_error"] = (
                            "Blocked: upload a road hazard image for the trained model to decide severity."
                        )
                        st.rerun()

                    saved_name = None
                    pred = None
                    if uploaded_road_img is not None:
                        saved_path = UPLOADS_DIR / uploaded_road_img.name
                        saved_path.write_bytes(uploaded_road_img.getbuffer())
                        saved_name = uploaded_road_img.name
                        pred = predict_hazard_severity(
                            uploaded_road_img,
                            severity_override=(hw_sev if hw_override_enabled else None),
                            force_close=hw_force,
                            manual_override_enabled=hw_override_enabled,
                        )

                    if hw_override_enabled:
                        effective_sev = "SEVERE" if hw_force else hw_sev
                        effective_summary = (
                            f"MANUAL OVERRIDE ({effective_sev}): {pred['summary']}"
                            if pred is not None
                            else f"MANUAL OVERRIDE ({effective_sev}): {hw_note}"
                        )
                    else:
                        effective_sev = pred["severity"]
                        effective_summary = f"{pred['summary']} | Note: {hw_note}" if hw_note else pred["summary"]

                    policy = _submit_hazard_alert(
                        authority=hw_auth,
                        road_name=hw_road,
                        lat=st.session_state.crash_lat,
                        lon=st.session_state.crash_lon,
                        hazard_summary=effective_summary,
                        image_name=saved_name,
                        severity=effective_sev,
                        force_close=hw_force,
                        manual_override_enabled=hw_override_enabled,
                    )
                    st.session_state["_hw_last_success"] = (
                        f"Logged hazard on {hw_road} ({policy['severity']} — {policy['status']})."
                    )
                    st.rerun()
                except Exception as exc:
                    st.session_state["_hw_last_error"] = f"Failed to record hazard: {exc}"
                    st.rerun()

        if closures_all:
            for cl in closures_all:
                c_cols = st.columns([4, 1.5, 1.5])
                c_cols[0].write(
                    f"**#{cl.get('id')} {cl.get('road_name')}** [{cl.get('severity')}] — "
                    f"`{cl.get('status')}` | {cl.get('hazard_summary', '')}"
                )
                if cl.get("status") != "Reopened":
                    if c_cols[1].button("Reopen Road", key=f"reopen_{cl['id']}"):
                        _set_closure_status(cl["id"], "Reopened")
                        st.rerun()
                else:
                    if c_cols[1].button("Re-close", key=f"reclose_{cl['id']}"):
                        _set_closure_status(cl["id"], "Temporarily Closed")
                        st.rerun()
        else:
            st.info("No road hazards or closures logged yet. Use the form above to record one.")
    except Exception as exc:
        st.error(f"Highways & Municipality error: {exc}")
        st.exception(exc)
