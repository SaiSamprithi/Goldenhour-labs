import argparse
import json


def score_to_severity(score: float) -> str:
    value = float(score)
    if value >= 70.0:
        return "SEVERE"
    if value >= 35.0:
        return "MODERATE"
    return "LOW"


def compute_hazard_score(
    *,
    detections: int = 0,
    max_conf: float = 0.0,
    area_ratio: float = 0.0,
    class_weights: list[float] | None = None,
    explicit_probs: list[float] | None = None,
) -> tuple[float, str]:
    if explicit_probs and len(explicit_probs) >= 3:
        p_low, p_mod, p_sev = [max(0.0, float(x)) for x in explicit_probs[:3]]
        total = max(p_low + p_mod + p_sev, 1e-6)
        score = 100.0 * (0.15 * p_low + 0.55 * p_mod + 1.0 * p_sev) / total
        return round(min(100.0, max(0.0, score)), 1), "class_probs"

    area_component = min(45.0, max(0.0, float(area_ratio)) * 260.0)
    conf_component = min(30.0, max(0.0, float(max_conf)) * 30.0)
    if class_weights:
        weighted_sum = sum(max(0.0, float(w)) for w in class_weights)
        count_component = min(25.0, weighted_sum * 10.0)
        method = "weighted_detections"
    else:
        count_component = min(25.0, max(0, int(detections)) * 8.0)
        method = "bbox_area_conf"

    score = area_component + conf_component + count_component
    return round(min(100.0, max(0.0, score)), 1), method


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="GoldenHour CV hazard scoring module and optional CLI check."
    )
    parser.add_argument("--detections", type=int, default=None, help="Detection box count")
    parser.add_argument("--max-conf", type=float, default=0.0, help="Max detection confidence (0-1)")
    parser.add_argument("--area-ratio", type=float, default=0.0, help="Bounding-box area ratio (0-1)")
    parser.add_argument(
        "--weights",
        type=float,
        nargs="*",
        default=None,
        help="Optional per-detection severity weights",
    )
    parser.add_argument(
        "--probs",
        type=float,
        nargs=3,
        metavar=("LOW", "MODERATE", "SEVERE"),
        default=None,
        help="Explicit 3-class probabilities",
    )
    parser.add_argument("--json", action="store_true", help="Print JSON output")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    has_custom_input = (
        args.probs is not None
        or args.detections is not None
        or args.weights is not None
        or args.max_conf > 0.0
        or args.area_ratio > 0.0
    )

    if has_custom_input:
        score, method = compute_hazard_score(
            detections=args.detections or 0,
            max_conf=args.max_conf,
            area_ratio=args.area_ratio,
            class_weights=args.weights,
            explicit_probs=args.probs,
        )
        rows = [
            {
                "case": "custom",
                "score": score,
                "severity": score_to_severity(score),
                "method": method,
            }
        ]
    else:
        samples = [
            ("low_probs", {"explicit_probs": [0.90, 0.08, 0.02]}),
            (
                "moderate_pothole",
                {"detections": 1, "max_conf": 0.72, "area_ratio": 0.08, "class_weights": [1.2]},
            ),
            ("severe_probs", {"explicit_probs": [0.02, 0.08, 0.90]}),
        ]
        rows = []
        for name, kwargs in samples:
            score, method = compute_hazard_score(**kwargs)
            rows.append(
                {
                    "case": name,
                    "score": score,
                    "severity": score_to_severity(score),
                    "method": method,
                }
            )

    if args.json:
        print(json.dumps(rows, indent=2))
        return

    for row in rows:
        print(
            f"{row['case']}: score={row['score']:.1f}/100 "
            f"severity={row['severity']} method={row['method']}"
        )


if __name__ == "__main__":
    main()