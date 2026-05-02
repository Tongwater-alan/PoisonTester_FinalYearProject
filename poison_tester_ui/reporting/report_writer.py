import os
import json
from dataclasses import dataclass, asdict
from typing import Dict, Any, List

from poison_tester_ui.utils.io import save_json


def _append_mapping_section(md: List[str], title: str, payload: Dict[str, Any]) -> None:
    if not payload:
        return
    md.append(f"\n## {title}\n")
    for k, v in payload.items():
        if isinstance(v, float):
            md.append(f"- {k}: **{v:.4f}**")
        elif isinstance(v, (dict, list)):
            md.append(f"- {k}: `{json.dumps(v, ensure_ascii=False)}`")
        else:
            md.append(f"- {k}: `{v}`")


def _append_preview_group_section(md: List[str], title: str, payload: Dict[str, Any]) -> None:
    if not payload:
        return
    count = int(payload.get("count", 0) or 0)
    md.append(f"\n### {title}\n")
    md.append(f"- count: `{count}`")
    for item in payload.get("items", []):
        image_path = item.get("image_path")
        caption = item.get("caption") or title
        if image_path:
            md.append(f"- {caption}: `{image_path}`")
            md.append(f"![{caption}]({image_path})")


@dataclass
class RunReport:
    meta: Dict[str, Any]
    environment: Dict[str, Any]
    seed: int
    data: Dict[str, Any]
    preprocess: Dict[str, Any]
    model: Dict[str, Any]
    results: Dict[str, Any]
    plots: Dict[str, str]

def write_run_report(report: RunReport, run_dir: str) -> None:
    save_json(os.path.join(run_dir, "report.json"), asdict(report))

    md = []
    md.append("# Poison Tester Report\n")
    _append_mapping_section(md, "Run", {"seed": report.seed, **report.meta})
    _append_mapping_section(md, "Data", report.data)
    _append_mapping_section(md, "Preprocess", report.preprocess)
    _append_mapping_section(md, "Model", report.model)
    _append_mapping_section(md, "Baseline", report.results.get("baseline", {}))
    _append_mapping_section(md, "Attack", report.results.get("attack", {}))

    defense_rows = report.results.get("defense", [])
    if defense_rows:
        md.append("\n## Defense\n")
        for d in defense_rows:
            md.append(f"### {d.get('name')}")
            for k, v in d.items():
                if k in ("name",):
                    continue
                if isinstance(v, float):
                    md.append(f"- {k}: **{v:.4f}**")
                elif isinstance(v, (dict, list)):
                    md.append(f"- {k}: `{json.dumps(v, ensure_ascii=False)}`")
                elif isinstance(v, (int, str)) or v is None:
                    md.append(f"- {k}: `{v}`")
            md.append("")

    per_defense_metrics = report.results.get("per_defense_metrics", [])
    if per_defense_metrics:
        md.append("\n## Per-defense Metrics\n")
        for row in per_defense_metrics:
            md.append(f"- `{json.dumps(row, ensure_ascii=False)}`")

    _append_mapping_section(md, "Final-filter Metrics", report.results.get("final_filter", {}))
    _append_mapping_section(md, "Post-defense", report.results.get("post_defense", {}))
    _append_mapping_section(md, "Defended Model", report.results.get("defended_model", {}))

    detection_previews = report.results.get("detection_previews", {})
    if detection_previews:
        md.append("\n## Detection Previews\n")
        _append_preview_group_section(md, "True Positives", detection_previews.get("true_positives", {}))
        _append_preview_group_section(md, "False Positives", detection_previews.get("false_positives", {}))
        _append_preview_group_section(md, "False Negatives", detection_previews.get("false_negatives", {}))

    poisoned_samples = report.results.get("poisoned_samples", {})
    if poisoned_samples:
        md.append("\n## Poisoned Samples\n")
        md.append(f"- count: `{int(poisoned_samples.get('count', 0) or 0)}`")
        for item in poisoned_samples.get("items", []):
            image_path = item.get("image_path")
            caption = item.get("caption") or "poisoned sample"
            if image_path:
                md.append(f"- {caption}: `{image_path}`")
                md.append(f"![{caption}]({image_path})")

    md.append("\n## Plots\n")
    for k, v in report.plots.items():
        md.append(f"- {k}: `{v}`")

    with open(os.path.join(run_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))