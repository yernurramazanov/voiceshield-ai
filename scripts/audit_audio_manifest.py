"""Check local audio manifest completeness and split leakage without exposing IDs."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

LABELS = {"real", "synthetic"}
SPLITS = {"train", "dev", "test"}
MAX_ENCODED_BYTES = 20_000_000
REQUIRED_FIELDS = ("sample_id", "path", "label", "split", "source", "condition", "consent_basis")
GROUP_FIELDS = ("speaker_group_id", "source_group_id", "generator_group_id")
GROUP_APPLIES_TO = {
    "speaker_group_id": LABELS,
    "source_group_id": LABELS,
    "generator_group_id": {"synthetic"},
}


def audit_manifest(path: Path) -> tuple[dict[str, object], list[str]]:
    errors: list[str] = []
    sample_ids: set[str] = set()
    split_counts: Counter[str] = Counter()
    label_counts: dict[str, Counter[str]] = defaultdict(Counter)
    group_splits: dict[str, dict[str, set[str]]] = {
        name: defaultdict(set) for name in GROUP_FIELDS
    }
    group_present: Counter[str] = Counter()
    group_applicable: Counter[str] = Counter()
    total = 0

    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"Cannot read the local manifest ({type(exc).__name__})") from None

    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        total += 1
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            errors.append(f"line {line_number}: invalid JSON")
            continue
        if not isinstance(row, dict):
            errors.append(f"line {line_number}: expected a JSON object")
            continue

        missing = [name for name in REQUIRED_FIELDS if not isinstance(row.get(name), str) or not row[name].strip()]
        if missing:
            errors.append(f"line {line_number}: missing required fields ({', '.join(missing)})")
            continue

        sample_id = row["sample_id"]
        audio_path = row["path"]
        label = row["label"]
        split = row["split"]
        if sample_id in sample_ids:
            errors.append(f"line {line_number}: duplicate sample_id")
        sample_ids.add(sample_id)
        if label not in LABELS:
            errors.append(f"line {line_number}: label must be 'real' or 'synthetic'")
        if split not in SPLITS:
            errors.append(f"line {line_number}: split must be train, dev, or test")
        if label in LABELS and split in SPLITS:
            split_counts[split] += 1
            label_counts[split][label] += 1

        resolved_audio = (path.parent / audio_path).resolve()
        try:
            if not resolved_audio.is_file():
                errors.append(f"line {line_number}: audio file is missing")
            elif resolved_audio.stat().st_size > MAX_ENCODED_BYTES:
                errors.append(f"line {line_number}: audio exceeds 20 MB")
        except OSError:
            errors.append(f"line {line_number}: audio file cannot be inspected")

        if split in SPLITS:
            for field in GROUP_FIELDS:
                if label in GROUP_APPLIES_TO[field]:
                    group_applicable[field] += 1
                group_id = row.get(field)
                if label in GROUP_APPLIES_TO[field] and isinstance(group_id, str) and group_id.strip():
                    group_present[field] += 1
                    group_splits[field][group_id].add(split)

    if total == 0:
        errors.append("manifest contains no rows")
    for split, counts in label_counts.items():
        if set(counts) != LABELS:
            errors.append(f"split '{split}' must contain both labels")

    overlap_counts = {
        field: sum(len(splits) > 1 for splits in groups.values())
        for field, groups in group_splits.items()
    }
    completeness = {
        field: {
            "rows_with_value": group_present[field],
            "applicable_rows": group_applicable[field],
            "complete": group_applicable[field] > 0 and group_present[field] == group_applicable[field],
        }
        for field in GROUP_FIELDS
    }
    disjoint = {
        field: (overlap_counts[field] == 0 if completeness[field]["complete"] else None)
        for field in GROUP_FIELDS
    }
    passed = not errors and all(value is True for value in disjoint.values())

    report: dict[str, object] = {
        "valid": not errors,
        "ready_for_split_claim": passed,
        "row_count": total,
        "split_counts": dict(split_counts),
        "label_counts": {split: dict(counts) for split, counts in label_counts.items()},
        "group_metadata": completeness,
        "group_ids_spanning_splits": overlap_counts,
        "groups_disjoint_across_splits": disjoint,
        "note": "A true value confirms only manifest-level separation; it does not prove the labels or provenance are correct.",
    }
    return report, errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("evaluation/audio/manifest.jsonl"))
    parser.add_argument("--output", type=Path, help="Optional path for the path-free JSON audit report")
    args = parser.parse_args()
    try:
        report, errors = audit_manifest(args.manifest)
    except ValueError as exc:
        parser.error(str(exc))
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if errors:
        print(json.dumps({"issues": errors}, ensure_ascii=False, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0 if report["ready_for_split_claim"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
