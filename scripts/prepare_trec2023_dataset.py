#!/usr/bin/env python3
"""Prepare the judged TREC 2023 training pairs with the narrative patient view."""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.download_trec2023_raw import checksums, verify
from src.json_ops import dump_jsonl, load_jsonl

# A historical trial identifier appears in the judgments for this snapshot.
QREL_ID_ALIASES = {"NCT04817787": "NCT03355469"}
PATIENT_VIEW_NAMES = ("questionnaire", "canonical_facts", "narrative")


def element_text(element: ET.Element | None) -> str:
    if element is None:
        return ""
    text = "".join(element.itertext()).replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.strip() for line in text.splitlines()]
    output: list[str] = []
    previous_blank = False
    for line in lines:
        if line:
            output.append(line)
            previous_blank = False
        elif output and not previous_blank:
            output.append("")
            previous_blank = True
    return "\n".join(output).strip()


def split_criteria(text: str) -> tuple[str, str]:
    if not text:
        return "", ""
    inclusion = re.search(r"(?im)^\s*(?:key\s+)?inclusion criteria\s*:?\s*", text)
    exclusion = re.search(r"(?im)^\s*(?:key\s+)?exclusion criteria\s*:?\s*", text)
    if inclusion and exclusion and inclusion.start() < exclusion.start():
        return text[inclusion.end() : exclusion.start()].strip(), text[exclusion.end() :].strip()
    if exclusion:
        return text[: exclusion.start()].strip(), text[exclusion.end() :].strip()
    if inclusion:
        return text[inclusion.end() :].strip(), ""
    return text.strip(), ""


def list_text(root: ET.Element, path: str) -> list[str]:
    values: list[str] = []
    seen: set[str] = set()
    for element in root.findall(path):
        value = element_text(element)
        if value and value not in seen:
            values.append(value)
            seen.add(value)
    return values


def parse_trial(xml_bytes: bytes) -> tuple[str, dict[str, Any]]:
    root = ET.fromstring(xml_bytes)
    nctid = element_text(root.find("./id_info/nct_id"))
    title = element_text(root.find("brief_title")) or element_text(root.find("official_title"))
    summary = element_text(root.find("./brief_summary/textblock"))
    criteria = element_text(root.find("./eligibility/criteria/textblock"))
    inclusion, exclusion = split_criteria(criteria)
    interventions = list_text(root, "./intervention/intervention_name")
    diseases = list_text(root, "./condition")
    phase = element_text(root.find("phase"))
    enrollment = element_text(root.find("enrollment"))

    metadata: dict[str, Any] = {
        "brief_title": title,
        "phase": phase,
        "drugs": str(interventions),
        "drugs_list": interventions,
        "diseases": str(diseases),
        "diseases_list": diseases,
        "enrollment": enrollment,
        "inclusion_criteria": inclusion,
        "exclusion_criteria": exclusion,
        "brief_summary": summary,
    }
    text = (
        f"Summary: {summary}\n"
        f"Inclusion criteria: {inclusion}\n"
        f"Exclusion criteria: {exclusion}"
    ).strip()
    return nctid, {"_id": nctid, "title": title, "text": text, "metadata": metadata}


def build_questionnaire_text(template: str, fields: list[dict[str, str]]) -> str:
    """Preserve the original non-empty questionnaire fields in a text-safe layout."""
    lines = [f"Condition: {template}"]
    for field in fields:
        if field["value"]:
            lines.append(f"{field['name']}: {field['value']}")
    return "\n".join(lines)


def build_canonical_facts_text(template: str, fields: list[dict[str, str]]) -> str:
    """Encode observed, explicitly negative, and missing facts without imputation."""
    known_fields = [field for field in fields if field["value"]]
    missing_fields = [field for field in fields if not field["value"]]
    lines = [f"Clinical context: {template}", "Observed patient facts:"]
    if known_fields:
        lines.extend(f"- {field['name']} = {field['value']}" for field in known_fields)
    else:
        lines.append("- None reported")
    lines.append("Unknown or unreported information:")
    if missing_fields:
        lines.extend(f"- {field['name']}" for field in missing_fields)
    else:
        lines.append("- None")
    return "\n".join(lines)


def _finish_sentence(text: str) -> str:
    text = text.strip()
    if text and text[-1] not in ".!?":
        text += "."
    return text


def build_narrative_text(template: str, fields: list[dict[str, str]]) -> str:
    """Render a faithful free-text vignette while retaining unknown information."""
    known_fields = [field for field in fields if field["value"]]
    missing_names = [field["name"] for field in fields if not field["value"]]
    sentences = [_finish_sentence(f"The clinical context is {template}")]
    sentences.extend(
        _finish_sentence(
            f"For {field['name']}, the reported value is {field['value']}"
        )
        for field in known_fields
    )
    if missing_names:
        sentences.append(
            _finish_sentence(
                "The following information is unknown or unreported: "
                + ", ".join(missing_names)
            )
        )
    return " ".join(sentences)


def build_patient_views(template: str, fields: list[dict[str, str]]) -> dict[str, str]:
    views = {
        "questionnaire": build_questionnaire_text(template, fields),
        "canonical_facts": build_canonical_facts_text(template, fields),
        "narrative": build_narrative_text(template, fields),
    }
    validate_patient_views(template, fields, views)
    return views


def validate_patient_views(
    template: str,
    fields: list[dict[str, str]],
    views: dict[str, str],
) -> None:
    """Fail fast if a converted view drops any source field name or observed value."""
    if tuple(views) != PATIENT_VIEW_NAMES:
        raise ValueError(f"Unexpected patient views: {tuple(views)}")
    for view_name, text in views.items():
        if not text.strip():
            raise ValueError(f"Empty {view_name} view")
        if template not in text:
            raise ValueError(f"Template {template!r} missing from {view_name} view")
        for field in fields:
            if field["name"] not in text and (
                field["value"] or view_name != "questionnaire"
            ):
                raise ValueError(
                    f"Field name {field['name']!r} missing from {view_name} view"
                )
            if field["value"] and field["value"] not in text:
                raise ValueError(
                    f"Field value {field['value']!r} missing from {view_name} view"
                )


def load_topics(path: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    root = ET.parse(path).getroot()
    queries: list[dict[str, Any]] = []
    by_official_id: dict[str, dict[str, Any]] = {}
    for topic in root.findall("topic"):
        official_id = topic.attrib["number"]
        template = topic.attrib.get("template", "")
        if not official_id.isdigit() or official_id in by_official_id or not template.strip():
            raise ValueError("Invalid or duplicate topic")
        fields = [
            {"name": field.attrib.get("name", ""), "value": element_text(field)}
            for field in topic.findall("field")
        ]
        if not fields or any(not field["name"].strip() for field in fields):
            raise ValueError(f"Missing questionnaire fields in topic {official_id}")
        local_id = f"trec-2023{official_id}"
        patient_views = build_patient_views(template, fields)
        query = {
            "_id": local_id,
            "text": patient_views["narrative"],
            "metadata": {
                "official_topic_id": official_id,
                "template": template,
                "fields": fields,
                "source_format": "trec2023_questionnaire",
                "primary_patient_view": "narrative",
                "patient_views": patient_views,
            },
        }
        queries.append(query)
        by_official_id[official_id] = query
    return queries, by_official_id


def load_qrels(path: Path) -> list[tuple[str, str, int]]:
    rows: list[tuple[str, str, int]] = []
    seen = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            parts = line.split()
            if len(parts) != 4:
                raise ValueError(f"Malformed qrels line {line_number}: {line.rstrip()}")
            topic_id, _, nctid, label = parts
            if not re.fullmatch(r"NCT[0-9]{8}", nctid) or label not in {"0", "1", "2"}:
                raise ValueError(f"Invalid trial ID or grade on line {line_number}")
            if (topic_id, nctid) in seen:
                raise ValueError(f"Duplicate judgment on line {line_number}")
            seen.add((topic_id, nctid))
            rows.append((topic_id, nctid, int(label)))
    return rows


def extract_judged_trials(raw_dir: Path, judged_ids: set[str]) -> dict[str, dict[str, Any]]:
    trials: dict[str, dict[str, Any]] = {}
    aliases_by_canonical: dict[str, list[str]] = defaultdict(list)
    for alias, canonical in QREL_ID_ALIASES.items():
        if alias in judged_ids:
            aliases_by_canonical[canonical].append(alias)
    archive_target_ids = judged_ids | set(aliases_by_canonical)
    archives = [raw_dir / name for name in checksums() if name.endswith(".zip")]
    seen = set()
    for archive in archives:
        found_in_archive = 0
        with zipfile.ZipFile(archive) as handle:
            for member in handle.infolist():
                if not member.filename.endswith(".xml"):
                    continue
                nctid = Path(member.filename).stem
                if nctid not in archive_target_ids:
                    continue
                if nctid in seen:
                    raise ValueError(f"Duplicate trial in snapshot: {nctid}")
                seen.add(nctid)
                parsed_id, trial = parse_trial(handle.read(member))
                if parsed_id != nctid:
                    raise ValueError(f"NCT ID mismatch in {member.filename}: {parsed_id}")
                if nctid in judged_ids and nctid not in QREL_ID_ALIASES:
                    trials[nctid] = trial
                for alias in aliases_by_canonical.get(nctid, []):
                    alias_trial = dict(trial)
                    alias_trial["_id"] = alias
                    alias_trial["metadata"] = dict(trial["metadata"])
                    alias_trial["metadata"]["canonical_nct_id"] = nctid
                    trials[alias] = alias_trial
                found_in_archive += 1
        print(f"[parsed] {archive.name}: {found_in_archive:,} judged trials", flush=True)
    missing = judged_ids - trials.keys()
    if missing:
        preview = ", ".join(sorted(missing)[:10])
        raise RuntimeError(f"Missing {len(missing)} judged trials from archives: {preview}")
    return trials


def inputs(raw_dir):
    for name in ("topics2023.xml", "qrels2023.txt"):
        verify(raw_dir / name, checksums()[name])
    queries, index = load_topics(raw_dir / "topics2023.xml")
    qrels = load_qrels(raw_dir / "qrels2023.txt")
    judged = {topic for topic, _, _ in qrels}
    excluded = sorted(set(index) - judged, key=int)
    if judged - index.keys() or excluded != ["2", "11", "40"] or len(judged) != 37:
        raise ValueError("Unexpected set of TREC 2023 topics")
    kept = [q for q in queries if q["metadata"]["official_topic_id"] in judged]
    pairs = [{"patient_id": index[topic]["_id"], "trial_id": trial, "grade": grade}
             for topic, trial, grade in qrels]
    stats = {
        "official_topics": len(queries),
        "judged_topics": len(kept),
        "excluded_topic_ids": excluded,
        "pairs": len(pairs),
        "unique_judged_trials": len({r["trial_id"] for r in pairs}),
        "labels": dict(sorted(Counter(str(r["grade"]) for r in pairs).items())),
        "missing_fields": sum(not field["value"] for q in kept for field in q["metadata"]["fields"]),
        "primary_patient_view": "narrative",
    }
    return kept, pairs, stats


def validate(raw_dir, output, expected_corpus=None):
    queries, pairs, stats = inputs(raw_dir)
    for name, expected in (("queries", queries), ("pairs", pairs)):
        actual = load_jsonl(output / f"{name}.jsonl")
        if name == "pairs" and any(type(row.get("grade")) is not int for row in actual):
            raise ValueError("Expected an integer grade in each pair")
        if actual != expected:
            raise ValueError(f"{name} differs from the source inputs")
    if json.loads((output / "stats.json").read_text(encoding="utf-8")) != stats:
        raise ValueError("Incorrect dataset counts")
    ids = {r["trial_id"] for r in pairs}
    if expected_corpus is None:
        expected_corpus = read_snapshot(raw_dir, ids)
    corpus = load_jsonl(output / "corpus.jsonl")
    if len(corpus) != len(ids) or any(
        row != expected_corpus[trial] for trial, row in zip(sorted(ids), corpus)
    ):
        raise ValueError("Trial corpus differs from the judged snapshot")
    return stats


def read_snapshot(raw_dir, ids):
    for name, digest in checksums().items():
        if name.endswith(".zip"):
            verify(raw_dir / name, digest)
    return extract_judged_trials(raw_dir, ids)


def prepare(raw_dir, output):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    queries, pairs, stats = inputs(raw_dir)
    trials = read_snapshot(raw_dir, {r["trial_id"] for r in pairs})
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        stage = Path(scratch) / "prepared"
        stage.mkdir()
        dump_jsonl(stage / "queries.jsonl", queries)
        dump_jsonl(stage / "pairs.jsonl", pairs)
        dump_jsonl(stage / "corpus.jsonl", (trials[key] for key in sorted(trials)))
        (stage / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        validate(raw_dir, stage, trials)
        stage.rename(output)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/trec_2023"))
    args = parser.parse_args()
    print(json.dumps(prepare(args.raw_dir, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
