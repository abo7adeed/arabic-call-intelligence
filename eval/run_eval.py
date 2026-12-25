"""Evaluation CLI.

    python -m eval.run_eval --manifest samples/eval_manifest.example.json
    python -m eval.run_eval --self-test

The manifest needs reference transcripts (and optionally reference intent and
sentiment labels). Without references this refuses to produce numbers: a WER
cannot be computed from unlabelled audio, and inventing one would be dishonest.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from app.config import Settings
from app.services.pipeline import CallAnalysisPipeline
from eval.metrics import cer, classification_metrics, corpus_wer, timing_stats, wer


def _load_manifest(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if "items" not in data or not isinstance(data["items"], list):
        raise SystemExit("Manifest must contain an 'items' list")
    return data


def _resolve(path_str: str, manifest_path: Path, base_dir: str | None) -> Path:
    candidate = Path(path_str)
    if candidate.is_absolute():
        return candidate
    if base_dir:
        return (manifest_path.parent / base_dir / path_str).resolve()
    return (manifest_path.parent / path_str).resolve()


def run(manifest_path: Path, out_dir: Path) -> int:
    manifest = _load_manifest(manifest_path)
    items = manifest["items"]
    labelled = [i for i in items if i.get("reference_transcript")]
    if not labelled:
        print("No reference_transcript values in the manifest, so WER/CER cannot be computed.\n"
              "Add transcripts for the files you have labels for, or run --self-test to check "
              "the metric implementation.", file=sys.stderr)
        return 2

    settings = Settings()
    from app.asr.registry import build_asr
    from app.diarization.base import build_diarizer

    pipeline = CallAnalysisPipeline(settings, build_asr(settings), build_diarizer(settings))

    rows = []
    asr_pairs: list[tuple[str, str]] = []
    intent_true: list[str] = []
    intent_pred: list[str] = []
    sentiment_true: list[str] = []
    sentiment_pred: list[str] = []
    rtf_values: list[float] = []

    for item in items:
        audio_path = _resolve(item["audio"], manifest_path, manifest.get("audio_dir"))
        if not audio_path.exists():
            print(f"skipping missing file: {audio_path}", file=sys.stderr)
            continue
        started = time.perf_counter()
        result = pipeline.analyze(audio_path, filename=audio_path.name,
                                  speaker_roles=item.get("speaker_roles"))
        wall = time.perf_counter() - started
        duration = result["audio"]["duration_seconds"]
        rtf = wall / duration if duration else None
        if rtf is not None:
            rtf_values.append(rtf)

        row = {
            "audio": audio_path.name,
            "duration_seconds": duration,
            "wall_seconds": round(wall, 3),
            "real_time_factor": round(rtf, 4) if rtf else None,
            "predicted_intent": result["analytics"]["interpretations"]["main_intent"]["value"],
            "predicted_sentiment": result["analytics"]["interpretations"]["overall_sentiment"]["value"],
        }
        reference = item.get("reference_transcript")
        if reference:
            hypothesis = result["transcript"].get("text") or " ".join(
                seg["text"] for seg in result["transcript"]["segments"])
            row["wer"] = wer(reference, hypothesis)["wer"]
            row["cer"] = cer(reference, hypothesis)["cer"]
            asr_pairs.append((reference, hypothesis))
        if item.get("reference_intent"):
            intent_true.append(item["reference_intent"])
            intent_pred.append(row["predicted_intent"])
        if item.get("reference_sentiment"):
            sentiment_true.append(item["reference_sentiment"])
            sentiment_pred.append(row["predicted_sentiment"])
        rows.append(row)
        print(f"{audio_path.name}: rtf={row['real_time_factor']} wer={row.get('wer')} "
              f"intent={row['predicted_intent']}")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "manifest": str(manifest_path),
        "model": settings.asr_model,
        "asr_backend": settings.asr_backend,
        "device": settings.asr_device,
        "compute_type": settings.asr_compute_type,
        "items": rows,
        "asr": corpus_wer(asr_pairs) if asr_pairs else {"corpus_wer": None, "note": "no references"},
        "rtf": timing_stats(rtf_values),
        "intent": classification_metrics(intent_true, intent_pred) if intent_true else
                  {"note": "no reference_intent labels in the manifest"},
        "sentiment": classification_metrics(sentiment_true, sentiment_pred) if sentiment_true else
                     {"note": "no reference_sentiment labels in the manifest"},
        "caveat": ("Numbers describe this manifest and this model configuration only. With a handful "
                   "of files they are a sanity check, not an accuracy claim."),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                              encoding="utf-8")
    (out_dir / "eval_report.md").write_text(_to_markdown(report), encoding="utf-8")
    print(f"\nwrote {out_dir / 'eval_report.json'} and {out_dir / 'eval_report.md'}")
    return 0


def _to_markdown(report: dict) -> str:
    lines = [
        "# Evaluation report",
        "",
        f"Generated: {report['generated_at']}",
        f"Model: {report['asr_backend']} / {report['model']} on {report['device']} ({report['compute_type']})",
        "",
        "| file | duration (s) | RTF | WER | CER | intent | sentiment |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in report["items"]:
        lines.append(
            f"| {row['audio']} | {row['duration_seconds']} | {row['real_time_factor']} | "
            f"{row.get('wer', '-')} | {row.get('cer', '-')} | {row['predicted_intent']} | "
            f"{row['predicted_sentiment']} |"
        )
    lines += ["", f"Corpus WER: {report['asr'].get('corpus_wer')}", "",
              f"RTF: {report['rtf']}", ""]
    for task in ("intent", "sentiment"):
        block = report[task]
        if "accuracy" in block:
            lines.append(f"{task}: accuracy {block['accuracy']}, macro F1 {block['macro_f1']}, n={block['n']}")
        else:
            lines.append(f"{task}: {block.get('note')}")
    lines += ["", f"> {report['caveat']}"]
    return "\n".join(lines) + "\n"


def self_test() -> int:
    """Verify the metric maths on hand-checked examples. No models involved."""
    checks = [
        (wer("الفاتورة غلط", "الفاتورة غلط")["wer"], 0.0),
        (wer("الفاتورة غلط", "الفاتورة صح")["wer"], 0.5),
        (wer("أنا مش راضي", "انا مش راضي")["wer"], 0.0),          # normalisation
        (cer("اب", "اب")["cer"], 0.0),
        (classification_metrics(["a", "b", "b"], ["a", "b", "a"])["accuracy"], 0.6667),
        (classification_metrics(["a", "b"], ["a", "b"])["macro_f1"], 1.0),
    ]
    failures = [(got, want) for got, want in checks if got != want]
    for got, want in checks:
        print(f"expected {want} got {got}")
    print("SELF-TEST", "PASSED" if not failures else f"FAILED ({len(failures)})")
    return 0 if not failures else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", default="samples/eval_manifest.example.json")
    parser.add_argument("--out", default="results")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        raise SystemExit(self_test())
    raise SystemExit(run(Path(args.manifest), Path(args.out)))
