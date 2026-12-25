"""Generate a synthetic two-speaker Egyptian Arabic call for demos and smoke tests.

The audio is text-to-speech (Microsoft Edge voices), not a real recording, so it
tests the pipeline, not the models' accuracy on real telephony audio.

    pip install edge-tts soundfile
    python scripts/make_sample_call.py --out samples/sample_call_egyptian.wav
"""
from __future__ import annotations

import argparse
import asyncio
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

AGENT_VOICE = "ar-EG-ShakirNeural"
CUSTOMER_VOICE = "ar-EG-SalmaNeural"

SCRIPT = [
    ("agent", "السلام عليكم، معاك خدمة عملاء، أهلا بيك. أسمعك."),
    ("customer", "أهلا، أنا بتكلم بخصوص الفاتورة بتاعة الشهر ده، المبلغ أكبر من اللي أنا متعودة عليه."),
    ("agent", "معلش يا فندم، هسألك عن رقم الخط وأتأكد من الفاتورة. ممكن رقم الموبايل؟"),
    ("customer", "الرقم هو 01012345678، وأنا اتخصم مني مرتين على نفس الباقة."),
    ("agent", "آسف على ده يا فندم. أنا شايف الخصم المكرر على السيستم، وهعمل طلب استرداد خلال 48 ساعة."),
    ("customer", "أنا استنيت أسبوع ومحدش رد عليا، ومش عايزة أدفع تاني."),
    ("agent", "حقك عليا، وهتابع الطلب بنفسي وأبعتلك رسالة لما يتم."),
    ("customer", "طيب، ولو ما حصلش خلال 48 ساعة هشتكي."),
    ("agent", "متفهم تماما، وهبعتلك رقم التذكرة النهاردة."),
    ("customer", "شكرا، أهو ده اللي كنت عايزاه."),
    ("agent", "شكرا لاتصالك، أي خدمة تانية تحت أمرك. مع السلامة."),
]


async def _synth(text: str, voice: str, path: Path, attempts: int = 4) -> None:
    """Edge TTS throttles aggressively; retry with backoff before giving up."""
    import edge_tts

    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            await edge_tts.Communicate(text, voice, rate="-10%").save(str(path))
            if path.exists() and path.stat().st_size > 0:
                return
        except Exception as exc:  # network / service-side throttling
            last_error = exc
        await asyncio.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"edge-tts failed for voice {voice} after {attempts} attempts: {last_error}")


def build(out_path: Path, *, gap_seconds: float = 0.45, sample_rate: int = 16000) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        pieces: list[np.ndarray] = []
        truth: list[dict] = []
        cursor = 0.0
        for index, (role, text) in enumerate(SCRIPT):
            voice = AGENT_VOICE if role == "agent" else CUSTOMER_VOICE
            mp3 = tmpdir / f"turn_{index:02d}.mp3"
            asyncio.run(_synth(text, voice, mp3))
            time.sleep(1.5)  # be gentle with the free endpoint
            wav = tmpdir / f"turn_{index:02d}.wav"
            subprocess.run(
                ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(mp3),
                 "-ac", "1", "-ar", str(sample_rate), str(wav)],
                check=True,
            )
            audio, sr = sf.read(str(wav), dtype="float32", always_2d=False)
            assert sr == sample_rate
            pieces.append(audio)
            pieces.append(np.zeros(int(gap_seconds * sample_rate), dtype=np.float32))
            start = cursor
            cursor += len(audio) / sample_rate + gap_seconds
            truth.append({"role": role, "text": text, "start": round(start, 2),
                          "end": round(cursor - gap_seconds, 2)})

        full = np.concatenate(pieces)
        peak = float(np.max(np.abs(full))) or 1.0
        full = (full / peak * 0.85).astype(np.float32)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), full, sample_rate, subtype="PCM_16")

    return {
        "file": str(out_path),
        "duration_seconds": round(len(full) / sample_rate, 2),
        "sample_rate": sample_rate,
        "speakers": {"agent": AGENT_VOICE, "customer": CUSTOMER_VOICE},
        "turns": truth,
        "note": "text-to-speech audio, not a real recording",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="samples/sample_call_egyptian.wav")
    parser.add_argument("--json", action="store_true", help="print the ground-truth turns as JSON")
    args = parser.parse_args()
    import json

    info = build(Path(args.out))
    print(json.dumps(info, ensure_ascii=False, indent=2) if args.json else
          f"wrote {info['file']} ({info['duration_seconds']}s)")
