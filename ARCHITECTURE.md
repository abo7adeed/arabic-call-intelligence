# Architecture and task breakdown

## Shape

```
audio file
   │
   ▼
loader ── validate extension/size/duration, ffmpeg decode → 16 kHz mono float32
   │
   ▼
VAD ───── energy + adaptive noise floor → speech regions, speech ratio, silence gaps
   │
   ├──────────────► diarizer (optional: pyannote) ──► speaker turns
   │                                                    │
   ▼                                                    ▼
ASR (faster-whisper) ──► timestamped segments ──► overlap alignment → speaker per segment
   │
   ▼
Arabic NLP (rule baselines, swap-friendly interfaces)
   sentiment · intent · topics · complaint · agent indicators · compliance · summary
   │
   ▼
analytics: facts (measured) + interpretations (labelled with method/confidence/evidence)
   │
   ├──► FastAPI: POST /api/v1/calls → job → GET /api/v1/calls/{id}
   └──► Streamlit dashboard
```

## Design decisions

**CPU is the default path.** `int8` on CPU, `small` model, one job at a time. A 4 GB GPU
cannot hold diarization + ASR at once, so the model manager never loads two large models:
the job runner has one worker, and each backend loads lazily.

**Facts are separate from interpretations.** Counts, durations and timings are measured.
Labels come from rules and are stored with their `method`, `kind`, `confidence` and the
segments that fired them. A reviewer can always see why the system said something.

**No fabricated speakers, no fabricated metrics.** Diarization that is not configured
returns `available: false` with a reason, speaker fields stay empty, and per-customer
sentiment becomes `null` instead of being approximated. The evaluation CLI exits with an
error rather than producing a number without references.

**Interfaces over frameworks.** `ASRBackend` and `DiarizationBackend` are small ABCs with
registries, so a fine-tuned Whisper, a different diarizer, or a trained intent classifier
drops in without touching the pipeline. The NLP components are plain functions with the
same result shape, so any of them can be replaced by a transformer later.

**Rule baselines are honest baselines.** They are readable, debuggable, need no labels and
no GPU. They also fail in visible ways (see the ASR-typo note in the README), which is
better for a first version than an unvalidated model.

## Implementation phases

Phase 1 — the working spine (complete in this build)
1. Config, logging, error taxonomy.
2. Audio validation, decoding, VAD.
3. ASR interface + faster-whisper, transcript segments.
4. NLP components and the analytics report.
5. FastAPI endpoints, SQLite store, job runner.
6. Tests for every module; end-to-end run on a real Arabic clip.

Phase 2 — depth (partly complete)
- Diarization backend and alignment (written, needs pyannote + token to run).
- Evaluation module and CLI (complete).
- Streamlit dashboard (complete, not visually reviewed).
- Optional LLM summariser behind a provider interface (written, off by default).

Phase 3 — what a real deployment needs next
- Trained Egyptian-Arabic intent and sentiment models, with a labelled set of ~500 calls.
- Auth, per-tenant storage, object storage for audio, retention policy.
- Batch endpoint and a queue (Celery/RQ) instead of an in-process executor.
- Real telephony VAD (silero or WebRTC) and 8 kHz handling.
- Calibration: report confidence only after measuring precision/recall on labelled calls.
