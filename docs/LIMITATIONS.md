# Limitations

Written to be read before a demo or an interview answer.

## What was not run in this build

- **Diarization with pyannote.** The integration and the alignment logic are written and
  the unavailable path is tested, but no pyannote model was installed here (it needs torch
  plus a gated Hugging Face token). Treat "diarization works" as untested until you run it.
- **The LLM summary layer.** It needs an API key. Off by default, and when it runs its
  output is labelled `llm` and kept separate from the extractive summary.
- **Docker image.** Dockerfile and compose file are written, not built here.
- **The dashboard in a browser.** It starts and serves, but the layout was not visually
  reviewed in this environment.
- **Windows.** The code was built and tested on Linux. The Windows guide is the equivalent
  path, not a tested one.

## Accuracy claims

- The NLP components are lexicons and keyword rules, not trained classifiers. There is no
  labelled data in this repo, so there are no accuracy numbers for intent or sentiment.
  The evaluation module computes them the moment you supply labels.
- The WER/CER table in the README comes from a synthetic text-to-speech clip. It measures
  the pipeline, not real call-centre audio. Real telephony audio (8 kHz, compression,
  background noise, overlapping speech) will be harder.
- `small` is the CPU default for a reason: `tiny` and `base` mangle Egyptian dialect
  noticeably. If quality matters more than latency, `medium` on a GPU is the next step.

## Detection limits

- The VAD is energy-based. On noisy audio it over-triggers, and on very quiet audio it
  under-triggers. A neural VAD (silero) is the upgrade path.
- Compliance checks only see text: missing greeting, missing verification phrasing,
  profanity, absolute promises, commitments without a timeframe. Interruption, tone,
  talk-over and disclosure rules are not evaluated, and the code says so in each result.
- Sentiment is computed per segment and averaged. Sarcasm, code-switching to English, and
  dialect words outside the lexicon are missed. The lexicon is Egyptian + MSA and lives in
  `app/nlp/lexicons.py`, which is meant to be extended.
- Intent matching tolerates one-letter ASR slips on words of four characters or more. That
  helps with dialect spelling, and it can also match a nearby word that means something
  else. The matched terms are always shown in `evidence.terms`.
- Diarization labels are anonymous (`SPEAKER_00`). Mapping them to agent/customer is either
  your explicit input or absent. Nothing in the pipeline invents a role.

## Product limits

- One job at a time by default, single process, SQLite. Fine for a laptop demo, not for a
  call centre. Auth, retention policy and object storage are not implemented.
- Uploads are capped at 25 MB and 30 minutes by default (both configurable).
- Arabic text normalisation is tuned for matching, not for display. Always show the raw
  transcript text, not the normalised version.
