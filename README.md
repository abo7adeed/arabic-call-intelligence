# Arabic Call Intelligence Platform

Arabic customer-service call recordings in, structured call analytics out: timestamped
transcript, optional speaker labels, Arabic NLP (sentiment, intent, topics, complaint,
agent behaviour, compliance flags), a FastAPI service and a Streamlit dashboard.

Built as a portfolio-grade MVP for Egyptian Arabic call centres. CPU-first, because the
development machine is a GTX 1650 (4 GB VRAM) with 8 GB RAM.

```text
audio -> validate -> decode 16 kHz mono -> VAD -> ASR (timestamps)
                                            \-> diarization (optional) -> alignment
      -> Arabic NLP (sentiment/intent/topics/complaint/quality) -> facts + interpretations
      -> FastAPI -> Streamlit dashboard
```

## What is actually implemented and tested

Every claim below was run in this build. Nothing here is a plan.

| Area | Status |
| --- | --- |
| Audio validation + decoding (WAV/MP3/M4A/FLAC → 16 kHz mono) | done, tested on all four formats |
| Voice activity detection (energy-based, numpy only) | done, tested |
| ASR with faster-whisper, timestamped segments | done, run end-to-end on a real 88 s Arabic clip |
| Swappable ASR interface (registry) | done, tested with a test double |
| Diarization interface + pyannote integration | **written, not run here** (needs torch + HF token) |
| Speaker-to-segment alignment, no fabricated speakers | done, tested |
| Arabic NLP: sentiment, intent, topics, complaint, agent indicators, compliance | done, tested (65 tests) |
| Extractive summary | done, tested |
| Optional LLM summary layer | written, **not run** (no API key in the build environment) |
| Call analytics report (facts vs interpretations) | done, tested |
| FastAPI service (upload, jobs, results, health, docs) | done, tested with the test client |
| Streamlit dashboard | written, started and served here, **not visually reviewed in a browser** |
| Evaluation: WER, CER, intent/sentiment metrics, RTF | done, ran on the sample |
| Windows setup guide | written |
| Docker | Dockerfile + compose written, **not built** in this environment |

Not implemented, deliberately: trained intent/sentiment transformers (interfaces are in
place), real-time streaming ASR, authentication, multi-tenant storage.

## Measured numbers

All numbers below are from one CPU-only Linux box (1 vCPU, ~1 GB RAM, no GPU), on
`samples/sample_call_egyptian.wav` — an 88.7 s **text-to-speech** Egyptian Arabic call with
111 reference words. It is synthetic audio, so these numbers describe the pipeline, not
how the models do on real telephone calls.

| Model | WER | CER | Real-time factor | Peak RSS |
| --- | --- | --- | --- | --- |
| tiny | 0.694 | 0.296 | 0.050 | ~300 MB |
| base | 0.519 | 0.252 | 0.090 | ~505 MB |
| small | 0.361 | 0.194 | 0.250 | ~1.1 GB |

Reading it: `small` needs about a quarter of the audio duration to transcribe on one
weak CPU core, and cuts the word error rate roughly in half compared with `base`. A GPU
changes the RTF, not the WER. Your laptop will be faster than this box.

Two honest consequences visible in the sample output: the base model wrote "الفتورة"
instead of "فاتورة", so intent matching uses a small fuzzy-match tolerance; and lexicon
sentiment stayed neutral on a complaint-heavy call because the sentiment words were
transcribed imperfectly. That is what a transparent baseline looks like without labelled
tuning data, and the README of the evaluation module says so too.

## Quick start (Windows or Linux)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env      # cp on Linux/macOS

uvicorn app.main:app --reload --port 8000
# open http://localhost:8000/docs

# second terminal
streamlit run dashboard/streamlit_app.py
# open http://localhost:8501
```

First analysis downloads the Whisper weights (~500 MB for `small`) and takes longer.

Full step-by-step Windows instructions, including ffmpeg and the GPU option:
[docs/WINDOWS_SETUP.md](docs/WINDOWS_SETUP.md).

## API in one minute

```bash
curl -X POST http://localhost:8000/api/v1/calls \
  -F "file=@samples/sample_call_egyptian.mp3" \
  -F "language=ar"
# {"call_id":"call_...","job_id":"job_...","status":"queued","detail_url":"/api/v1/calls/call_..."}

curl http://localhost:8000/api/v1/jobs/job_...
curl http://localhost:8000/api/v1/calls/call_...
```

More examples, including speaker roles and error cases: [docs/SAMPLE_REQUESTS.md](docs/SAMPLE_REQUESTS.md).

## What the output looks like

Every result separates two blocks:

- `analytics.facts` — measured: duration, speech ratio, silence gaps, segment and word
  counts, model and device, timings, whether diarization ran, how many segments got a
  speaker label.
- `analytics.interpretations` — rules (or an LLM if you enable one): sentiment, intent,
  topics, complaint, agent indicators, compliance flags, summary. Each carries `method`,
  `kind` (`detected` or `interpreted`), `confidence` and the transcript segments that
  triggered it.

Follow-up actions are rule-derived from those signals, with a `source` field.

If diarization is not configured, speaker fields stay `null` and `customer_sentiment` is
`null` with a note. The platform does not guess who is the customer. To get per-role
metrics without pyannote, pass a role map yourself:

```bash
curl -X POST http://localhost:8000/api/v1/calls \
  -F "file=@samples/sample_call_egyptian.wav" \
  -F 'speaker_roles={"SPEAKER_00":"agent","SPEAKER_01":"customer"}'
```

## Evaluation

```bash
python -m eval.run_eval --manifest samples/eval_manifest.example.json --out results
python -m eval.run_eval --self-test     # checks the metric maths, no models needed
```

It refuses to run without reference transcripts. It will not print an accuracy number it
cannot compute. `results/eval_report.md` is the artifact to show in an interview, with
its caveat line attached.

## Layout

```
app/
  audio/        loader (ffmpeg decode, 16 kHz mono), energy VAD
  asr/          ASR interface, faster-whisper backend, registry
  diarization/  interface, pyannote backend, null backend, alignment
  nlp/          Arabic text normalisation, lexicons, sentiment, intent, topics,
                complaint, agent indicators, compliance, summarisation
  analytics/    facts vs interpretations report, follow-up rules
  services/     pipeline, SQLite store, job runner
  api/          FastAPI routes
eval/           WER/CER, classification metrics, evaluation CLI
dashboard/      Streamlit app
tests/          65 tests, no model downloads
docs/           architecture, Windows setup, sample requests, limitations
samples/        synthetic Egyptian Arabic call in 4 formats + eval manifest
```

## Limits worth knowing before you demo it

See [docs/LIMITATIONS.md](docs/LIMITATIONS.md) for the full list. The short version:
the NLP is a lexicon/keyword baseline, not a trained model; diarization is untested here;
compliance flags only read text; and 20 calls is not a benchmark.
