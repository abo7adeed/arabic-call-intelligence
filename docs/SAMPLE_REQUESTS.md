# Sample API requests

Base URL `http://localhost:8000`. Interactive docs at `/docs`.

## Health and capabilities

```bash
curl http://localhost:8000/health
curl http://localhost:8000/api/v1/capabilities
```

`/health` reports the ASR model, whether diarization is available and why not, and whether
an LLM is configured.

## Upload and analyse

```bash
curl -X POST http://localhost:8000/api/v1/calls \
  -F "file=@samples/sample_call_egyptian.wav" \
  -F "language=ar"
```

Response (202):

```json
{
  "call_id": "call_6f1c0d9a3b21",
  "job_id": "job_9a2f4c11b7d0",
  "status": "queued",
  "detail_url": "/api/v1/calls/call_6f1c0d9a3b21"
}
```

## Poll the job

```bash
curl http://localhost:8000/api/v1/jobs/job_9a2f4c11b7d0
```

`status` moves `queued → running → succeeded | failed`. On failure, `error` carries the
message.

## Fetch the result

```bash
curl http://localhost:8000/api/v1/calls/call_6f1c0d9a3b21 > call.json
```

Key paths inside:

- `result.transcript.segments[]` — `{id, start, end, text, speaker, avg_logprob}`
- `result.analytics.facts` — measured numbers
- `result.analytics.interpretations` — labels with `method`, `kind`, `confidence`, `evidence`
- `result.analytics.follow_up_actions[]` — suggested next steps with priority
- `result.warnings[]` — what the pipeline could not do (for example diarization unavailable)

## Speaker roles without diarization

If you already know which diarization label is the agent:

```bash
curl -X POST http://localhost:8000/api/v1/calls \
  -F "file=@samples/sample_call_egyptian.wav" \
  -F 'speaker_roles={"SPEAKER_00":"agent","SPEAKER_01":"customer"}'
```

With roles known, the response adds `customer_sentiment` and `agent_sentiment`, and the
agent indicators are computed over agent turns only.

## Force diarization for one call

```bash
curl -X POST http://localhost:8000/api/v1/calls \
  -F "file=@samples/sample_call_egyptian.wav" \
  -F "diarization=true"
```

If the server has no pyannote or no token, the call still completes: `warnings` says
diarization was requested but unavailable, and speaker fields stay empty.

## List and delete

```bash
curl "http://localhost:8000/api/v1/calls?limit=20&offset=0"
curl -X DELETE http://localhost:8000/api/v1/calls/call_6f1c0d9a3b21
```

## Error shapes

| Status | When | Body |
| --- | --- | --- |
| 422 | bad extension, empty file, bad `speaker_roles` JSON | `{"error": {"code": "validation_failed", ...}}` |
| 413 | file larger than `ACI_MAX_UPLOAD_MB` | `{"error": {"code": "payload_too_large", ...}}` |
| 404 | unknown call or job | `{"error": {"code": "not_found", ...}}` |
| 500 | unexpected failure | includes `request_id` matching the log line |
