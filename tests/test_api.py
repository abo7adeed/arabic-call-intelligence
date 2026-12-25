from tests.conftest import wait_for_call


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["components"]["diarization"]["available"] is False


def test_capabilities(client):
    body = client.get("/api/v1/capabilities").json()
    assert body["supported_formats"] == ["wav", "mp3", "m4a", "flac"]
    assert "billing_invoice" in body["intents"]


def test_upload_analyse_and_fetch(client, speech_wav):
    with speech_wav.open("rb") as handle:
        response = client.post("/api/v1/calls", files={"file": ("call.wav", handle, "audio/wav")})
    assert response.status_code == 202
    created = response.json()
    assert created["status"] == "queued"

    job = client.get(f"/api/v1/jobs/{created['job_id']}").json()
    assert job["status"] in ("queued", "running", "succeeded")

    record = wait_for_call(client, created["call_id"])
    assert record["status"] == "completed"
    assert record["result"]["transcript"]["segments"]
    assert record["result"]["analytics"]["facts"]["transcript"]["asr_model"] == "fake"

    listing = client.get("/api/v1/calls").json()
    assert listing["count"] == 1
    assert listing["calls"][0]["id"] == created["call_id"]


def test_upload_rejects_unsupported_extension(client):
    response = client.post("/api/v1/calls", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_failed"


def test_upload_rejects_bad_speaker_roles_json(client, speech_wav):
    with speech_wav.open("rb") as handle:
        response = client.post(
            "/api/v1/calls",
            files={"file": ("call.wav", handle, "audio/wav")},
            data={"speaker_roles": "{not json"},
        )
    assert response.status_code == 422


def test_missing_call_returns_404(client):
    response = client.get("/api/v1/calls/call_doesnotexist")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


def test_missing_job_returns_404(client):
    assert client.get("/api/v1/jobs/job_nope").status_code == 404


def test_delete_call(client, speech_wav):
    with speech_wav.open("rb") as handle:
        created = client.post("/api/v1/calls", files={"file": ("call.wav", handle, "audio/wav")}).json()
    wait_for_call(client, created["call_id"])
    assert client.delete(f"/api/v1/calls/{created['call_id']}").status_code == 204
    assert client.get(f"/api/v1/calls/{created['call_id']}").status_code == 404


def test_request_id_header_present(client):
    response = client.get("/health")
    assert response.headers["x-request-id"]
    assert response.headers["x-process-time-ms"]


def test_diarized_upload_with_roles(client_with_diarization, speech_wav):
    with speech_wav.open("rb") as handle:
        created = client_with_diarization.post(
            "/api/v1/calls",
            files={"file": ("call.wav", handle, "audio/wav")},
            data={"speaker_roles": '{"SPEAKER_00": "agent", "SPEAKER_01": "customer"}',
                  "diarization": "true"},
        ).json()
    record = wait_for_call(client_with_diarization, created["call_id"])
    assert record["result"]["analytics"]["facts"]["speakers"]["roles_known"] is True
    assert record["result"]["diarization"]["available"] is True
