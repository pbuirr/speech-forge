"""Request checks in the local web server: origin, content type, body size, deck lock."""

import base64
import json
import threading
import time
from io import BytesIO

from test_local_asr import wav_bytes
from webapp import server
from linguaforge.speech.local_asr import LocalCTCRecognizer, MAX_WAV_BYTES

HOST = f"127.0.0.1:{server.PORT}"


def raw_request(method, path, body=b"", headers=None):
    """Send one request through the real handler; return (status, json body)."""
    headers = {"Host": HOST, **(headers or {})}
    lines = [f"{method} {path} HTTP/1.1"]
    lines += [f"{k}: {v}" for k, v in headers.items() if v is not None]
    raw = ("\r\n".join(lines) + "\r\n\r\n").encode() + body

    class Connection:
        def __init__(self):
            self.output = bytearray()

        def makefile(self, *args):
            return BytesIO(raw)

        def sendall(self, data):
            self.output.extend(data)

    connection = Connection()
    server.Handler(connection, ("127.0.0.1", 0), None)
    head, response = bytes(connection.output).split(b"\r\n\r\n", 1)
    status = int(head.split()[1])
    return status, json.loads(response) if response else None


def post_json(path, payload, **headers):
    body = json.dumps(payload).encode()
    headers = {"Content-Type": "application/json", "Content-Length": str(len(body)), **headers}
    return raw_request("POST", path, body, headers)


def test_same_origin_requests_work():
    status, result = post_json("/api/detect", {"text": "hello there"})
    assert status == 200 and result["language"]
    for host in [HOST, f"localhost:{server.PORT}"]:
        origin = f"http://{host}"
        status, _ = post_json("/api/detect", {"text": "hi"}, Host=host, Origin=origin)
        assert status == 200
    status, _ = raw_request("GET", "/api/languages")
    assert status == 200


def test_cross_origin_and_rebinding_are_rejected():
    status, result = post_json("/api/detect", {"text": "hi"}, Origin="http://evil.example")
    assert status == 403 and "Cross-origin" in result["error"]
    status, _ = post_json("/api/detect", {"text": "hi"}, Origin="http://127.0.0.1:9999")
    assert status == 403
    # DNS rebinding: the page is on another name that resolves to 127.0.0.1.
    status, result = post_json("/api/detect", {"text": "hi"}, Host=f"evil.example:{server.PORT}")
    assert status == 403 and "Host" in result["error"]
    status, _ = raw_request("GET", "/api/deck", headers={"Host": "evil.example"})
    assert status == 403


def test_simple_cross_site_post_content_types_are_rejected():
    body = json.dumps({"card_id": 1}).encode()
    for content_type in ["text/plain", "application/x-www-form-urlencoded", None]:
        headers = {"Content-Type": content_type, "Content-Length": str(len(body))}
        status, result = raw_request("POST", "/api/delete_card", body, headers)
        assert status == 415 and "application/json" in result["error"]
    headers = {"Content-Type": "application/json; charset=utf-8", "Content-Length": str(len(body))}
    status, _ = raw_request("POST", "/api/detect", body, headers)
    assert status == 200


def test_bad_lengths_and_bodies():
    def send(length, body=b"{}"):
        headers = {"Content-Type": "application/json", "Content-Length": length}
        return raw_request("POST", "/api/detect", body, headers)[0]

    assert send(None) == 411
    assert send("abc") == 400
    assert send("-5") == 400
    assert send(str(server.MAX_JSON_BYTES + 1)) == 413
    assert send("8", b"not json") == 400
    assert send("2", b"[]") == 400
    assert send("0", b"") == 200


def test_correction_sized_json_fits_under_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "CORRECTIONS_DIR", tmp_path)
    # The largest WAV the app accepts must still fit once base64-encoded.
    assert MAX_WAV_BYTES * 4 / 3 + 1000 < server.MAX_JSON_BYTES
    payload = {
        "audio_base64": base64.b64encode(wav_bytes()).decode(),
        "model_transcript": "helo",
        "corrected": "hello",
    }
    status, result = post_json("/api/speech_correction", payload, Origin=f"http://{HOST}")
    assert status == 200 and result["saved"]


def test_transcribe_takes_wav_only(tmp_path, monkeypatch):
    missing = LocalCTCRecognizer(tmp_path / "missing.pt", tmp_path / "missing.json", "en")
    monkeypatch.setattr(server, "local_asr", missing)
    audio = wav_bytes()

    def send(content_type, body=audio, length=None, **extra):
        headers = {"Content-Type": content_type, "Content-Length": length or str(len(body))}
        return raw_request("POST", "/api/transcribe", body, {**headers, **extra})[0]

    # 503 means the request passed every check and reached the (missing) model.
    assert send("audio/wav", Origin=f"http://{HOST}") == 503
    assert send("audio/x-wav") == 503
    assert send("text/plain") == 415
    assert send("audio/wav", Origin="http://evil.example") == 403
    assert send("audio/wav", length=str(MAX_WAV_BYTES + 1)) == 413
    assert send("audio/wav", length="oops") == 400
    assert send("audio/wav", b"", length="0") == 400


def test_concurrent_deck_writes_keep_every_card(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "DECK_PATH", tmp_path / "deck.json")
    real_load = server._load_deck

    def slow_load():
        deck = real_load()
        time.sleep(0.02)  # widen the load-save window so a race would show up
        return deck

    monkeypatch.setattr(server, "_load_deck", slow_load)
    results = []

    def add(i):
        results.append(post_json("/api/add_card", {"front": f"w{i}", "back": f"b{i}"})[0])

    threads = [threading.Thread(target=add, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == [200] * 8
    assert len(server.FlashcardDeck.load(tmp_path / "deck.json").all()) == 8
