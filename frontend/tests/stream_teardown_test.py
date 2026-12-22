#!/usr/bin/env python3
"""The stream-teardown obligation test for the UnbiasedHalo front end (id:9d391f).

A stream this server tears down while its client is still attached must end with an explicit
error event - never a silent clean close - because a silent close is indistinguishable, at every
hop behind a proxy (llama-swap, the Hermes relay), from the bug this card was filed for:
"Clean EOF, no finish_reason". An OAI-format stream additionally ends with `data: [DONE]`.

Cases:
  A  a client that aborts mid-stream (RST, as an HTTP/1.1 client teardown does): the engine notices
     ("cancelled by the client") and the next request is healthy. This log line is the abandonment
     half of the engine-vs-client discriminator behind llama-swap: an engine-initiated teardown
     never logs it, and only emits the silent close when the client is already gone.
  B  SIGTERM while a stream is attached: the attached client must capture an error event + [DONE].
  C  the engine process dies mid-stream: the attached client must capture an explicit error event
     + [DONE] before the connection closes. (Whether the front end then exits non-zero so a
     service manager restarts it is a known pre-existing supervisor race, printed as INFO only.)

No GPU, no model weights: the fake engine plus llama.cpp's vocab-only GGUF, as in e2e.sh.
Also serves as a falsifiable-verification verifier: the last argument is the binary under test,
so a pristine (unpatched) binary is the negative control for cases B and C.

  python3 frontend/tests/stream_teardown_test.py build-frontend/bin/unbiased-strata
"""
import json
import os
import pathlib
import random
import signal
import socket
import struct
import subprocess
import sys
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent

failures = []

def fail(invariant, detail):
    print(f"FAIL: {invariant} ({detail})")
    failures.append(invariant)

def setup_error(reason):
    print(f"SETUP ERROR: {reason}")
    sys.exit(2)

def free_port():
    for _ in range(20):
        port = random.randrange(18940, 18999)
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError as exc:
                print(f"note: port {port} unusable: {exc}")
                continue
    setup_error("no free port in 18940-18998")

class Server:
    def __init__(self, binary, model, port, env_extra):
        self.port = port
        self.log = f"/tmp/us2-teardown-{port}.log"
        env = dict(os.environ)
        # FAKE_TOKEN_ID must detokenize to valid UTF-8: a token whose text is an invalid byte sequence
        # is held back by the incomplete-UTF-8 guard, so nothing streams until the final flush (e2e's ids).
        env.update({"FAKE_INFO": "head_vocab=4 head_vocab_fallback=1",
                    "FAKE_N_TOKENS": "400", "FAKE_TOKEN_ID": "9707", "FAKE_DELAY_MS": "50"})
        env.update(env_extra)
        self.logfile = open(self.log, "w")
        self.proc = subprocess.Popen(
            [str(binary), "--engine", str(HERE / "fake-engine.py"), "-m", str(model),
             "--host", "127.0.0.1", "--port", str(port), "--alias", "fake",
             "--", "--max-context", "4096"],
            env=env, stdout=self.logfile, stderr=subprocess.STDOUT)

    def wait_ready(self, timeout=30.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                setup_error(f"server exited early (code {self.proc.returncode}), see {self.log}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if r.status == 200:
                        return True
            except Exception:
                time.sleep(0.2)
        setup_error(f"server not ready in {timeout}s, see {self.log}")

    def stop(self, wait=15.0):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=wait)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        self.logfile.close()

    def read_log(self):
        self.logfile.flush()
        return open(self.log, errors="replace").read()

def stream_request(port, body):
    """Open a streaming POST on a raw socket and return it ready to recv."""
    s = socket.create_connection(("127.0.0.1", port), timeout=10)
    payload = json.dumps(body).encode()
    s.sendall((f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
               f"Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n"
               f"Connection: close\r\n\r\n").encode() + payload)
    return s

def collect(sock, want_data_lines, deadline_s, stop=None):
    """Read until `want_data_lines` SSE data lines arrive, or until EOF/deadline/stop().
    Returns (captured_bytes, saw_eof)."""
    sock.settimeout(1.0)
    buf = b""
    eof = False
    read_windows = 0
    deadline = time.monotonic() + deadline_s
    while time.monotonic() < deadline:
        if stop is not None and stop():
            break
        if buf.count(b"\ndata:") >= want_data_lines and want_data_lines > 0:
            break
        try:
            chunk = sock.recv(4096)
        except socket.timeout:
            read_windows += 1
            continue
        except OSError:
            break
        if not chunk:
            eof = True
            break
        buf += chunk
    return buf, eof

def main():
    binary = pathlib.Path(sys.argv[-1]).resolve()
    if not binary.is_file():
        setup_error(f"binary not found: {binary}")
    model = pathlib.Path(os.environ.get("TEARDOWN_MODEL",
                      ROOT / "third_party/llama.cpp/models/ggml-vocab-qwen35.gguf"))
    if not model.is_file():
        setup_error(f"vocab GGUF not found: {model}")
    body = {"model": "fake", "stream": True, "max_tokens": 200,
            "messages": [{"role": "user", "content": "count for a long time"}]}

    # ---- server 1: abandonment (A) then shutdown (B) --------------------------------
    port = free_port()
    srv = Server(binary, model, port, {})
    try:
        srv.wait_ready()

        # A: the client aborts (RST) mid-stream - the engine must notice and stay healthy
        s = stream_request(port, body)
        _, _ = collect(s, 3, 10)
        # an abort, not a graceful FIN: SO_LINGER(1,0) makes close() send RST, as an HTTP client teardown does,
        # so the server's next write fails instead of quietly filling the loopback buffer
        s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        s.close()
        deadline = time.monotonic() + 15
        while "cancelled by the client" not in srv.read_log() and time.monotonic() < deadline:
            time.sleep(0.25)
        if "cancelled by the client" not in srv.read_log():
            fail("a disconnected client is noticed by the engine (cancellation log)",
                 f"no cancellation line in {srv.log}")
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                     data=json.dumps({**body, "stream": False, "max_tokens": 30}).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                after = json.load(r)
            if not after.get("choices") or after["choices"][0].get("finish_reason") is None:
                fail("the next request after an abandoned stream is healthy", "no finish_reason")
        except Exception as e:
            fail("the next request after an abandoned stream is healthy", repr(e))

        # B: the SERVER ends an attached stream (shutdown) - the client must see why
        s = stream_request(port, body)
        pre, _ = collect(s, 3, 10)
        if pre.count(b"\ndata:") < 1 or b" 200 " not in pre.split(b"\r\n", 1)[0]:
            fail("shutdown case fixture: the stream is attached and streaming",
                 f"pre-SIGTERM capture: {pre[:200]!r}")
            srv.stop()
        else:
            srv.proc.send_signal(signal.SIGTERM)
            captured, eof = collect(s, 0, 6)
            s.close()
            both = pre + captured
            if not eof:
                fail("a shutdown stream reaches EOF promptly", "no EOF within 6s of SIGTERM")
            if b'"error"' not in both:
                fail("a shutdown-emitted stream close carries an explicit SSE error event",
                     f"captured after headers: {captured[:300]!r}")
            if b"data: [DONE]" not in both:
                fail("a shutdown-emitted OAI stream ends with the [DONE] terminator",
                     f"captured after headers: {captured[:300]!r}")
            srv.stop()
    finally:
        srv.stop()

    # ---- server 2: the engine dies mid-stream (C) ------------------------------------
    port = free_port()
    srv = Server(binary, model, port, {"FAKE_DIE_AFTER": "3", "FAKE_DELAY_MS": "80"})
    try:
        srv.wait_ready()
        s = stream_request(port, body)
        captured, eof = collect(s, 0, 30)
        s.close()
        if not eof:
            fail("engine-death case fixture: the stream reaches EOF", "no EOF within 30s")
        if b'"error"' not in captured:
            fail("an engine death mid-stream reaches the attached client as an explicit SSE error event",
                 f"captured: {captured[:300]!r}")
        if b"data: [DONE]" not in captured:
            fail("an engine-death OAI stream ends with the [DONE] terminator",
                 f"captured: {captured[:300]!r}")
        # the exit code after an engine death is a pre-existing supervisor race (the EOF_ line terminates
        # the task loop before the supervisor can record engine_died): printed, not judged - flagged on the card
        try:
            rc = srv.proc.wait(timeout=15)
            print(f"INFO: front end exit code after engine death = {rc} (restart-path race, out of this card)")
        except subprocess.TimeoutExpired:
            print("INFO: front end still running 15s after the engine died (out of this card)")
    finally:
        srv.stop()

    if failures:
        print(f"{len(failures)} invariant(s) violated")
        return 1
    print("== stream_teardown: ALL PASS ==")
    return 0

if __name__ == "__main__":
    sys.exit(main())
