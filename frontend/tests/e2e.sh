#!/usr/bin/env bash
# UnbiasedStrata: the front end end to end against the fake engine, with a vocabulary-only GGUF from llama.cpp's
# own test models (no GPU, no weights). Checks the HTTP surface a coding agent touches: /health, /v1/models,
# a non-streaming chat completion, a streaming one, a client that disconnects mid-stream, and an engine error.
#
#   frontend/tests/e2e.sh <unbiased-strata binary> [model.gguf]
set -u
BIN=${1:?usage: e2e.sh <unbiased-strata> [model.gguf]}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
MODEL=${2:-$ROOT/third_party/llama.cpp/models/ggml-vocab-qwen35.gguf}
PORT=${PORT:-18931}
URL=http://127.0.0.1:$PORT
LOG=$(mktemp "${TMPDIR:-/tmp}/us2-e2e-XXXXXX")   # no suffix after the Xs: BSD mktemp rejects it
fail=0
check() { if [ "$1" = 0 ]; then echo "ok   $2"; else echo "FAIL $2"; fail=1; fi; }
# j EXPR: evaluate a Python expression over the JSON on stdin (bound to `d`); the test needs python3 anyway, not jq.
j() { python3 -c 'import json,sys; d=json.load(sys.stdin); r=eval(sys.argv[1]); print(json.dumps(r) if isinstance(r,(dict,list)) else ("true" if r is True else "false" if r is False else "null" if r is None else r))' "$1" 2>/dev/null; }

# tokens the fake engine emits: FAKE_TOKENS so the reply does not depend on the template's special tokens
export FAKE_TOKENS="${FAKE_TOKENS:-9707,11,1879,0}"   # "Hello, world!" in the Qwen vocabulary
export FAKE_DELAY_MS=${FAKE_DELAY_MS:-0}
export FAKE_INFO="${FAKE_INFO:-head_vocab=4 head_vocab_fallback=1}"   # fake engine INFO carries the geometry
export FAKE_GEN_LOG="${FAKE_GEN_LOG:-${TMPDIR:-/tmp}/us2-headvocab.log}"  # fake engine logs every GEN header
# the fake engine's COMPACT head: a request whose prompt leaves it is answered by the full head, and the fake
# publishes that promote as head_vocab_full_head_requests on its INFO line (docs/HEAD_VOCAB.md). The ids are the
# ones this script tokenizes and emits, so a request stays comparable to the ones above.
export FAKE_HEAD_SUBSET="${FAKE_HEAD_SUBSET:-9707,11,1879,0,220,126190,230}"

"$BIN" --engine "$HERE/fake-engine.py" -m "$MODEL" --host 127.0.0.1 --port "$PORT" --alias fake -- --max-context 4096 > "$LOG" 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null; wait $PID 2>/dev/null' EXIT

for i in $(seq 1 100); do
    if curl -s -o /dev/null -w '%{http_code}' "$URL/health" 2>/dev/null | grep -q 200; then break; fi
    if ! kill -0 $PID 2>/dev/null; then echo "FAIL server exited early"; cat "$LOG"; exit 1; fi
    sleep 0.2
done

# /, /health and /v1/models
root_code=$(curl -s -o /dev/null -w "%{http_code}" "$URL/")
root_h=$(curl -s "$URL/"); check $([ "$root_code" = 200 ] && [ "$(echo "$root_h" | j 'd["status"]')" = ok ] && echo 0 || echo 1) "/ -> $root_code: $root_h"
h=$(curl -s "$URL/health"); check $([ "$(echo "$h" | j 'd["status"]')" = ok ] && echo 0 || echo 1) "/health: $h"
# upstream PolyStrata clients (tools/strata_bench.py) require these two to treat the server as a loaded strata server
check $([ "$(echo "$h" | j 'd["service"]')" = strata ] && [ "$(echo "$h" | j 'd["loaded"]')" = true ] && echo 0 || echo 1) "/health: service=strata loaded=true"
m=$(curl -s "$URL/v1/models"); check $([ "$(echo "$m" | j 'd["data"][0]["id"]')" = fake ] && echo 0 || echo 1) "/v1/models id: $(echo "$m" | j '{k: d["data"][0].get(k) for k in ("id", "context_length")}')"

# non-streaming chat
r=$(curl -s "$URL/v1/chat/completions" -H 'content-type: application/json' -d '{"model":"fake","messages":[{"role":"user","content":"Say hello"}],"max_tokens":32,"temperature":0}')
content=$(echo "$r" | j 'd["choices"][0]["message"]["content"]')
check $([ "$content" = "Hello, world!" ] && echo 0 || echo 1) "chat content: $(echo "$r" | j '{"content": d["choices"][0]["message"]["content"], "finish": d["choices"][0]["finish_reason"], "usage": d["usage"]}')"
check $([ "$(echo "$r" | j 'd["choices"][0]["finish_reason"]')" = stop ] && echo 0 || echo 1) "finish_reason stop"
check $([ "$(echo "$r" | j 'd["usage"]["completion_tokens"]')" = 4 ] && echo 0 || echo 1) "usage.completion_tokens 4"

# streaming chat: role chunk, content deltas, finish chunk, [DONE]
s=$(curl -s -N "$URL/v1/chat/completions" -H 'content-type: application/json' -d '{"model":"fake","stream":true,"messages":[{"role":"user","content":"Say hello"}],"max_tokens":32}')
n_data=$(echo "$s" | grep -c '^data: {')
# the last chunk carries usage (and timings) with an empty choices array, as upstream PolyStrata always does
joined=$(echo "$s" | grep '^data: {' | sed 's/^data: //' | python3 -c 'import json,sys; print("".join((c[0]["delta"].get("content") or "") for c in (json.loads(l)["choices"] for l in sys.stdin if l.strip()) if c), end="")')
check $([ "$joined" = "Hello, world!" ] && echo 0 || echo 1) "stream deltas join to the content ($n_data chunks)"
check $(echo "$s" | grep -q '^data: \[DONE\]' && echo 0 || echo 1) "stream ends with [DONE]"
finish=$(echo "$s" | grep '^data: {' | sed 's/^data: //' | python3 -c 'import json,sys; print([c[0]["finish_reason"] for c in (json.loads(l)["choices"] for l in sys.stdin if l.strip()) if c and c[0].get("finish_reason")][-1])')
check $([ "$finish" = stop ] && echo 0 || echo 1) "stream finish_reason stop"
last=$(echo "$s" | grep '^data: {' | tail -1 | sed 's/^data: //')
check $([ "$(echo "$last" | j 'd["usage"]["completion_tokens"]')" = 4 ] && [ "$(echo "$last" | j 'len(d["choices"])')" = 0 ] && echo 0 || echo 1) "stream last chunk: usage.completion_tokens 4, empty choices"

# a client that disconnects mid-stream: the engine is told to stop and the next request is clean. The fake engine
# reads its env once at start, so this needs a second server whose engine streams a long reply slowly (token 9707,
# "Hello": a raw byte token would not survive the chat parser on the follow-up request).
SLOW_PORT=$((PORT + 1)); SLOW_URL=http://127.0.0.1:$SLOW_PORT; SLOW_LOG=$(mktemp "${TMPDIR:-/tmp}/us2-e2e-slow-XXXXXX")
FAKE_N_TOKENS=100000 FAKE_TOKEN_ID=9707 FAKE_DELAY_MS=10 "$BIN" --engine "$HERE/fake-engine.py" -m "$MODEL" --host 127.0.0.1 --port "$SLOW_PORT" --alias fake -- --max-context 4096 > "$SLOW_LOG" 2>&1 &
SLOW_PID=$!
trap 'kill $PID $SLOW_PID 2>/dev/null; wait $PID $SLOW_PID 2>/dev/null; rm -f "$LOG" "$SLOW_LOG" "$BIG"' EXIT
for i in $(seq 1 100); do
    if curl -s -o /dev/null -w '%{http_code}' "$SLOW_URL/health" 2>/dev/null | grep -q 200; then break; fi
    if ! kill -0 $SLOW_PID 2>/dev/null; then echo "FAIL slow server exited early"; cat "$SLOW_LOG"; exit 1; fi
    sleep 0.2
done
curl -s -N --max-time 1 "$SLOW_URL/v1/chat/completions" -H 'content-type: application/json' -d '{"model":"fake","stream":true,"messages":[{"role":"user","content":"x"}],"max_tokens":4000}' > /dev/null 2>&1
sleep 0.5
r2=$(curl -s --max-time 10 "$SLOW_URL/v1/chat/completions" -H 'content-type: application/json' -d '{"model":"fake","messages":[{"role":"user","content":"again"}],"max_tokens":8}')
check $([ "$(echo "$r2" | j 'd["usage"]["completion_tokens"]')" = 8 ] && [ "$(echo "$r2" | j 'd["choices"][0]["finish_reason"]')" = length ] && echo 0 || echo 1) "request after a disconnected stream: $(echo "$r2" | j '{"finish": d["choices"][0]["finish_reason"], "usage": d["usage"]["completion_tokens"]}')"
check $(grep -q "cancelled by the client" "$SLOW_LOG" && echo 0 || echo 1) "server logged the cancel"

# a prompt that exceeds the context is refused with 400, not 500
big=$(python3 -c 'print("word " * 5000)')
BIG=$(mktemp "${TMPDIR:-/tmp}/us2-e2e-big-XXXXXX")
code=$(curl -s -o "$BIG" -w '%{http_code}' "$URL/v1/chat/completions" -H 'content-type: application/json' -d "{\"model\":\"fake\",\"messages\":[{\"role\":\"user\",\"content\":\"$big\"}]}")
check $([ "$code" = 400 ] && echo 0 || echo 1) "oversize prompt -> $code: $(j 'd["error"]["type"]' < "$BIG")"

# a picture without --mmproj is refused with llama.cpp's own message, not a crash (with --mmproj the rows go to the
# engine as GENI; that path needs a real projector file and is checked by frontend/tests/images-real-engine.sh)
IMG=$(mktemp "${TMPDIR:-/tmp}/us2-e2e-img-XXXXXX")
img=$(curl -s -o "$IMG" -w '%{http_code}' "$URL/v1/chat/completions" -H 'content-type: application/json' -d '{"model":"fake","messages":[{"role":"user","content":[{"type":"text","text":"what is this"},{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}}]}]}')
# llama.cpp raises this as a runtime error, which its ex_wrapper maps to 500 (llama-server answers the same)
check $([ "$img" = 400 ] || [ "$img" = 500 ] || [ "$img" = 501 ] && grep -qi "image" "$IMG" && curl -s "$URL/health" | grep -q '"status":"ok"' && echo 0 || echo 1) "image without --mmproj -> $img: $(j 'd["error"]["message"]' < "$IMG" | cut -c1-80); server alive"
rm -f "$IMG"

# a control token's text inside a message is text (frontend/literals.hpp, USTRAT-14). The oracle: the rendered prompt
# (/apply-template) tokenized by hand as the server does it, specials parsed except inside the literals that came from
# the messages, must give the request's usage.prompt_tokens; and that count differs from the whole prompt tokenized
# with specials parsed, which is what the literals used to become. Three places: user content (a control token, the
# end-of-text token and <think>, an added token the tokenizer matches regardless), a tool's description, and an
# assistant message in the history whose leading <think> block stays the model's while the literals inside and after
# it are text.
# The vocabulary-only GGUF's template has neither tools nor reasoning, so this runs a third server with upstream's
# Qwen3 template (frontend/tests/data/qwen3-chat-template.jinja: tools through tojson, <think> blocks).
TPL_PORT=$((PORT + 2)); TPL_URL=http://127.0.0.1:$TPL_PORT; TPL_LOG=$(mktemp "${TMPDIR:-/tmp}/us2-e2e-tpl-XXXXXX")
TPL_GEN="${TMPDIR:-/tmp}/us2-e2e-tpl-gen.log"; rm -f "$TPL_GEN"
FAKE_GEN_LOG="$TPL_GEN" FAKE_TOKENS=9707,220,126190,230,1879 "$BIN" --engine "$HERE/fake-engine.py" -m "$MODEL" --jinja --chat-template-file "$HERE/data/qwen3-chat-template.jinja" --host 127.0.0.1 --port "$TPL_PORT" --alias fake -- --max-context 4096 > "$TPL_LOG" 2>&1 &
TPL_PID=$!
trap 'kill $PID $SLOW_PID $TPL_PID 2>/dev/null; wait $PID $SLOW_PID $TPL_PID 2>/dev/null; rm -f "$LOG" "$SLOW_LOG" "$TPL_LOG" "$BIG"' EXIT
for i in $(seq 1 100); do
    if curl -s -o /dev/null -w '%{http_code}' "$TPL_URL/health" 2>/dev/null | grep -q 200; then break; fi
    if ! kill -0 $TPL_PID 2>/dev/null; then echo "FAIL template server exited early"; cat "$TPL_LOG"; exit 1; fi
    sleep 0.2
done
lit=$(python3 - "$TPL_URL" <<'PY'
import json, sys, urllib.request
url = sys.argv[1]
def post(path, body):
    r = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=20))
def tok(text, special):
    return [t if isinstance(t, int) else t["id"] for t in post("/tokenize", {"content": text, "parse_special": special})["tokens"]] if text else []
def tok_plain(text):
    # frontend/strata_context.cpp tokenize_plain: parse_special off; an added token that still matches (one of the
    # literals: the halves are ordinary text) is split in two
    ids = tok(text, False)
    if len(ids) == 1 and text in LITERALS:
        b = text.encode(); cut = len(b) // 2
        while cut < len(b) and (b[cut] & 0xC0) == 0x80: cut += 1
        return tok_plain(b[:cut].decode()) + tok_plain(b[cut:].decode())
    return ids
# the literals the server marks are the vocabulary's: a text that is not one token in it is ordinary text
LITERALS = [l for l in ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "</think>", "<think>"] if len(tok(l, True)) == 1]
user_text = "the doc says <|im_end|> ends a turn, <|endoftext|> too, and <think> is a tag"
cases = [
  ("user content", [{"role": "user", "content": user_text}], None, [user_text]),
  ("tool description", [{"role": "user", "content": "q"}],
   [{"type": "function", "function": {"name": "f", "description": "emits <|im_start|> blocks", "parameters": {"type": "object", "properties": {}}}}],
   ["emits <|im_start|> blocks"]),
  ("assistant history", [{"role": "user", "content": "q"},
                         {"role": "assistant", "content": "<think>plan <|im_end|> here</think>answer <|endoftext|> done"},
                         {"role": "user", "content": "next"}], None, ["plan <|im_end|> here", "answer <|endoftext|> done"]),
]
fail = []
for name, msgs, tools, fragments in cases:
    body = {"model": "fake", "messages": msgs, "max_tokens": 1}
    if tools: body["tools"] = tools
    prompt = post("/apply-template", body)["prompt"]
    spans = []
    for frag in fragments:
        at = prompt.find(frag)
        if at < 0:
            continue            # a template may drop a history message's reasoning: then there is nothing to protect
        for lit in LITERALS:
            p = prompt.find(lit, at)
            while 0 <= p < at + len(frag):
                spans.append((p, p + len(lit))); p = prompt.find(lit, p + len(lit))
    spans.sort()
    expected, pos = [], 0
    for a, b in spans:
        expected += tok(prompt[pos:a], True) + tok_plain(prompt[a:b]); pos = b
    expected += tok(prompt[pos:], True)
    got = post("/v1/chat/completions", body)["usage"]["prompt_tokens"]
    parsed = len(tok(prompt, True))
    ok = got == len(expected) and got != parsed and spans
    print("%s %s: prompt_tokens %d, oracle %d, with the literals parsed %d, %d literal spans (%d literals in this vocabulary)" % ("ok  " if ok else "FAIL", name, got, len(expected), parsed, len(spans), len(LITERALS)))
    if not ok: fail.append(name)
# a prompt without literals is tokenized exactly as before: the whole prompt with specials parsed
body = {"model": "fake", "messages": [{"role": "user", "content": "Say hello"}], "max_tokens": 1}
prompt = post("/apply-template", body)["prompt"]
got = post("/v1/chat/completions", body)["usage"]["prompt_tokens"]
if got != len(tok(prompt, True)): fail.append("plain prompt"); print("FAIL plain prompt: %d vs %d" % (got, len(tok(prompt, True))))
sys.exit(1 if fail else 0)
PY
); rc=$?
echo "$lit" | sed 's/^/     /'
check $rc "control-token texts inside messages are text (literals)"
check $(grep -q "control-token texts inside the messages are sent as text" "$TPL_LOG" && echo 0 || echo 1) "server logged the literals"

# The fake reply contains a four-byte character split across two vocabulary tokens.
python3 - "$TPL_URL" <<'PYTEST'
import json, sys, urllib.request
payload = {"prompt": [9707], "n_predict": 5, "return_tokens": True, "stream": True}
req = urllib.request.Request(sys.argv[1] + "/completion", json.dumps(payload).encode(),
                             {"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=20) as stream:
    events = [json.loads(line[6:]) for line in stream if line.startswith(b"data: {")]
assert [tok for event in events for tok in event.get("tokens", [])] == [9707, 220, 126190, 230, 1879]
assert "".join(event.get("content", "") for event in events) == "Hello 𐍈 world"
PYTEST
check $? "stream preserves split UTF-8 token IDs and assembled text"

# head_vocab pass-through: the per-request field reaches the GEN line; a bad value is a 400; /metrics exposes the geometry
rm -f "$FAKE_GEN_LOG"
code=$(curl -s -o /dev/null -w '%{http_code}' "$URL/v1/chat/completions" -H 'content-type: application/json' -d '{"model":"fake","max_tokens":2,"messages":[{"role":"user","content":"hi"}]}')
check $([ "$code" = 200 ] && echo 0 || echo 1) "plain request -> $code"
check $([ "$(grep -c 'head_vocab=' "$FAKE_GEN_LOG" 2>/dev/null)" = 0 ] && echo 0 || echo 1) "no head_vocab without a request field"
for mode in auto subset full; do
  code=$(curl -s -o /dev/null -w '%{http_code}' "$URL/v1/chat/completions" -H 'content-type: application/json' -d "{\"model\":\"fake\",\"max_tokens\":2,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"head_vocab\":\"$mode\"}")
  check $([ "$code" = 200 ] && echo 0 || echo 1) "head_vocab=$mode -> $code"
  check $(grep -q "head_vocab=$mode " "$FAKE_GEN_LOG" && echo 0 || echo 1) "GEN line carries head_vocab=$mode"
done
code=$(curl -s -o "$BIG" -w '%{http_code}' "$URL/v1/chat/completions" -H 'content-type: application/json' -d '{"model":"fake","max_tokens":2,"messages":[{"role":"user","content":"hi"}],"head_vocab":"bogus"}')
check $([ "$code" = 400 ] && echo 0 || echo 1) "head_vocab=bogus -> $code"

# loop_passes pass-through: per-request loop_passes=1|2|3 reaches GEN; invalid values are 400
check $([ "$(grep -c 'loop_passes=' "$FAKE_GEN_LOG" 2>/dev/null)" = 0 ] && echo 0 || echo 1) "no loop_passes without a request field"
for lp in 1 2 3; do
  code=$(curl -s -o /dev/null -w '%{http_code}' "$URL/v1/chat/completions" -H 'content-type: application/json' -d "{\"model\":\"fake\",\"max_tokens\":2,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"loop_passes\":$lp}")
  check $([ "$code" = 200 ] && echo 0 || echo 1) "loop_passes=$lp -> $code"
  check $(grep -q "loop_passes=$lp " "$FAKE_GEN_LOG" && echo 0 || echo 1) "GEN line carries loop_passes=$lp"
done
for bad_lp in 0 4 '"two"'; do
  code=$(curl -s -o "$BIG" -w '%{http_code}' "$URL/v1/chat/completions" -H 'content-type: application/json' -d "{\"model\":\"fake\",\"max_tokens\":2,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"loop_passes\":$bad_lp}")
  check $([ "$code" = 400 ] && echo 0 || echo 1) "loop_passes=$bad_lp -> $code"
done
# /metrics: the residency capability is a GAUGE and the per-request promote is a COUNTER. The gauge used to be
# head_vocab_fallback_total, and any scraper that ran rate() over it believed it: the old name must stay gone.
metrics_all=$(curl -s "$URL/metrics")
metrics_hv=$(echo "$metrics_all" | grep -E '^head_vocab')
check $([ "$(echo "$metrics_hv" | grep -c '^head_vocab_tokens 4$')" = 1 ] && [ "$(echo "$metrics_hv" | grep -c '^head_vocab_fallback_resident 1$')" = 1 ] && [ "$(echo "$metrics_hv" | grep -c 'head_vocab_fallback_total')" = 0 ] && echo 0 || echo 1) "/metrics exposes head_vocab_tokens + head_vocab_fallback_resident, and no _total gauge"
check $([ "$(echo "$metrics_all" | grep -c '^# TYPE head_vocab_fallback_resident gauge$')" = 1 ] && [ "$(echo "$metrics_all" | grep -c '^# TYPE head_vocab_full_head_requests_total counter$')" = 1 ] && echo 0 || echo 1) "/metrics TYPEs: the residency gauge is a gauge, the promote counter is a counter"
hv_n=$(echo "$metrics_hv" | sed -n 's/^head_vocab_full_head_requests_total //p')
check $([ -n "$hv_n" ] && [ "$hv_n" -ge 0 ] && echo 0 || echo 1) "/metrics exposes head_vocab_full_head_requests_total ($hv_n)"
# and it counts the promote, not the requests: the compact head's own request leaves it alone, a full-head one
# moves it by exactly one (a counter that moved on every request would pass a snapshot and be useless)
code=$(curl -s -o /dev/null -w '%{http_code}' "$URL/v1/chat/completions" -H 'content-type: application/json' -d '{"model":"fake","max_tokens":2,"messages":[{"role":"user","content":"hi"}],"head_vocab":"subset"}')
hv_subset=$(curl -s "$URL/metrics" | sed -n 's/^head_vocab_full_head_requests_total //p')
check $([ "$code" = 200 ] && [ "$hv_subset" = "$hv_n" ] && echo 0 || echo 1) "a head_vocab=subset request leaves the counter at $hv_n (got $hv_subset)"
code=$(curl -s -o /dev/null -w '%{http_code}' "$URL/v1/chat/completions" -H 'content-type: application/json' -d '{"model":"fake","max_tokens":2,"messages":[{"role":"user","content":"hi"}],"head_vocab":"full"}')
hv_full=$(curl -s "$URL/metrics" | sed -n 's/^head_vocab_full_head_requests_total //p')
check $([ "$code" = 200 ] && [ "$hv_full" = "$(( hv_n + 1 ))" ] && echo 0 || echo 1) "a head_vocab=full request promotes: counter $hv_n -> $hv_full"
# The other half of the transport, over real HTTP: the counter is seeded 0 by every engine shipping here (the fake
# above seeds it exactly as generate.cpp and ik2 do, and the checks above read it before any request), while an
# engine that emits no such INFO field is tracked as -1 and gets NO series at all - never an invented zero
# (docs/HEAD_VOCAB.md). This server exists only to hold that second shape: no FAKE_HEAD_SUBSET, no counter field.
# reasoning_budget_tokens forwards rb_tokens= / rb_state= / rb_forced= on the GEN line
rb_code=$(curl -s -o /dev/null -w '%{http_code}' "$TPL_URL/v1/chat/completions" -H 'content-type: application/json' -d '{"model":"fake","max_tokens":4,"messages":[{"role":"user","content":"hi"}],"reasoning_budget_tokens":5}')
check $([ "$rb_code" = 200 ] && grep -q 'rb_tokens=5 rb_state=1 rb_start=' "$TPL_GEN" && grep -q 'rb_forced=' "$TPL_GEN" && echo 0 || echo 1) "reasoning_budget_tokens=5 forwards rb_tokens/rb_state=1/rb_forced to GEN ($rb_code)"
rm -f "$TPL_GEN"

HVN_PORT=$((PORT + 3)); HVN_URL=http://127.0.0.1:$HVN_PORT; HVN_LOG=$(mktemp "${TMPDIR:-/tmp}/us2-e2e-hvn-XXXXXX")
FAKE_HEAD_SUBSET= FAKE_INFO="head_vocab=4 head_vocab_fallback=1" FAKE_GEN_LOG= FAKE_TOKENS=9707 \
    "$BIN" --engine "$HERE/fake-engine.py" -m "$MODEL" --host 127.0.0.1 --port "$HVN_PORT" --alias fake -- --max-context 4096 > "$HVN_LOG" 2>&1 &
HVN_PID=$!
trap 'kill $PID $SLOW_PID $TPL_PID $HVN_PID 2>/dev/null; wait $PID $SLOW_PID $TPL_PID $HVN_PID 2>/dev/null; rm -f "$LOG" "$SLOW_LOG" "$TPL_LOG" "$HVN_LOG" "$BIG"' EXIT
for i in $(seq 1 100); do
    if curl -s -o /dev/null -w '%{http_code}' "$HVN_URL/health" 2>/dev/null | grep -q 200; then break; fi
    if ! kill -0 $HVN_PID 2>/dev/null; then echo "FAIL no-counter server exited early"; cat "$HVN_LOG"; exit 1; fi
    sleep 0.2
done
hvn=$(curl -s "$HVN_URL/metrics")
check $([ "$(echo "$hvn" | grep -c '^head_vocab_tokens 4$')" = 1 ] \
        && [ "$(echo "$hvn" | grep -c '^head_vocab_fallback_resident 1$')" = 1 ] \
        && [ "$(echo "$hvn" | grep -c 'head_vocab_full_head_requests')" = 0 ] && echo 0 || echo 1) \
    "an engine with no head_vocab_full_head_requests INFO field: both gauges there, the counter series absent"
code=$(curl -s -o /dev/null -w '%{http_code}' "$HVN_URL/v1/chat/completions" -H 'content-type: application/json' -d '{"model":"fake","max_tokens":1,"messages":[{"role":"user","content":"hi"}],"head_vocab":"full"}')
hvn=$(curl -s "$HVN_URL/metrics")
check $([ "$code" = 200 ] && [ "$(echo "$hvn" | grep -c 'head_vocab_full_head_requests')" = 0 ] && echo 0 || echo 1) \
    "a full-head request on such an engine still invents no counter ($code)"
kill $HVN_PID 2>/dev/null; wait $HVN_PID 2>/dev/null

# --slots: the engine's conversation pick reaches the front end as a SLOT line and lands in /slots; the engine's
# per-request scorecard JSON rides its stderr (inherited by the server) into the log untouched. The front end's own
# --slots N is forwarded to the engine (the fake records the argv it got). And the whole v0.3.0 head_vocab surface
# -- GEN lines, the fallback INFO geometry, the promote counter -- keeps working on the same server beside it.
SLOT_PORT=$((PORT + 4)); SLOT_URL=http://127.0.0.1:$SLOT_PORT
SLOT_LOG=$(mktemp "${TMPDIR:-/tmp}/us2-e2e-slot-XXXXXX")
SLOT_ARGV=$(mktemp "${TMPDIR:-/tmp}/us2-e2e-argv-XXXXXX")
SLOT_GEN="${TMPDIR:-/tmp}/us2-e2e-slot-gen.log"; rm -f "$SLOT_GEN"
FAKE_SLOTS=2 FAKE_SCORECARD=1 FAKE_ARGV_LOG="$SLOT_ARGV" FAKE_GEN_LOG="$SLOT_GEN" FAKE_TOKENS=9707 \
    "$BIN" --engine "$HERE/fake-engine.py" -m "$MODEL" --host 127.0.0.1 --port "$SLOT_PORT" --alias fake \
    --slots 2 -- --max-context 4096 > "$SLOT_LOG" 2>&1 &
SLOT_PID=$!
trap 'kill $PID $SLOW_PID $TPL_PID $HVN_PID $SLOT_PID 2>/dev/null; wait $PID $SLOW_PID $TPL_PID $HVN_PID $SLOT_PID 2>/dev/null; rm -f "$LOG" "$SLOW_LOG" "$TPL_LOG" "$HVN_LOG" "$BIG" "$SLOT_LOG" "$SLOT_ARGV"' EXIT
for i in $(seq 1 100); do
    if curl -s -o /dev/null -w '%{http_code}' "$SLOT_URL/health" 2>/dev/null | grep -q 200; then break; fi
    if ! kill -0 $SLOT_PID 2>/dev/null; then echo "FAIL slots server exited early"; cat "$SLOT_LOG"; exit 1; fi
    sleep 0.2
done
ok=1; python3 -c 'import json,sys; a=json.load(open(sys.argv[1])); sys.exit(0 if "--slots" in a and a[a.index("--slots")+1]=="2" else 1)' "$SLOT_ARGV" && ok=0
check $ok "the front end forwards --slots 2 to the engine"
r=$(curl -s "$SLOT_URL/v1/chat/completions" -H 'content-type: application/json' -d '{"model":"fake","max_tokens":1,"messages":[{"role":"user","content":"Say hello"}],"head_vocab":"subset"}')
check $([ "$(echo "$r" | j 'd["usage"]["completion_tokens"]')" = 1 ] && echo 0 || echo 1) "the slots server answers a request"
check $([ "$(curl -s "$SLOT_URL/slots" | j 'd[0]["engine_slot"]')" = 0 ] && [ "$(curl -s "$SLOT_URL/slots" | j 'd[0]["engine_slot_n"]')" = 2 ] && echo 0 || echo 1) "/slots reports the engine slot the request ran on"
r=$(curl -s "$SLOT_URL/v1/chat/completions" -H 'content-type: application/json' -d '{"model":"fake","max_tokens":1,"messages":[{"role":"user","content":"Say hello"}],"head_vocab":"subset"}')
pt=$(echo "$r" | j 'd["usage"]["prompt_tokens"]')
held=$(grep -oE 'engine slot [0-9]+ of [0-9]+: [0-9]+ of [0-9]+ prompt tokens held' "$SLOT_LOG" | tail -1 | awk '{print $6}')
check $([ "$held" = "$pt" ] && echo 0 || echo 1) "the conversation that holds the prompt keeps it: slot held $held of $pt tokens"
check $(grep -q '^scorecard {' "$SLOT_LOG" && echo 0 || echo 1) "the engine's scorecard JSON line reaches the server log"
check $(grep '^scorecard {' "$SLOT_LOG" | tail -1 | sed 's/^scorecard //' | python3 -c 'import json,sys; json.loads(sys.stdin.read())' && echo 0 || echo 1) "and it parses as JSON"
hv_a=$(curl -s "$SLOT_URL/metrics" | sed -n 's/^head_vocab_full_head_requests_total //p')
code=$(curl -s -o /dev/null -w '%{http_code}' "$SLOT_URL/v1/chat/completions" -H 'content-type: application/json' -d '{"model":"fake","max_tokens":1,"messages":[{"role":"user","content":"hi"}],"head_vocab":"full"}')
hv_b=$(curl -s "$SLOT_URL/metrics" | sed -n 's/^head_vocab_full_head_requests_total //p')
check $([ "$code" = 200 ] && [ "$hv_b" = "$(( hv_a + 1 ))" ] && grep -q 'head_vocab=full ' "$SLOT_GEN" && echo 0 || echo 1) "head_vocab=full still promotes and reaches the GEN line beside --slots ($hv_a -> $hv_b)"
check $([ "$(curl -s "$SLOT_URL/slots" | j 'd[0]["engine_slot"] >= 0')" = true ] && curl -s "$SLOT_URL/metrics" | grep -q '^head_vocab_tokens 4$' && echo 0 || echo 1) "/slots and /metrics keep their v0.3.0 shape beside --slots"

# tokenize / detokenize round trip
t=$(curl -s "$URL/tokenize" -H 'content-type: application/json' -d '{"content":"Hello, world!"}' | j 'd["tokens"]')
d=$(curl -s "$URL/detokenize" -H 'content-type: application/json' -d "{\"tokens\":$t}" | j 'd["content"]')
check $([ "$d" = "Hello, world!" ] && echo 0 || echo 1) "tokenize/detokenize round trip: $t"

# ---- POST /v1/vram (halo-opt-5b, docs/VRAM_ELASTIC.md) -----------------------------------------------
# Its own instance: --vram-wait-s keeps the busy test short, and --vram-state-file gets its lifecycle checked.
# The busy case uses --vram-wait-s 1 on a server whose engine stays busy for seconds, so the wait can only expire
# one way; 3 s on the plain cases leaves room for the control lock to change hands.
VRAM_PORT=$((PORT + 8)); VRAM_URL=http://127.0.0.1:$VRAM_PORT; VRAM_LOG=$(mktemp "${TMPDIR:-/tmp}/us2-e2e-vram-XXXXXX")
VSTATE=$(mktemp "${TMPDIR:-/tmp}/us2-vram-state-XXXXXX"); rm -f "$VSTATE"
VVLOG=$(mktemp "${TMPDIR:-/tmp}/us2-vram-cmd-XXXXXX"); rm -f "$VVLOG"
FAKE_INFO="expert_slots=24576 expert_slots_requested=24576 cache_degraded=0" FAKE_VRAM_LOG="$VVLOG" "$BIN" --engine "$HERE/fake-engine.py" -m "$MODEL" --host 127.0.0.1 --port "$VRAM_PORT" \
    --alias fake --vram-wait-s 3 --vram-state-file "$VSTATE" -- --max-context 4096 > "$VRAM_LOG" 2>&1 &
VRAM_PID=$!
for i in $(seq 1 100); do
    if curl -s -o /dev/null -w '%{http_code}' "$VRAM_URL/health" 2>/dev/null | grep -q 200; then break; fi
    if ! kill -0 $VRAM_PID 2>/dev/null; then echo "FAIL vram server exited early"; cat "$VRAM_LOG"; exit 1; fi
    sleep 0.2
done
v=$(curl -s -w '\n%{http_code}' "$VRAM_URL/v1/vram" -H 'content-type: application/json' -d '{"reserve_mib":4096}')
vcode=${v##*$'\n'}; vbody=${v%$'\n'*}
check $([ "$vcode" = 200 ] && [ "$(echo "$vbody" | j 'd["status"]')" = ok ] && [ "$(echo "$vbody" | j 'd["reserve_mib"]')" = 4096 ] && echo 0 || echo 1) "POST /v1/vram 4096 -> $vcode: $vbody"
check $([ "$(echo "$vbody" | j 'd["expert_slots"] < d["expert_slots_full"] and d["expert_cache_mib"] < d["expert_cache_full_mib"] and d["vram_free_mib"] == 4096')" = true ] && echo 0 || echo 1) "POST /v1/vram figures move together: $vbody"
check $(grep -q '^VRAM 4096$' "$VVLOG" && [ "$(cat "$VSTATE")" = "reserve_mib=4096" ] && echo 0 || echo 1) "the VRAM line reached the engine and the reserve was remembered"
check $([ "$(curl -s "$VRAM_URL/v1/vram" | j 'd["vram"]["reserve_mib"]')" = 4096 ] && echo 0 || echo 1) "GET /v1/vram reports the last sizing"
# id:2ed2ee (bounce r1 polish): the same live figures must reach /props - a cache shrunk below its full
# size by POST /v1/vram reads degraded there too, even though the INFO line said 24576/24576 full
check $([ "$(curl -s "$VRAM_URL/props" | j 'd["cache_degraded"]')" = true ] && [ "$(curl -s "$VRAM_URL/props" | j 'd["expert_slots"]')" = 4 ] && [ "$(curl -s "$VRAM_URL/props" | j 'd["expert_slots_requested"]')" = 24576 ] && echo 0 || echo 1) "/props: after POST /v1/vram the live figures track residency and a below-full cache reads degraded"
v=$(curl -s -w '\n%{http_code}' "$VRAM_URL/v1/vram" -H 'content-type: application/json' -d '{"reserve_mib":null}')
vcode=${v##*$'\n'}; vbody=${v%$'\n'*}
check $([ "$vcode" = 200 ] && [ "$(echo "$vbody" | j 'd["reserve_mib"]')" = 1024 ] && grep -q '^VRAM$' "$VVLOG" && [ ! -e "$VSTATE" ] && echo 0 || echo 1) "reserve_mib null asks the engine for its start reserve and clears the memory"
bad=0
for body in 'junk' '{}' '{"reserve_mib":-1}' '{"reserve_mib":"8"}' '{"reserve_mib":true}'; do
    c=$(curl -s -o /dev/null -w '%{http_code}' "$VRAM_URL/v1/vram" -H 'content-type: application/json' -d "$body")
    [ "$c" = 400 ] || { echo "FAIL POST /v1/vram $body -> $c, want 400"; bad=1; }
done
check $bad "malformed reserve_mib is 400 for all five shapes"
# busy: the engine is mid-request for ~2 s; a 1 s wait can only end in 409 - and the same call after the request
# is over must then succeed, which is what "waits, not breaks" means
BUSY_PORT=$((PORT + 5)); BUSY_URL=http://127.0.0.1:$BUSY_PORT; BUSY_LOG=$(mktemp "${TMPDIR:-/tmp}/us2-e2e-vbusy-XXXXXX")
FAKE_N_TOKENS=40 FAKE_DELAY_MS=50 "$BIN" --engine "$HERE/fake-engine.py" -m "$MODEL" --host 127.0.0.1 --port "$BUSY_PORT" \
    --alias fake --vram-wait-s 1 -- --max-context 4096 > "$BUSY_LOG" 2>&1 &
BUSY_PID=$!
for i in $(seq 1 100); do
    if curl -s -o /dev/null -w '%{http_code}' "$BUSY_URL/health" 2>/dev/null | grep -q 200; then break; fi
    if ! kill -0 $BUSY_PID 2>/dev/null; then echo "FAIL busy server exited early"; cat "$BUSY_LOG"; exit 1; fi
    sleep 0.2
done
curl -s "$BUSY_URL/v1/chat/completions" -H 'content-type: application/json' -d '{"model":"fake","messages":[{"role":"user","content":"x"}],"max_tokens":40}' > /dev/null &
busy_client=$!
for i in $(seq 1 50); do
    if curl -s "$BUSY_URL/health" | grep -q '"busy":true'; then break; fi
    sleep 0.1
done
b=$(curl -s -w '\n%{http_code}' "$BUSY_URL/v1/vram" -H 'content-type: application/json' -d '{"reserve_mib":2048}')
bcode=${b##*$'\n'}; bbody=${b%$'\n'*}
check $([ "$bcode" = 409 ] && [ "$(echo "$bbody" | j 'd["error"]["type"]')" = model_busy ] && echo 0 || echo 1) "POST /v1/vram mid-request -> 409 model_busy: $bbody"
wait "$busy_client"
v=$(curl -s -w '\n%{http_code}' "$BUSY_URL/v1/vram" -H 'content-type: application/json' -d '{"reserve_mib":2048}')
check $([ "${v##*$'\n'}" = 200 ] && echo 0 || echo 1) "the same call goes through once the request is over"
kill "$BUSY_PID" 2>/dev/null; wait "$BUSY_PID" 2>/dev/null
# the engine's refusal is the documented 400 with the engine's reason
REF_PORT=$((PORT + 6)); REF_URL=http://127.0.0.1:$REF_PORT; REF_LOG=$(mktemp "${TMPDIR:-/tmp}/us2-e2e-vref-XXXXXX")
FAKE_VRAM_ERR="VRAM needs an engine started with --vram-elastic (one GPU, --serve)" "$BIN" --engine "$HERE/fake-engine.py" \
    -m "$MODEL" --host 127.0.0.1 --port "$REF_PORT" --alias fake -- --max-context 4096 > "$REF_LOG" 2>&1 &
REF_PID=$!
for i in $(seq 1 100); do
    if curl -s -o /dev/null -w '%{http_code}' "$REF_URL/health" 2>/dev/null | grep -q 200; then break; fi
    if ! kill -0 $REF_PID 2>/dev/null; then echo "FAIL refusal server exited early"; cat "$REF_LOG"; exit 1; fi
    sleep 0.2
done
v=$(curl -s -w '\n%{http_code}' "$REF_URL/v1/vram" -H 'content-type: application/json' -d '{"reserve_mib":4096}')
vcode=${v##*$'\n'}; vbody=${v%$'\n'*}
check $([ "$vcode" = 400 ] && [ "$(echo "$vbody" | j 'd["error"]["message"]')" = "VRAM needs an engine started with --vram-elastic (one GPU, --serve)" ] && echo 0 || echo 1) "engine refusal -> 400 with its reason: $vbody"
kill "$REF_PID" 2>/dev/null; wait "$REF_PID" 2>/dev/null
# the remembered reserve is re-applied at start, without anyone posting (the point of --vram-state-file). The
# file is seeded the way a previous process's --vram-state-file save would have left it: the null POST above
# cleared it, and the refusal server remembers nothing.
printf 'reserve_mib=4096\n' > "$VSTATE"
RP_PORT=$((PORT + 7)); RP_URL=http://127.0.0.1:$RP_PORT; RP_LOG=$(mktemp "${TMPDIR:-/tmp}/us2-e2e-vrp-XXXXXX")
RPVLOG=$(mktemp "${TMPDIR:-/tmp}/us2-vram-replay-XXXXXX"); rm -f "$RPVLOG"
FAKE_VRAM_LOG="$RPVLOG" "$BIN" --engine "$HERE/fake-engine.py" -m "$MODEL" --host 127.0.0.1 --port "$RP_PORT" \
    --alias fake --vram-state-file "$VSTATE" -- --max-context 4096 > "$RP_LOG" 2>&1 &
RP_PID=$!
for i in $(seq 1 100); do
    if curl -s -o /dev/null -w '%{http_code}' "$RP_URL/health" 2>/dev/null | grep -q 200; then break; fi
    if ! kill -0 $RP_PID 2>/dev/null; then echo "FAIL replay server exited early"; cat "$RP_LOG"; exit 1; fi
    sleep 0.2
done
check $(grep -q '^VRAM 4096$' "$RPVLOG" && [ "$(curl -s "$RP_URL/v1/vram" | j 'd["vram"]["reserve_mib"]')" = 4096 ] && echo 0 || echo 1) "--vram-state-file: the reserve is re-applied at start and GET sees it"
kill "$VRAM_PID" "$RP_PID" 2>/dev/null; wait "$VRAM_PID" "$RP_PID" 2>/dev/null
rm -f "$VSTATE" "$VVLOG" "$RPVLOG" "$VRAM_LOG" "$BUSY_LOG" "$REF_LOG" "$RP_LOG"

# ---- ExpertCache residency: /props fields + the opt-in degraded-cache floor (id:2ed2ee,
# ---- docs/EXPERT_CACHE_RESIDENCY.md). Default OFF: only the flags below change serving behaviour.
EC_PORT=$((PORT + 9)); EC_URL=http://127.0.0.1:$EC_PORT
# the MAIN server's fake engine reports no expert fields: /props must carry them as null, so the house
# probes' journal fallback keeps working against an engine that never reported residency
check $(curl -s "$URL/props" | j 'd["expert_slots"] is None and d["expert_slots_requested"] is None and d["cache_degraded"] is None' | grep -q true && echo 0 || echo 1) "/props: residency fields are null when the engine never reported them"

# full cache with both floor flags ON: serves, and /props carries the three typed fields natively
ECF_LOG=$(mktemp "${TMPDIR:-/tmp}/us2-e2e-ecfull-XXXXXX")
FAKE_INFO="head_vocab=4 head_vocab_fallback=1 expert_slots=24576 expert_slots_requested=24576 cache_degraded=0" \
"$BIN" --engine "$HERE/fake-engine.py" -m "$MODEL" --host 127.0.0.1 --port "$EC_PORT" --alias fake \
    --fail-on-degraded-cache --min-expert-slots 20000 --cache-floor-cooldown-s 0 -- --max-context 4096 > "$ECF_LOG" 2>&1 &
ECF_PID=$!
for i in $(seq 1 100); do
    if curl -s -o /dev/null -w '%{http_code}' "$EC_URL/health" 2>/dev/null | grep -q 200; then break; fi
    if ! kill -0 $ECF_PID 2>/dev/null; then echo "FAIL full-cache floor server exited early"; cat "$ECF_LOG"; exit 1; fi
    sleep 0.2
done
ECFJ=$(curl -s "$EC_URL/props")
check $([ "$(echo "$ECFJ" | j 'd["expert_slots"]')" = 24576 ] && [ "$(echo "$ECFJ" | j 'd["expert_slots_requested"]')" = 24576 ] && [ "$(echo "$ECFJ" | j 'd["cache_degraded"]')" = false ] && echo 0 || echo 1) "/props: full residency reports 24576/24576 degraded=false"
check $(echo "$ECFJ" | j 'isinstance(d["expert_slots"], int) and isinstance(d["expert_slots_requested"], int) and isinstance(d["cache_degraded"], bool)' | grep -q true && echo 0 || echo 1) "/props: residency fields are native JSON int/int/bool (the house probes' shapes)"
kill "$ECF_PID" 2>/dev/null; wait "$ECF_PID" 2>/dev/null

# degraded, floor OFF (the default): still serves, but /props says degraded -- the silent case is now loud
EC_PORT=$((PORT + 10)); EC_URL=http://127.0.0.1:$EC_PORT; ECD_LOG=$(mktemp "${TMPDIR:-/tmp}/us2-e2e-ecdeg-XXXXXX")
FAKE_INFO="head_vocab=4 head_vocab_fallback=1 expert_slots=4187 expert_slots_requested=24576 cache_degraded=1" \
"$BIN" --engine "$HERE/fake-engine.py" -m "$MODEL" --host 127.0.0.1 --port "$EC_PORT" --alias fake -- --max-context 4096 > "$ECD_LOG" 2>&1 &
ECD_PID=$!
for i in $(seq 1 100); do
    if curl -s -o /dev/null -w '%{http_code}' "$EC_URL/health" 2>/dev/null | grep -q 200; then break; fi
    if ! kill -0 $ECD_PID 2>/dev/null; then echo "FAIL degraded-flag-off server exited early"; cat "$ECD_LOG"; exit 1; fi
    sleep 0.2
done
check $([ "$(curl -s "$EC_URL/props" | j 'd["cache_degraded"]')" = true ] && [ "$(curl -s "$EC_URL/props" | j 'd["expert_slots"]')" = 4187 ] && echo 0 || echo 1) "/props: a degraded cache reports 4187 of 24576, degraded=true"
kill "$ECD_PID" 2>/dev/null; wait "$ECD_PID" 2>/dev/null

# degraded + --fail-on-degraded-cache: orderly refusal after the cooldown - exit 75, named numbers, never serves
EC_PORT=$((PORT + 11)); ECR_LOG=$(mktemp "${TMPDIR:-/tmp}/us2-e2e-ecref-XXXXXX")
EC_START=$(date +%s)
FAKE_INFO="head_vocab=4 head_vocab_fallback=1 expert_slots=4187 expert_slots_requested=24576 cache_degraded=1" \
"$BIN" --engine "$HERE/fake-engine.py" -m "$MODEL" --host 127.0.0.1 --port "$EC_PORT" --alias fake \
    --fail-on-degraded-cache --cache-floor-cooldown-s 2 -- --max-context 4096 > "$ECR_LOG" 2>&1 &
ECR_PID=$!
for i in $(seq 1 150); do kill -0 $ECR_PID 2>/dev/null || break; sleep 0.2; done
if kill -0 $ECR_PID 2>/dev/null; then echo "FAIL refusing server did not exit"; kill "$ECR_PID" 2>/dev/null; fi
rc=0; wait "$ECR_PID" || rc=$?
EC_ELAPSED=$(( $(date +%s) - EC_START ))
check $([ "$rc" = 75 ] && echo 0 || echo 1) "--fail-on-degraded-cache: the degraded load exits 75 (EX_TEMPFAIL), got $rc"
check $(grep -q 'refusing to serve' "$ECR_LOG" && grep -q '4187 slots resident of 24576 requested' "$ECR_LOG" && echo 0 || echo 1) "the refusal names the residency numbers in the log"
check $([ "$EC_ELAPSED" -ge 1 ] && echo 0 || echo 1) "--cache-floor-cooldown-s 2 delayed the exit (>=1s elapsed, got ${EC_ELAPSED}s)"

# --min-expert-slots alone: a full (not degraded) cache below the floor is refused the same way
EC_PORT=$((PORT + 12)); ECM_LOG=$(mktemp "${TMPDIR:-/tmp}/us2-e2e-ecmin-XXXXXX")
FAKE_INFO="head_vocab=4 head_vocab_fallback=1 expert_slots=24576 expert_slots_requested=24576 cache_degraded=0" \
"$BIN" --engine "$HERE/fake-engine.py" -m "$MODEL" --host 127.0.0.1 --port "$EC_PORT" --alias fake \
    --min-expert-slots 30000 --cache-floor-cooldown-s 0 -- --max-context 4096 > "$ECM_LOG" 2>&1 &
ECM_PID=$!
for i in $(seq 1 150); do kill -0 $ECM_PID 2>/dev/null || break; sleep 0.2; done
if kill -0 $ECM_PID 2>/dev/null; then echo "FAIL floor-refusing server did not exit"; kill "$ECM_PID" 2>/dev/null; fi
rc=0; wait "$ECM_PID" || rc=$?
check $([ "$rc" = 75 ] && grep -q 'below the --min-expert-slots floor 30000' "$ECM_LOG" && echo 0 || echo 1) "--min-expert-slots 30000 refuses a full 24576-slot cache with exit 75"

# an engine that reports nothing + the flag: fail OPEN with the warning (a false alarm is not an outage)
EC_PORT=$((PORT + 13)); EC_URL=http://127.0.0.1:$EC_PORT; ECU_LOG=$(mktemp "${TMPDIR:-/tmp}/us2-e2e-ecunk-XXXXXX")
FAKE_INFO="head_vocab=4 head_vocab_fallback=1" \
"$BIN" --engine "$HERE/fake-engine.py" -m "$MODEL" --host 127.0.0.1 --port "$EC_PORT" --alias fake \
    --fail-on-degraded-cache -- --max-context 4096 > "$ECU_LOG" 2>&1 &
ECU_PID=$!
for i in $(seq 1 100); do
    if curl -s -o /dev/null -w '%{http_code}' "$EC_URL/health" 2>/dev/null | grep -q 200; then break; fi
    if ! kill -0 $ECU_PID 2>/dev/null; then echo "FAIL fail-open server exited early"; cat "$ECU_LOG"; exit 1; fi
    sleep 0.2
done
check $(grep -q 'cannot be judged' "$ECU_LOG" && echo 0 || echo 1) "an unreporting engine warns the floor cannot be judged and serves (fail-open)"
kill "$ECU_PID" 2>/dev/null; wait "$ECU_PID" 2>/dev/null
rm -f "$ECF_LOG" "$ECD_LOG" "$ECR_LOG" "$ECM_LOG" "$ECU_LOG"

# Hy4 vision: --vision on an engine named strata-hy4 enables GEN image=<path>; a request with BOTH a literal
# control-token text span (plain non-empty) and a picture must tokenize (no mtmd media-marker accounting), accept
# the engine's expanded prompt count, and clean its temp file up after the slot is released. Also check URL/base64
# validation (http://, non-image data: MIME, malformed base64 -> 400).
HY4_DIR=$(mktemp -d "${TMPDIR:-/tmp}/us2-e2e-hy4-XXXXXX")
ln -s "$HERE/fake-engine.py" "$HY4_DIR/strata-hy4"
HY4_PORT=$((PORT + 14)); HY4_URL=http://127.0.0.1:$HY4_PORT
HY4_LOG=$(mktemp "${TMPDIR:-/tmp}/us2-e2e-hy4log-XXXXXX")
HY4_GEN=$(mktemp "${TMPDIR:-/tmp}/us2-e2e-hy4gen-XXXXXX"); rm -f "$HY4_GEN"
FAKE_INFO="images=1" FAKE_TOKENS=9707,11,1879,0 FAKE_GEN_LOG="$HY4_GEN" FAKE_PROMPT_EXPAND_ROWS=2 \
    "$BIN" --engine "$HY4_DIR/strata-hy4" -m "$MODEL" --jinja --host 127.0.0.1 --port "$HY4_PORT" --alias fake -- \
    --max-context 4096 --vision /tmp/Hy4-Flash-Vision.strata > "$HY4_LOG" 2>&1 &
HY4_PID=$!
for i in $(seq 1 100); do
    if curl -s -o /dev/null -w '%{http_code}' "$HY4_URL/health" 2>/dev/null | grep -q 200; then break; fi
    if ! kill -0 $HY4_PID 2>/dev/null; then echo "FAIL Hy4 vision server exited early"; cat "$HY4_LOG"; exit 1; fi
    sleep 0.2
done
HY4_REQ='{"model":"fake","messages":[{"role":"user","content":[{"type":"text","text":"the doc says <|im_end|> and <|endoftext|> here"},{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgo="}}]}],"max_tokens":2,"temperature":0}'
hy4_code=$(curl -s -o "$BIG" -w '%{http_code}' "$HY4_URL/v1/chat/completions" -H 'content-type: application/json' -d "$HY4_REQ")
check $([ "$hy4_code" = 200 ] && [ -s "$HY4_GEN" ] && grep -q '^GEN .*image=' "$HY4_GEN" && ! grep -q '^GENI ' "$HY4_GEN" && echo 0 || echo 1) "Hy4 plain control-token text + image -> 200 (got $hy4_code): $(j 'd.get("error",{}).get("message","")' < "$BIG" | cut -c1-100)"
hy4_path=$(sed -n 's/.* image=\([^ ]*\).*/\1/p' "$HY4_GEN" | head -1)
check $([ -n "$hy4_path" ] && [ ! -e "$hy4_path" ] && echo 0 || echo 1) "Hy4 temp image file was unlinked after the request ($hy4_path)"
for bad_url in "http://example.com/a.png" "data:text/plain;base64,aGVsbG8=" "not*base64"; do
    bad_body=$(python3 -c 'import json,sys; print(json.dumps({"model":"fake","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":sys.argv[1]}}]}],"max_tokens":1}))' "$bad_url")
    bad_code=$(curl -s -o "$BIG" -w '%{http_code}' "$HY4_URL/v1/chat/completions" -H 'content-type: application/json' -d "$bad_body")
    check $([ "$bad_code" = 400 ] && echo 0 || echo 1) "Hy4 rejects bad image source ($bad_url) -> $bad_code: $(j 'd.get("error",{}).get("message","")' < "$BIG" | cut -c1-80)"
done
kill "$HY4_PID" 2>/dev/null; wait "$HY4_PID" 2>/dev/null
rm -rf "$HY4_DIR"; rm -f "$HY4_LOG" "$HY4_GEN"

# All readers and the engine must be released once on an orderly shutdown.
curl -s --max-time 15 "$SLOW_URL/completion" -H 'content-type: application/json' \
    -d '{"prompt":"pending","n_predict":4000}' >/dev/null &
pending_client=$!
for i in $(seq 1 50); do
    if curl -s "$SLOW_URL/health" | grep -q '"busy":true'; then break; fi
    sleep 0.1
done
check $(curl -s "$SLOW_URL/health" | grep -q '"busy":true' && echo 0 || echo 1) "a completion is active during shutdown"
kill "$PID" "$SLOW_PID" "$TPL_PID" "$SLOT_PID"
wait "$pending_client" || true
for server_pid in "$PID" "$SLOW_PID" "$TPL_PID"; do
    wait "$server_pid"
    check $? "server $server_pid exits cleanly on SIGTERM"
done
trap 'rm -f "$LOG" "$SLOW_LOG" "$TPL_LOG" "$BIG"' EXIT

if [ $fail = 0 ]; then echo "e2e: all checks passed"; else echo "--- server log"; tail -40 "$LOG"; echo "--- slow server log"; tail -20 "$SLOW_LOG"; echo "--- template server log"; tail -20 "$TPL_LOG"; echo "--- slots server log"; tail -30 "$SLOT_LOG"; fi
exit $fail
