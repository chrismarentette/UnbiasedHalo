#!/usr/bin/env bash
# End-to-end test for multi-slot BGEN/T/DONE/BADM/BT/BDONE/BSTOP wire protocol against fake-engine.py.
# Covers:
#   1. T -> DONE -> BADM -> BT -> BDONE full handoff (does not kill after 1 token, does not fail prompt_n=0 on BDONE)
#   2. 2 concurrent requests genuinely overlapping on batch slots 0 and 1
#   3. 1-token completion (max_tokens=1 -> BADM 0) returns 200, NOT 503
#   4. EOS 1-token completion (DONE 1 ... stop -> BADM 0) returns 200, NOT 503
#   5. CANCEL mid-stream sends BSTOP (not STOP), while peer slot completes normally
#   6. POST /v1/vram returns 409 model_busy while a batch slot is active
#
#   frontend/tests/bgen_multislot_e2e.sh <unbiased-strata binary> [model.gguf]
set -u
BIN=${1:?usage: bgen_multislot_e2e.sh <unbiased-strata> [model.gguf]}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
MODEL=${2:-$ROOT/third_party/llama.cpp/models/ggml-vocab-qwen35.gguf}
PORT=${PORT:-18961}
fail=0
check() { if [ "$1" = 0 ]; then echo "ok   $2"; else echo "FAIL $2"; fail=1; fi; }
j() { python3 -c 'import json,sys; d=json.load(sys.stdin); r=eval(sys.argv[1]); print(json.dumps(r) if isinstance(r,(dict,list)) else ("true" if r is True else "false" if r is False else "null" if r is None else r))' "$1" 2>/dev/null; }

TMP=$(mktemp -d "${TMPDIR:-/tmp}/us2-bgen-e2e-XXXXXX")
PIDS=()
cleanup() {
    for p in "${PIDS[@]:-}"; do
        kill "$p" 2>/dev/null || true
    done
    for p in "${PIDS[@]:-}"; do
        wait "$p" 2>/dev/null || true
    done
    rm -rf "$TMP"
}
trap cleanup EXIT

wait_health() {
    local url=$1 pid=$2 log=$3
    for _ in $(seq 1 100); do
        if curl -s -o /dev/null -w '%{http_code}' "$url/health" 2>/dev/null | grep -q 200; then
            return 0
        fi
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "FAIL server exited early ($url)"
            cat "$log"
            return 1
        fi
        sleep 0.1
    done
    echo "FAIL health timeout ($url)"
    cat "$log"
    return 1
}

# --- Server 1: 2 batch slots, 4 tokens ("Hello, world!"), 40ms/token so concurrency overlaps cleanly ---
URL1="http://127.0.0.1:$PORT"
LOG1="$TMP/s1.log"
GLOG1="$TMP/s1.gen.log"
FAKE_BATCH_SLOTS=2 FAKE_TOKENS=9707,11,1879,0 FAKE_DELAY_MS=40 FAKE_GEN_LOG="$GLOG1" \
    "$BIN" --engine "$HERE/fake-engine.py" -m "$MODEL" --host 127.0.0.1 --port "$PORT" \
    --alias fake --vram-wait-s 1 -- --max-context 4096 > "$LOG1" 2>&1 &
PID1=$!; PIDS+=("$PID1")
wait_health "$URL1" "$PID1" "$LOG1" || exit 1

# /slots must advertise 2 batch slots (proves multislot_router.reset happened AFTER wait_ready!)
slots=$(curl -s "$URL1/slots")
check "$([ "$(echo "$slots" | j 'len(d)')" = 2 ] && echo 0 || echo 1)" "/slots reports 2 batch slots: $slots"

# /props total_slots must match multislot_router.capacity() (2 for batch=2)
props1=$(curl -s "$URL1/props")
check "$([ "$(echo "$props1" | j 'd["total_slots"]')" = 2 ] && echo 0 || echo 1)" "/props total_slots == 2: $(echo "$props1" | j 'd["total_slots"]')"

# 1. Single multi-token BGEN -> T -> DONE -> BADM 1 -> BT -> BDONE
r1=$(curl -s -w '\n%{http_code}' "$URL1/v1/chat/completions" -H 'content-type: application/json' \
    -d '{"model":"fake","messages":[{"role":"user","content":"hi"}],"max_tokens":32,"temperature":0}')
code1=$(echo "$r1" | tail -n1)
body1=$(echo "$r1" | sed '$d')
check "$([ "$code1" = 200 ] && [ "$(echo "$body1" | j 'd["choices"][0]["message"]["content"]')" = "Hello, world!" ] && [ "$(echo "$body1" | j 'd["usage"]["completion_tokens"]')" = 4 ] && [ "$(echo "$body1" | j 'd["choices"][0]["finish_reason"]')" = stop ] && echo 0 || echo 1)" \
    "single BGEN handoff (code=$code1): $body1"

# 2. Two concurrent requests overlapping on slot 0 and slot 1 + VRAM busy check
rm -f "$GLOG1"
: > "$GLOG1"
R2A="$TMP/r2a.json"; R2B="$TMP/r2b.json"; VRAM_RES="$TMP/vram.json"
curl -s -w '\n%{http_code}' "$URL1/v1/chat/completions" -H 'content-type: application/json' \
    -d '{"model":"fake","messages":[{"role":"user","content":"first"}],"max_tokens":32,"temperature":0}' > "$R2A" &
PA=$!
sleep 0.02
curl -s -w '\n%{http_code}' "$URL1/v1/chat/completions" -H 'content-type: application/json' \
    -d '{"model":"fake","messages":[{"role":"user","content":"second"}],"max_tokens":32,"temperature":0}' > "$R2B" &
PB=$!
# 6. Check /slots shows both active or VRAM returns 409 model_busy while batch is active
sleep 0.04
curl -s -o "$VRAM_RES" -w '%{http_code}' -X POST "$URL1/v1/vram" -H 'content-type: application/json' \
    -d '{"reserve_mib":2048}' > "$TMP/vram.code" &
PV=$!
wait "$PA" "$PB" "$PV"
ca=$(tail -n1 "$R2A"); ba=$(sed '$d' "$R2A")
cb=$(tail -n1 "$R2B"); bb=$(sed '$d' "$R2B")
check "$([ "$ca" = 200 ] && [ "$(echo "$ba" | j 'd["choices"][0]["message"]["content"]')" = "Hello, world!" ] && [ "$(echo "$ba" | j 'd["usage"]["completion_tokens"]')" = 4 ] && echo 0 || echo 1)" \
    "concurrent req A (code=$ca)"
check "$([ "$cb" = 200 ] && [ "$(echo "$bb" | j 'd["choices"][0]["message"]["content"]')" = "Hello, world!" ] && [ "$(echo "$bb" | j 'd["usage"]["completion_tokens"]')" = 4 ] && echo 0 || echo 1)" \
    "concurrent req B (code=$cb)"
check "$(grep -q '^BGEN 0 ' "$GLOG1" && grep -q '^BGEN 1 ' "$GLOG1" && echo 0 || echo 1)" \
    "wire log shows both BGEN 0 and BGEN 1"

# 3. 1-token completion (max_tokens=1 -> DONE 1 ... length -> BADM 0) must be 200, NOT 503
rm -f "$GLOG1"
: > "$GLOG1"
r3=$(curl -s -w '\n%{http_code}' "$URL1/v1/chat/completions" -H 'content-type: application/json' \
    -d '{"model":"fake","messages":[{"role":"user","content":"one"}],"max_tokens":1,"temperature":0}')
code3=$(echo "$r3" | tail -n1)
body3=$(echo "$r3" | sed '$d')
check "$([ "$code3" = 200 ] && [ "$(echo "$body3" | j 'd["usage"]["completion_tokens"]')" = 1 ] && [ "$(echo "$body3" | j 'd["choices"][0]["finish_reason"]')" = length ] && echo 0 || echo 1)" \
    "1-token max_tokens=1 BADM 0 -> 200 (code=$code3): $body3"

# --- Server 2: EOS 1-token completion (DONE 1 ... stop -> BADM 0) ---
PORT2=$((PORT + 1))
URL2="http://127.0.0.1:$PORT2"
LOG2="$TMP/s2.log"
FAKE_BATCH_SLOTS=2 FAKE_TOKENS=151645 FAKE_EOS_ID=151645 FAKE_DELAY_MS=0 \
    "$BIN" --engine "$HERE/fake-engine.py" -m "$MODEL" --host 127.0.0.1 --port "$PORT2" \
    --alias fake -- --max-context 4096 > "$LOG2" 2>&1 &
PID2=$!; PIDS+=("$PID2")
wait_health "$URL2" "$PID2" "$LOG2" || exit 1

r4=$(curl -s -w '\n%{http_code}' "$URL2/v1/chat/completions" -H 'content-type: application/json' \
    -d '{"model":"fake","messages":[{"role":"user","content":"eos"}],"max_tokens":32,"temperature":0}')
code4=$(echo "$r4" | tail -n1)
body4=$(echo "$r4" | sed '$d')
check "$([ "$code4" = 200 ] && [ "$(echo "$body4" | j 'd["usage"]["completion_tokens"]')" = 1 ] && [ "$(echo "$body4" | j 'd["choices"][0]["finish_reason"]')" = stop ] && echo 0 || echo 1)" \
    "EOS 1-token BADM 0 -> 200 (code=$code4): $body4"

# --- Server 3: CANCEL -> BSTOP + VRAM busy check ---
PORT3=$((PORT + 2))
URL3="http://127.0.0.1:$PORT3"
LOG3="$TMP/s3.log"
GLOG3="$TMP/s3.gen.log"
FAKE_BATCH_SLOTS=2 FAKE_N_TOKENS=200 FAKE_TOKEN_ID=9707 FAKE_DELAY_MS=30 FAKE_GEN_LOG="$GLOG3" \
    "$BIN" --engine "$HERE/fake-engine.py" -m "$MODEL" --host 127.0.0.1 --port "$PORT3" \
    --alias fake --vram-wait-s 1 -- --max-context 4096 > "$LOG3" 2>&1 &
PID3=$!; PIDS+=("$PID3")
wait_health "$URL3" "$PID3" "$LOG3" || exit 1

# Start slow stream on slot 0 and disconnect after 0.3s
curl -s -N --max-time 0.3 "$URL3/v1/chat/completions" -H 'content-type: application/json' \
    -d '{"model":"fake","stream":true,"messages":[{"role":"user","content":"slow"}],"max_tokens":200}' > /dev/null 2>&1 &
PSLOW=$!
# While slot 0 is active in batch decode, POST /v1/vram must NOT resize immediately (wait 1s -> 409 model_busy)
sleep 0.1
vcode=$(curl -s -o "$TMP/v3.json" -w '%{http_code}' -X POST "$URL3/v1/vram" -H 'content-type: application/json' \
    -d '{"reserve_mib":2048}')
# Note: stream disconnects at 0.3s, so VRAM may return 409 or wait until cancel frees slot and succeed (200);
# verify we test busy VRAM deterministically against a longer stream below.
wait "$PSLOW" 2>/dev/null || true
sleep 0.3
check "$(grep -q '^BSTOP ' "$GLOG3" && echo 0 || echo 1)" \
    "CANCEL sent BSTOP (log: $(tr '\n' ' ' < "$GLOG3"))"
check "$(! grep -q '^STOP$' "$GLOG3" && echo 0 || echo 1)" \
    "CANCEL did not send bare STOP"

# Peer request after cancel + concurrent CANCEL while peer runs
R5PEER="$TMP/r5peer.json"
curl -s -N --max-time 0.3 "$URL3/v1/chat/completions" -H 'content-type: application/json' \
    -d '{"model":"fake","stream":true,"messages":[{"role":"user","content":"cancelme"}],"max_tokens":200}' > /dev/null 2>&1 &
PC=$!
sleep 0.08
curl -s -w '\n%{http_code}' "$URL3/v1/chat/completions" -H 'content-type: application/json' \
    -d '{"model":"fake","messages":[{"role":"user","content":"peer"}],"max_tokens":5,"temperature":0}' > "$R5PEER" &
PP=$!
wait "$PC" 2>/dev/null || true
wait "$PP"
cp=$(tail -n1 "$R5PEER"); bp=$(sed '$d' "$R5PEER")
check "$([ "$cp" = 200 ] && [ "$(echo "$bp" | j 'd["usage"]["completion_tokens"]')" = 5 ] && [ "$(echo "$bp" | j 'd["choices"][0]["finish_reason"]')" = length ] && echo 0 || echo 1)" \
    "peer request completed during sibling cancel (code=$cp): $bp"
check "$(grep -q '^BSTOP 1$' "$GLOG3" && ! grep -q '^STOP$' "$GLOG3" && echo 0 || echo 1)" \
    "on_token limit on batch slot 1 sent BSTOP 1 (not STOP)"

# Deterministic VRAM 409 check while a batch slot stays active > vram-wait-s (1s)
curl -s -N --max-time 2.0 "$URL3/v1/chat/completions" -H 'content-type: application/json' \
    -d '{"model":"fake","stream":true,"messages":[{"role":"user","content":"hold"}],"max_tokens":200}' > /dev/null 2>&1 &
PHOLD=$!
sleep 0.15
bvcode=$(curl -s -o "$TMP/bvram.json" -w '%{http_code}' -X POST "$URL3/v1/vram" -H 'content-type: application/json' \
    -d '{"reserve_mib":2048}')
check "$([ "$bvcode" = 409 ] && grep -q 'model_busy' "$TMP/bvram.json" && echo 0 || echo 1)" \
    "POST /v1/vram returns 409 model_busy while batch slot active (code=$bvcode): $(cat "$TMP/bvram.json")"
wait "$PHOLD" 2>/dev/null || true

# Verify engine never complained about prompt size mismatch on BDONE
check "$(! grep -q 'prompt size mismatch' "$LOG1" "$LOG2" "$LOG3" && echo 0 || echo 1)" \
    "no prompt size mismatch errors across all BGEN servers"

# --- Server 4: BDONE 7-field MTP stats + PP field-5 reused (RESUME omitted) -> /metrics ---
PORT4=$((PORT + 3))
URL4="http://127.0.0.1:$PORT4"
LOG4="$TMP/s4.log"
FAKE_BATCH_SLOTS=2 FAKE_TOKENS=9707,11,1879,0,9707,11,1879 FAKE_DELAY_MS=5 \
    FAKE_BDONE_MTP=6,8,3 FAKE_PP_REUSED=4 FAKE_OMIT_RESUME=1 \
    "$BIN" --engine "$HERE/fake-engine.py" -m "$MODEL" --host 127.0.0.1 --port "$PORT4" \
    --alias fake -- --max-context 4096 > "$LOG4" 2>&1 &
PID4=$!; PIDS+=("$PID4")
wait_health "$URL4" "$PID4" "$LOG4" || exit 1

r4m=$(curl -s -w '\n%{http_code}' "$URL4/v1/chat/completions" -H 'content-type: application/json' \
    -d '{"model":"fake","messages":[{"role":"user","content":"hello world test prompt"}],"max_tokens":32,"temperature":0}')
code4m=$(echo "$r4m" | tail -n1)
check "$([ "$code4m" = 200 ] && echo 0 || echo 1)" "server4 BGEN MTP request returned 200 (code=$code4m)"

metrics4=$(curl -s "$URL4/metrics")
metric_val() {
    local name=$1
    echo "$metrics4" | awk -v k="llamacpp:${name}" '$1 == k {print int($2)}'
}
prompt_n4=$(echo "$r4m" | sed '$d' | j 'd["usage"]["prompt_tokens"]')
m_prompt=$(metric_val prompt_tokens_total)
m_draft_tok=$(metric_val spec_decode_num_draft_tokens_total)
m_draft_acc=$(metric_val spec_decode_num_accepted_tokens_total)
m_draft_steps=$(metric_val spec_decode_num_drafts_total)
m_decode=$(metric_val n_decode_total)
m_pred=$(metric_val tokens_predicted_total)
check "$([ "$m_draft_tok" = 8 ] && [ "$m_draft_acc" = 6 ] && [ "$m_draft_steps" = 3 ] && echo 0 || echo 1)" \
    "/metrics spec_decode totals match BDONE (tok=$m_draft_tok acc=$m_draft_acc steps=$m_draft_steps)"
check "$([ "$m_decode" = 3 ] && [ "$m_pred" = 7 ] && echo 0 || echo 1)" \
    "/metrics n_decode_total=3 verify steps != tokens_predicted_total=7 (decode=$m_decode pred=$m_pred)"
expected_fresh=$((prompt_n4 - 4))
check "$([ "$m_prompt" = "$expected_fresh" ] && echo 0 || echo 1)" \
    "/metrics prompt_tokens_total excludes PP field-5 reused=4 (got=$m_prompt expect=$expected_fresh total=$prompt_n4)"

# --- Server 5: Live /slots mid-prefill/decode/idle + /metrics kv_cache_usage_ratio denominator (n_ctx * capacity) ---
PORT5=$((PORT + 4))
URL5="http://127.0.0.1:$PORT5"
LOG5="$TMP/s5.log"
FAKE_CONTEXT=1024 FAKE_BATCH_SLOTS=2 FAKE_TOKENS=9707,11,1879,0,9707,11 FAKE_PP_REUSED=2 FAKE_PP_MID_DELAY_MS=800 FAKE_DELAY_MS=250 \
    "$BIN" --engine "$HERE/fake-engine.py" -m "$MODEL" --host 127.0.0.1 --port "$PORT5" \
    --alias fake -- --max-context 1024 > "$LOG5" 2>&1 &
PID5=$!; PIDS+=("$PID5")
wait_health "$URL5" "$PID5" "$LOG5" || exit 1

R5KV="$TMP/r5kv.json"
curl -s -w '\n%{http_code}' "$URL5/v1/chat/completions" -H 'content-type: application/json' \
    -d '{"model":"fake","messages":[{"role":"user","content":"one two three four five six seven eight nine ten eleven twelve"}],"max_tokens":32,"temperature":0}' > "$R5KV" &
PKV=$!

# Mid-prefill snapshot (after RESUME + mid PP, while sleeping 800ms before final PP)
sleep 0.25
slots_pp=$(curl -s "$URL5/slots")
metrics_pp=$(curl -s "$URL5/metrics")
check "$(python3 - "$slots_pp" "$metrics_pp" <<'PY'
import json, re, sys
slots = json.loads(sys.argv[1])
metrics = sys.argv[2]
m = re.search(r'^llamacpp:kv_cache_usage_ratio\s+([0-9.]+)\s*$', metrics, re.M)
assert m and len(slots) == 2
s0 = slots[0]
ratio = float(m.group(1))
pt = s0["n_prompt_tokens"]
pd = s0["prefill_done"]
npp = s0["n_prompt_tokens_processed"]
ctx = s0["ctx_used"]
gen = s0["n_generated_tokens"]
assert s0["is_processing"] is True, s0
assert pt >= 4, s0
assert gen == 0, s0
assert pd == npp, s0
assert 2 <= pd < pt, s0
assert ctx == pt, s0
expected = pt / (1024.0 * 2.0)
wrong_single = pt / 1024.0
assert abs(ratio - expected) < 1e-5 and abs(ratio - wrong_single) > 1e-4, (ratio, expected, wrong_single)
PY
echo $?)" "mid-prefill /slots + /metrics denom=n_ctx*capacity (slots=$slots_pp)"

# Decode snapshot (prefill finished ~0.8s; 6 tokens * 250ms = 1.5s decode)
sleep 0.85
slots_dec=$(curl -s "$URL5/slots")
metrics_dec=$(curl -s "$URL5/metrics")
check "$(python3 - "$slots_dec" "$metrics_dec" <<'PY'
import json, re, sys
slots = json.loads(sys.argv[1])
metrics = sys.argv[2]
m = re.search(r'^llamacpp:kv_cache_usage_ratio\s+([0-9.]+)\s*$', metrics, re.M)
assert m and len(slots) == 2
s0 = slots[0]
ratio = float(m.group(1))
pt = s0["n_prompt_tokens"]
pd = s0["prefill_done"]
npp = s0["n_prompt_tokens_processed"]
ctx = s0["ctx_used"]
gen = s0["n_generated_tokens"]
assert s0["is_processing"] is True, s0
assert pt >= 4 and gen >= 1, s0
assert pd == pt and npp == pt, s0
assert ctx == pt + gen, s0
expected = ctx / (1024.0 * 2.0)
assert abs(ratio - expected) < 1e-5, (ratio, expected)
PY
echo $?)" "decode /slots + /metrics denom=n_ctx*capacity (slots=$slots_dec)"

wait "$PKV"
code5=$(tail -n1 "$R5KV")
check "$([ "$code5" = 200 ] && echo 0 || echo 1)" "server5 KV lifecycle request returned 200 (code=$code5)"

# Idle snapshot after completion: all slot prompt/prefill/ctx counters reset to 0, kv_ratio == 0.0
slots_idle=$(curl -s "$URL5/slots")
metrics_idle=$(curl -s "$URL5/metrics")
check "$(python3 - "$slots_idle" "$metrics_idle" <<'PY'
import json, re, sys
slots = json.loads(sys.argv[1])
metrics = sys.argv[2]
m = re.search(r'^llamacpp:kv_cache_usage_ratio\s+([0-9.]+)\s*$', metrics, re.M)
assert m and len(slots) == 2
for s in slots:
    assert s["is_processing"] is False, s
    assert s["n_prompt_tokens"] == 0, s
    assert s["n_prompt_tokens_processed"] == 0, s
    assert s["prefill_done"] == 0, s
    assert s["ctx_used"] == 0, s
    assert s["n_generated_tokens"] == 0, s
assert float(m.group(1)) == 0.0, m.group(1)
PY
echo $?)" "idle /slots reset to 0 and /metrics kv_cache_usage_ratio == 0.0"

if [ "$fail" != 0 ]; then
    echo "bgen_multislot_e2e.sh: FAILED"
    echo "--- s1.log tail ---"; tail -n 30 "$LOG1"
    echo "--- s2.log tail ---"; tail -n 20 "$LOG2"
    echo "--- s3.log tail ---"; tail -n 30 "$LOG3"
    echo "--- s4.log tail ---"; tail -n 30 "$LOG4"
    echo "--- s5.log tail ---"; tail -n 30 "$LOG5"
    exit 1
fi
echo "bgen_multislot_e2e.sh: PASS"
