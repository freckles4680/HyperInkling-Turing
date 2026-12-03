#!/bin/bash
# Serve Inkling 2 Mini to the local network from a 22 GB RTX 2080 Ti (Turing), with the
# settings measured on that card. An OpenAI-compatible API: point a front end
# (Open WebUI, Unsloth Studio, any OpenAI client) at  http://<this machine>:<PORT>/v1
#
#   scripts/serve.sh                          # foreground; run it inside tmux to keep it up
#   BIND=127.0.0.1 PORT=9000 API_KEY=secret scripts/serve.sh   # anything below can be set on the command line
#
# This is a thin wrapper: it sets the variables below and runs ./start.sh, which holds the
# full list of knobs with their measurements. Edit the defaults here to keep a change.
#
# Check from another machine (replace the address, and drop the header without a key):
#   curl http://192.168.1.50:8080/v1/models -H "Authorization: Bearer $API_KEY"
#
# Firewall: the port must be open to the LAN.
#   (8081 too for the speed line, see SPEED_PORT below)
#   Fedora/RHEL:   sudo firewall-cmd --add-port=8080/tcp --permanent && sudo firewall-cmd --reload
#   Ubuntu/Debian: sudo ufw allow from 192.168.1.0/24 to any port 8080 proto tcp
#
# Speed: a desktop on the same GPU costs about 2 ms of every decode step, 5-10% of prefill and
# 13k tokens of context (measured 2026-12-03: 21.8 ms a step headless against 24 at 8k). For
# the fastest server stop the display manager first (this closes the graphical session):
#   sudo systemctl isolate multi-user.target      # back: sudo systemctl isolate graphical.target
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# This machine's own settings (BIND, API_KEY, ...), one NAME=value a line without quotes,
# in a file git ignores (.local/). Only for the variables not already set: the command
# line wins, as with every default below.
if [ -f .local/serve.env ]; then
	while IFS='=' read -r key value || [ -n "$key" ]; do
		case "$key" in
		'' | '#'*) continue ;;
		*[!A-Za-z0-9_]* | [0-9]*) # a typo here must not start a server without its key
			echo ".local/serve.env: '$key' is not a variable name (API_KEY, BIND, ...)" >&2
			exit 1 ;;
		esac
		if [ -z "${!key+set}" ]; then export "$key=$value"; fi
	done < .local/serve.env
fi

# --- network ---------------------------------------------------------------------------
# 0.0.0.0 listens on every interface (the LAN). 127.0.0.1 = this machine only. (Not named
# HOST: some shells and login setups already set HOST to the machine's name, which would
# override the value here.)
BIND=${BIND:-0.0.0.0}
export HOST=$BIND
# The port clients connect to. Change it if 8080 is taken (start.sh refuses a busy port).
export PORT=${PORT:-8080}
# A shared secret every client must send ("Authorization: Bearer <key>"; front ends call it
# the API key). Empty = anyone who can reach the port can use the model: fine on a home
# network you trust, not on anything shared. Make one with: openssl rand -hex 16
API_KEY=${API_KEY:-}
# The model name clients ask for. "local" also answers (SERVED_ALIASES in start.sh).
export SERVED_NAME=${SERVED_NAME:-inkling-2-mini}

# --- capacity --------------------------------------------------------------------------
# Requests decoded at the same time. Each slot reserves cache memory, so fewer slots leave
# more context. 2 = one chat plus the side request front ends send (titles, tags). Raise it
# for several users; one request alone is fastest per user.
export MAX_SEQS=${MAX_SEQS:-2}
# Longest request in tokens (prompt + answer): auto = whatever the card holds at boot, so
# it shrinks without a word when a desktop or another program takes some of the card. What
# the card holds at two slots with a desktop on it (2026-11-29):
#   DFlash2, async scheduling off, vision on the GPU    144k  (headless, 2026-12-03: 156,800;
#       196,736 with the vision tower in host RAM, as set here; 227,456 with NBT=1024 too)
#   DFlash2, async scheduling on                        123k
#   DFlash2, async on, NBT=1024                         153k
#   DSpark, async on (SPEC=dspark)                      137k
# What the running server took:
#   curl -s http://127.0.0.1:8080/v1/models | grep -o '"max_model_len":[0-9]*'
# A number here instead of auto caps the length, and the boot fails if it does not fit: the
# way to be told at once when a setting stopped it fitting.
export MAX_LEN=${MAX_LEN:-auto}
# Async scheduling keeps two steps in flight, and each holds its share of the caches: about
# 20k tokens of context. Off costs nothing measurable for one request (24.2 ms a step
# either way, same prefill) and 2-6% of the total with six at once, so it is off here to
# hold the most context with the DFlash2 drafter. ASYNC=1 for the last few percent with many users
# (or NBT=1024 below: 30k more, prefill 13-17% slower).
export ASYNC=${ASYNC:-0}
# Share of the GPU's memory vLLM may use. 0.95 leaves room for a desktop; headless, 0.97
# gives a little more context (not measured on this card: lower it again if the boot runs
# out of memory).
export GPU_UTIL=${GPU_UTIL:-0.95}
# Prefix cache in RAM (/dev/shm), in GiB: a conversation that left the GPU's cache comes
# back without a full prefill. 0 = off, the safe choice with 32 GB of RAM; "auto" sizes it
# from free RAM on machines with more.
export KV_OFFLOAD_GB=${KV_OFFLOAD_GB:-0}
# Images per request, and whether the vision tower's weights live in host RAM (0.6 GB,
# copied in layer by layer for each image): 1 gives 40k tokens more context headless
# (156,800 -> 196,736, 2026-12-03) and costs images only, +27 ms per A4 page on the
# 3090 Ti (not measured on this card). 0 keeps the tower on the GPU.
export IMAGES=${IMAGES:-50}
export HYPERINKLING_VISION_HOST=${HYPERINKLING_VISION_HOST:-1}

# --- speed -----------------------------------------------------------------------------
# Speculative decoding: a small drafter proposes 7 tokens a step and the model keeps the
# ones it would have produced, 2.5 to 5 tokens per step in place of one, same output
# distribution. dflash2 = the DFlash2 drafter (models/Inkling-2-Mini-DFlash2; start.sh says
# how to download it when it is missing): on this card chat 86 -> 131 tok/s, code 146 ->
# 166, 6 requests 229 -> 268 (2026-11-30, means of two runs) against dspark, the checkpoint's own drafter, which holds
# about 14k tokens more context (see MAX_LEN above). "off" = plain decoding (to compare,
# or to debug).
export SPEC=${SPEC:-dflash2}
# Verify lengths the server picks from at each step, from what the text accepts and what a
# step costs on this card. 2,4,7 suits mixed use. Empty = the fixed schedule SPEC_K
# (4 drafts for 1-2 requests): steadier step times, for benchmarks.
export HYPERINKLING_SPEC_ADAPTIVE=${HYPERINKLING_SPEC_ADAPTIVE-2,4,7}
# Drafts copied from the request's own context when the answer repeats it (quoting, code
# edits). Lossless; 0 disables.
export HYPERINKLING_LOOKUP=${HYPERINKLING_LOOKUP-1}
# Prefill chunk in tokens. 2048 is the fastest prefill; 1024 frees about 30k tokens of
# context and prefills 13-17% slower.
export NBT=${NBT:-2048}
# The Turing tensor-core attention kernel (scripts/build-sm75-kernels.sh). start.sh finds
# it at this path by itself; without it the server falls back to a kernel about 4x slower
# at long context, so refuse to start instead.
SM75_LIB=${HYPERINKLING_SM75_LIB-venv/hyperinkling_sm75.so}

# --- answers ---------------------------------------------------------------------------
# How long the model reasons before it answers, for requests that do not say
# (`reasoning_effort`: none, minimal, low, medium, high, xhigh, or 0.0-0.99). The model's
# own default is 0.9; 0.3 answered evals/agentic_bench.py (code, tool calls, multi-turn
# tool use, repository fixes) as well or better with half the tokens, and 0.9 lost answers
# to reasoning that never ended (NOTES.md, "Agentic checks and reasoning effort"). A client
# that sends its own value keeps it. Empty = the model's default.
export REASONING_EFFORT=${REASONING_EFFORT-0.3}

# --- speed shown in the front end ------------------------------------------------------
# scripts/speed_proxy.py adds a line under every streamed chat answer:
#   prefill 8,185 tok in 3.4 s (2,407 tok/s) · decode 512 tok at 84.1 tok/s
# Point the front end at this port instead of PORT to see it (the plain API stays on
# PORT). Empty = do not start it.
SPEED_PORT=${SPEED_PORT-8081}
# The server reports how much of each prompt its prefix cache already held, which the
# line above needs to give a true prefill rate.
export EXTRA_ARGS="${EXTRA_ARGS:-} --enable-prompt-tokens-details"

# --- sanity ----------------------------------------------------------------------------
# The wizard's .env is skipped so that this file is the whole configuration. Set
# ENV_FILE=.env to layer it underneath (values here still win).
export ENV_FILE=${ENV_FILE-}
cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2> /dev/null | head -1 || true)
if [ "$cc" = 7.5 ] && [ -n "$SM75_LIB" ] && [ ! -f "$SM75_LIB" ]; then
	echo "serve: $SM75_LIB is missing: run scripts/build-sm75-kernels.sh" \
		"(or HYPERINKLING_SM75_LIB= to serve on the slow kernel)" >&2
	exit 1
fi
if [ -n "$API_KEY" ]; then export VLLM_API_KEY=$API_KEY; fi
if nvidia-smi --query-compute-apps=name --format=csv,noheader 2> /dev/null | grep -q .; then
	echo "serve: other programs are computing on the GPU (nvidia-smi); the server shares it" >&2
fi
if [ "$BIND" = 0.0.0.0 ]; then
	address=$(hostname -I 2> /dev/null | awk '{print $1}')
	echo "serve: listening on every interface"
else
	address=$BIND
	echo "serve: listening on $BIND only"
fi
echo "serve: http://${address:-<this machine>}:$PORT/v1  model '$SERVED_NAME'" \
	"$([ -n "$API_KEY" ] && echo '(API key required)' || echo '(no API key)')"
local_address=$([ "$BIND" = 0.0.0.0 ] && echo 127.0.0.1 || echo "$BIND")
echo "serve: ready when  curl -sf http://$local_address:$PORT/health  succeeds (a minute or two)"
if [ -n "$SPEED_PORT" ]; then
	echo "serve: with the speed line under each answer: http://${address:-<this machine>}:$SPEED_PORT/v1"
	python3 scripts/speed_proxy.py --bind "$BIND" --port "$SPEED_PORT" \
		--upstream "http://$local_address:$PORT" &
	proxy=$!
	trap 'kill "$proxy" 2> /dev/null || true' EXIT
fi
./start.sh
