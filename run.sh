#!/usr/bin/env bash
# Starts the Robot Orchestra dashboard. Safe to run every time: it installs what
# is missing, rebuilds the page if the code changed, then opens it.
#
#   ./run.sh                  start and open the browser
#   ./run.sh --port 9000      use this exact port
#   ./run.sh --no-browser     start without opening a browser
#   ./run.sh --test           run the tests instead
set -euo pipefail

cd "$(dirname "$0")"

port=8840
port_chosen=false
open_browser=true
run_tests=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --port) port="${2:?--port needs a number}"; port_chosen=true; shift 2 ;;
        --no-browser) open_browser=false; shift ;;
        --test) run_tests=true; shift ;;
        -h|--help) sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "Unknown option: $1 (try --help)" >&2; exit 2 ;;
    esac
done

need() {
    command -v "$1" >/dev/null 2>&1 && return
    echo "Missing $1. Install it with: $2" >&2
    exit 1
}
need uv "curl -LsSf https://astral.sh/uv/install.sh | sh"
need npm "brew install node"

echo "Checking Python packages..."
uv sync --quiet

if $run_tests; then
    exec uv run pytest -q
fi

port_busy() { lsof -nP -iTCP:"$1" -sTCP:LISTEN >/dev/null 2>&1; }

if port_busy "$port"; then
    if $port_chosen; then
        echo "Port $port is already in use, by this:" >&2
        lsof -nP -iTCP:"$port" -sTCP:LISTEN >&2
        echo "Close it, or leave out --port to use a free one." >&2
        exit 1
    fi
    # Editors and other tools grab local ports, so step past whatever is there.
    for _ in $(seq 1 20); do
        port=$((port + 1))
        port_busy "$port" || break
    done
    if port_busy "$port"; then
        echo "No free port found near 8840. Choose one with --port." >&2
        exit 1
    fi
fi

if [[ ! -d frontend/node_modules || frontend/package-lock.json -nt frontend/node_modules ]]; then
    echo "Installing dashboard packages..."
    (cd frontend && npm install --silent --no-fund --no-audit)
fi

# Rebuild only when a source file is newer than the built page.
stamp=frontend/dist/index.html
if [[ ! -f "$stamp" ]] || [[ -n "$(find frontend/src frontend/index.html frontend/vite.config.ts -newer "$stamp" -print -quit)" ]]; then
    echo "Building the dashboard..."
    (cd frontend && npm run --silent build)
fi

url="http://127.0.0.1:$port"
if $open_browser; then
    # Open once the server answers, so the first load is not a connection error.
    (
        for _ in $(seq 1 60); do
            if curl -sf -o /dev/null "$url/"; then
                open "$url"
                exit 0
            fi
            sleep 0.5
        done
    ) &
fi

echo "Dashboard: $url  (Ctrl-C to stop)"
exec uv run python -m orchestra.app --port "$port"
