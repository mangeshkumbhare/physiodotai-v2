#!/bin/sh
set -eu

ollama serve &
ollama_pid=$!

cleanup() {
    kill "$ollama_pid" 2>/dev/null || true
    if [ -n "${api_pid:-}" ]; then
        kill "$api_pid" 2>/dev/null || true
    fi
}
trap cleanup INT TERM EXIT

ready=0
attempt=0
while [ "$attempt" -lt 60 ]; do
    if curl -fsS http://127.0.0.1:11434/api/tags >/dev/null; then
        ready=1
        break
    fi
    attempt=$((attempt + 1))
    sleep 1
done

if [ "$ready" -ne 1 ] || ! ollama list | grep -q 'nomic-embed-text'; then
    echo "Ollama or the required Nomic embedding model is unavailable." >&2
    exit 1
fi

expected_digest="${OLLAMA_NOMIC_EMBEDDING_DIGEST:-0a109f422b47e3a30ba2b10eca18548e944e8a23073ee3f3e947efcf3c45e59f}"
actual_digest="$(curl -fsS http://127.0.0.1:11434/api/tags | python -c 'import json,sys; models=json.load(sys.stdin).get("models", []); print(next((model.get("digest", "") for model in models if model.get("name") == "nomic-embed-text:latest"), ""))')"
if [ "$actual_digest" != "$expected_digest" ]; then
    echo "Ollama Nomic model digest is incompatible with the installed knowledge index." >&2
    exit 1
fi

uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-10000}" --workers 1 --timeout-keep-alive 75 &
api_pid=$!
set +e
wait "$api_pid"
status=$?
set -e
exit "$status"
