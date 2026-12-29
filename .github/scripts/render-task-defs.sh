#!/usr/bin/env bash
set -euo pipefail

IMAGE_URI="${IMAGE_URI:?IMAGE_URI is required}"
AWS_REGION="${AWS_REGION:?AWS_REGION is required}"
AWS_ACCOUNT_ID="${AWS_ACCOUNT_ID:?AWS_ACCOUNT_ID is required}"
GROQ_MODEL="${GROQ_MODEL:?GROQ_MODEL is required}"
LANGSMITH_PROJECT="${LANGSMITH_PROJECT:?LANGSMITH_PROJECT is required}"
BACKEND_URL="${BACKEND_URL:?BACKEND_URL is required}"

render() {
  local src="$1"
  local dest="$2"
  sed \
    -e "s|<IMAGE_NAME>|${IMAGE_URI}|g" \
    -e "s|<AWS_REGION>|${AWS_REGION}|g" \
    -e "s|<AWS_ACCOUNT_ID>|${AWS_ACCOUNT_ID}|g" \
    -e "s|<GROQ_MODEL>|${GROQ_MODEL}|g" \
    -e "s|<LANGSMITH_PROJECT>|${LANGSMITH_PROJECT}|g" \
    -e "s|<BACKEND_URL>|${BACKEND_URL}|g" \
    -e "s|<NEON_DB_URL_ARN>|${NEON_DB_URL_ARN}|g" \
    -e "s|<UPSTASH_REDIS_URL_ARN>|${UPSTASH_REDIS_URL_ARN}|g" \
    -e "s|<UPSTASH_REDIS_REST_TOKEN_ARN>|${UPSTASH_REDIS_REST_TOKEN_ARN}|g" \
    -e "s|<QDRANT_URL_ARN>|${QDRANT_URL_ARN}|g" \
    -e "s|<QDRANT_API_KEY_ARN>|${QDRANT_API_KEY_ARN}|g" \
    -e "s|<GROQ_API_KEY_ARN>|${GROQ_API_KEY_ARN}|g" \
    -e "s|<JINA_API_KEY_ARN>|${JINA_API_KEY_ARN}|g" \
    -e "s|<RAG_API_KEY_ARN>|${RAG_API_KEY_ARN}|g" \
    -e "s|<LOGFIRE_TOKEN_ARN>|${LOGFIRE_TOKEN_ARN}|g" \
    -e "s|<LANGSMITH_API_KEY_ARN>|${LANGSMITH_API_KEY_ARN}|g" \
    "$src" > "$dest"

  if grep -E '<[A-Z0-9_]+>' "$dest"; then
    echo "Unresolved placeholders remain in $dest" >&2
    exit 1
  fi
}

render .aws/task-definitions/rag-api.json /tmp/rag-api.json
render .aws/task-definitions/rag-ui.json /tmp/rag-ui.json
echo "Rendered /tmp/rag-api.json and /tmp/rag-ui.json"
