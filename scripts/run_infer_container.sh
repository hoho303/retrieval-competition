#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

IMAGE_NAME="${IMAGE_NAME:-retrieval-competition:latest}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/output}"
ENV_FILE="${ENV_FILE:-${PROJECT_ROOT}/.env}"
BUILD="${BUILD:-1}"
CONTAINER_RESULTS_DIR="/app/results"

docker_path() {
  if command -v cygpath >/dev/null 2>&1; then
    cygpath -am "$1"
  else
    printf '%s\n' "$1"
  fi
}

mkdir -p "${OUTPUT_DIR}"

DOCKER_PROJECT_ROOT="$(docker_path "${PROJECT_ROOT}")"
DOCKER_OUTPUT_DIR="$(docker_path "${OUTPUT_DIR}")"
DOCKER_ENV_FILE="$(docker_path "${ENV_FILE}")"

if [[ "${BUILD}" != "0" ]]; then
  MSYS_NO_PATHCONV=1 docker build -t "${IMAGE_NAME}" "${DOCKER_PROJECT_ROOT}"
fi

docker_args=(
  --rm
  --volume "${DOCKER_OUTPUT_DIR}:${CONTAINER_RESULTS_DIR}"
)

if [[ -f "${ENV_FILE}" ]]; then
  docker_args+=(--env-file "${DOCKER_ENV_FILE}")
else
  echo "Warning: env file not found at ${ENV_FILE}. The container may fail if required variables are missing." >&2
fi

MSYS_NO_PATHCONV=1 docker run "${docker_args[@]}" "${IMAGE_NAME}"

echo "Output directory: ${OUTPUT_DIR}"
