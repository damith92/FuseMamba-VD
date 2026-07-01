#!/usr/bin/env bash
set -euo pipefail

# Install the OpenGVLab VideoMamba forks of causal-conv1d and mamba-ssm.
# The standard PyPI mamba-ssm package is not sufficient because VideoMamba
# requires the bidirectional `bimamba` argument in mamba_ssm.modules.Mamba.

REPO_URL=${VIDEOMAMBA_REPO:-https://github.com/OpenGVLab/VideoMamba.git}
REF=${VIDEOMAMBA_REF:-main}
THIRD_PARTY_DIR=${VIDEOMAMBA_DIR:-third_party/VideoMamba}
PYTHON_BIN=${PYTHON:-python}

mkdir -p "$(dirname "${THIRD_PARTY_DIR}")"

if [ ! -d "${THIRD_PARTY_DIR}/.git" ]; then
  echo "Cloning ${REPO_URL} into ${THIRD_PARTY_DIR} ..."
  git clone --depth 1 "${REPO_URL}" "${THIRD_PARTY_DIR}"
else
  echo "Using existing ${THIRD_PARTY_DIR}; fetching latest metadata ..."
  git -C "${THIRD_PARTY_DIR}" fetch --depth 1 origin "${REF}" || true
fi

if [ "${REF}" != "main" ]; then
  echo "Checking out VideoMamba ref: ${REF}"
  git -C "${THIRD_PARTY_DIR}" checkout "${REF}" || git -C "${THIRD_PARTY_DIR}" checkout FETCH_HEAD
fi

if [ ! -d "${THIRD_PARTY_DIR}/causal-conv1d" ] || [ ! -d "${THIRD_PARTY_DIR}/mamba" ]; then
  echo "ERROR: ${THIRD_PARTY_DIR} does not contain both causal-conv1d/ and mamba/." >&2
  echo "Check that VIDEOMAMBA_REPO points to https://github.com/OpenGVLab/VideoMamba.git." >&2
  exit 1
fi

"${PYTHON_BIN}" -m pip install --upgrade pip setuptools wheel packaging ninja

# Remove the public PyPI package if it was installed earlier; otherwise it can
# shadow the VideoMamba fork in editable installs on some environments.
"${PYTHON_BIN}" -m pip uninstall -y mamba-ssm causal-conv1d || true

"${PYTHON_BIN}" -m pip install --no-build-isolation -e "${THIRD_PARTY_DIR}/causal-conv1d"
"${PYTHON_BIN}" -m pip install --no-build-isolation -e "${THIRD_PARTY_DIR}/mamba"

"${PYTHON_BIN}" - <<'PY'
import inspect
from mamba_ssm.modules.mamba_simple import Mamba
params = inspect.signature(Mamba.__init__).parameters
if "bimamba" not in params:
    raise SystemExit(
        "Installed mamba_ssm does not expose Mamba(..., bimamba=...). "
        "Re-run scripts/install_videomamba_mamba.sh in a clean environment."
    )
print("OK: OpenGVLab VideoMamba mamba fork detected; bimamba is available.")
PY
