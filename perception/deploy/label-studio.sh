#!/usr/bin/env bash
# Start Label Studio for the labeling projects (scripts/labelstudio.py), on the machine that holds the data only (PDPA).
# All phone-home is off: version check, analytics and Sentry (backend and browser) otherwise call outside servers,
# and those calls stall the app whenever the Wi-Fi hangs.
#   deploy/label-studio.sh                          # then open http://localhost:8080
#   LS_USER=me@x LS_PASS=... LS_TOKEN=... deploy/label-studio.sh   # first start only: creates the admin user + API token
set -euo pipefail
cd "$(dirname "$0")/.."
export LATEST_VERSION_CHECK=false COLLECT_ANALYTICS=false SENTRY_DSN= FRONTEND_SENTRY_DSN=
export LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
export LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="$PWD/data/labelstudio/files"
export LABEL_STUDIO_BASE_DATA_DIR="$PWD/data/labelstudio/db"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate label-studio
args=(start --no-browser --port 8080 --internal-host 127.0.0.1)
if [[ -n "${LS_USER:-}" ]]; then args+=(--username "$LS_USER" --password "$LS_PASS" --user-token "$LS_TOKEN"); fi
exec label-studio "${args[@]}"
