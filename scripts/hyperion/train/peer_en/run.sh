#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/../xsdpo.sh" --peer peer_en "${1:-submit}"
