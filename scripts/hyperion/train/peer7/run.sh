#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/../xsdpo.sh" --peer peer7 "${1:-submit}"
