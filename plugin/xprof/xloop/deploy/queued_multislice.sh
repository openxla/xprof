#!/bin/bash
# Copyright 2026 The XProf Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
#
# Creates a multi-slice Cloud TPU environment with queued resources, runs one
# XLoop item file on every host of every slice, and deletes the environment.
#
# The TPU runtime gives each host the multi-slice settings, so `xloop run
# --multihost` needs no addresses. An item for it declares `dcn_size` on the
# mesh axis that spans the slices. Install the engine on every host first, as
# the README "Install" section says. Set NODE_COUNT for more than 2 slices, and
# XLOOP_BIN if `xloop` is not on the PATH of the hosts.

set -euo pipefail

readonly NODE_COUNT="${NODE_COUNT:-2}"
readonly XLOOP_BIN="${XLOOP_BIN:-xloop}"
readonly REMOTE_ITEM_STEM="xloop_items"
readonly REMOTE_TOKEN_FILE="xloop_token.env"

# Single-quotes each argument, so that any POSIX login shell reads it back.
posix_quote() {
  local arg
  for arg in "$@"; do
    printf "'%s' " "${arg//\'/\'\\\'\'}"
  done
}

# Prints the name of the item file on the hosts. It keeps the extension of
# the local file, because the engine picks the item loader by the extension.
# A name without a plain extension gets .json, the default loader.
remote_item_name() {
  local base="${1##*/}"
  local extension="${base##*.}"
  if [[ "${base#.}" != *.* || ! "${extension}" =~ ^[A-Za-z0-9]+$ ]]; then
    extension="json"
  fi
  printf '%s.%s' "${REMOTE_ITEM_STEM}" "${extension}"
}

usage() {
  cat >&2 <<'EOF'
Usage:
  queued_multislice.sh create QR_ID ZONE ACCELERATOR_TYPE RUNTIME_VERSION \
    [GCLOUD_FLAG...]
  queued_multislice.sh run QR_ID ZONE ITEM_PATH OUTPUT_URI [XLOOP_FLAG...]
  queued_multislice.sh delete QR_ID ZONE
Example (2 slices of v6e-4):
  queued_multislice.sh create my-qr us-east1-d v6e-4 v2-alpha-tpuv6e --spot
  queued_multislice.sh run my-qr us-east1-d items.json gs://my-bucket/run1
  queued_multislice.sh delete my-qr us-east1-d
EOF
  exit 2
}

create() {
  local qr_id="$1" zone="$2" accelerator_type="$3" runtime_version="$4"
  shift 4
  gcloud compute tpus queued-resources create "${qr_id}" --zone="${zone}" \
    --accelerator-type="${accelerator_type}" \
    --runtime-version="${runtime_version}" \
    --node-count="${NODE_COUNT}" --node-prefix="${qr_id}" "$@"
  echo "Wait until 'gcloud compute tpus queued-resources describe ${qr_id}" \
    "--zone=${zone}' shows the state ACTIVE."
}

run() {
  local qr_id="$1" zone="$2" item_path="$3" output_uri="$4"
  shift 4
  local remote_item_path
  remote_item_path="$(remote_item_name "${item_path}")"
  readonly remote_item_path
  gcloud compute tpus queued-resources scp "${item_path}" \
    "${qr_id}:${remote_item_path}" --zone="${zone}" --node=all --worker=all
  # Every host gets the same new secret for the rendezvous service, unless
  # XLOOP_MULTIHOST_TOKEN is set here. See the README "Multi-host" section.
  local token="${XLOOP_MULTIHOST_TOKEN:-}"
  if [[ -z "${token}" ]]; then
    token="$(od -An -N32 -tx1 /dev/urandom | tr -d ' \n')"
  fi
  # The secret goes to the hosts in a file that only the user can read, not on
  # a command line, where `ps` would show it. `scp -p` keeps the 0600 mode of
  # the local file on each host, also for a file that is already there. The
  # remote command reads the file and deletes it before it starts the engine.
  local token_file
  token_file="$(mktemp)"
  # Expand the path now, quoted: the variable is local, and `TMPDIR` may hold
  # any character.
  # shellcheck disable=SC2064
  trap "$(posix_quote rm -f -- "${token_file}")" EXIT
  printf 'XLOOP_MULTIHOST_TOKEN=%s\nexport XLOOP_MULTIHOST_TOKEN\n' \
    "$(posix_quote "${token}")" > "${token_file}"
  # Remove a file left by an earlier run first: `scp -p` sets the mode of the
  # new file, and no other user can then read the old content.
  gcloud compute tpus queued-resources ssh "${qr_id}" --zone="${zone}" \
    --node=all --worker=all --batch-size=all \
    --command="$(posix_quote rm -f -- "${REMOTE_TOKEN_FILE}")"
  gcloud compute tpus queued-resources scp "${token_file}" \
    "${qr_id}:${REMOTE_TOKEN_FILE}" --zone="${zone}" --node=all --worker=all \
    --scp-flag=-p

  # Each run writes to a new private directory on every host, so that no
  # other user of a host can create it first or read it.
  local remote_command
  remote_command="umask 077 && \
d=\"\$(mktemp -d \"\${TMPDIR:-/tmp}/xloop_run.XXXXXX\")\" && \
. ./${REMOTE_TOKEN_FILE} && $(posix_quote rm -f -- "${REMOTE_TOKEN_FILE}")&& \
exec $(posix_quote "${XLOOP_BIN}" run "${remote_item_path}")\"\$d\" \
$(posix_quote --multihost "--output_uri=${output_uri}" "$@")"

  # All hosts get the command at once: none finishes before all have started.
  gcloud compute tpus queued-resources ssh "${qr_id}" --zone="${zone}" \
    --node=all --worker=all --batch-size=all --command="${remote_command}"
}

delete() {
  local qr_id="$1" zone="$2"
  gcloud compute tpus queued-resources delete "${qr_id}" --zone="${zone}" \
    --force --quiet
}

main() {
  local subcommand="${1:-}"
  shift "$(( $# > 0 ))"
  case "${subcommand}" in
    create) (( $# >= 4 )) || usage; create "$@" ;;
    run) (( $# >= 4 )) || usage; run "$@" ;;
    delete) (( $# == 2 )) || usage; delete "$@" ;;
    *) usage ;;
  esac
}

main "$@"
