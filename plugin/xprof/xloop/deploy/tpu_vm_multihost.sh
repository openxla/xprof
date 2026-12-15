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
# Runs one XLoop item file on every host of a multi-host Cloud TPU VM slice.
#
# Every host gets a copy of the item file and runs the same
# `xloop run --multihost` command at the same time. On a Cloud TPU VM the TPU
# runtime gives each host its worker ID and the host list, so JAX finds the
# other hosts with no addresses. Each host writes its traces under OUTPUT_URI
# (a gs:// prefix, or a directory that every host mounts), and host 0 writes
# the merged result there.
#
# Install the engine on every host first, as the README "Install" section
# says, with `gcloud compute tpus tpu-vm ssh TPU_NAME --worker=all`.
# Commands that target several workers need your key in the SSH agent:
#   ssh-add ~/.ssh/google_compute_engine
# Set XLOOP_BIN if `xloop` is not on the PATH of the hosts, for example in a
# virtual environment.

set -euo pipefail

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
Usage: tpu_vm_multihost.sh TPU_NAME ZONE ITEM_PATH OUTPUT_URI [XLOOP_FLAG...]
Example:
  tpu_vm_multihost.sh my-v6e-16 us-east1-d items.json gs://my-bucket/run1 \
    --num_executions=20
EOF
  exit 2
}

main() {
  if (( $# < 4 )); then
    usage
  fi
  local tpu_name="$1" zone="$2" item_path="$3" output_uri="$4"
  shift 4
  local remote_item_path
  remote_item_path="$(remote_item_name "${item_path}")"
  readonly remote_item_path

  gcloud compute tpus tpu-vm scp "${item_path}" \
    "${tpu_name}:${remote_item_path}" --zone="${zone}" --worker=all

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
  gcloud compute tpus tpu-vm ssh "${tpu_name}" --zone="${zone}" --worker=all \
    --command="$(posix_quote rm -f -- "${REMOTE_TOKEN_FILE}")"
  gcloud compute tpus tpu-vm scp "${token_file}" \
    "${tpu_name}:${REMOTE_TOKEN_FILE}" --zone="${zone}" --worker=all \
    --scp-flag=-p

  # Each run writes to a new private directory on every host, so that no
  # other user of a host can create it first or read it.
  local remote_command
  remote_command="umask 077 && \
d=\"\$(mktemp -d \"\${TMPDIR:-/tmp}/xloop_run.XXXXXX\")\" && \
. ./${REMOTE_TOKEN_FILE} && $(posix_quote rm -f -- "${REMOTE_TOKEN_FILE}")&& \
exec $(posix_quote "${XLOOP_BIN}" run "${remote_item_path}")\"\$d\" \
$(posix_quote --multihost "--output_uri=${output_uri}" "$@")"

  # `--worker=all` starts the command on every host at the same time.
  gcloud compute tpus tpu-vm ssh "${tpu_name}" --zone="${zone}" --worker=all \
    --command="${remote_command}"
}

main "$@"
