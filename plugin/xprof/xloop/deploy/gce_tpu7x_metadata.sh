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
# Adds the TPU metadata that a plain Compute Engine TPU7x VM can lack, then
# resets the VM so that the TPU runtime starts.
#
# Use it when `xloop doctor` on the VM reports that the `accelerator-type` or
# `tpu-env` metadata is missing. Without them the TPU runtime does not start,
# and environment variables alone do not replace them. The shapes:
#   1t  tpu7x-standard-1t: 1 chip, accelerator type tpu7x-2, topology 1x1x1
#   4t  tpu7x-standard-4t: 4 chips, accelerator type tpu7x-8, topology 2x2x1
# The script is for a single-host VM. Run it from a workstation with gcloud,
# with the VM's project as the active project.

set -euo pipefail

usage() {
  echo "Usage: gce_tpu7x_metadata.sh INSTANCE ZONE {1t|4t}" >&2
  exit 2
}

main() {
  (( $# == 3 )) || usage
  local instance="$1" zone="$2" shape="$3"
  local accelerator_type topology chips_per_host_bounds
  case "${shape}" in
    1t)
      accelerator_type="tpu7x-2"
      topology="1x1x1"
      chips_per_host_bounds="1,1,1"
      ;;
    4t)
      accelerator_type="tpu7x-8"
      topology="2x2x1"
      chips_per_host_bounds="2,2,1"
      ;;
    *)
      usage
      ;;
  esac

  local project internal_ip work_dir
  project="$(gcloud config get-value project)"
  internal_ip="$(gcloud compute instances describe "${instance}" \
    --zone="${zone}" --format='get(networkInterfaces[0].networkIP)')"
  # gcloud can print nothing and still exit 0, for example with no active
  # project. Stop before any change to the VM.
  if [[ -z "${project}" || -z "${internal_ip}" ]]; then
    echo "Error: no project ('${project}') or internal IP ('${internal_ip}')" \
      "of ${instance}. Check the instance, the zone and the active project." >&2
    exit 1
  fi
  work_dir="$(mktemp -d)"
  # Expanded now: `work_dir` is local and out of scope when the trap runs.
  trap "rm -rf -- $(printf '%q' "${work_dir}")" EXIT

  printf 'unknown:unknown:%s' "${internal_ip}" > "${work_dir}/endpoints.txt"
  cat > "${work_dir}/tpu_env.yaml" <<EOF
TPU_ACCELERATOR_TYPE: ''
TPU_PROCESS_ADDRESSES: ''
TPU_WORKER_ID: ''
NODE_ID: 'nodeid'
CONSUMER_PROJECT_ID: '${project}'
ZONE: '${zone}'
TOPOLOGY: '${topology}'
WRAP: 'false,false,false'
ALT: 'false'
CHIPS_PER_HOST_BOUNDS: '${chips_per_host_bounds}'
HOST_BOUNDS: '1,1,1'
TPU_RUNTIME_METRICS_PORTS: '8431,8432,8433,8434,8435,8436,8437,8438'
ENABLE_ICI_RESILIENCY: 'false'
ENABLE_IMPROVED_REROUTE_ALLREDUCE_STRATEGY: 'false'
INJECT_SLICE_BUILDER_FAULT: 'false'
EOF

  gcloud compute instances add-metadata "${instance}" --zone="${zone}" \
    --metadata="accelerator-type=${accelerator_type},agent-worker-number=0" \
    --metadata-from-file="worker-network-endpoints=${work_dir}/endpoints.txt,tpu-env=${work_dir}/tpu_env.yaml"
  gcloud compute instances reset "${instance}" --zone="${zone}"
  echo "Reset ${instance}. After it boots, run 'xloop doctor' on the VM."
}

main "$@"
