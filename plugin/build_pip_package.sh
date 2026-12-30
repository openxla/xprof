#!/bin/bash
# Copyright 2019 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the 'License');
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an 'AS IS' BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set -x
set -e
copy="cp"

OUTPUT_DIR="${XPROF_OUTPUT_DIR:-/tmp/profile-pip}"
POSITIONAL_ARGS=()

while [[ $# -gt 0 ]]; do
  case $1 in
    -o|--output)
      OUTPUT_DIR="$2"
      shift
      shift
      ;;
    -*|--*)
      echo "Unknown option $1"
      exit 1
      ;;
    *)
      POSITIONAL_ARGS+=("$1")
      shift
      ;;
  esac
done

if [ -z "${RUNFILES}" ]; then
  if [[ "$(uname)" == "MSYS_NT"* ]]; then
    build_workspace="$(cygpath "$BUILD_WORKSPACE_DIRECTORY")"
    runfiles_dir="${build_workspace}/bazel-out/x64_windows-fastbuild/"
    RUNFILES="$(CDPATH= cd -- "$0.exe.runfiles" && pwd)"

    dest="/c$OUTPUT_DIR"
    PLUGIN_RUNFILE_DIR="${RUNFILES}/org_xprof/plugin"
    FRONTEND_RUNFILE_DIR="${RUNFILES}/org_xprof/frontend"
  else
    RUNFILES="$(CDPATH= cd -- "$0.runfiles" && pwd)"
    build_workspace="$BUILD_WORKSPACE_DIRECTORY"
    dest="$OUTPUT_DIR"
    PLUGIN_RUNFILE_DIR="${RUNFILES}/org_xprof/plugin"
    FRONTEND_RUNFILE_DIR="${RUNFILES}/org_xprof/frontend"
  fi
fi

if [ "$(uname)" = "Darwin" ]; then
  copy="gcp"
fi


ROOT_RUNFILE_DIR="${RUNFILES}/org_xprof/"

mkdir -p "$dest"
cd "$dest"

# Copy root README for pip package
cp -L "$ROOT_RUNFILE_DIR/README.md" README.md

# Copy requirements.in and MANIFEST.in for pip package
cp -L "$ROOT_RUNFILE_DIR/requirements.in" "$dest/requirements.in"
if [ -f "$PLUGIN_RUNFILE_DIR/MANIFEST.in" ]; then
  cp -L "$PLUGIN_RUNFILE_DIR/MANIFEST.in" "$dest/MANIFEST.in"
fi

# Copy plugin python files.
cd ${PLUGIN_RUNFILE_DIR}
find . -name '*.py' -exec ${copy} --parents -Lrpv {} $dest \;
cd $dest
chmod -R 755 "$dest"
cp -fL ${build_workspace}/bazel-bin/plugin/xprof/protobuf/*_pb2.py \
  xprof/protobuf/ || echo "Files already exist"
chmod -R 755 "$dest"

find xprof/protobuf -name \*.py -exec sed -i.bak -e '
    s/^from plugin.xprof/from xprof/
    /from google.protobuf import runtime_version/d
    /_runtime_version.ValidateProtobufRuntimeVersion(/,/^[[:space:]]*)/d
  ' {} +

find . -name "*.bak" -exec rm -f {} \;

# Copy the HLO FileDescriptorSet loaded by the CLI's OSS hlo_tools.
cp -L "${PLUGIN_RUNFILE_DIR}/xprof/cli/internal/oss/hlo_descriptor_set.pb" \
  xprof/cli/internal/oss/
# Copy the XSpace FileDescriptorSet loaded by the CLI's xplane_proto.
cp -L "${PLUGIN_RUNFILE_DIR}/xprof/cli/internal/oss/xplane_descriptor_set.pb" \
  xprof/cli/internal/oss/

cp -L ${build_workspace}/bazel-bin/xprof/pywrap/profiler_plugin_c_api.so \
  xprof/convert/
cp -L ${ROOT_RUNFILE_DIR}/xprof/pywrap/_pywrap_profiler_plugin.py \
  xprof/convert/

mkdir -p xprof/convert/events_db/python
touch xprof/convert/events_db/__init__.py
touch xprof/convert/events_db/python/__init__.py
cp -L ${build_workspace}/bazel-bin/xprof/convert/events_db/python/libpywrap_events_db_c_api.so \
  xprof/convert/events_db/python/
cp -L ${ROOT_RUNFILE_DIR}/xprof/convert/events_db/python/pywrap_events_db_c_api.py \
  xprof/convert/events_db/python/

if [[ "$(uname)" == *MSYS_NT* ]]; then
  mv xprof/convert/profiler_plugin_c_api.so \
    xprof/convert/profiler_plugin_c_api.pyd
  mv xprof/convert/events_db/python/libpywrap_events_db_c_api.so \
    xprof/convert/events_db/python/libpywrap_events_db_c_api.pyd
fi

# Copy static files.
cd xprof
mkdir -p utils
cp -L "${ROOT_RUNFILE_DIR}/xprof/utils/tpu_counter_ids_v7x.h" utils/
cp -L "${ROOT_RUNFILE_DIR}/xprof/utils/tpu_counter_ids_v6e.h" utils/

# Copy skill files.
if [ -d "${ROOT_RUNFILE_DIR}/skills" ]; then
  mkdir -p skills
  touch skills/__init__.py
  cp -LR "${ROOT_RUNFILE_DIR}/skills/xprof" skills/
  if [ -d "${ROOT_RUNFILE_DIR}/skills/xparity" ]; then
    cp -LR "${ROOT_RUNFILE_DIR}/skills/xparity" skills/
  fi
fi

# Copy the XLoop calibration items. The wheel ships them so that `xloop run`
# can run them from an installed package. calibration_test.py is not shipped.
mkdir -p xloop/testdata
cp -L "${PLUGIN_RUNFILE_DIR}"/xprof/xloop/testdata/*.json \
  "${PLUGIN_RUNFILE_DIR}"/xprof/xloop/testdata/*.jsonl xloop/testdata/
mkdir -p xloop/testdata/kineto
cp -L "${PLUGIN_RUNFILE_DIR}"/xprof/xloop/testdata/kineto/*.json \
  xloop/testdata/kineto/

# Copy the default XLoop scoring policy. scoring_lib reads it as package data.
mkdir -p xloop/scoring
cp -L "${PLUGIN_RUNFILE_DIR}"/xprof/xloop/scoring/default_policy.textproto \
  xloop/scoring/
# The scoring tests read these fixtures from the installed package.
mkdir -p xloop/scoring/testdata
cp -L "${PLUGIN_RUNFILE_DIR}"/xprof/xloop/scoring/testdata/*.json \
  xloop/scoring/testdata/

# Copy the XLoop deploy recipes (Dockerfile, cluster manifests, launch
# scripts), without their tests.
xloop_deploy_dir="${PLUGIN_RUNFILE_DIR}/xprof/xloop/deploy"
if [[ -d "${xloop_deploy_dir}" ]]; then
  mkdir -p xloop/deploy
  find -L "${xloop_deploy_dir}" -maxdepth 1 -type f ! -name '*.py' \
    ! -name 'BUILD' -exec cp -L {} xloop/deploy/ \;
fi

mkdir -p static
cd static
cp -L "$PLUGIN_RUNFILE_DIR/xprof/static/index.html" .
cp -L "$PLUGIN_RUNFILE_DIR/xprof/static/index.js" .
cp -L "$PLUGIN_RUNFILE_DIR/xprof/static/materialicons.woff2" .
cp -L "$PLUGIN_RUNFILE_DIR/xprof/static/material_symbols_outlined.woff2" .
cp -L "$PLUGIN_RUNFILE_DIR/trace_viewer/trace_viewer_index.html" .
cp -L "$PLUGIN_RUNFILE_DIR/trace_viewer/trace_viewer_index.js" .
WASM_DIR="$FRONTEND_RUNFILE_DIR/app/components/trace_viewer_v2"
WASM_DIR="$WASM_DIR/trace_viewer_v2_wasm"
cp -L "$WASM_DIR/trace_viewer_v2.js" .
cp -L "$WASM_DIR/trace_viewer_v2.wasm" .
cp -LR "$FRONTEND_RUNFILE_DIR/bundle.js" .
cp -LR "$FRONTEND_RUNFILE_DIR/styles.css" .
cp -LR "$FRONTEND_RUNFILE_DIR/zone.js" .
cp -LR "$FRONTEND_RUNFILE_DIR/runtime.js" .
chmod -R 755 "$dest"
