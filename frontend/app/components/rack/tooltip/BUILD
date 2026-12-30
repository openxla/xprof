# Copyright 2026 The OpenXLA Authors.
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

load("//defs:defs.bzl", "sass_binary", "xprof_ng_module")

package(default_visibility = ["//frontend:internal"])

licenses(["notice"])

xprof_ng_module(
    name = "tooltip",
    srcs = [
        "index.ts",
        "tooltip.ts",
    ],
    assets = [
        ":tooltip_css",
    ],
    deps = [
        "//:node_modules/@angular/core",
        "@org_xprof//frontend/app/common/angular:angular_cdk_a11y",
        "@org_xprof//frontend/app/common/angular:angular_cdk_overlay",
        "@org_xprof//frontend/app/common/angular:angular_cdk_portal",
    ],
)

sass_binary(
    name = "tooltip_css",
    src = "tooltip.scss",
    # stack = True,
    sourcemap = False,
)
