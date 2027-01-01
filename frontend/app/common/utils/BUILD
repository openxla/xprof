load("//defs:defs.bzl", "ts_library")

package(default_visibility = ["//frontend:internal"])

ts_library(
    name = "testing",
    testonly = True,
    srcs = [
        "testing.ts",
    ],
    deps = [
        "@org_xprof//frontend/app/common/constants:testing",
    ],
)

ts_library(
    name = "gm3_flag",
    srcs = [
        "gm3_flag.ts",
    ],
)

ts_library(
    name = "dark_theme_preference",
    srcs = [
        "dark_theme_preference.ts",
    ],
    deps = [
        ":gm3_flag",
        "@org_xprof//frontend/app/common/constants",
    ],
)

ts_library(
    name = "utils",
    srcs = [
        "diff_utils.ts",
        "serving_metadata_utils.ts",
        "utils.ts",
    ],
    deps = [
        "//:node_modules/@ngrx/store",
        "@org_xprof//frontend/app/common/constants",
        "@org_xprof//frontend/app/common/interfaces",
        "@org_xprof//frontend/app/common/interfaces:chart",
        "@org_xprof//frontend/app/common/interfaces:op_profile_proto_defs",
        "@org_xprof//frontend/app/store",
    ],
)

ts_library(
    name = "chart_theme",
    srcs = [
        "chart_theme.ts",
    ],
    deps = [
        "//:node_modules/@types/google.visualization",
        "@org_xprof//frontend/app/common/interfaces:chart",
    ],
)

ts_library(
    name = "chart_utils",
    srcs = [
        "chart_utils.ts",
    ],
    deps = [
        "//:node_modules/@types/google.visualization",
    ],
)

ts_library(
    name = "perfetto_controller",
    srcs = [
        "perfetto_controller.ts",
    ],
    deps = [
        ":utils",
        "//:node_modules/@ngrx/store",
        "@org_xprof//frontend/app/store",
    ],
)
