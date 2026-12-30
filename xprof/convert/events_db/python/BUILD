# load("//third_party/bazel_rules/rules_cc/cc:cc_binary.bzl", "cc_binary")
# load("//third_party/bazel_rules/rules_cc/cc:cc_test.bzl", "cc_test")

load("@rules_python//python:py_library.bzl", "py_library")
load("@rules_python//python:py_test.bzl", "py_test")
load("//plugin/xprof/build_utils:pytype.default.bzl", "pytype_library", "pytype_strict_binary", "pytype_strict_contrib_test", "pytype_strict_library")

package(
    default_visibility = ["//visibility:private"],
    features = ["-use_header_modules"],
    licenses = ["notice"],
)

exports_files(
    [
        "test_data/hlo_ops.xplane.pb",
        "test_data/hlo_ops_gpu.xplane.pb",
        "test_data/perf_counters.xplane.pb",
        "test_data/test.xplane.pb",
    ],
    visibility = [
        "//plugin/xprof/cli/tests:__pkg__",
    ],
)

cc_library(
    name = "gpu_cost_analysis_factory",
    srcs = ["gpu_cost_analysis_factory.cc"],
    hdrs = ["gpu_cost_analysis_factory.h"],
    deps = [
        "//plugin/xprof/protobuf:hardware_types_proto_cc",
        "@org_xprof//xprof/convert/events_db:hlo_op_meta_parser",
        "@org_xprof//xprof/utils:device_caps_utils",
        "@org_xprof//xprof/utils:hlo_cost_analysis_wrapper",
        "@org_xprof//xprof/utils:xprof_gpu_cost_analysis",
        "@tsl//tsl/profiler/protobuf:xplane_proto_cc",
        "@xla//xla/service:hlo_cost_analysis",
        "@xla//xla/tsl/profiler/utils:xplane_schema",
        "@xla//xla/tsl/profiler/utils:xplane_utils",
    ],
)

cc_library(
    name = "gpu_cost_analysis_factory",
    srcs = ["gpu_cost_analysis_factory.cc"],
    hdrs = ["gpu_cost_analysis_factory.h"],
    deps = [
        "//plugin/xprof/protobuf:hardware_types_proto_cc",
        "@org_xprof//xprof/convert/events_db:hlo_op_meta_parser",
        "@org_xprof//xprof/utils:device_caps_utils",
        "@org_xprof//xprof/utils:hlo_cost_analysis_wrapper",
        "@org_xprof//xprof/utils:xprof_gpu_cost_analysis",
        "@tsl//tsl/profiler/protobuf:xplane_proto_cc",
        "@xla//xla/service:hlo_cost_analysis",
        "@xla//xla/tsl/profiler/utils:xplane_schema",
        "@xla//xla/tsl/profiler/utils:xplane_utils",
    ],
)

cc_library(
    name = "pywrap_events_db_c_api",
    srcs = ["pywrap_events_db_c_api.cc"],
    hdrs = ["pywrap_events_db_c_api.h"],
    copts = ["-fvisibility=hidden"],
    linkstatic = 1,
    deps = [
        ":gpu_cost_analysis_factory",
        "@arrow//:arrow_core",
        "@arrow//:util_hdrs",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@org_xprof//xprof/convert:file_utils",
        "@org_xprof//xprof/convert/events_db:hlo_op_meta_parser",
        "@org_xprof//xprof/convert/events_db:parquet_record_consumer",
        "@org_xprof//xprof/convert/events_db:perf_counter_parser",
        "@org_xprof//xprof/convert/events_db:record_consumer",
        "@org_xprof//xprof/convert/events_db:schema",
        "@org_xprof//xprof/convert/events_db:xspace_parser",
        "@tsl//tsl/profiler/protobuf:xplane_proto_cc",
        "@xla//xla/tsl/platform:env",
        "@xla//xla/tsl/platform:errors",
        "@xla//xla/tsl/platform:statusor",
    ],
    alwayslink = 1,
)

cc_binary(
    name = "libpywrap_events_db_c_api.so",
    additional_linker_inputs = select({
        "@xla//xla/tsl:macos": [],
        "@xla//xla/tsl:windows": [],
        "//conditions:default": [":pywrap_events_db_c_api.lds"],
    }),
    linkopts = select({
        "@xla//xla/tsl:windows": [
            "/OPT:REF",
            "/OPT:ICF",
            "/DEBUG:NONE",
        ],
        "@xla//xla/tsl:macos": [
            "-Wl,-dead_strip",
            "-Wl,-S",
        ],
        "//conditions:default": [
            "-Wl,-Bsymbolic-functions",
            # Omit -Wl,--exclude-libs,ALL: pywrap_events_db_c_api is an
            # alwayslink cc_library, so excluding archives overrides the version
            # script and hides the C API symbols; `local: *;` in the script
            # already hides everything else.
            "-Wl,--version-script=$(execpath :pywrap_events_db_c_api.lds)",
            "-Wl,--gc-sections",
            "-Wl,--icf=all",
            "-Wl,--strip-all",
        ],
    }),
    linkshared = True,
    deps = [":pywrap_events_db_c_api"],
)

cc_test(
    name = "pywrap_events_db_c_api_test",
    srcs = ["pywrap_events_db_c_api_test.cc"],
    deps = [
        ":pywrap_events_db_c_api",
        "//plugin/xprof/protobuf:hardware_types_proto_cc",
        "@arrow",
        "@arrow//:parquet_cpp2",
        "@arrow//:util_hdrs",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
        "@org_xprof//xprof/convert/events_db:arrow_utils",
        "@org_xprof//xprof/convert/events_db:parquet_record_consumer",
        "@org_xprof//xprof/utils:device_caps_utils",
        "@tsl//tsl/platform:path",
        "@tsl//tsl/platform:protobuf",
        "@tsl//tsl/profiler/protobuf:xplane_proto_cc",
        "@xla//xla/backends/profiler/cpu:metadata_utils",
        "@xla//xla/hlo/ir:hlo",
        "@xla//xla/hlo/parser:hlo_parser",
        "@xla//xla/service:hlo_proto_cc",
        "@xla//xla/tsl/platform:env",
        "@xla//xla/tsl/platform:errors",
        "@xla//xla/tsl/platform:statusor",
        "@xla//xla/tsl/profiler/utils:xplane_builder",
        "@xla//xla/tsl/profiler/utils:xplane_schema",
        "@xla//xla/tsl/profiler/utils:xplane_utils",
    ],
)

py_library(
    name = "pywrap_events_db_c_api_py",
    srcs = ["pywrap_events_db_c_api.py"],
    # type_checking = True,
    data = [":libpywrap_events_db_c_api.so"],
    visibility = ["//visibility:public"],
    deps = [
        "@pypi//etils",
        "@rules_python//python/runfiles",
    ],
)

py_test(
    name = "pywrap_events_db_c_api_test_py",
    srcs = ["pywrap_events_db_c_api_test.py"],
    data = [
        "test_data/hlo_ops.xplane.pb",
        "test_data/perf_counters.xplane.pb",
        "test_data/test.xplane.pb",
    ],
    main = "pywrap_events_db_c_api_test.py",
    # type_checking = True,
    deps = [
        ":pywrap_events_db_c_api_py",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
        "@rules_python//python/runfiles",
    ],
)
