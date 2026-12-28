load("@org_xprof//frontend/app/components/trace_viewer_v2:build_defs.bzl", "wasm_cc_library", "wasm_cc_test")
load("@rules_proto//proto:defs.bzl", "proto_library")
load("//defs:defs.bzl", "ts_library")
# load("//third_party/bazel_rules/rules_cc/cc:cc_library.bzl", "cc_library")
# load("//third_party/bazel_rules/rules_cc/cc:cc_test.bzl", "cc_test")

package(default_visibility = [
    "@org_xprof//frontend/app/components/trace_viewer:__pkg__",
    "@org_xprof//frontend/app/components/trace_viewer_v2:__subpackages__",
])

ts_library(
    name = "event_args_keys",
    srcs = ["event_args_keys.ts"],
)

wasm_cc_library(
    name = "trace_event",
    srcs = ["trace_event.cc"],
    hdrs = ["trace_event.h"],
    deps = [
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/strings",
        "@tsl//tsl/platform:fingerprint",
        "@tsl//tsl/profiler/lib:context_types",
    ],
)

wasm_cc_library(
    name = "proto_event_ref",
    hdrs = ["proto_event_ref.h"],
    deps = [
        ":trace_event",
        "@com_google_absl//absl/strings:string_view",
        "@tsl//tsl/profiler/lib:context_types",
    ],
)

wasm_cc_library(
    name = "wire_trace_reader",
    srcs = ["wire_trace_reader.cc"],
    hdrs = ["wire_trace_reader.h"],
    deps = [
        "//plugin/xprof/protobuf:trace_data_response_proto_cc",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/numeric:bits",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_protobuf//:protobuf",
    ],
)

cc_test(
    name = "wire_trace_reader_test",
    srcs = ["wire_trace_reader_test.cc"],
    deps = [
        ":wire_trace_reader",
        "//plugin/xprof/protobuf:trace_data_response_proto_cc",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

wasm_cc_library(
    name = "wire_event_unpack",
    srcs = ["wire_event_unpack.cc"],
    hdrs = ["wire_event_unpack.h"],
    deps = [
        ":trace_event",
        ":trace_event_parser_core",
        ":wire_trace_reader",
        "//plugin/xprof/protobuf:trace_data_response_proto_cc",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline:staged_packed_track",
        "@tsl//tsl/profiler/lib:context_types_hdrs",
    ],
)

wasm_cc_library(
    name = "packed_xchn_ingestor",
    srcs = ["packed_xchn_ingestor.cc"],
    hdrs = ["packed_xchn_ingestor.h"],
    deps = [
        ":trace_event",
        ":trace_event_parser_core",
        ":wire_event_unpack",
        ":wire_trace_reader",
        "//plugin/xprof/protobuf:trace_data_response_proto_cc",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@com_google_protobuf//:protobuf",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline:constants",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline:data_provider",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline:staged_packed_track",
        "@org_xprof//xprof/convert/trace_viewer/delta_series:zstd_compression",
        "@tsl//tsl/profiler/lib:context_types_hdrs",
    ],
)

wasm_cc_library(
    name = "trace_event_parser",
    srcs = ["trace_event_parser.cc"],
    hdrs = ["trace_event_parser.h"],
    deps = [
        ":trace_event",
        ":trace_event_parser_core",
        "//plugin/xprof/protobuf:trace_data_response_proto_cc",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/strings",
        "@org_xprof//frontend/app/components/trace_viewer_v2:application",
        "@org_xprof//frontend/app/components/trace_viewer_v2/helper:time_formatter",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline:data_provider",
        "@org_xprof//xprof/convert/trace_viewer/delta_series:zstd_compression",
        "@tsl//tsl/profiler/lib:context_types",
    ],
    alwayslink = True,
)

wasm_cc_library(
    name = "trace_pb_event_parser",
    srcs = ["trace_pb_event_parser.cc"],
    hdrs = ["trace_pb_event_parser.h"],
    deps = [
        ":packed_xchn_ingestor",
        ":trace_event",
        ":trace_event_parser_core",
        ":wire_trace_reader",
        "//plugin/xprof/protobuf:trace_data_response_proto_cc",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@org_xprof//frontend/app/components/trace_viewer_v2/helper:time_formatter",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline:data_provider",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline:time_range",
        "@org_xprof//xprof/convert/trace_viewer/delta_series:zstd_compression",
        "@tsl//tsl/profiler/lib:context_types_hdrs",
    ] + select({
        "@org_xprof//frontend/app/components/trace_viewer_v2:is_emscripten": [
            "@org_xprof//frontend/app/components/trace_viewer_v2:application",
        ],
        "//conditions:default": [],
    }),
    alwayslink = True,
)

# Core Parsing Functions decoupled from Emscripten/Application (Boundary-Free)
cc_library(
    name = "trace_event_parser_core",
    srcs = ["trace_event_parser_core.cc"],
    hdrs = ["trace_event_parser_core.h"],
    copts = select({
        "@org_xprof//frontend/app/components/trace_viewer_v2:is_emscripten": [
            "-msimd128",
        ],
        "//conditions:default": [],
    }),
    deps = [
        ":trace_event",
        ":wire_trace_reader",
        "//plugin/xprof/protobuf:trace_data_response_proto_cc",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@tsl//tsl/profiler/lib:context_types",
    ],
)

proto_library(
    name = "trace_lite_proto",
    srcs = ["trace_lite.proto"],
)

cc_proto_library(
    name = "trace_lite_cc_proto",
    deps = [":trace_lite_proto"],
)

cc_library(
    name = "perfetto_constants",
    hdrs = ["perfetto_constants.h"],
)

wasm_cc_library(
    name = "perfetto_proto_parser",
    srcs = ["perfetto_proto_parser.cc"],
    hdrs = ["perfetto_proto_parser.h"],
    deps = [
        ":perfetto_constants",
        ":trace_event",
        ":trace_event_parser",
        ":trace_lite_cc_proto",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/strings:string_view",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline:data_provider",
    ],
    alwayslink = True,
)

wasm_cc_test(
    name = "perfetto_proto_parser_test",
    srcs = ["perfetto_proto_parser_test.cc"],
    deps = [
        ":perfetto_proto_parser",
        ":trace_event",
        ":trace_lite_cc_proto",
        "@com_google_googletest//:gtest_main",
        "@org_xprof//frontend/app/components/trace_viewer_v2/color:colors",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline:data_provider",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline:time_range",
    ],
)

cc_test(
    name = "packed_xchn_ingestor_test",
    srcs = ["packed_xchn_ingestor_test.cc"],
    deps = [
        ":packed_xchn_ingestor",
        ":trace_event",
        ":trace_pb_event_parser",
        ":wire_event_unpack",
        ":wire_trace_reader",
        "//plugin/xprof/protobuf:trace_data_response_proto_cc",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
        "@org_xprof//frontend/app/components/trace_viewer_v2/color:colors",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline:data_provider",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline:staged_packed_track",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline:time_range",
        "@org_xprof//xprof/convert/trace_viewer/delta_series:zstd_compression",
        "@tsl//tsl/profiler/lib:context_types_hdrs",
    ],
)

wasm_cc_test(
    name = "packed_xchn_ingestor_wasm_test",
    srcs = ["packed_xchn_ingestor_test.cc"],
    deps = [
        ":packed_xchn_ingestor",
        ":trace_event",
        ":trace_pb_event_parser",
        ":wire_event_unpack",
        ":wire_trace_reader",
        "//plugin/xprof/protobuf:trace_data_response_proto_cc",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
        "@org_xprof//frontend/app/components/trace_viewer_v2/color:colors",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline:data_provider",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline:staged_packed_track",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline:time_range",
        "@org_xprof//xprof/convert/trace_viewer/delta_series:zstd_compression",
        "@tsl//tsl/profiler/lib:context_types_hdrs",
    ],
)

wasm_cc_test(
    name = "trace_pb_event_parser_test",
    srcs = ["trace_pb_event_parser_test.cc"],
    deps = [
        ":trace_event",
        ":trace_event_parser_core",
        ":trace_pb_event_parser",
        "//plugin/xprof/protobuf:trace_data_response_proto_cc",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
        "@org_xprof//frontend/app/components/trace_viewer_v2:event_data",
        "@org_xprof//frontend/app/components/trace_viewer_v2/color:colors",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline:constants",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline:data_provider",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline:time_range",
        "@org_xprof//xprof/convert/trace_viewer/delta_series:zstd_compression",
        "@tsl//tsl/profiler/lib:context_types_hdrs",
    ],
)

cc_test(
    name = "trace_pb_event_parser_native_test",
    srcs = ["trace_pb_event_parser_test.cc"],
    deps = [
        ":trace_event",
        ":trace_event_parser_core",
        ":trace_pb_event_parser",
        "//plugin/xprof/protobuf:trace_data_response_proto_cc",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
        "@org_xprof//frontend/app/components/trace_viewer_v2:event_data",
        "@org_xprof//frontend/app/components/trace_viewer_v2/color:colors",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline:constants",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline:data_provider",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline:time_range",
        "@org_xprof//xprof/convert/trace_viewer/delta_series:zstd_compression",
        "@tsl//tsl/profiler/lib:context_types_hdrs",
    ],
)

wasm_cc_test(
    name = "trace_event_parser_test",
    srcs = ["trace_event_parser_test.cc"],
    deps = [
        ":trace_event",
        ":trace_event_parser",
        "@com_google_googletest//:gtest_main",
        "@org_xprof//frontend/app/components/trace_viewer_v2/color:colors",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline:data_provider",
        "@org_xprof//frontend/app/components/trace_viewer_v2/timeline:time_range",
        "@tsl//tsl/platform:fingerprint",
        "@tsl//tsl/profiler/lib:context_types",
    ],
)

wasm_cc_library(
    name = "trace_event_tree",
    srcs = ["trace_event_tree.cc"],
    hdrs = ["trace_event_tree.h"],
    deps = [
        ":trace_event",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "trace_event_tree_test",
    srcs = ["trace_event_tree_test.cc"],
    deps = [
        ":trace_event",
        ":trace_event_tree",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "trace_event_parser_core_test",
    srcs = ["trace_event_parser_core_test.cc"],
    deps = [
        ":trace_event",
        ":trace_event_parser_core",
        "//plugin/xprof/protobuf:trace_data_response_proto_cc",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_googletest//:gtest_main",
        "@tsl//tsl/profiler/lib:context_types",
    ],
)

wasm_cc_library(
    name = "trace_event_packer",
    srcs = ["trace_event_packer.cc"],
    hdrs = ["trace_event_packer.h"],
    deps = [
        ":trace_event",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "trace_event_packer_test",
    srcs = ["trace_event_packer_test.cc"],
    deps = [
        ":trace_event",
        ":trace_event_packer",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)
