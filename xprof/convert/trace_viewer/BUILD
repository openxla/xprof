# load("//third_party/bazel_rules/rules_cc/cc:cc_library.bzl", "cc_library")
# load("//third_party/bazel_rules/rules_cc/cc:cc_test.bzl", "cc_test")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/tensorflow:license"],
    default_visibility = ["//visibility:public"],
    licenses = ["notice"],
)

cc_library(
    name = "trace_events_filter_interface",
    hdrs = ["trace_events_filter_interface.h"],
    deps = [
        "//plugin/xprof/protobuf:trace_events_proto_cc",
    ],
)

cc_library(
    name = "trace_viewer_visibility",
    srcs = [
        "trace_viewer_visibility.cc",
    ],
    hdrs = ["trace_viewer_visibility.h"],
    deps = [
        ":trace_events_filter_interface",
        ":trace_options",
        ":trace_utils",
        "//plugin/xprof/protobuf:trace_events_proto_cc",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@xla//xla/tsl/profiler/utils:timespan",
    ],
)

cc_test(
    name = "trace_viewer_visibility_test",
    srcs = ["trace_viewer_visibility_test.cc"],
    deps = [
        ":trace_options",
        ":trace_viewer_visibility",
        "//plugin/xprof/protobuf:trace_events_proto_cc",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
        "@xla//xla/tsl/profiler/utils:timespan",
    ],
)

cc_library(
    name = "trace_viewer_color",
    srcs = ["trace_viewer_color.cc"],
    hdrs = ["trace_viewer_color.h"],
    deps = [
        "//plugin/xprof/protobuf:trace_events_proto_cc",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:optional",
    ],
)

cc_library(
    name = "trace_events_to_json",
    srcs = ["trace_events_to_json.cc"],
    hdrs = ["trace_events_to_json.h"],
    deps = [
        ":trace_events_util",
        ":trace_viewer_color",
        "//plugin/xprof/protobuf:task_proto_cc",
        "//plugin/xprof/protobuf:trace_events_proto_cc",
        "//plugin/xprof/protobuf:trace_events_raw_proto_cc",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/container:fixed_array",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/time",
        "@com_googlesource_code_re2//:re2",
        "@tsl//tsl/platform:protobuf",
        "@tsl//tsl/profiler/lib:context_types",
        "@xla//xla/tsl/profiler/utils:timespan",
    ],
)

cc_test(
    name = "trace_events_to_json_test",
    srcs = ["trace_events_to_json_test.cc"],
    deps = [
        ":trace_events_to_json",
        ":trace_viewer_color",
        "//plugin/xprof/protobuf:task_proto_cc",
        "//plugin/xprof/protobuf:trace_events_proto_cc",
        "//plugin/xprof/protobuf:trace_events_raw_proto_cc",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
        "@com_google_protobuf//:protobuf",
    ],
)

cc_library(
    name = "trace_event_arguments_builder",
    hdrs = ["trace_event_arguments_builder.h"],
    deps = [
        "//plugin/xprof/protobuf:trace_events_raw_proto_cc",
        "@com_google_absl//absl/strings",
    ],
)

cc_library(
    name = "trace_events_util",
    srcs = ["trace_events_util.cc"],
    hdrs = ["trace_events_util.h"],
    deps = [
        "//plugin/xprof/protobuf:trace_events_proto_cc",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@xla//xla/tsl/profiler/utils:timespan",
    ],
)

cc_test(
    name = "trace_events_util_test",
    srcs = ["trace_events_util_test.cc"],
    deps = [
        ":trace_events_util",
        "@com_google_googletest//:gtest_main",
        "@xla//xla/tsl/profiler/utils:timespan",
    ],
)

cc_library(
    name = "trace_events",
    srcs = [
        "lite_trace_events.cc",
        "trace_events.cc",
    ],
    hdrs = [
        "lite_trace_events.h",
        "lite_trace_events_visibility.h",
        "trace_events.h",
    ],
    deps = [
        ":prefix_trie",
        ":trace_events_filter_interface",
        ":trace_events_util",
        ":trace_viewer_visibility",
        "//plugin/xprof/protobuf:task_proto_cc",
        "//plugin/xprof/protobuf:trace_events_proto_cc",
        "//plugin/xprof/protobuf:trace_events_raw_proto_cc",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/functional:bind_front",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/numeric:bits",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/synchronization",
        "@com_google_absl//absl/time",
        "@com_google_protobuf//:protobuf",
        "@com_googlesource_code_re2//:re2",
        "@org_xprof//xprof/convert:xprof_thread_pool_executor",
        "@tsl//tsl/platform:platform_port",
        "@tsl//tsl/profiler/lib:context_types_hdrs",
        "@tsl//tsl/profiler/protobuf:xplane_proto_cc",
        "@xla//xla/tsl/lib/io:block",
        "@xla//xla/tsl/lib/io:iterator",
        "@xla//xla/tsl/lib/io:table",
        "@xla//xla/tsl/lib/io:table_options",
        "@xla//xla/tsl/platform:env",
        "@xla//xla/tsl/platform:errors",
        "@xla//xla/tsl/platform:macros",
        "@xla//xla/tsl/profiler/utils:group_events",
        "@xla//xla/tsl/profiler/utils:timespan",
        "@xla//xla/tsl/profiler/utils:xplane_schema",
        "@xla//xla/tsl/profiler/utils:xplane_visitor",
    ],
)

cc_library(
    name = "trace_filter_matcher",
    srcs = ["trace_filter_matcher.cc"],
    hdrs = ["trace_filter_matcher.h"],
    deps = [
        "//plugin/xprof/protobuf:trace_events_proto_cc",
        "//plugin/xprof/protobuf:trace_events_raw_proto_cc",
        "//plugin/xprof/protobuf:trace_filter_config_proto_cc",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_googlesource_code_re2//:re2",
    ],
)

cc_test(
    name = "trace_filter_matcher_test",
    srcs = ["trace_filter_matcher_test.cc"],
    deps = [
        ":trace_filter_matcher",
        "//plugin/xprof/protobuf:trace_events_proto_cc",
        "//plugin/xprof/protobuf:trace_events_raw_proto_cc",
        "//plugin/xprof/protobuf:trace_filter_config_proto_cc",
        "@com_google_googletest//:gtest_main",
        "@xla//xla/tsl/util/proto:parse_text_proto",
    ],
)

cc_library(
    name = "trace_options",
    srcs = ["trace_options.cc"],
    hdrs = ["trace_options.h"],
    deps = [
        ":trace_events_filter_interface",
        ":trace_events_to_json",
        ":trace_filter_matcher",
        ":trace_utils",
        "//plugin/xprof/protobuf:trace_filter_config_proto_cc",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/strings",
        "@org_xprof//xprof/convert:tool_options",
        "@tsl//tsl/platform:protobuf",
        "@xla//xla/tsl/profiler/utils:trace_utils",
        "@xla//xla/tsl/profiler/utils:xplane_schema",
    ],
)

cc_test(
    name = "trace_options_test",
    srcs = ["trace_options_test.cc"],
    deps = [
        ":trace_events_filter_interface",
        ":trace_options",
        "//plugin/xprof/protobuf:trace_events_proto_cc",
        "//plugin/xprof/protobuf:trace_filter_config_proto_cc",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
        "@org_xprof//xprof/convert:tool_options",
        "@xla//xla/tsl/profiler/utils:trace_utils",
        "@xla//xla/tsl/profiler/utils:xplane_schema",
    ],
)

cc_library(
    name = "trace_utils",
    srcs = ["trace_utils.cc"],
    hdrs = ["trace_utils.h"],
    deps = [
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@xla//xla/tsl/profiler/utils:trace_utils",
        "@xla//xla/tsl/profiler/utils:xplane_schema",
    ],
)

cc_library(
    name = "prefix_trie",
    srcs = ["prefix_trie.cc"],
    hdrs = ["prefix_trie.h"],
    deps = [
        "//plugin/xprof/protobuf:prefix_trie_node_proto_cc",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/time",
        "@xla//xla/tsl/lib/io:block",
        "@xla//xla/tsl/lib/io:iterator",
        "@xla//xla/tsl/lib/io:table",
        "@xla//xla/tsl/lib/io:table_options",
        "@xla//xla/tsl/platform:env",
        "@xla//xla/tsl/platform:errors",
    ],
)

cc_test(
    name = "trace_utils_test",
    srcs = ["trace_utils_test.cc"],
    deps = [
        ":trace_utils",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_test(
    name = "prefix_trie_test",
    srcs = ["prefix_trie_test.cc"],
    deps = [
        ":prefix_trie",
        "//plugin/xprof/protobuf:prefix_trie_node_proto_cc",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
        "@xla//xla/tsl/lib/io:block",
        "@xla//xla/tsl/lib/io:table_options",
        "@xla//xla/tsl/platform:env",
    ],
)

cc_library(
    name = "trace_events_test_utils",
    testonly = True,
    hdrs = ["trace_events_test_utils.h"],
    deps = [
        ":trace_events",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@xla//xla/tsl/platform:env",
    ],
)

cc_test(
    name = "trace_events_test",
    srcs = ["trace_events_test.cc"],
    deps = [
        ":trace_events",
        ":trace_events_filter_interface",
        ":trace_events_test_utils",
        ":trace_viewer_visibility",
        "//net/proto2/contrib/parse_proto:parse_text_proto",
        "//plugin/xprof/protobuf:trace_events_proto_cc",
        "//plugin/xprof/protobuf:trace_events_raw_proto_cc",
        "@com_google_absl//absl/flags:flag",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
        "@com_google_protobuf//:protobuf",
        "@xla//xla/tsl/profiler/utils:timespan",
    ],
)

cc_library(
    name = "xchunk_trace_data_builder",
    srcs = ["xchunk_trace_data_builder.cc"],
    hdrs = ["xchunk_trace_data_builder.h"],
    deps = [
        ":trace_events_filter_interface",
        ":trace_events_to_json",
        ":trace_options",
        ":trace_utils",
        ":trace_viewer_visibility",
        "//plugin/xprof/protobuf:trace_data_response_proto_cc",
        "//plugin/xprof/protobuf:trace_events_proto_cc",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@org_xprof//xprof/convert/trace_viewer/delta_series:trace_data_to_compressed_delta_series_proto",
        "@org_xprof//xprof/convert/trace_viewer/delta_series:zstd_compression",
        "@tsl//tsl/platform:protobuf",
        "@tsl//tsl/profiler/lib:context_types_hdrs",
        "@xla//xla/tsl/profiler/utils:timespan",
        "@xla//xla/tsl/profiler/utils:trace_utils",
        "@xla//xla/tsl/profiler/utils:xplane_schema",
        "@xla//xla/tsl/profiler/utils/xchunk",
        "@xla//xla/tsl/profiler/utils/xchunk:xchunk_visitor",
    ],
)

cc_test(
    name = "xchunk_trace_data_builder_test",
    srcs = ["xchunk_trace_data_builder_test.cc"],
    deps = [
        ":trace_events_filter_interface",
        ":trace_options",
        ":trace_utils",
        ":trace_viewer_visibility",
        ":xchunk_trace_data_builder",
        "//plugin/xprof/protobuf:trace_data_response_proto_cc",
        "//plugin/xprof/protobuf:trace_events_proto_cc",
        "//plugin/xprof/protobuf:trace_filter_config_proto_cc",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:status_matchers",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
        "@com_google_googletest//:gtest_main",
        "@org_xprof//xprof/convert:xplane_to_trace_container",
        "@org_xprof//xprof/convert/trace_viewer/delta_series:trace_data_to_compressed_delta_series_proto",
        "@org_xprof//xprof/convert/trace_viewer/delta_series:zstd_compression",
        "@tsl//tsl/platform:protobuf",
        "@tsl//tsl/profiler/lib:context_types",
        "@tsl//tsl/profiler/protobuf:xplane_proto_cc",
        "@xla//xla/tsl/profiler/utils:timespan",
        "@xla//xla/tsl/profiler/utils:trace_utils",
        "@xla//xla/tsl/profiler/utils:xplane_builder",
        "@xla//xla/tsl/profiler/utils:xplane_schema",
        "@xla//xla/tsl/profiler/utils/xchunk",
        "@xla//xla/tsl/profiler/utils/xchunk:xplane_to_xchunk",
    ],
)
