# load("//third_party/bazel_rules/rules_cc/cc:cc_library.bzl", "cc_library")
# load("//third_party/bazel_rules/rules_cc/cc:cc_test.bzl", "cc_test")
load("@org_xprof//frontend/app/components/trace_viewer_v2:build_defs.bzl", "wasm_cc_library", "wasm_cc_test")

package(default_visibility = [
    "@org_xprof//frontend/app/components/trace_viewer_v2:__subpackages__",
])

cc_library(
    name = "constants",
    hdrs = ["constants.h"],
    deps = [
        "@com_google_absl//absl/strings:string_view",
        "@imgui",
        "@org_xprof//frontend/app/components/trace_viewer_v2/color:colors",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:trace_event",
    ],
)

wasm_cc_library(
    name = "draw_helpers",
    srcs = ["draw_helpers.cc"],
    hdrs = ["draw_helpers.h"],
    deps = [
        ":constants",
        "@imgui",
    ],
)

wasm_cc_library(
    name = "motion",
    srcs = ["motion.cc"],
    hdrs = ["motion.h"],
)

cc_test(
    name = "motion_test",
    srcs = ["motion_test.cc"],
    deps = [
        ":motion",
        "@com_google_googletest//:gtest_main",
    ],
)

wasm_cc_library(
    name = "time_range",
    srcs = ["time_range.cc"],
    hdrs = ["time_range.h"],
    deps = [
        "@com_google_absl//absl/log",
        "@org_xprof//frontend/app/components/trace_viewer_v2:animation",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:trace_event",
    ],
)

cc_test(
    name = "time_range_test",
    srcs = ["time_range_test.cc"],
    deps = [
        ":time_range",
        "@com_google_googletest//:gtest_main",
        "@org_xprof//frontend/app/components/trace_viewer_v2:animation",
    ],
)

wasm_cc_library(
    name = "track_order",
    srcs = ["track_order.cc"],
    hdrs = ["track_order.h"],
    deps = [
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
    ],
)

cc_test(
    name = "track_order_test",
    srcs = ["track_order_test.cc"],
    deps = [
        ":track_order",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "view_history",
    hdrs = ["view_history.h"],
)

cc_test(
    name = "view_history_test",
    srcs = ["view_history_test.cc"],
    deps = [
        ":view_history",
        "@com_google_googletest//:gtest_main",
    ],
)

wasm_cc_library(
    name = "packed_timeline_storage",
    srcs = ["packed_timeline_storage.cc"],
    hdrs = ["packed_timeline_storage.h"],
    deps = [
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/numeric:bits",
        "@com_google_absl//absl/types:span",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:trace_event",
    ],
)

cc_test(
    name = "packed_timeline_storage_test",
    srcs = ["packed_timeline_storage_test.cc"],
    deps = [
        ":packed_timeline_storage",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
    ],
)

cc_library(
    name = "expanded_state_key",
    hdrs = ["expanded_state_key.h"],
    deps = [
        "@com_google_absl//absl/container:flat_hash_map",
    ],
)

wasm_cc_library(
    name = "timeline",
    srcs = [
        "timeline.cc",
        "timeline_event_lookup.cc",
        "timeline_hlo_dependencies.cc",
        "timeline_mip_renderer.cc",
        "timeline_player_sync.cc",
        "timeline_schedule_sync.cc",
        "timeline_temporary_highlight.cc",
    ],
    hdrs = [
        "timeline.h",
        "timeline_event_lookup.h",
        "timeline_hlo_dependencies.h",
        "timeline_internal.h",
    ],
    deps = [
        ":constants",
        ":draw_helpers",
        ":expanded_state_key",
        ":motion",
        ":packed_timeline_storage",
        ":time_range",
        ":track_order",
        ":view_history",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/hash",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:str_format",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@imgui",
        "@org_xprof//frontend/app/components/trace_viewer_v2:animation",
        "@org_xprof//frontend/app/components/trace_viewer_v2:event_data",
        "@org_xprof//frontend/app/components/trace_viewer_v2/color:colors",
        "@org_xprof//frontend/app/components/trace_viewer_v2/color:counter_colors",
        "@org_xprof//frontend/app/components/trace_viewer_v2/fonts",
        "@org_xprof//frontend/app/components/trace_viewer_v2/helper:clipboard",
        "@org_xprof//frontend/app/components/trace_viewer_v2/helper:counter_formatter",
        "@org_xprof//frontend/app/components/trace_viewer_v2/helper:time_formatter",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:trace_event",
        "@org_xprof//xprof/convert/hierarchical_trace_viewer:htv_role_names",
        "@tsl//tsl/profiler/lib:context_types_hdrs",
    ] + select({
        "@org_xprof//frontend/app/components/trace_viewer_v2:is_emscripten": [
            "@org_xprof//frontend/app/components/trace_viewer_v2:imgui_webgpu_backend",
        ],
        "//conditions:default": [],
    }),
)

cc_library(
    name = "timeline_test_fixture",
    testonly = True,
    hdrs = ["timeline_test_fixture.h"],
    deps = [
        ":constants",
        ":timeline",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest",
        "@imgui",
        "@org_xprof//frontend/app/components/trace_viewer_v2:animation",
        "@org_xprof//frontend/app/components/trace_viewer_v2:event_data",
        "@org_xprof//frontend/app/components/trace_viewer_v2/color:colors",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:trace_event",
    ],
)

cc_test(
    name = "timeline_test",
    srcs = ["timeline_test.cc"],
    deps = [
        ":constants",
        ":draw_helpers",
        ":packed_timeline_storage",
        ":time_range",
        ":timeline",
        ":timeline_test_fixture",
        "@com_github_nlohmann_json//:json",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@imgui",
        "@org_xprof//frontend/app/components/trace_viewer_v2:animation",
        "@org_xprof//frontend/app/components/trace_viewer_v2:event_data",
        "@org_xprof//frontend/app/components/trace_viewer_v2/color:colors",
        "@org_xprof//frontend/app/components/trace_viewer_v2/color:counter_colors",
        "@org_xprof//frontend/app/components/trace_viewer_v2/fonts",
        "@org_xprof//frontend/app/components/trace_viewer_v2/helper:time_formatter",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:trace_event",
        "@org_xprof//xprof/convert/hierarchical_trace_viewer:htv_role_names",
        "@tsl//tsl/profiler/lib:context_types_hdrs",
    ],
)

cc_test(
    name = "timeline_compaction_test",
    srcs = ["timeline_compaction_test.cc"],
    deps = [
        ":constants",
        ":packed_timeline_storage",
        ":time_range",
        ":timeline",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@imgui",
        "@org_xprof//frontend/app/components/trace_viewer_v2:animation",
        "@org_xprof//frontend/app/components/trace_viewer_v2:event_data",
        "@org_xprof//frontend/app/components/trace_viewer_v2/color:colors",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:trace_event",
    ],
)

cc_test(
    name = "timeline_mip_renderer_test",
    srcs = ["timeline_mip_renderer_test.cc"],
    deps = [
        ":constants",
        ":time_range",
        ":timeline",
        ":timeline_test_fixture",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@imgui",
        "@org_xprof//frontend/app/components/trace_viewer_v2:event_data",
        "@org_xprof//frontend/app/components/trace_viewer_v2/color:colors",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:trace_event",
    ],
)

cc_test(
    name = "timeline_mip_simd_native_test",
    srcs = ["timeline_mip_simd_wasm_test.cc"],
    deps = [
        ":constants",
        ":timeline",
        "@com_google_googletest//:gtest_main",
        "@imgui",
        "@org_xprof//frontend/app/components/trace_viewer_v2/color:colors",
    ],
)

cc_test(
    name = "timeline_event_lookup_test",
    srcs = ["timeline_event_lookup_test.cc"],
    deps = [
        ":constants",
        ":timeline",
        "@com_google_googletest//:gtest_main",
        "@org_xprof//frontend/app/components/trace_viewer_v2/color:colors",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:trace_event",
    ],
)

cc_test(
    name = "timeline_temporary_highlight_test",
    srcs = ["timeline_temporary_highlight_test.cc"],
    deps = [
        ":constants",
        ":time_range",
        ":timeline",
        ":timeline_test_fixture",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
        "@imgui",
        "@org_xprof//frontend/app/components/trace_viewer_v2:event_data",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:trace_event",
    ],
)

cc_test(
    name = "timeline_hlo_dependencies_test",
    srcs = ["timeline_hlo_dependencies_test.cc"],
    deps = [
        ":constants",
        ":timeline",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@org_xprof//frontend/app/components/trace_viewer_v2:event_data",
        "@org_xprof//frontend/app/components/trace_viewer_v2/color:colors",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:trace_event",
    ],
)

cc_test(
    name = "timeline_op_category_test",
    srcs = ["timeline_op_category_test.cc"],
    deps = [
        ":constants",
        ":timeline",
        ":timeline_test_fixture",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_googletest//:gtest_main",
        "@imgui",
        "@org_xprof//frontend/app/components/trace_viewer_v2/color:colors",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:trace_event",
    ],
)

wasm_cc_library(
    name = "saved_expanded_states",
    srcs = ["saved_expanded_states.cc"],
    hdrs = ["saved_expanded_states.h"],
    deps = [
        ":expanded_state_key",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
    ],
)

cc_test(
    name = "saved_expanded_states_test",
    srcs = ["saved_expanded_states_test.cc"],
    deps = [
        ":constants",
        ":expanded_state_key",
        ":saved_expanded_states",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_googletest//:gtest_main",
    ],
)

wasm_cc_library(
    name = "staged_packed_track",
    srcs = ["staged_packed_track.cc"],
    hdrs = ["staged_packed_track.h"],
    deps = [
        ":constants",
        ":timeline",
        "//plugin/xprof/protobuf:trace_data_response_proto_cc",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/container:inlined_vector",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/log:check",
        "@com_google_absl//absl/memory",
        "@com_google_absl//absl/numeric:bits",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:proto_event_ref",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:trace_event",
        "@tsl//tsl/profiler/lib:context_types_hdrs",
    ],
)

cc_test(
    name = "staged_packed_track_test",
    srcs = ["staged_packed_track_test.cc"],
    deps = [
        ":constants",
        ":staged_packed_track",
        ":timeline",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:proto_event_ref",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:trace_event",
        "@tsl//tsl/profiler/lib:context_types_hdrs",
    ],
)

wasm_cc_library(
    name = "track_packer",
    srcs = ["track_packer.cc"],
    hdrs = ["track_packer.h"],
    deps = [
        ":staged_packed_track",
        ":timeline",
        "//plugin/xprof/protobuf:trace_data_response_proto_cc",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_protobuf//:protobuf",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:trace_event",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:trace_event_parser_core",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:wire_event_unpack",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:wire_trace_reader",
        "@tsl//tsl/profiler/lib:context_types_hdrs",
    ],
)

cc_test(
    name = "track_packer_test",
    srcs = ["track_packer_test.cc"],
    deps = [
        ":constants",
        ":staged_packed_track",
        ":timeline",
        ":track_packer",
        "//plugin/xprof/protobuf:trace_data_response_proto_cc",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/strings:string_view",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:proto_event_ref",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:trace_event",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:wire_event_unpack",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:wire_trace_reader",
        "@tsl//tsl/profiler/lib:context_types_hdrs",
    ],
)

wasm_cc_library(
    name = "data_provider",
    srcs = [
        "data_provider.cc",
        "data_provider_internal.h",
        "data_provider_packed.cc",
    ],
    hdrs = ["data_provider.h"],
    deps = [
        ":constants",
        ":staged_packed_track",
        ":time_range",
        ":timeline",
        ":track_packer",
        "//plugin/xprof/protobuf:trace_data_response_proto_cc",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/base:core_headers",
        "@com_google_absl//absl/base:no_destructor",
        "@com_google_absl//absl/base:nullability",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/container:flat_hash_set",
        "@com_google_absl//absl/functional:any_invocable",
        "@com_google_absl//absl/functional:function_ref",
        "@com_google_absl//absl/log",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@com_google_protobuf//:protobuf",
        "@com_googlesource_code_re2//:re2",
        "@imgui",
        "@org_xprof//frontend/app/components/trace_viewer_v2/color:colors",
        "@org_xprof//frontend/app/components/trace_viewer_v2/helper:time_formatter",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:proto_event_ref",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:trace_event",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:trace_event_packer",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:trace_event_parser_core",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:trace_event_tree",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:wire_trace_reader",
        "@org_xprof//xprof/convert/trace_viewer/delta_series:zstd_compression",
        "@tsl//tsl/profiler/lib:context_types_hdrs",
    ],
)

cc_test(
    name = "data_provider_packed_test",
    srcs = ["data_provider_packed_test.cc"],
    deps = [
        ":constants",
        ":data_provider",
        ":staged_packed_track",
        ":time_range",
        ":timeline",
        "//plugin/xprof/protobuf:trace_data_response_proto_cc",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:btree",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/time",
        "@com_google_absl//absl/types:span",
        "@com_google_googletest//:gtest_main",
        "@org_xprof//frontend/app/components/trace_viewer_v2:event_data",
        "@org_xprof//frontend/app/components/trace_viewer_v2/color:colors",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:proto_event_ref",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:trace_event",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:wire_trace_reader",
        "@org_xprof//xprof/convert/trace_viewer/delta_series:zstd_compression",
        "@tsl//tsl/profiler/lib:context_types_hdrs",
    ],
)

cc_test(
    name = "data_provider_test",
    srcs = ["data_provider_test.cc"],
    deps = [
        ":constants",
        ":data_provider",
        ":time_range",
        ":timeline",
        "//third_party/tcmalloc:malloc_extension",
        "@com_google_absl//absl/algorithm:container",
        "@com_google_absl//absl/container:flat_hash_map",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/time",
        "@com_google_googletest//:gtest_main",
        "@imgui",
        "@org_xprof//frontend/app/components/trace_viewer_v2/color:colors",
        "@org_xprof//frontend/app/components/trace_viewer_v2/trace_helper:trace_event",
        "@tsl//tsl/profiler/lib:context_types_hdrs",
    ],
)
