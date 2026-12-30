load("@rules_python//python:py_library.bzl", "py_library")
load("//plugin/xprof/build_utils:pytype.default.bzl", "pytype_library", "pytype_strict_binary", "pytype_strict_contrib_test", "pytype_strict_library")

package(default_visibility = [
    "//plugin/xprof:__subpackages__",
    "@org_xprof//plugin:__pkg__",
])

py_library(
    name = "get_kernel_stats_tool",
    srcs = ["get_kernel_stats_tool.py"],
    # type_checking = True,
    visibility = [
        "//plugin/xprof:__subpackages__",
        "//vr:__subpackages__",
    ],
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal/oss:kernel_stats_tools",
    ],
)

py_library(
    name = "analyze_async_overlap_tool",
    srcs = ["analyze_async_overlap_tool.py"],
    # type_checking = True,
    visibility = [
        "//plugin/xprof:__subpackages__",
        "//vr:__subpackages__",
    ],
    deps = [
        "//plugin/xprof/cli/internal:async_overlap",
        "//plugin/xprof/cli/internal:async_overlap_sql",
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal/oss:events_db_sql",
        "//plugin/xprof/cli/internal/oss:xplane_tools",
    ],
)

py_library(
    name = "get_time_breakdown_tool",
    srcs = ["get_time_breakdown_tool.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal:time_breakdown",
        "//plugin/xprof/cli/internal:trace_selection",
        "//plugin/xprof/cli/internal/oss:hlo_tools",
        "//plugin/xprof/cli/internal/oss:xplane_tools",
        "//plugin/xprof/cli/internal/oss:xprof_client",
    ],
)

py_library(
    name = "events_db_info_tool",
    srcs = ["events_db_info_tool.py"],
    # type_checking = True,
    visibility = [
        "//plugin/xprof:__subpackages__",
        "//vr:__subpackages__",
    ],
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal:events_db_queries",
        "//plugin/xprof/cli/internal/oss:events_db_sql",
    ],
)

py_library(
    name = "events_db_top_ops_tool",
    srcs = ["events_db_top_ops_tool.py"],
    # type_checking = True,
    visibility = [
        "//plugin/xprof:__subpackages__",
        "//vr:__subpackages__",
    ],
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal:events_db_queries",
        "//plugin/xprof/cli/internal/oss:events_db_sql",
    ],
)

py_library(
    name = "check_host_boundness_tool",
    srcs = ["check_host_boundness_tool.py"],
    # type_checking = True,
    visibility = [
        "//plugin/xprof:__subpackages__",
        "//vr:__subpackages__",
    ],
    deps = [
        ":get_overview_tool",
        ":get_utilization_viewer_tool",
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal/oss:xprof_client",
    ],
)

py_library(
    name = "check_trace_quality_tool",
    srcs = ["check_trace_quality_tool.py"],
    # type_checking = True,
    visibility = [
        "//plugin/xprof:__subpackages__",
    ],
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal:hlo_op_loader",
        "//plugin/xprof/cli/internal:trace_quality",
        "//plugin/xprof/cli/internal/oss:xplane_proto",
    ],
)

py_library(
    name = "get_overview_tool",
    srcs = ["get_overview_tool.py"],
    # type_checking = True,
    deps = [
        ":get_roofline_model_tool",
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal:trace_selection",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "//plugin/xprof/protobuf:op_stats_proto_py",
    ],
)

py_library(
    name = "get_roofline_model_tool",
    srcs = ["get_roofline_model_tool.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal:hlo_shape_utils",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "//plugin/xprof/protobuf:op_profile_proto_py",
        "@pypi//protobuf",
    ],
)

py_library(
    name = "get_step_trace_tool",
    srcs = ["get_step_trace_tool.py"],
    # type_checking = True,
    visibility = [
        "//plugin/xprof:__subpackages__",
    ],
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal/oss:xprof_client",
    ],
)

py_library(
    name = "get_memory_profile_tool",
    srcs = ["get_memory_profile_tool.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal/oss:xprof_client",
    ],
)

py_library(
    name = "get_op_categories_tool",
    srcs = ["get_op_categories_tool.py"],
    # type_checking = True,
    visibility = [
        "//plugin/xprof:__subpackages__",
    ],
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal:hlo_op_loader",
        "//plugin/xprof/cli/internal:op_category",
        "//plugin/xprof/cli/internal/oss:xplane_proto",
    ],
)

py_library(
    name = "get_llo_analysis_tool",
    srcs = ["get_llo_analysis_tool.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "@org_xprof//xprof/pywrap:_pywrap_profiler_plugin",
    ],
)

py_library(
    name = "get_llo_debug_string_tool",
    srcs = ["get_llo_debug_string_tool.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "@org_xprof//xprof/pywrap:_pywrap_profiler_plugin",
    ],
)

py_library(
    name = "get_peak_allocations_tool",
    srcs = ["get_peak_allocations_tool.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal/oss:hlo_tools",
        "//plugin/xprof/cli/internal/oss:xprof_client",
    ],
)

py_library(
    name = "get_utilization_viewer_tool",
    srcs = ["get_utilization_viewer_tool.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal:xprof_data",
        "//plugin/xprof/cli/internal/oss:xprof_client",
    ],
)

py_library(
    name = "get_perf_counters_tool",
    srcs = ["get_perf_counters_tool.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal/oss:xprof_client",
    ],
)

py_library(
    name = "get_top_hlo_ops_tool",
    srcs = ["get_top_hlo_ops_tool.py"],
    # type_checking = True,
    deps = [
        ":get_hlo_stats_tool",
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal:hlo_shape_utils",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "//plugin/xprof/protobuf:op_profile_proto_py",
        "@pypi//protobuf",
    ],
)

py_library(
    name = "get_hlo_stats_tool",
    srcs = ["get_hlo_stats_tool.py"],
    # type_checking = True,
    visibility = [
        "//plugin/xprof:__subpackages__",
        "//vr:__subpackages__",
    ],
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "//plugin/xprof/protobuf:hlo_stats_proto_py",
        "@pypi//protobuf",
    ],
)

py_library(
    name = "get_kpi_metrics_tool",
    srcs = ["get_kpi_metrics_tool.py"],
    # type_checking = True,
    deps = [
        ":get_memory_profile_tool",
        ":get_overview_tool",
        ":get_roofline_model_tool",
        "//plugin/xprof/cli/internal:trace_selection",
    ],
)

py_library(
    name = "detect_layout_mismatch_copies_tool",
    srcs = ["detect_layout_mismatch_copies_tool.py"],
    # type_checking = True,
    deps = [
        ":get_top_hlo_ops_tool",
        "//plugin/xprof/cli/internal:hlo_graph_db",
        "//plugin/xprof/cli/internal/oss:hlo_tools",
    ],
)

py_library(
    name = "detect_unfused_reshapes_tool",
    srcs = ["detect_unfused_reshapes_tool.py"],
    # type_checking = True,
    deps = [
        ":get_top_hlo_ops_tool",
        "//plugin/xprof/cli/internal/oss:hlo_tools",
    ],
)

py_library(
    name = "detect_unfused_updates_tool",
    srcs = ["detect_unfused_updates_tool.py"],
    # type_checking = True,
    deps = [
        ":get_top_hlo_ops_tool",
        "//plugin/xprof/cli/internal:hlo_graph_db",
        "//plugin/xprof/cli/internal/oss:hlo_tools",
    ],
)

py_library(
    name = "detect_unnecessary_convert_dynamic_scale_tool",
    srcs = ["detect_unnecessary_convert_dynamic_scale_tool.py"],
    # type_checking = True,
    deps = [
        ":get_top_hlo_ops_tool",
        "//plugin/xprof/cli/internal/oss:hlo_tools",
    ],
)

py_library(
    name = "detect_unnecessary_convert_reduce_tool",
    srcs = ["detect_unnecessary_convert_reduce_tool.py"],
    # type_checking = True,
    deps = [
        ":get_top_hlo_ops_tool",
        "//plugin/xprof/cli/internal/oss:hlo_tools",
    ],
)

py_library(
    name = "install_skills_tool",
    srcs = ["install_skills_tool.py"],
    data = ["//:skills_files"],
)
