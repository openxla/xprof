load("@rules_python//python:py_binary.bzl", "py_binary")
load("@rules_python//python:py_library.bzl", "py_library")
load("//plugin/xprof/build_utils:pytype.default.bzl", "pytype_library", "pytype_strict_binary", "pytype_strict_contrib_test", "pytype_strict_library")

package(default_visibility = [
    "//plugin:internal",
    "@org_xprof//plugin:__subpackages__",
])

py_library(
    name = "xprof_cli_lib",
    srcs = ["xprof_cli.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof:server",
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal:trace_selection",
        "//plugin/xprof/cli/internal:xprof_data",
        "//plugin/xprof/cli/internal/oss:hlo_tools",
        "//plugin/xprof/cli/internal/oss:xplane_tools",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "//plugin/xprof/cli/tools:analyze_async_overlap_tool",
        "//plugin/xprof/cli/tools:check_host_boundness_tool",
        "//plugin/xprof/cli/tools:check_trace_quality_tool",
        "//plugin/xprof/cli/tools:detect_layout_mismatch_copies_tool",
        "//plugin/xprof/cli/tools:detect_unfused_reshapes_tool",
        "//plugin/xprof/cli/tools:detect_unfused_updates_tool",
        "//plugin/xprof/cli/tools:detect_unnecessary_convert_dynamic_scale_tool",
        "//plugin/xprof/cli/tools:detect_unnecessary_convert_reduce_tool",
        "//plugin/xprof/cli/tools:events_db_info_tool",
        "//plugin/xprof/cli/tools:events_db_top_ops_tool",
        "//plugin/xprof/cli/tools:get_hlo_stats_tool",
        "//plugin/xprof/cli/tools:get_kernel_stats_tool",
        "//plugin/xprof/cli/tools:get_kpi_metrics_tool",
        "//plugin/xprof/cli/tools:get_llo_analysis_tool",
        "//plugin/xprof/cli/tools:get_llo_debug_string_tool",
        "//plugin/xprof/cli/tools:get_memory_profile_tool",
        "//plugin/xprof/cli/tools:get_op_categories_tool",
        "//plugin/xprof/cli/tools:get_overview_tool",
        "//plugin/xprof/cli/tools:get_peak_allocations_tool",
        "//plugin/xprof/cli/tools:get_perf_counters_tool",
        "//plugin/xprof/cli/tools:get_roofline_model_tool",
        "//plugin/xprof/cli/tools:get_step_trace_tool",
        "//plugin/xprof/cli/tools:get_time_breakdown_tool",
        "//plugin/xprof/cli/tools:get_top_hlo_ops_tool",
        "//plugin/xprof/cli/tools:get_utilization_viewer_tool",
        "//plugin/xprof/cli/tools:install_skills_tool",
        "//plugin/xprof/cli/tools/oss:diff_sessions_tool",
        "//plugin/xprof/cli/tools/oss:events_db_tool",
        "//plugin/xprof/cli/tools/oss:get_graph_viewer_tool",
        "//plugin/xprof/cli/tools/oss:get_kernel_utilization_tool",
        "//plugin/xprof/cli/tools/oss:llo_static_analysis_tool",
        "//plugin/xprof/cli/tools/oss:upload_trace_tool",
        "@absl_py//absl/flags",
        "@pypi//absl_py",
        "@pypi//fire",
    ],
)

py_binary(
    name = "xprof_cli",
    srcs = ["xprof_cli.py"],
    # type_checking = True,
    deps = [
        ":xprof_cli_lib",
        "@absl_py//absl/flags",
        "@pypi//absl_py",
    ],
)
