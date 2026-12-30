load("@rules_python//python:py_library.bzl", "py_library")
load("//plugin/xprof/build_utils:pytype.default.bzl", "pytype_library", "pytype_strict_binary", "pytype_strict_contrib_test", "pytype_strict_library")

package(default_visibility = ["@org_xprof//plugin:__subpackages__"])

py_library(
    name = "get_graph_viewer_tool",
    srcs = [
        "__init__.py",
        "get_graph_viewer_tool.py",
    ],
    # type_checking = True,
    deps = [
        "//plugin/xprof/cli/internal/oss:hlo_tools",
        "//plugin/xprof/cli/internal/oss:xprof_client",
    ],
)

py_library(
    name = "get_kernel_utilization_tool",
    srcs = [
        "__init__.py",
        "get_kernel_utilization_tool.py",
    ],
    # type_checking = True,
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal:kernel_utilization_utils",
        "//plugin/xprof/cli/internal/oss:kernel_stats_tools",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "//plugin/xprof/convert:raw_to_tool_data",
    ],
)

py_library(
    name = "upload_trace_tool",
    srcs = [
        "__init__.py",
        "upload_trace_tool.py",
    ],
    # type_checking = True,
    deps = ["//plugin/xprof/cli/internal/oss:xprof_client"],
)

py_library(
    name = "events_db_tool",
    srcs = ["events_db_tool.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof:version",
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "@org_xprof//xprof/convert/events_db/python:pywrap_events_db_c_api_py",
        "@pypi//duckdb",
    ],
)

py_library(
    name = "llo_static_analysis_tool",
    srcs = [
        "__init__.py",
        "llo_static_analysis_tool.py",
    ],
    # type_checking = True,
    deps = ["@org_xprof//xprof/pywrap:_pywrap_profiler_plugin"],
)

py_library(
    name = "diff_sessions_tool",
    srcs = [
        "__init__.py",
        "diff_sessions_tool.py",
    ],
    # type_checking = True,
    deps = [
        "//plugin/xprof/cli/internal:trace_diff_coverage",
        "//plugin/xprof/cli/internal:trace_diff_coverage_loader",
        "//plugin/xprof/cli/tools:get_hlo_stats_tool",
        "//plugin/xprof/cli/tools:get_kernel_stats_tool",
        "//plugin/xprof/cli/tools:get_kpi_metrics_tool",
    ],
)
