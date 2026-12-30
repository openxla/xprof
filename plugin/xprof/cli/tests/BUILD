load("@rules_python//python:defs.bzl", "py_library", "py_test")
load("//plugin/xprof/build_utils:pytype.default.bzl", "pytype_library", "pytype_strict_binary", "pytype_strict_contrib_test", "pytype_strict_library")

package(default_visibility = ["//plugin/xprof:__subpackages__"])

py_test(
    name = "oss_kernel_stats_tools_test",
    srcs = ["oss_kernel_stats_tools_test.py"],
    # type_checking = False,
    visibility = ["//visibility:public"],
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal/oss:kernel_stats_tools",
        "//plugin/xprof/cli/internal/oss:xplane_tools",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "//plugin/xprof/cli/tools:get_kernel_stats_tool",
    ],
)

py_test(
    name = "hlo_shape_utils_test",
    srcs = ["hlo_shape_utils_test.py"],
    # type_checking = False,
    visibility = ["//visibility:public"],
    deps = [
        "//plugin/xprof/cli/internal:hlo_shape_utils",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "hlo_graph_db_test",
    srcs = ["hlo_graph_db_test.py"],
    # type_checking = False,
    deps = [
        "//plugin/xprof/cli/internal:hlo_graph_db",
        "@absl_py//absl/testing:absltest",
    ],
)

py_test(
    name = "xplane_event_query_test",
    srcs = ["xplane_event_query_test.py"],
    # type_checking = False,
    visibility = ["//visibility:public"],
    deps = [
        "//plugin/xprof/cli/internal:xplane_event_query",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "async_overlap_test",
    srcs = ["async_overlap_test.py"],
    # type_checking = False,
    visibility = ["//visibility:public"],
    deps = [
        "//plugin/xprof/cli/internal:async_overlap",
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal/oss:events_db_sql",
        "//plugin/xprof/cli/internal/oss:xplane_tools",
        "//plugin/xprof/cli/tools:analyze_async_overlap_tool",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "get_time_breakdown_tool_test",
    srcs = ["get_time_breakdown_tool_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal:time_breakdown",
        "//plugin/xprof/cli/internal:trace_selection",
        "//plugin/xprof/cli/tools:get_time_breakdown_tool",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "async_overlap_sql_test",
    srcs = ["async_overlap_sql_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/cli/internal:async_overlap",
        "//plugin/xprof/cli/internal:async_overlap_sql",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
        "@pypi//duckdb",
    ],
)

py_test(
    name = "events_db_queries_test",
    srcs = ["events_db_queries_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/cli/internal:events_db_queries",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
        "@pypi//duckdb",
    ],
)

py_test(
    name = "oss_async_overlap_events_db_test",
    srcs = ["oss_async_overlap_events_db_test.py"],
    data = [
        "//xprof:demo_traces",
    ],
    # type_checking = True,
    deps = [
        "//plugin/xprof/cli/internal:async_overlap",
        "//plugin/xprof/cli/internal:async_overlap_sql",
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal/oss:events_db_sql",
        "//plugin/xprof/cli/internal/oss:xplane_tools",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
        "@rules_python//python/runfiles",
    ],
)

py_test(
    name = "check_host_boundness_tool_test",
    srcs = ["check_host_boundness_tool_test.py"],
    # type_checking = False,
    visibility = ["//visibility:public"],
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "//plugin/xprof/cli/tools:check_host_boundness_tool",
        "//plugin/xprof/cli/tools:get_utilization_viewer_tool",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "trace_quality_test",
    srcs = ["trace_quality_test.py"],
    # type_checking = True,
    deps = [
        ":op_category_test_utils",
        "//plugin/xprof/cli/internal:hlo_op_loader",
        "//plugin/xprof/cli/internal:op_category",
        "//plugin/xprof/cli/internal:trace_quality",
        "//plugin/xprof/cli/internal:trace_quality_steps",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "check_trace_quality_tool_test",
    srcs = ["check_trace_quality_tool_test.py"],
    # type_checking = True,
    deps = [
        ":op_category_test_utils",
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal:hlo_op_loader",
        "//plugin/xprof/cli/internal:op_category",
        "//plugin/xprof/cli/internal/oss:xplane_proto",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "//plugin/xprof/cli/tools:check_trace_quality_tool",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "get_memory_profile_tool_test",
    srcs = ["get_memory_profile_tool_test.py"],
    # type_checking = False,
    visibility = ["//visibility:public"],
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "//plugin/xprof/cli/tools:get_memory_profile_tool",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_library(
    name = "op_category_test_utils",
    testonly = True,
    srcs = ["op_category_test_utils.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/cli/internal:hlo_op_loader",
        "//plugin/xprof/cli/internal/oss:xplane_proto",
    ],
)

py_test(
    name = "hlo_op_loader_test",
    srcs = ["hlo_op_loader_test.py"],
    # type_checking = True,
    deps = [
        ":op_category_test_utils",
        "//plugin/xprof/cli/internal:hlo_op_loader",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "op_category_test",
    srcs = ["op_category_test.py"],
    # type_checking = True,
    deps = [
        ":op_category_test_utils",
        "//plugin/xprof/cli/internal:hlo_op_loader",
        "//plugin/xprof/cli/internal:op_category",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "get_op_categories_tool_test",
    srcs = ["get_op_categories_tool_test.py"],
    # type_checking = True,
    deps = [
        ":op_category_test_utils",
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal:op_category",
        "//plugin/xprof/cli/internal/oss:xplane_proto",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "//plugin/xprof/cli/tools:get_op_categories_tool",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "get_peak_allocations_tool_test",
    srcs = ["get_peak_allocations_tool_test.py"],
    # type_checking = False,
    visibility = ["//visibility:public"],
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "//plugin/xprof/cli/tools:get_peak_allocations_tool",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "get_perf_counters_tool_test",
    srcs = ["get_perf_counters_tool_test.py"],
    # type_checking = False,
    visibility = ["//visibility:public"],
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "//plugin/xprof/cli/tools:get_perf_counters_tool",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "get_step_trace_tool_test",
    srcs = ["get_step_trace_tool_test.py"],
    # type_checking = False,
    visibility = ["//visibility:public"],
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "//plugin/xprof/cli/tools:get_step_trace_tool",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "get_top_hlo_ops_tool_test",
    srcs = ["get_top_hlo_ops_tool_test.py"],
    # type_checking = False,
    visibility = ["//visibility:public"],
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "//plugin/xprof/cli/tools:get_top_hlo_ops_tool",
        "//plugin/xprof/protobuf:hlo_stats_proto_py",
        "//plugin/xprof/protobuf:op_profile_proto_py",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "get_hlo_stats_tool_test",
    srcs = ["get_hlo_stats_tool_test.py"],
    # type_checking = True,
    visibility = ["//visibility:public"],
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "//plugin/xprof/cli/tools:get_hlo_stats_tool",
        "//plugin/xprof/protobuf:hlo_stats_proto_py",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
        "@pypi//protobuf",
    ],
)

py_test(
    name = "get_kpi_metrics_tool_test",
    srcs = ["get_kpi_metrics_tool_test.py"],
    # type_checking = False,
    visibility = ["//visibility:public"],
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "//plugin/xprof/cli/tools:get_kpi_metrics_tool",
        "//plugin/xprof/cli/tools:get_overview_tool",
        "//plugin/xprof/cli/tools:get_roofline_model_tool",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "get_roofline_model_tool_test",
    srcs = ["get_roofline_model_tool_test.py"],
    # type_checking = False,
    visibility = ["//visibility:public"],
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "//plugin/xprof/cli/tools:get_roofline_model_tool",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "get_overview_tool_test",
    srcs = ["get_overview_tool_test.py"],
    # type_checking = False,
    visibility = ["//visibility:public"],
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "//plugin/xprof/cli/tools:get_overview_tool",
        "//plugin/xprof/protobuf:op_stats_proto_py",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "oss_graph_viewer_tool_test",
    srcs = ["oss_graph_viewer_tool_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "//plugin/xprof/cli/tools/oss:get_graph_viewer_tool",
        "@absl_py//absl/testing:absltest",
    ],
)

py_test(
    name = "oss_llo_parser_test",
    srcs = ["oss_llo_parser_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/cli/internal/oss:llo_parser",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
        "@tsl//tsl/profiler/protobuf:xplane_proto_py_proto",
    ],
)

py_test(
    name = "oss_llo_static_analysis_tool_test",
    srcs = ["oss_llo_static_analysis_tool_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/cli/tools/oss:llo_static_analysis_tool",
        "@absl_py//absl/testing:absltest",
    ],
)

py_test(
    name = "xprof_data_test",
    srcs = ["xprof_data_test.py"],
    # type_checking = True,
    visibility = ["//visibility:public"],
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal:xprof_data",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "//plugin/xprof/protobuf:op_profile_proto_py",
        "@absl_py//absl/testing:absltest",
    ],
)

py_test(
    name = "xprof_cli_test",
    srcs = ["xprof_cli_test.py"],
    # type_checking = True,
    visibility = ["//visibility:public"],
    deps = [
        "//plugin/xprof:server",
        "//plugin/xprof/cli:xprof_cli_lib",
        "//plugin/xprof/cli/internal:trace_selection",
        "//plugin/xprof/cli/tools:get_hlo_stats_tool",
        "//plugin/xprof/cli/tools:get_kernel_stats_tool",
        "//plugin/xprof/cli/tools:get_kpi_metrics_tool",
        "//plugin/xprof/cli/tools:install_skills_tool",
        "//plugin/xprof/cli/tools/oss:diff_sessions_tool",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
        "@pypi//fire",
    ],
)

py_test(
    name = "get_utilization_viewer_tool_test",
    srcs = ["get_utilization_viewer_tool_test.py"],
    # type_checking = False,
    visibility = ["//visibility:public"],
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "//plugin/xprof/cli/tools:get_utilization_viewer_tool",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "decorators_test",
    srcs = ["decorators_test.py"],
    # type_checking = False,
    visibility = ["//visibility:public"],
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "@absl_py//absl/testing:absltest",
    ],
)

py_test(
    name = "oss_xprof_client_test",
    srcs = ["oss_xprof_client_test.py"],
    # type_checking = False,
    visibility = ["//visibility:public"],
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "@absl_py//absl/testing:absltest",
    ],
)

py_test(
    name = "oss_xplane_tools_test",
    srcs = ["oss_xplane_tools_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal/oss:xplane_tools",
        "@absl_py//absl/testing:absltest",
        "@pypi//fire",
    ],
)

py_test(
    name = "oss_hlo_tools_test",
    srcs = ["oss_hlo_tools_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/cli/internal/oss:hlo_tools",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "@absl_py//absl/testing:absltest",
        "@pypi//protobuf",
    ],
)

py_test(
    name = "oss_detect_tools_test",
    srcs = ["oss_detect_tools_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/cli/internal/oss:hlo_tools",
        "//plugin/xprof/cli/tools:detect_layout_mismatch_copies_tool",
        "//plugin/xprof/cli/tools:detect_unfused_reshapes_tool",
        "//plugin/xprof/cli/tools:detect_unfused_updates_tool",
        "//plugin/xprof/cli/tools:detect_unnecessary_convert_dynamic_scale_tool",
        "//plugin/xprof/cli/tools:detect_unnecessary_convert_reduce_tool",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "oss_upload_trace_tool_test",
    srcs = ["oss_upload_trace_tool_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "//plugin/xprof/cli/tools/oss:upload_trace_tool",
        "@absl_py//absl/testing:absltest",
    ],
)

py_test(
    name = "oss_events_db_tool_test",
    srcs = ["oss_events_db_tool_test.py"],
    data = [
        "//xprof:demo_traces",
        "@org_xprof//xprof/convert/events_db/python:test_data/hlo_ops.xplane.pb",
        "@org_xprof//xprof/convert/events_db/python:test_data/hlo_ops_gpu.xplane.pb",
        "@org_xprof//xprof/convert/events_db/python:test_data/perf_counters.xplane.pb",
        "@org_xprof//xprof/convert/events_db/python:test_data/test.xplane.pb",
    ],
    # type_checking = True,
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "//plugin/xprof/cli/tools/oss:events_db_tool",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
        "@org_xprof//xprof/convert/events_db/python:pywrap_events_db_c_api_py",
        "@rules_python//python/runfiles",
    ],
)

py_test(
    name = "oss_events_db_sql_test",
    srcs = ["oss_events_db_sql_test.py"],
    data = [
        "//xprof:demo_traces",
        "@org_xprof//xprof/convert/events_db/python:test_data/hlo_ops.xplane.pb",
        "@org_xprof//xprof/convert/events_db/python:test_data/perf_counters.xplane.pb",
        "@org_xprof//xprof/convert/events_db/python:test_data/test.xplane.pb",
    ],
    # type_checking = True,
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal/oss:events_db_sql",
        "//plugin/xprof/cli/tools:events_db_info_tool",
        "//plugin/xprof/cli/tools:events_db_top_ops_tool",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
        "@pypi//duckdb",
        "@rules_python//python/runfiles",
    ],
)

py_test(
    name = "kernel_utilization_utils_test",
    srcs = ["kernel_utilization_utils_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/cli/internal:kernel_utilization_utils",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "oss_kernel_utilization_tool_test",
    srcs = ["oss_kernel_utilization_tool_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal:kernel_utilization_utils",
        "//plugin/xprof/cli/internal/oss:kernel_stats_tools",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "//plugin/xprof/cli/tools/oss:get_kernel_utilization_tool",
        "//plugin/xprof/convert:raw_to_tool_data",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
        "@tsl//tsl/profiler/protobuf:xplane_proto_py_proto",
    ],
)

py_library(
    name = "oracles",
    srcs = ["e2e/oracles.py"],
    # type_checking = False,
    visibility = ["//visibility:public"],
    deps = [
        "//plugin/xprof/cli/internal/oss:xplane_tools",
    ],
)

py_test(
    name = "test_numerical_fidelity",
    srcs = ["e2e/test_numerical_fidelity.py"],
    data = [
        "//xprof:demo_traces",
    ],
    # type_checking = False,
    visibility = ["//visibility:public"],
    deps = [
        ":oracles",
        "//plugin/xprof/cli/internal/oss:xplane_tools",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "//plugin/xprof/cli/tools:get_kpi_metrics_tool",
        "//plugin/xprof/cli/tools:get_memory_profile_tool",
        "//plugin/xprof/cli/tools:get_overview_tool",
        "//plugin/xprof/cli/tools:get_peak_allocations_tool",
        "//plugin/xprof/cli/tools:get_roofline_model_tool",
        "//plugin/xprof/cli/tools:get_step_trace_tool",
        "//plugin/xprof/cli/tools:get_top_hlo_ops_tool",
        "//plugin/xprof/cli/tools:get_utilization_viewer_tool",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "test_cross_cutting_contracts",
    srcs = ["e2e/test_cross_cutting_contracts.py"],
    data = [
        "//xprof:demo_traces",
    ],
    # type_checking = False,
    visibility = ["//visibility:public"],
    deps = [
        "//plugin/xprof/cli:xprof_cli_lib",
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal/oss:xplane_tools",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "//plugin/xprof/cli/tools:get_kpi_metrics_tool",
        "//plugin/xprof/cli/tools:get_overview_tool",
        "//plugin/xprof/cli/tools:get_top_hlo_ops_tool",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "test_defect_regressions",
    timeout = "moderate",
    srcs = ["e2e/test_defect_regressions.py"],
    data = [
        "//xprof:demo_traces",
    ],
    # type_checking = False,
    visibility = ["//visibility:public"],
    deps = [
        "//plugin/xprof/cli:xprof_cli_lib",
        "//plugin/xprof/cli/internal:decorators",
        "//plugin/xprof/cli/internal:xprof_data",
        "//plugin/xprof/cli/internal/oss:hlo_tools",
        "//plugin/xprof/cli/internal/oss:kernel_stats_tools",
        "//plugin/xprof/cli/internal/oss:xplane_tools",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "//plugin/xprof/cli/tools:get_hlo_stats_tool",
        "//plugin/xprof/cli/tools:get_kernel_stats_tool",
        "//plugin/xprof/cli/tools:get_llo_analysis_tool",
        "//plugin/xprof/cli/tools:get_llo_debug_string_tool",
        "//plugin/xprof/cli/tools:get_overview_tool",
        "//plugin/xprof/cli/tools:get_top_hlo_ops_tool",
        "//plugin/xprof/cli/tools:get_utilization_viewer_tool",
        "//plugin/xprof/cli/tools/oss:upload_trace_tool",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
        "@org_xprof//xprof/pywrap:_pywrap_profiler_plugin",
        "@tsl//tsl/profiler/protobuf:xplane_proto_py_proto",
    ],
)

py_test(
    name = "test_agent_analysis_rubrics",
    srcs = ["e2e/test_agent_analysis_rubrics.py"],
    data = [
        "//xprof:demo_traces",
    ],
    # type_checking = False,
    visibility = ["//visibility:public"],
    deps = [
        ":oracles",
        "//plugin/xprof/cli/internal:xprof_data",
        "//plugin/xprof/cli/internal/oss:xplane_tools",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "//plugin/xprof/cli/tools:get_kpi_metrics_tool",
        "//plugin/xprof/cli/tools:get_memory_profile_tool",
        "//plugin/xprof/cli/tools:get_overview_tool",
        "//plugin/xprof/cli/tools:get_roofline_model_tool",
        "//plugin/xprof/cli/tools:get_top_hlo_ops_tool",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "test_detect_tools_e2e",
    timeout = "moderate",
    srcs = ["e2e/test_detect_tools_e2e.py"],
    data = [
        "//xprof:demo_traces",
    ],
    # type_checking = False,
    visibility = ["//visibility:public"],
    deps = [
        "//plugin/xprof/cli/internal/oss:hlo_tools",
        "//plugin/xprof/cli/tools:detect_layout_mismatch_copies_tool",
        "//plugin/xprof/cli/tools:detect_unfused_reshapes_tool",
        "//plugin/xprof/cli/tools:detect_unfused_updates_tool",
        "//plugin/xprof/cli/tools:detect_unnecessary_convert_dynamic_scale_tool",
        "//plugin/xprof/cli/tools:detect_unnecessary_convert_reduce_tool",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)
