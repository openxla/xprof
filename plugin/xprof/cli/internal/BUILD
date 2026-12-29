load("@rules_python//python:py_library.bzl", "py_library")
load("//plugin/xprof/build_utils:pytype.default.bzl", "pytype_library", "pytype_strict_binary", "pytype_strict_contrib_test", "pytype_strict_library")

package(default_visibility = [
    "//plugin/xprof:__subpackages__",
])

py_library(
    name = "hlo_shape_utils",
    srcs = ["hlo_shape_utils.py"],
    # type_checking = True,
)

py_library(
    name = "hlo_graph_db",
    srcs = ["hlo_graph_db.py"],
    # type_checking = True,
    deps = [":hlo_shape_utils"],
)

py_library(
    name = "xprof_data",
    srcs = ["xprof_data.py"],
    # type_checking = True,
    deps = [
        ":decorators",
        ":hlo_shape_utils",
        "//plugin/xprof/cli/internal/oss:xprof_client",
        "//plugin/xprof/protobuf:op_profile_proto_py",
        "@pypi//protobuf",
    ],
)

py_library(
    name = "decorators",
    srcs = ["decorators.py"],
    # type_checking = True,
    deps = ["@absl_py//absl/logging"],
)

py_library(
    name = "trace_selection",
    srcs = ["trace_selection.py"],
    # type_checking = True,
    deps = ["@pypi//fire"],
)

py_library(
    name = "xplane_event_query",
    srcs = ["xplane_event_query.py"],
    # type_checking = True,
)

py_library(
    name = "async_overlap",
    srcs = ["async_overlap.py"],
    # type_checking = True,
)

py_library(
    name = "time_breakdown",
    srcs = ["time_breakdown.py"],
    # type_checking = True,
)

py_library(
    name = "async_overlap_sql",
    srcs = ["async_overlap_sql.py"],
    # type_checking = True,
    deps = [":async_overlap"],
)

py_library(
    name = "collective_skew",
    srcs = ["collective_skew.py"],
    # type_checking = True,
    deps = [
        ":collective_skew_hlo",
        ":time_breakdown",
    ],
)

py_library(
    name = "collective_skew_hlo",
    srcs = ["collective_skew_hlo.py"],
    # type_checking = True,
)

py_library(
    name = "collective_skew_xspace",
    srcs = ["collective_skew_xspace.py"],
    # type_checking = True,
    deps = [
        ":collective_skew",
        ":time_breakdown",
        ":trace_selection",
        "//plugin/xprof:profile_data",  # buildcleaner: keep
    ],
)

py_library(
    name = "events_db_queries",
    srcs = ["events_db_queries.py"],
    # type_checking = True,
)

py_library(
    name = "kernel_utilization_utils",
    srcs = ["kernel_utilization_utils.py"],
    # type_checking = True,
)
