load("@rules_python//python:py_binary.bzl", "py_binary")
load("@rules_python//python:py_library.bzl", "py_library")
load("@rules_python//python:py_test.bzl", "py_test")
load("//plugin/xprof/build_utils:pytype.default.bzl", "pytype_library", "pytype_strict_binary", "pytype_strict_contrib_test", "pytype_strict_library")

package(
    # copybara:uncomment default_applicable_licenses = ["//xprof:license"],
    default_visibility = ["//visibility:private"],
    licenses = ["notice"],
)

py_library(
    name = "xspace_to_parquet_lib",
    srcs = ["xspace_to_parquet.py"],
    # type_checking = True,
    deps = [
        "//third_party/py/absl:app",
        "@absl_py//absl/flags",
        "@org_xprof//xprof/convert/events_db/python:events_db",
        "@pypi//etils",
    ],
)

py_binary(
    name = "xspace_to_parquet",
    srcs = ["xspace_to_parquet.py"],
    # type_checking = True,
    deps = [
        ":xspace_to_parquet_lib",
    ],
)

py_test(
    name = "xspace_to_parquet_test",
    srcs = ["xspace_to_parquet_test.py"],
    # type_checking = True,
    deps = [
        ":xspace_to_parquet_lib",
        "//third_party/py/absl:app",
        "@absl_py//absl/flags",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:flagsaver",
        "@org_xprof//xprof/convert/events_db/python:events_db",
        "@pypi//etils",
    ],
)

py_library(
    name = "count_zero_self_time_events_lib",
    srcs = ["count_zero_self_time_events.py"],
    # type_checking = True,
    deps = [
        "//third_party/py/absl:app",
        "@org_xprof//xprof/convert/events_db/python:events_db",
        "@pypi//etils",
    ],
)

py_binary(
    name = "count_zero_self_time_events",
    srcs = ["count_zero_self_time_events.py"],
    # type_checking = True,
    deps = [
        ":count_zero_self_time_events_lib",
    ],
)

py_test(
    name = "count_zero_self_time_events_test",
    srcs = ["count_zero_self_time_events_test.py"],
    data = ["@org_xprof//xprof/convert/events_db/examples/test_data:test.xplane.pb"],
    # type_checking = True,
    deps = [
        ":count_zero_self_time_events_lib",
        "//third_party/py/absl:app",
        "@absl_py//absl/flags",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:flagsaver",
        "@pypi//etils",
        "@rules_python//python/runfiles",
    ],
)

py_library(
    name = "zero_self_time_ratio_lib",
    srcs = ["zero_self_time_ratio.py"],
    # type_checking = True,
    deps = [
        "//third_party/py/absl:app",
        "@org_xprof//xprof/convert/events_db/python:events_db",
        "@pypi//etils",
    ],
)

py_binary(
    name = "zero_self_time_ratio",
    srcs = ["zero_self_time_ratio.py"],
    # type_checking = True,
    deps = [
        ":zero_self_time_ratio_lib",
    ],
)

py_test(
    name = "zero_self_time_ratio_test",
    srcs = ["zero_self_time_ratio_test.py"],
    data = ["@org_xprof//xprof/convert/events_db/examples/test_data:test.xplane.pb"],
    # type_checking = True,
    deps = [
        ":zero_self_time_ratio_lib",
        "//third_party/py/absl:app",
        "@absl_py//absl/flags",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:flagsaver",
        "@pypi//etils",
        "@rules_python//python/runfiles",
    ],
)
