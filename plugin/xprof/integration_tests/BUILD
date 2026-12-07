# Description:
#  Integration test package
load("@rules_python//python:py_library.bzl", "py_library")
load("//plugin/xprof/build_utils:pytype.default.bzl", "pytype_strict_library")

visibility = ["//plugin:internal"]

package(
    default_visibility = visibility,
    licenses = ["notice"],  # Apache 2.0
)

py_library(
    name = "tf_mnist",
    srcs = ["tf_mnist.py"],
    # type_checking = True,
    visibility = visibility,
    deps = [],
)

py_library(
    name = "tf_profiler_session",
    srcs = ["tf_profiler_session.py"],
    # type_checking = True,
    visibility = visibility,
    deps = [],
)

filegroup(
    name = "resources",
    srcs = [
        "__init__.py",
    ],
)
