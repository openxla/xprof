# Description:
#   A collection of classes to bypass Tensorboard dependencies.

load("@rules_python//python:defs.bzl", "py_test")
load("@rules_python//python:py_library.bzl", "py_library")
load("//plugin/xprof/build_utils:pytype.default.bzl", "pytype_library", "pytype_strict_binary", "pytype_strict_contrib_test", "pytype_strict_library")

visibility = ["//plugin:internal"]

package(
    default_visibility = visibility,
    licenses = ["notice"],  # Apache 2.0
)

py_library(
    name = "tensorboard_shim",
    srcs = ["tensorboard_shim.py"],
    # strict_deps = False,
    # type_checking = False,
    deps = [
        ":all_libs",
    ],
)

py_library(
    name = "all_libs",
    # strict_deps = False,
    # type_checking = False,
    deps = [
        ":base_plugin",
        ":context",
        ":data_provider",
        ":plugin_asset_util",
        ":plugin_event_multiplexer",
    ],
)

py_library(
    name = "base_plugin",
    srcs = ["base_plugin.py"],
    # strict_deps = False,
    # type_checking = True,
    deps = [":plugin_event_multiplexer"],
)

py_library(
    name = "plugin_event_multiplexer",
    srcs = ["plugin_event_multiplexer.py"],
    # strict_deps = False,
    # type_checking = False,
    deps = [
        ":plugin_asset_util",
        "@pypi//etils",
    ],
)

py_library(
    name = "data_provider",
    srcs = ["data_provider.py"],
    # strict_deps = False,
    # type_checking = False,
)

py_library(
    name = "plugin_asset_util",
    srcs = ["plugin_asset_util.py"],
)

py_library(
    name = "context",
    srcs = ["context.py"],
)

py_test(
    name = "plugin_asset_util_test",
    srcs = ["plugin_asset_util_test.py"],
    # strict_deps = False,
    # type_checking = False,
    deps = [
        ":plugin_asset_util",
        "//third_party/py/fsspec",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)
