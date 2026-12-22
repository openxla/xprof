load("@rules_python//python:py_library.bzl", "py_library")
load("//plugin/xprof/build_utils:pytype.default.bzl", "pytype_library", "pytype_strict_binary", "pytype_strict_contrib_test", "pytype_strict_library")

package(default_visibility = ["@org_xprof//plugin:__subpackages__"])

licenses(["notice"])

py_library(
    name = "findings",
    srcs = ["findings.py"],
    # type_checking = True,
)

py_library(
    name = "jaxpr_util",
    srcs = ["jaxpr_util.py"],
    # type_checking = True,
    deps = [":findings"],
)

py_library(
    name = "precision_lint",
    srcs = ["precision_lint.py"],
    # type_checking = True,
    deps = [
        ":findings",
        ":jaxpr_util",
        ":precision_sources",
    ],
)

py_library(
    name = "precision_sources",
    srcs = ["precision_sources.py"],
    # type_checking = True,
    deps = [":jaxpr_util"],
)

py_library(
    name = "output_collision",
    srcs = ["output_collision.py"],
    # type_checking = True,
    deps = [
        ":findings",
        ":jaxpr_util",
    ],
)

py_library(
    name = "interpret_sweep",
    srcs = ["interpret_sweep.py"],
    # type_checking = True,
    deps = [
        ":findings",
        ":jaxpr_util",
        ":kernel_run",
        "@absl_py//absl/logging",
    ],
)

py_library(
    name = "api",
    srcs = ["api.py"],
    # type_checking = True,
    deps = [
        ":findings",
        ":interpret_sweep",
        ":jaxpr_util",
        ":metamorphic",
        ":output_collision",
        ":precision_lint",
        ":rounding_bound",
    ],
)

py_library(
    name = "kernel_loader",
    srcs = ["kernel_loader.py"],
    # type_checking = True,
    deps = [":findings"],
)

py_library(
    name = "kernel_run",
    srcs = ["kernel_run.py"],
    # type_checking = True,
    deps = [
        ":jaxpr_util",
        ":kernel_loader",
        "@absl_py//absl/logging",
    ],
)

py_library(
    name = "jaxpr_eval",
    srcs = ["jaxpr_eval.py"],
    # type_checking = True,
    deps = [":jaxpr_util"],
)

py_library(
    name = "rounding_bound",
    srcs = ["rounding_bound.py"],
    # type_checking = True,
    deps = [
        ":findings",
        ":jaxpr_eval",
        ":jaxpr_util",
        ":kernel_run",
        ":precision_lint",
    ],
)

py_library(
    name = "metamorphic",
    srcs = ["metamorphic.py"],
    # type_checking = True,
    deps = [
        ":findings",
        ":jaxpr_eval",
        ":jaxpr_util",
        ":kernel_run",
    ],
)

py_library(
    name = "formal_cli",
    srcs = ["formal_cli.py"],
    # type_checking = True,
    deps = [
        ":api",
        ":findings",
        ":kernel_loader",
    ],
)
