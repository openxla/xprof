load("@rules_python//python:py_binary.bzl", "py_binary")
load("@rules_python//python:py_library.bzl", "py_library")
load("//plugin/xprof/build_utils:pytype.default.bzl", "pytype_library", "pytype_strict_binary", "pytype_strict_contrib_test", "pytype_strict_library")

package(default_visibility = ["@org_xprof//plugin:__subpackages__"])

licenses(["notice"])

py_library(
    name = "numerical_generator",
    srcs = ["numerical_generator.py"],
)

py_library(
    name = "ulp",
    srcs = ["ulp.py"],
)

py_library(
    name = "rel_l2",
    srcs = ["rel_l2.py"],
)

py_library(
    name = "sqnr_stats",
    srcs = ["sqnr_stats.py"],
)

# Imports only ml_dtypes and NumPy, so harnesses can carry it inline.
py_library(
    name = "dump_format",
    srcs = ["dump_format.py"],
)

# JAX backend of the SQNR tile stats. `:sqnr` loads it at run time for JAX
# arrays and does not depend on it, so `:sqnr` needs no JAX. `:xparity` and
# `:xparity_cli_lib` ship it.
py_library(
    name = "sqnr_stats_jax",
    srcs = ["sqnr_stats_jax.py"],
    # type_checking = True,
    deps = [":sqnr_stats"],
)

# Optional PyTorch backend of the SQNR tile stats. `sqnr` loads it only for
# PyTorch inputs, so `:sqnr` does not depend on it. The open source build has
# no PyTorch dependency, and the open source wheel ships this module.
py_library(
    name = "sqnr_stats_torch",
    srcs = ["sqnr_stats_torch.py"],
    # type_checking = True,
    deps = [":sqnr_stats"],
)

py_library(
    name = "sqnr",
    srcs = ["sqnr.py"],
    # type_checking = True,
    deps = [":sqnr_stats"],
)

py_library(
    name = "numerical_validator",
    srcs = ["numerical_validator.py"],
    # type_checking = True,
    deps = [
        ":numerical_generator",
        ":rel_l2",
        ":sqnr",
        ":ulp",
        "@absl_py//absl/logging",
    ],
)

py_library(
    name = "xparity_tool",
    srcs = ["xparity_tool.py"],
    # type_checking = True,
    deps = [
        ":numerical_generator",
        ":numerical_validator",
        ":rel_l2",
        ":sqnr",
    ],
)

py_library(
    name = "xparity",
    srcs = ["__init__.py"],
    # type_checking = True,
    deps = [
        ":numerical_generator",
        ":numerical_validator",
        ":rel_l2",
        ":sqnr",
        # `sqnr` loads it at run time for JAX arrays.
        ":sqnr_stats_jax",  # build_cleaner: keep
        ":ulp",
        ":xparity_tool",
    ],
)

py_library(
    name = "xparity_cli_lib",
    srcs = ["xparity_cli.py"],
    # type_checking = True,
    deps = [
        # `sqnr` loads it at run time for JAX arrays. This also puts it in the
        # pip package.
        ":sqnr_stats_jax",  # build_cleaner: keep
        ":xparity_tool",
        "@pypi//absl_py",
        "@absl_py//absl/flags",
        "@pypi//fire",
        "//plugin/xprof/xparity/formal:findings",
        "//plugin/xprof/xparity/formal:formal_cli",
    ],
)

py_binary(
    name = "xparity_cli",
    srcs = ["xparity_cli.py"],
    main = "xparity_cli.py",
    # type_checking = True,
    deps = [
        ":xparity_cli_lib",
    ],
)

py_library(
    name = "sqnr_replay_lib",
    srcs = ["sqnr_replay.py"],
    # type_checking = True,
    deps = [
        ":dump_format",
        ":sqnr",
        ":ulp",
        "@absl_py//absl/flags",
        "@pypi//absl_py",
    ],
)

py_binary(
    name = "sqnr_replay",
    srcs = ["sqnr_replay.py"],
    main = "sqnr_replay.py",
    # type_checking = True,
    deps = [":sqnr_replay_lib"],
)
