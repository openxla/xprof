load("//plugin/xprof/build_utils:pytype.default.bzl", "pytype_library", "pytype_strict_binary", "pytype_strict_contrib_test", "pytype_strict_library")

package(default_visibility = ["@org_xprof//plugin:__subpackages__"])

licenses(["notice"])

pytype_strict_library(
    name = "numerical_generator",
    srcs = ["numerical_generator.py"],
)

pytype_strict_library(
    name = "ulp",
    srcs = ["ulp.py"],
)

pytype_strict_library(
    name = "rel_l2",
    srcs = ["rel_l2.py"],
)

pytype_strict_library(
    name = "sqnr_stats",
    srcs = ["sqnr_stats.py"],
)

# JAX backend of the SQNR tile stats. `:sqnr` loads it at run time for JAX
# arrays and does not depend on it, so `:sqnr` needs no JAX. `:xparity` and
# `:xparity_cli_lib` ship it.
pytype_strict_library(
    name = "sqnr_stats_jax",
    srcs = ["sqnr_stats_jax.py"],
    deps = [":sqnr_stats"],
)

# Optional PyTorch backend of the SQNR tile stats. `sqnr` loads it only for
# PyTorch inputs, so `:sqnr` and the wheel do not depend on it.
pytype_strict_library(
    name = "sqnr_stats_torch",
    srcs = ["sqnr_stats_torch.py"],
    deps = [":sqnr_stats"],
)

pytype_strict_library(
    name = "sqnr",
    srcs = ["sqnr.py"],
    deps = [":sqnr_stats"],
)

pytype_strict_library(
    name = "numerical_validator",
    srcs = ["numerical_validator.py"],
    deps = [
        ":numerical_generator",
        ":rel_l2",
        ":sqnr",
        ":ulp",
        "@absl_py//absl/logging",
    ],
)

pytype_strict_library(
    name = "xparity_tool",
    srcs = ["xparity_tool.py"],
    deps = [
        ":numerical_generator",
        ":numerical_validator",
        ":rel_l2",
        ":sqnr",
    ],
)

pytype_strict_library(
    name = "xparity",
    srcs = ["__init__.py"],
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

pytype_strict_library(
    name = "xparity_cli_lib",
    srcs = ["xparity_cli.py"],
    deps = [
        # `sqnr` loads it at run time for JAX arrays. This also puts it in the
        # pip package.
        ":sqnr_stats_jax",  # build_cleaner: keep
        ":xparity_tool",
        "@pypi//absl_py",
        "@absl_py//absl/flags",
        "@pypi//fire",
    ],
)

pytype_strict_binary(
    name = "xparity_cli",
    srcs = ["xparity_cli.py"],
    main = "xparity_cli.py",
    deps = [
        ":xparity_cli_lib",
    ],
)
