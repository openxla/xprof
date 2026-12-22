load("@rules_python//python:py_binary.bzl", "py_binary")
load("@rules_python//python:py_library.bzl", "py_library")
load("@rules_python//python:py_test.bzl", "py_test")
load("//plugin/xprof/build_utils:pytype.default.bzl", "pytype_library", "pytype_strict_binary", "pytype_strict_contrib_test", "pytype_strict_library")

package(default_visibility = ["//plugin/xprof:__subpackages__"])

licenses(["notice"])

py_test(
    name = "attention_inputs_test",
    srcs = ["attention_inputs_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity:numerical_generator",
        "//plugin/xprof/xparity:numerical_validator",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "bitwise_contract_test",
    srcs = ["bitwise_contract_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity:numerical_generator",
        "//plugin/xprof/xparity:numerical_validator",
        "//plugin/xprof/xparity:xparity_tool",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "compact_verdict_test",
    srcs = ["compact_verdict_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity:xparity_cli_lib",
        "//plugin/xprof/xparity:xparity_tool",
        "@absl_py//absl/testing:absltest",
    ],
)

py_test(
    name = "dump_format_test",
    srcs = ["dump_format_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity:dump_format",
        "@absl_py//absl/testing:absltest",
    ],
)

py_test(
    name = "pytree_outputs_test",
    srcs = ["pytree_outputs_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity:numerical_validator",
        "//plugin/xprof/xparity:xparity_tool",
        "@absl_py//absl/testing:absltest",
    ],
)

py_test(
    name = "failure_replay_test",
    srcs = ["failure_replay_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity:numerical_generator",
        "//plugin/xprof/xparity:numerical_validator",
        "//plugin/xprof/xparity:xparity_cli_lib",
        "//plugin/xprof/xparity:xparity_tool",
        "@absl_py//absl/testing:absltest",
    ],
)

py_test(
    name = "rel_l2_test",
    srcs = ["rel_l2_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity:rel_l2",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "sqnr_test",
    srcs = ["sqnr_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity:sqnr",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "row_rel_l2_contract_test",
    srcs = ["row_rel_l2_contract_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity:numerical_validator",
        "//plugin/xprof/xparity:rel_l2",
        "//plugin/xprof/xparity:xparity_cli_lib",
        "//plugin/xprof/xparity:xparity_tool",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "sqnr_contract_validator_test",
    srcs = ["sqnr_contract_validator_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity",
        "//plugin/xprof/xparity:numerical_validator",
        "//plugin/xprof/xparity:sqnr",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "sqnr_contract_cli_test",
    srcs = ["sqnr_contract_cli_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity:sqnr",
        "//plugin/xprof/xparity:xparity_cli_lib",
        "//plugin/xprof/xparity:xparity_tool",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "regime_coverage_test",
    srcs = ["regime_coverage_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity:numerical_generator",
        "//plugin/xprof/xparity:numerical_validator",
        "//plugin/xprof/xparity:xparity_tool",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "fp4_outputs_test",
    srcs = ["fp4_outputs_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity:numerical_validator",
        "//plugin/xprof/xparity:ulp",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "numerical_generator_test",
    srcs = ["numerical_generator_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity:numerical_generator",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "numerical_validator_test",
    srcs = ["numerical_validator_test.py"],
    shard_count = 4,
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity:numerical_generator",
        "//plugin/xprof/xparity:numerical_validator",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "xparity_cli_test",
    srcs = ["xparity_cli_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity",
        "//plugin/xprof/xparity:numerical_generator",
        "//plugin/xprof/xparity:numerical_validator",
        "//plugin/xprof/xparity:xparity_cli_lib",
        "//plugin/xprof/xparity:xparity_tool",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "tolerance_dilemma_test",
    srcs = ["tolerance_dilemma_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity:numerical_generator",
        "//plugin/xprof/xparity:numerical_validator",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "ulp_test",
    srcs = ["ulp_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity:numerical_validator",
        "//plugin/xprof/xparity:ulp",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "tolerance_headroom_test",
    srcs = ["tolerance_headroom_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity:numerical_validator",
        "//plugin/xprof/xparity:xparity_tool",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "sqnr_checks_test",
    srcs = ["sqnr_checks_test.py"],
    shard_count = 4,
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity:numerical_generator",
        "//plugin/xprof/xparity:numerical_validator",
        "//plugin/xprof/xparity:sqnr",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_library(
    name = "sqnr_head_to_head_heldout",
    testonly = True,
    srcs = ["sqnr_head_to_head_heldout.py"],
    # type_checking = True,
    deps = ["//plugin/xprof/xparity:sqnr"],
)

py_library(
    name = "sqnr_head_to_head_lib",
    testonly = True,
    srcs = ["sqnr_head_to_head.py"],
    # type_checking = True,
    deps = [
        ":sqnr_head_to_head_heldout",
        "//plugin/xprof/xparity:numerical_generator",
        "//plugin/xprof/xparity:sqnr",
        "//plugin/xprof/xparity:sqnr_stats",
        "//plugin/xprof/xparity:sqnr_stats_jax",
        "//plugin/xprof/xparity:sqnr_stats_torch",
        "@absl_py//absl/flags",
        "@pypi//absl_py",
    ],
)

py_binary(
    name = "sqnr_head_to_head",
    testonly = True,
    srcs = ["sqnr_head_to_head.py"],
    main = "sqnr_head_to_head.py",
    # type_checking = True,
    deps = [":sqnr_head_to_head_lib"],
)

py_test(
    name = "sqnr_head_to_head_test",
    size = "large",
    srcs = ["sqnr_head_to_head_test.py"],
    # type_checking = True,
    deps = [
        ":sqnr_head_to_head_heldout",
        ":sqnr_head_to_head_lib",
        "//plugin/xprof/xparity:sqnr",
        "//plugin/xprof/xparity:sqnr_stats",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_library(
    name = "sqnr_baseline_lib",
    testonly = True,
    srcs = ["sqnr_baseline.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity:sqnr",
        "@absl_py//absl/flags",
        "@pypi//absl_py",
    ],
)

py_binary(
    name = "sqnr_baseline",
    testonly = True,
    srcs = ["sqnr_baseline.py"],
    main = "sqnr_baseline.py",
    # type_checking = True,
    deps = [":sqnr_baseline_lib"],
)

py_test(
    name = "sqnr_baseline_test",
    srcs = ["sqnr_baseline_test.py"],
    # type_checking = True,
    deps = [
        ":sqnr_baseline_lib",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:flagsaver",
        "@pypi//absl_py",
    ],
)

py_library(
    name = "sqnr_h2h_compare_lib",
    testonly = True,
    srcs = ["sqnr_h2h_compare.py"],
    # type_checking = True,
    deps = [
        "@absl_py//absl/flags",
        "@pypi//absl_py",
    ],
)

py_binary(
    name = "sqnr_h2h_compare",
    testonly = True,
    srcs = ["sqnr_h2h_compare.py"],
    main = "sqnr_h2h_compare.py",
    # type_checking = True,
    deps = [":sqnr_h2h_compare_lib"],
)

py_test(
    name = "sqnr_h2h_compare_test",
    srcs = ["sqnr_h2h_compare_test.py"],
    # type_checking = True,
    deps = [
        ":sqnr_h2h_compare_lib",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:flagsaver",
        "@pypi//absl_py",
    ],
)

py_test(
    name = "sqnr_replay_test",
    srcs = ["sqnr_replay_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity:dump_format",
        "//plugin/xprof/xparity:sqnr_replay_lib",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:flagsaver",
    ],
)

py_test(
    name = "sqnr_stats_jax_test",
    srcs = ["sqnr_stats_jax_test.py"],
    shard_count = 6,
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity:sqnr",
        "//plugin/xprof/xparity:sqnr_stats",
        "//plugin/xprof/xparity:sqnr_stats_jax",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "sqnr_stats_test",
    srcs = ["sqnr_stats_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity:sqnr",
        "//plugin/xprof/xparity:sqnr_stats",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "formal_checks_test",
    srcs = ["formal_checks_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity/formal:api",
        "//plugin/xprof/xparity/formal:findings",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "formal_static_edge_test",
    srcs = ["formal_static_edge_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity/formal:api",
        "//plugin/xprof/xparity/formal:findings",
        "//plugin/xprof/xparity/formal:jaxpr_util",
        "//plugin/xprof/xparity/formal:output_collision",
        "//plugin/xprof/xparity/formal:precision_lint",
        "//plugin/xprof/xparity/formal:precision_sources",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "formal_precision_sources_test",
    srcs = ["formal_precision_sources_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity/formal:jaxpr_util",
        "//plugin/xprof/xparity/formal:precision_sources",
        "@absl_py//absl/testing:absltest",
    ],
)

py_test(
    name = "formal_interpret_sweep_rules_test",
    size = "medium",
    srcs = ["formal_interpret_sweep_rules_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity/formal:api",
        "//plugin/xprof/xparity/formal:findings",
        "//plugin/xprof/xparity/formal:interpret_sweep",
        "@absl_py//absl/testing:absltest",
    ],
)

py_test(
    name = "formal_interpret_sweep_test",
    size = "medium",
    srcs = ["formal_interpret_sweep_test.py"],
    shard_count = 4,
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity:xparity_cli_lib",
        "//plugin/xprof/xparity/formal:api",
        "//plugin/xprof/xparity/formal:findings",
        "//plugin/xprof/xparity/formal:interpret_sweep",
        "//plugin/xprof/xparity/formal:jaxpr_util",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "formal_rounding_metamorphic_test",
    size = "medium",
    srcs = ["formal_rounding_metamorphic_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity/formal:api",
        "//plugin/xprof/xparity/formal:findings",
        "//plugin/xprof/xparity/formal:kernel_run",
        "//plugin/xprof/xparity/formal:metamorphic",
        "//plugin/xprof/xparity/formal:rounding_bound",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "formal_cli_test",
    srcs = ["formal_cli_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity:xparity_cli_lib",
        "//plugin/xprof/xparity/formal:api",
        "//plugin/xprof/xparity/formal:findings",
        "//plugin/xprof/xparity/formal:formal_cli",
        "@absl_py//absl/testing:absltest",
    ],
)

py_test(
    name = "formal_framework_test",
    srcs = ["formal_framework_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity/formal:api",
        "//plugin/xprof/xparity/formal:findings",
        "//plugin/xprof/xparity/formal:jaxpr_util",
        "//plugin/xprof/xparity/formal:kernel_loader",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "formal_rounding_bound_edge_test",
    size = "medium",
    srcs = ["formal_rounding_bound_edge_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity/formal:findings",
        "//plugin/xprof/xparity/formal:jaxpr_eval",
        "//plugin/xprof/xparity/formal:jaxpr_util",
        "//plugin/xprof/xparity/formal:kernel_run",
        "//plugin/xprof/xparity/formal:rounding_bound",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "formal_metamorphic_edge_test",
    size = "medium",
    srcs = ["formal_metamorphic_edge_test.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/xparity/formal:findings",
        "//plugin/xprof/xparity/formal:jaxpr_eval",
        "//plugin/xprof/xparity/formal:kernel_run",
        "//plugin/xprof/xparity/formal:metamorphic",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)
