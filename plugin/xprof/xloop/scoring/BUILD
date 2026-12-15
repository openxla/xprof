# Scoring of XLoop results under an eval-owned scoring policy.

load("@rules_python//python:py_library.bzl", "py_library")
load("@rules_python//python:py_test.bzl", "py_test")

package(
    default_visibility = [
        "//plugin:internal",
        "@org_xprof//plugin:__subpackages__",
    ],
    licenses = ["notice"],  # Apache 2.0
)

exports_files(["default_policy.textproto"])

# Fixtures that the pip package ships, as setup.py lists them.
filegroup(
    name = "testdata_files",
    srcs = glob(["testdata/*.json"]),
)

py_library(
    name = "estimator_lib",
    srcs = ["estimator_lib.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/protobuf:xloop_item_proto_py",
        "//plugin/xprof/xloop:summarize_results_lib",
    ],
)

py_library(
    name = "reward_lib",
    srcs = ["reward_lib.py"],
    # type_checking = True,
)

py_library(
    name = "scoring_lib",
    srcs = ["scoring_lib.py"],
    data = ["default_policy.textproto"],
    # type_checking = True,
    deps = [
        ":estimator_lib",
        ":reward_lib",
        "//plugin/xprof/protobuf:xloop_item_proto_py",
        "//plugin/xprof/xloop:input_utils",
        "//plugin/xprof/xloop:kernel_result_lib",
        "//plugin/xprof/xloop:summarize_results_lib",
        "@pypi//protobuf",
    ],
)

py_library(
    name = "scoring_test_util",
    testonly = True,
    srcs = ["scoring_test_util.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/protobuf:xloop_item_proto_py",
        "@pypi//protobuf",
    ],
)

py_test(
    name = "estimator_lib_test",
    srcs = ["estimator_lib_test.py"],
    # type_checking = True,
    deps = [
        ":estimator_lib",
        "//plugin/xprof/xloop:summarize_results_lib",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "reward_lib_test",
    srcs = ["reward_lib_test.py"],
    # type_checking = True,
    deps = [
        ":reward_lib",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "scoring_lib_test",
    srcs = ["scoring_lib_test.py"],
    data = ["testdata/kernel_result_before_oracle.json"],
    # type_checking = True,
    deps = [
        ":scoring_lib",
        ":scoring_test_util",
        "//plugin/xprof/protobuf:xloop_item_proto_py",
        "//plugin/xprof/xloop:baseline_lib",
        "//plugin/xprof/xloop:summarize_results_lib",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
        "@pypi//protobuf",
    ],
)

py_test(
    name = "paired_ratio_policy_test",
    srcs = ["paired_ratio_policy_test.py"],
    # type_checking = True,
    deps = [
        ":scoring_lib",
        ":scoring_test_util",
        "//plugin/xprof/protobuf:xloop_item_proto_py",
        "@absl_py//absl/testing:absltest",
    ],
)
