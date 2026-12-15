load("@rules_python//python:py_test.bzl", "py_test")

package(
    default_visibility = ["//visibility:private"],
    licenses = ["notice"],  # Apache 2.0
)

# Example Dockerfile, GKE manifests and launch scripts for running the XLoop
# Engine on Cloud TPU. The wheel ships them as package data. The test is not
# shipped.
filegroup(
    name = "deploy_files",
    srcs = glob(
        ["**"],
        exclude = [
            "BUILD",
            "*_test.py",
        ],
    ),
    visibility = ["@org_xprof//plugin:__subpackages__"],
)

py_test(
    name = "deploy_files_test",
    srcs = ["deploy_files_test.py"],
    # The test reads xloop_cli.py as text, for the CLI's flags.
    data = [
        ":deploy_files",
        "//plugin/xprof/xloop:xloop_cli",
    ],
    # type_checking = True,
    deps = [
        "//plugin/xprof/xloop:doctor_lib",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)
