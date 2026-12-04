# load("//third_party/bazel_rules/rules_cc/cc:cc_library.bzl", "cc_library")
# load("//third_party/bazel_rules/rules_cc/cc:cc_test.bzl", "cc_test")

package(
    # copybara:uncomment default_applicable_licenses = ["//third_party/tensorflow:license"],
    default_visibility = [
        "//xprof:__subpackages__",
    ],
    licenses = ["notice"],
)

cc_library(
    name = "htv_track_classifier",
    srcs = ["htv_track_classifier.cc"],
    hdrs = ["htv_track_classifier.h"],
    deps = [
        "//plugin/xprof/protobuf:trace_data_response_proto_cc",
        "@com_google_absl//absl/strings",
        "@com_google_absl//absl/strings:string_view",
        "@xla//xla/tsl/profiler/utils:tpu_xplane_utils",
        "@xla//xla/tsl/profiler/utils:xplane_schema",
    ],
)

cc_test(
    name = "htv_track_classifier_test",
    srcs = ["htv_track_classifier_test.cc"],
    deps = [
        ":htv_track_classifier",
        "//plugin/xprof/protobuf:trace_data_response_proto_cc",
        "@com_google_absl//absl/strings",
        "@com_google_googletest//:gtest_main",
        "@xla//xla/tsl/profiler/utils:xplane_schema",
    ],
)
