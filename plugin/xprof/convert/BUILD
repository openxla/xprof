# Description:
#   Converter from protobuf to gviz/json formats.

load("@rules_python//python:defs.bzl", "py_library", "py_test")

visibility = ["//plugin:internal"]

package(
    default_visibility = visibility,
    licenses = ["notice"],  # Apache 2.0
)

py_library(
    name = "all_libs",
    # strict_deps = False,
    # type_checking = False,
    deps = [
        ":counter_extractor",
        ":raw_to_tool_data",
        ":trace_events_json",
    ],
)

py_library(
    name = "trace_events_json",
    srcs = ["trace_events_json.py"],
    # strict_deps = False,
    # type_checking = False,
    deps = [
        "@pypi//six",
    ],
)

py_test(
    name = "trace_events_json_test",
    size = "small",
    srcs = ["trace_events_json_test.py"],
    main = "trace_events_json_test.py",
    # strict_deps = False,
    # type_checking = False,
    deps = [
        ":trace_events_json",
        "//:expect_tensorflow_installed",
        "//plugin/xprof/protobuf:trace_events_old_proto_py",
        "//third_party/py/google/protobuf",
        "//third_party/py/google/protobuf:use_fast_cpp_protos",  # Automatically added go/proto_python_upb_flip
        "@pypi//absl-py",  # build_cleaner: keep; go/disable_tf2
    ],
)

py_library(
    name = "raw_to_tool_data",
    srcs = [
        "raw_to_tool_data.py",
    ],
    # strict_deps = False,
    # type_checking = False,
    visibility = visibility,
    deps = [
        ":csv_writer",
        ":trace_events_json",
        "//plugin/xprof/protobuf:trace_events_old_proto_py",
        "@org_xprof//xprof/pywrap:_pywrap_profiler_plugin",
    ],
)

py_library(
    name = "counter_extractor",
    srcs = ["counter_extractor.py"],
    data = ["@org_xprof//xprof/utils:tpu_counter_ids_headers"],
    # strict_deps = False,
    # type_checking = False,
)

py_test(
    name = "counter_extractor_test",
    srcs = ["counter_extractor_test.py"],
    # strict_deps = False,
    # type_checking = False,
    deps = [
        ":counter_extractor",
        "@absl_py//absl/testing:absltest",
    ],
)

py_test(
    name = "raw_to_tool_data_test",
    srcs = ["raw_to_tool_data_test.py"],
    # strict_deps = False,
    # type_checking = False,
    deps = [
        ":raw_to_tool_data",
        "//:expect_tensorflow_installed",
    ],
)

py_library(
    name = "csv_writer",
    srcs = ["csv_writer.py"],
    # strict_deps = False,
    # type_checking = False,
)

py_test(
    name = "csv_writer_test",
    srcs = ["csv_writer_test.py"],
    # strict_deps = False,
    # type_checking = False,
    deps = [":csv_writer"],
)
