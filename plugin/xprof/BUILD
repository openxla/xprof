load("@aspect_bazel_lib//lib:copy_to_bin.bzl", "copy_to_bin")

# Description:
#  TensorBoard plugin for the performance profiling.
package(default_visibility = ["//plugin:internal"])

licenses(["notice"])  # Apache 2.0

py_library(
    name = "profile_io",
    srcs = ["profile_io.py"],
    deps = [
        "@pypi//etils",
    ],
)

py_library(
    name = "profile_plugin",
    srcs = ["profile_plugin.py"],
    deps = [
        "@org_tensorflow_tensorboard//tensorboard/backend/event_processing:plugin_asset_util",
        "@org_tensorflow_tensorboard//tensorboard/plugins:base_plugin",
        "@org_xprof//plugin/xprof/convert:all_libs",
        "@org_xprof//plugin/xprof/protobuf:protos_all_py",
        "@org_xprof//plugin/xprof/standalone:tensorboard_shim",
        "@org_xprof//xprof/convert/events_db/python:pywrap_events_db_c_api_py",
        "@org_xprof//xprof/pywrap:_pywrap_profiler_plugin",
        "@pypi//etils",
        "@pypi//werkzeug",
    ],
)

py_library(
    name = "profile_plugin_test_utils",
    srcs = ["profile_plugin_test_utils.py"],
    deps = [
        ":profile_plugin",
        "@org_pocoo_werkzeug",
        "@org_xprof//plugin/xprof/protobuf:protos_all_py",
        "@org_xprof//plugin/xprof/standalone:tensorboard_shim",
        "@pypi//werkzeug",
    ],
)

py_test(
    name = "profile_plugin_with_tb_test",
    srcs = ["profile_plugin_test.py"],
    imports = [".."],
    main = "profile_plugin_test.py",
    deps = [
        ":profile_plugin",
        ":profile_plugin_test_utils",
        "@org_tensorflow_tensorboard//tensorboard:context",
        "@org_tensorflow_tensorboard//tensorboard/backend/event_processing:data_provider",
        "@org_tensorflow_tensorboard//tensorboard/backend/event_processing:event_multiplexer",
        "@org_tensorflow_tensorboard//tensorboard/backend/event_processing:plugin_asset_util",
        "@org_tensorflow_tensorboard//tensorboard/plugins:base_plugin",
        "@org_xprof//plugin/xprof/protobuf:protos_all_py",
        "@org_xprof//plugin/xprof/standalone:tensorboard_shim",
        "@pypi//absl-py",
    ],
)

py_test(
    name = "profile_plugin_without_tb_test",
    srcs = ["profile_plugin_test.py"],
    imports = [".."],
    main = "profile_plugin_test.py",
    deps = [
        ":profile_plugin",
        ":profile_plugin_test_utils",
        "@org_xprof//plugin/xprof/protobuf:protos_all_py",
        "@org_xprof//plugin/xprof/standalone:tensorboard_shim",
        "@pypi//absl-py",
    ],
)

py_library(
    name = "profile_plugin_loader",
    srcs = ["profile_plugin_loader.py"],
    deps = [
        ":profile_plugin",
        "@org_xprof//plugin/xprof/standalone:tensorboard_shim",
    ],
)

py_library(
    name = "server",
    srcs = ["server.py"],
    deps = [
        ":profile_plugin",
        ":profile_plugin_loader",
        "@org_xprof//plugin/xprof/standalone:tensorboard_shim",
    ],
)

py_library(
    name = "version",
    srcs = ["version.py"],
)

copy_to_bin(
    name = "resources",
    srcs = [
        "__init__.py",
        "static/index.html",
        "static/index.js",
        "static/material_symbols_outlined.woff2",
        "static/materialicons.woff2",
    ],
    visibility = ["//visibility:public"],
)

py_test(
    name = "profile_io_test",
    srcs = ["profile_io_test.py"],
    imports = [".."],
    main = "profile_io_test.py",
    deps = [
        ":profile_io",
        "@pypi//absl-py",
    ],
)

py_library(
    name = "profile_data",
    srcs = ["profile_data.py"],
    deps = [
        "@org_xprof//xprof/pywrap:_pywrap_profiler_plugin",
        "@pypi//etils",
    ],
)

py_test(
    name = "profile_data_test",
    srcs = ["profile_data_test.py"],
    imports = [".."],
    main = "profile_data_test.py",
    deps = [
        ":profile_data",
        "@pypi//absl-py",
        "@tsl//tsl/profiler/protobuf:xplane_proto_py",
    ],
)
