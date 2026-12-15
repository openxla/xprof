# XLoop Engine: microbenchmarking for JAX functions and Pallas kernels.

load("@rules_python//python:py_binary.bzl", "py_binary")
load("@rules_python//python:py_library.bzl", "py_library")
load("@rules_python//python:py_test.bzl", "py_test")

package(
    default_visibility = [
        "//plugin:internal",
        "@org_xprof//plugin:__subpackages__",
    ],
    licenses = ["notice"],  # Apache 2.0
)

# Calibration items that the wheel ships, so that `xloop run` can run them
# from an installed package. calibration_test.py is not shipped.
filegroup(
    name = "testdata_files",
    srcs = glob([
        "testdata/*.json",
        "testdata/*.jsonl",
        "testdata/kineto/*.json",
    ]),
)

py_library(
    name = "input_utils",
    srcs = ["input_utils.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof/protobuf:xloop_item_proto_py",
        "@pypi//protobuf",
    ],
)

py_library(
    name = "chip_broker",
    srcs = ["chip_broker.py"],
    # type_checking = True,
)

# Multi-host runs: cluster discovery, rendezvous, group lease, launch
# environments and the trace merge. Import-safe without JAX.
py_library(
    name = "multihost_lib",
    srcs = ["multihost_lib.py"],
    # type_checking = True,
    deps = [
        ":chip_broker",
        ":input_utils",
        ":trace_timing_lib",
        # Imported lazily, for the Cloud Storage client.
        "//plugin/xprof:profile_io",
    ],
)

# Device meshes and sharded inputs. Requires JAX, like :eval_jax_lib.
py_library(
    name = "mesh_lib",
    srcs = ["mesh_lib.py"],
    # type_checking = True,
    deps = [
        ":compare_lib",
        ":harness_utils",
        ":multihost_lib",
        "//plugin/xprof/protobuf:xloop_item_proto_py",
    ],
)

# Builds items from source files for `xloop pack`. Reads sources as text, so it
# needs neither JAX nor torch.
py_library(
    name = "pack_lib",
    srcs = ["pack_lib.py"],
    # type_checking = True,
    deps = [
        ":env_lib",
        "//plugin/xprof/protobuf:xloop_item_proto_py",
    ],
)

py_test(
    name = "pack_lib_test",
    srcs = ["pack_lib_test.py"],
    # type_checking = True,
    deps = [
        ":input_utils",
        ":pack_lib",
        "//plugin/xprof/protobuf:xloop_item_proto_py",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

# Requires JAX. Kept a separate target from the rest of the engine so that
# `xprof` itself, and the CLI registry, import without a JAX install; the
# open-source wheel declares JAX under the `xloop` extra rather than as a
# runtime dependency.
py_library(
    name = "eval_jax_lib",
    srcs = ["eval_jax_lib.py"],
    # type_checking = True,
    deps = [
        ":compare_lib",
        ":fingerprint_lib",
        ":harness_utils",
        ":integrity_lib",
    ],
)

# Block order, trace directories, trace files, environment records and keyword
# inspection that the measurement modules share. Standard library only, so the
# task parent can import it.
py_library(
    name = "harness_utils",
    srcs = ["harness_utils.py"],
    # type_checking = True,
)

py_test(
    name = "harness_utils_test",
    srcs = ["harness_utils_test.py"],
    # type_checking = True,
    deps = [
        ":harness_utils",
        "@absl_py//absl/testing:absltest",
    ],
)

# Checks that the engine parent runs on the headers of its children: output
# sharding digests and Flax weight digests. No JAX and no NumPy, so the parent
# can import it.
py_library(
    name = "integrity_lib",
    srcs = ["integrity_lib.py"],
    # type_checking = True,
)

py_test(
    name = "integrity_lib_test",
    srcs = ["integrity_lib_test.py"],
    # type_checking = True,
    deps = [
        ":integrity_lib",
        "@absl_py//absl/testing:absltest",
    ],
)

# Output comparison and SQNR on host arrays. Needs NumPy and ml_dtypes, not
# JAX, so the process that judges correctness can import it.
py_library(
    name = "compare_lib",
    srcs = ["compare_lib.py"],
)

py_test(
    name = "compare_lib_test",
    srcs = ["compare_lib_test.py"],
    # type_checking = True,
    deps = [
        ":compare_lib",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

# Output fingerprints. Imports JAX only inside `device_fingerprint` and PyTorch
# only inside `torch_fingerprint`, so that a process that loads neither can
# compare fingerprints with NumPy alone. PyTorch is not a dependency: callers
# that pass tensors have it. google/fingerprint_lib_torch_test checks the
# PyTorch side.
py_library(
    name = "fingerprint_lib",
    srcs = ["fingerprint_lib.py"],
)

py_test(
    name = "fingerprint_lib_test",
    srcs = ["fingerprint_lib_test.py"],
    # type_checking = True,
    deps = [
        ":fingerprint_lib",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

# Requires torch, and torch_tpu to run on a TPU. torch_tpu is imported at run
# time only, so this target does not depend on it. The open-source wheel
# declares both under the `xloop` extra.
py_library(
    name = "eval_torch_tpu_lib",
    srcs = ["eval_torch_tpu_lib.py"],
    # type_checking = True,
    deps = [
        ":compare_lib",
        ":fingerprint_lib",
        ":harness_utils",
    ],
)

# Kineto (torch.profiler) trace to XSpace, for CUDA roles. Standard library
# only: the XSpace is encoded by hand.
py_library(
    name = "kineto_xspace_lib",
    srcs = ["kineto_xspace_lib.py"],
    # type_checking = True,
)

py_test(
    name = "kineto_xspace_lib_test",
    srcs = ["kineto_xspace_lib_test.py"],
    data = glob(["testdata/kineto/*.json"]),
    # type_checking = True,
    deps = [
        ":kineto_xspace_lib",
        ":trace_timing_lib",
        "@absl_py//absl/testing:absltest",
        "@tsl//tsl/profiler/protobuf:xplane_proto_py",
    ],
)

# PyTorch roles on a CUDA GPU; the worker loads it for a torch item when
# XLOOP_TORCH_RUNTIME=cuda is set.
py_library(
    name = "eval_torch_cuda_lib",
    srcs = ["eval_torch_cuda_lib.py"],
    # type_checking = True,
    deps = [
        ":eval_torch_tpu_lib",
        ":kineto_xspace_lib",
    ],
)

# Needs NumPy and the xparity ULP module, not JAX.
py_library(
    name = "ulp_report_lib",
    srcs = ["ulp_report_lib.py"],
    # type_checking = True,
    deps = [
        ":compare_lib",
        "//plugin/xprof/xparity:ulp",
    ],
)

py_test(
    name = "ulp_report_lib_test",
    srcs = ["ulp_report_lib_test.py"],
    # type_checking = True,
    deps = [
        ":compare_lib",
        ":ulp_report_lib",
        "@absl_py//absl/testing:absltest",
    ],
)

# Needs NumPy and the xparity SQNR module, not JAX. Depends on xparity's
# `:sqnr`, not on `:xparity`, which also holds the JAX backend.
py_library(
    name = "sqnr_report_lib",
    srcs = ["sqnr_report_lib.py"],
    # type_checking = True,
    deps = [
        ":compare_lib",
        "//plugin/xprof/xparity:sqnr",
    ],
)

py_test(
    name = "sqnr_report_lib_test",
    srcs = ["sqnr_report_lib_test.py"],
    data = ["testdata/sqnr_reference_reports.json"],
    # type_checking = True,
    deps = [
        ":compare_lib",
        ":sqnr_report_lib",
        "//plugin/xprof/xparity:sqnr",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_library(
    name = "trace_timing_lib",
    srcs = ["trace_timing_lib.py"],
    # type_checking = True,
    deps = [
        "//plugin/xprof:profile_data",
        "@absl_py//absl/logging",
    ],
)

py_test(
    name = "trace_timing_lib_test",
    srcs = ["trace_timing_lib_test.py"],
    data = glob(["testdata/gpu_raw_*.xplane.pb"]),
    # type_checking = True,
    deps = [
        ":trace_timing_lib",
        "@absl_py//absl/testing:absltest",
        "@tsl//tsl/profiler/protobuf:xplane_proto_py",
    ],
)

py_test(
    name = "calibration_test",
    srcs = ["calibration_test.py"],
    data = [
        ":testdata_files",
        ":xloop_worker",
    ],
    tags = [
        "manual",
        "notap",
    ],
    # type_checking = True,
    deps = [
        ":chip_broker",
        ":input_utils",
        ":summarize_results_lib",
        ":xloop_lib",
        "//plugin/xprof/protobuf:xloop_item_proto_py",
        "@absl_py//absl/logging",
        "@absl_py//absl/testing:absltest",
    ],
)

# The device oracle on a real TPU. Skips without one.
py_test(
    name = "device_oracle_test",
    srcs = ["device_oracle_test.py"],
    data = [":xloop_worker"],
    tags = [
        "manual",
        "notap",
    ],
    # type_checking = True,
    deps = [
        ":chip_broker",
        ":xloop_lib",
        "//plugin/xprof/protobuf:xloop_item_proto_py",
        "@absl_py//absl/testing:absltest",
    ],
)

py_library(
    name = "summarize_results_lib",
    srcs = ["summarize_results_lib.py"],
    # type_checking = True,
    deps = [
        ":input_utils",
        "//plugin/xprof/protobuf:xloop_item_proto_py",
        "@pypi//protobuf",
    ],
)

# Import-safe: no module-level flags. The task parent never imports JAX or
# torch; :eval_jax_lib is imported only in a child process.
py_library(
    name = "xloop_worker_lib",
    srcs = ["xloop_worker_lib.py"],
    # type_checking = True,
    deps = [
        ":baseline_lib",
        ":chip_broker",
        ":compare_lib",
        ":dump_lib",
        ":env_lib",
        ":eval_jax_lib",
        ":failure_record",
        ":fingerprint_lib",
        ":harness_utils",
        ":input_utils",
        ":integrity_lib",
        ":mesh_lib",
        ":multihost_lib",
        ":sqnr_report_lib",
        ":trace_timing_lib",
        ":ulp_report_lib",
        "//plugin/xprof/protobuf:xloop_item_proto_py",
        "@pypi//protobuf",
    ],
)

# Integrity and cheat tests: real child processes on CPU. Every process sees
# 8 CPU devices, for the mesh tests; an item without a mesh uses one of them.
# Each case starts several worker processes that compile on the CPU, so a shard
# of 8 came close to the 300 s timeout.
py_test(
    name = "xloop_worker_lib_test",
    srcs = ["xloop_worker_lib_test.py"],
    data = [":xloop_worker"],
    env = {"XLA_FLAGS": "--xla_force_host_platform_device_count=8"},
    shard_count = 16,
    # type_checking = True,
    deps = [
        ":baseline_lib",
        ":compare_lib",
        ":env_lib",
        ":kernel_result_lib",
        ":sqnr_report_lib",
        ":summarize_results_lib",
        ":trace_timing_lib",
        ":xloop_lib",
        ":xloop_worker_lib",
        ":xloop_worker_main_lib",
        "//plugin/xprof/protobuf:xloop_item_proto_py",
        "@absl_py//absl/testing:absltest",
    ],
)

# The worker entry point as a library, so that a binary that links an
# accelerator backend can start it.
py_library(
    name = "xloop_worker_main_lib",
    srcs = ["xloop_worker_main.py"],
    # type_checking = True,
    visibility = [
        "@org_xprof//plugin:__subpackages__",
    ],
    deps = [
        ":compare_lib",
        ":eval_torch_cuda_lib",
        ":eval_torch_tpu_lib",
        ":fingerprint_lib",
        ":input_utils",
        ":mesh_lib",
        ":multihost_lib",
        ":sqnr_report_lib",
        ":xloop_worker_lib",
        "@absl_py//absl/flags",
        "@pypi//absl_py",
    ],
)

py_binary(
    name = "xloop_worker",
    srcs = ["xloop_worker_main.py"],
    main = "xloop_worker_main.py",
    # type_checking = True,
    visibility = ["//visibility:public"],
    deps = [
        ":compare_lib",
        ":eval_torch_cuda_lib",
        ":eval_torch_tpu_lib",
        ":fingerprint_lib",
        ":input_utils",
        ":mesh_lib",
        ":multihost_lib",
        ":sqnr_report_lib",
        ":xloop_worker_lib",
        "@absl_py//absl/flags",
        "@pypi//absl_py",
    ],
)

py_binary(
    name = "xloop",
    srcs = ["xloop_cli.py"],
    # The engine starts each child with this binary, which it finds next to
    # xloop_worker_lib.py in the runfiles.
    data = [":xloop_worker"],
    main = "xloop_cli.py",
    # type_checking = True,
    visibility = ["//visibility:public"],
    deps = [
        ":xloop_cli",
        "@absl_py//absl/flags",
        "@pypi//absl_py",
        "@pypi//fire",
    ],
)

py_library(
    name = "xloop_lib",
    srcs = ["xloop_lib.py"],
    # type_checking = True,
    deps = [
        ":baseline_lib",
        ":chip_broker",
        ":dump_lib",
        ":failure_record",
        ":input_utils",
        ":kernel_result_lib",
        ":multihost_lib",
        ":sqnr_report_lib",
        ":summarize_results_lib",
        ":xloop_worker_lib",
        "//plugin/xprof/protobuf:xloop_item_proto_py",
    ],
)

# Flag variables for compiler dumps and low-level debug info.
# Environment variables that only the engine sets in a child process. Shared by
# :pack_lib and :xloop_worker_lib so that an item that packs also runs.
py_library(
    name = "env_lib",
    srcs = ["env_lib.py"],
    # type_checking = True,
)

py_library(
    name = "dump_lib",
    srcs = ["dump_lib.py"],
    # type_checking = True,
)

py_test(
    name = "dump_lib_test",
    srcs = ["dump_lib_test.py"],
    # type_checking = True,
    deps = [
        ":dump_lib",
        "@absl_py//absl/flags",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:flagsaver",
        "@absl_py//absl/testing:parameterized",
    ],
)

# Copies a finished run to Cloud Storage or a mounted path. The Cloud Storage
# client library is optional at run time: without it the upload uses the
# `gcloud` or `gsutil` command.
py_library(
    name = "sink_lib",
    srcs = ["sink_lib.py"],
    # type_checking = True,
    deps = [
        # Imported lazily, for the Cloud Storage client.
        "//plugin/xprof:profile_io",
    ],
)

py_test(
    name = "sink_lib_test",
    srcs = ["sink_lib_test.py"],
    # type_checking = True,
    deps = [
        ":sink_lib",
        "//plugin/xprof:profile_io",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

# Requests, scoring policies and KernelResult files. Imports no framework; the
# scoring library is loaded by name when the build has it.
py_library(
    name = "kernel_result_lib",
    srcs = ["kernel_result_lib.py"],
    # type_checking = True,
    deps = [
        ":input_utils",
        ":summarize_results_lib",
        "//plugin/xprof/protobuf:xloop_item_proto_py",
        "@pypi//protobuf",
    ],
)

# Grading a port of a kernel against a baseline record from another platform:
# host-made inputs, goldens, the float64 oracle and the cross-platform ratio.
# Imports no framework.
py_library(
    name = "baseline_lib",
    srcs = ["baseline_lib.py"],
    # type_checking = True,
    deps = [
        ":compare_lib",
        ":input_utils",
        ":kernel_result_lib",
        ":summarize_results_lib",
        ":ulp_report_lib",
        "//plugin/xprof/protobuf:xloop_item_proto_py",
        "@pypi//protobuf",
    ],
)

py_test(
    name = "baseline_lib_test",
    srcs = ["baseline_lib_test.py"],
    # type_checking = True,
    deps = [
        ":baseline_lib",
        ":kernel_result_lib",
        "//plugin/xprof/protobuf:xloop_item_proto_py",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "kernel_result_lib_test",
    srcs = ["kernel_result_lib_test.py"],
    # type_checking = True,
    deps = [
        ":kernel_result_lib",
        "//plugin/xprof/protobuf:xloop_item_proto_py",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
        "@pypi//protobuf",
    ],
)

# Structured JSON records of failed tasks and runs. Imports only the standard
# library.
py_library(
    name = "failure_record",
    srcs = ["failure_record.py"],
    # type_checking = True,
)

py_test(
    name = "failure_record_test",
    srcs = ["failure_record_test.py"],
    # type_checking = True,
    deps = [
        ":failure_record",
        "@absl_py//absl/testing:absltest",
    ],
)

# Host checks for `xloop doctor`. Imports no framework: the profiler checks run
# in child processes.
py_library(
    name = "doctor_lib",
    srcs = ["doctor_lib.py"],
    # type_checking = True,
    deps = [
        ":chip_broker",
        ":failure_record",
        ":harness_utils",
        ":trace_timing_lib",
    ],
)

py_test(
    name = "doctor_lib_test",
    srcs = ["doctor_lib_test.py"],
    # type_checking = True,
    deps = [
        ":chip_broker",
        ":doctor_lib",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_library(
    name = "xloop_cli",
    srcs = ["xloop_cli.py"],
    # type_checking = True,
    visibility = ["//visibility:public"],
    deps = [
        ":baseline_lib",
        ":chip_broker",
        ":compare_lib",
        ":doctor_lib",
        ":dump_lib",
        ":env_lib",
        ":input_utils",
        ":kernel_result_lib",
        ":multihost_lib",
        ":pack_lib",
        ":sink_lib",
        ":sqnr_report_lib",
        ":summarize_results_lib",
        ":xloop_lib",
        ":xloop_worker_lib",
        "@pypi//absl_py",
        "@absl_py//absl/flags",
        "@pypi//fire",
        "//plugin/xprof:version",
        "//plugin/xprof/protobuf:xloop_item_proto_py",
        # kernel_result_lib imports it by name, to score each KernelResult.
        "//plugin/xprof/xloop/scoring:scoring_lib",  # keep
    ],
)

py_test(
    name = "input_utils_test",
    srcs = ["input_utils_test.py"],
    # type_checking = True,
    deps = [
        ":input_utils",
        "//plugin/xprof/protobuf:xloop_item_proto_py",
        "@absl_py//absl/testing:absltest",
        "@pypi//protobuf",
    ],
)

py_test(
    name = "chip_broker_test",
    srcs = ["chip_broker_test.py"],
    # type_checking = True,
    deps = [
        ":chip_broker",
        "@absl_py//absl/testing:absltest",
    ],
)

py_test(
    name = "mesh_lib_test",
    srcs = ["mesh_lib_test.py"],
    env = {"XLA_FLAGS": "--xla_force_host_platform_device_count=8"},
    shard_count = 8,
    # type_checking = True,
    deps = [
        ":compare_lib",
        ":eval_jax_lib",
        ":fingerprint_lib",
        ":mesh_lib",
        ":multihost_lib",
        "//plugin/xprof/protobuf:xloop_item_proto_py",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

# Starts copies of itself as local "hosts": a rendezvous service on
# 127.0.0.1, and JAX over two CPU processes with gloo collectives.
py_test(
    name = "multihost_lib_test",
    srcs = ["multihost_lib_test.py"],
    data = [
        ":multihost_test_worker",
        ":xloop_worker",
    ],
    shard_count = 4,
    # type_checking = True,
    deps = [
        ":multihost_lib",
        ":multihost_test_util",
        "//plugin/xprof:profile_io",
        "//plugin/xprof/protobuf:xloop_item_proto_py",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

# Synthetic traces and the protocol between multihost_lib_test and its
# workers.
py_library(
    name = "multihost_test_util",
    testonly = True,
    srcs = ["multihost_test_util.py"],
    # type_checking = True,
)

# One "host" of multihost_lib_test. The test starts several copies of it.
py_binary(
    name = "multihost_test_worker",
    testonly = True,
    srcs = ["multihost_test_worker.py"],
    main = "multihost_test_worker.py",
    # type_checking = True,
    deps = [
        ":mesh_lib",
        ":multihost_lib",
        ":multihost_test_util",
        ":xloop_lib",
        "//plugin/xprof/protobuf:xloop_item_proto_py",
        "@pypi//absl_py",
    ],
)

py_test(
    name = "eval_jax_lib_test",
    srcs = ["eval_jax_lib_test.py"],
    data = glob(["testdata/reference_fixtures/**"]),
    env = {"XLA_FLAGS": "--xla_force_host_platform_device_count=8"},
    shard_count = 8,
    # type_checking = True,
    deps = [
        ":eval_jax_lib",
        ":fingerprint_lib",
        ":mesh_lib",
        "@absl_py//absl/testing:absltest",
    ],
)

py_test(
    name = "summarize_results_lib_test",
    srcs = ["summarize_results_lib_test.py"],
    # type_checking = True,
    deps = [
        ":summarize_results_lib",
        "//plugin/xprof/protobuf:xloop_item_proto_py",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
        "@pypi//protobuf",
    ],
)

# End-to-end: drives real kernels through the worker on CPU.
# More shards for the same reason as xloop_worker_lib_test.
py_test(
    name = "xloop_lib_test",
    srcs = ["xloop_lib_test.py"],
    data = [":xloop_worker"],
    shard_count = 8,
    # type_checking = True,
    deps = [
        ":baseline_lib",
        ":chip_broker",
        ":dump_lib",
        ":failure_record",
        ":input_utils",
        ":kernel_result_lib",
        ":multihost_lib",
        ":sqnr_report_lib",
        ":summarize_results_lib",
        ":xloop_cli",
        ":xloop_lib",
        ":xloop_worker_lib",
        "//plugin/xprof/protobuf:xloop_item_proto_py",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
    ],
)

py_test(
    name = "xloop_cli_test",
    srcs = ["xloop_cli_test.py"],
    # type_checking = True,
    deps = [
        ":baseline_lib",
        ":compare_lib",
        ":doctor_lib",
        ":input_utils",
        ":kernel_result_lib",
        ":multihost_lib",
        ":sqnr_report_lib",
        ":xloop_cli",
        ":xloop_lib",
        ":xloop_worker_lib",
        "//plugin/xprof:version",
        "//plugin/xprof/protobuf:xloop_item_proto_py",
        "@absl_py//absl/testing:absltest",
        "@absl_py//absl/testing:parameterized",
        "@pypi//protobuf",
    ],
)
