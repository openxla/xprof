workspace(name = "org_xprof")

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive", "http_file")
load("//:config.bzl", "repository_configuration")

repository_configuration(name = "repository_configuration")

load("@repository_configuration//:repository_config.bzl", "HERMETIC_PYTHON_VERSION", "PROFILER_REQUIREMENTS_FILE")

print("Using Python Version = {}".format(HERMETIC_PYTHON_VERSION))

http_file(
    name = "roboto_font",
    downloaded_file_path = "Roboto[wdth,wght].ttf",
    sha256 = "d7598e12c5dbef095ff8272cfc55da0250bd07fbdecbac8a530b9b277872a134",
    urls = [
        "https://raw.githubusercontent.com/google/fonts/main/ofl/roboto/Roboto%5Bwdth%2Cwght%5D.ttf",
    ],
)

http_archive(
    name = "curl",
    build_file = "//third_party:curl.BUILD",
    sha256 = "264537d90e58d2b09dddc50944baf3c38e7089151c8986715e2aaeaaf2b8118f",
    strip_prefix = "curl-8.11.0",
    urls = ["https://curl.se/download/curl-8.11.0.tar.gz"],
)

http_archive(
    name = "arrow",
    build_file = "//third_party:arrow.BUILD",
    sha256 = "46d72113d776592195162ebd9f0b181ed224cdc3262f78508a0e7ef72e08cf74",
    strip_prefix = "arrow-ee4d09ebef61c663c1efbfa4c18e518a03b798be",
    urls = ["https://github.com/apache/arrow/archive/ee4d09ebef61c663c1efbfa4c18e518a03b798be.zip"],
)

http_archive(
    name = "rapidjson",
    build_file_content = """
cc_library(
    name = "rapidjson",
    hdrs = glob(["include/rapidjson/**/*.h"]),
    includes = ["include"],
    visibility = ["//visibility:public"],
)
""",
    sha256 = "b9290a9a6d444c8e049bd589ab804e0ccf2b05dc5984a19ed5ae75d090064806",
    strip_prefix = "rapidjson-232389d4f1012dddec4ef84861face2d2ba85709",
    urls = [
        "https://github.com/Tencent/rapidjson/archive/232389d4f1012dddec4ef84861face2d2ba85709.tar.gz",
    ],
)

http_archive(
    name = "boost_predef",
    build_file_content = """
cc_library(
    name = "predef",
    hdrs = glob(["include/boost/**/*.h"]),
    includes = ["include"],
    visibility = ["//visibility:public"],
)
""",
    sha256 = "7791fe4065d04950bb60bd0004860da3322ab7abc7847e34feb38d9cf51f8c8d",
    strip_prefix = "predef-boost-1.84.0",
    urls = [
        "https://github.com/boostorg/predef/archive/refs/tags/boost-1.84.0.tar.gz",
    ],
)

http_archive(
    name = "thrift",
    build_file_content = """
genrule(
    name = "config_h",
    outs = ["lib/cpp/src/thrift/config.h"],
    cmd = \"\"\"cat << 'CFG' > $@
#ifndef CONFIG_H
#define CONFIG_H
#define ARITHMETIC_RIGHT_SHIFT 1
#define SIGNED_RIGHT_SHIFT_IS 1
#define HAVE_STDINT_H 1
#define HAVE_INTTYPES_H 1
#define HAVE_SYS_TYPES_H 1
#define PACKAGE_VERSION "0.22.0"
#ifndef _WIN32
#define HAVE_NETINET_IN_H 1
#define HAVE_ARPA_INET_H 1
#define HAVE_STRERROR_R 1
#if !defined(__APPLE__)
#define STRERROR_R_CHAR_P 1
#endif
#endif
#endif
CFG
\"\"\",
)

genrule(
    name = "boost_cast_h",
    outs = ["lib/cpp/src/boost/numeric/conversion/cast.hpp"],
    cmd = \"\"\"cat << 'CFG' > $@
#pragma once
namespace boost {
template <typename To, typename From>
To numeric_cast(From from) {
  return static_cast<To>(from);
}
}
CFG
\"\"\",
)

cc_library(
    name = "thrift",
    srcs = [
        "lib/cpp/src/thrift/TApplicationException.cpp",
        "lib/cpp/src/thrift/TOutput.cpp",
        "lib/cpp/src/thrift/protocol/TProtocol.cpp",
        "lib/cpp/src/thrift/transport/TBufferTransports.cpp",
        "lib/cpp/src/thrift/transport/TTransportException.cpp",
    ],
    hdrs = glob([
        "lib/cpp/src/thrift/**/*.h",
    ]) + [
        "lib/cpp/src/thrift/config.h",
        "lib/cpp/src/boost/numeric/conversion/cast.hpp",
    ],
    textual_hdrs = glob([
        "lib/cpp/src/thrift/**/*.tcc",
    ]),
    includes = ["lib/cpp/src"],
    linkopts = select({
        "@platforms//os:windows": ["ws2_32.lib"],
        "//conditions:default": [],
    }),
    visibility = ["//visibility:public"],
    deps = [
        "@boost_predef//:predef",
    ],
)
""",
    sha256 = "c4649c5879dd56c88f1e7a1c03e0fbfcc3b2a2872fb81616bffba5aa8a225a37",
    strip_prefix = "thrift-0.22.0",
    urls = [
        "https://github.com/apache/thrift/archive/refs/tags/v0.22.0.tar.gz",
    ],
)

http_archive(
    name = "zstd",
    build_file_content = """
cc_library(
    name = "zstd",
    srcs = glob([
        "lib/common/*.c",
        "lib/common/*.h",
        "lib/compress/*.c",
        "lib/compress/*.h",
        "lib/decompress/*.c",
        "lib/decompress/*.h",
        "lib/dictBuilder/*.c",
        "lib/dictBuilder/*.h",
    ]) + select({
        "@platforms//cpu:x86_64": ["lib/decompress/huf_decompress_amd64.S"],
        "//conditions:default": [],
    }),
    hdrs = glob([
        "lib/*.h",
        "lib/common/*.h",
        "lib/dictBuilder/*.h",
    ]),
    local_defines = select({
        "@platforms//cpu:x86_64": [],
        "//conditions:default": ["ZSTD_DISABLE_ASM=1"],
    }),
    includes = ["lib", "lib/common", "lib/dictBuilder"],
    visibility = ["//visibility:public"],
)
""",
    sha256 = "37d7284556b20954e56e1ca85b80226768902e2edabd3b649e9e72c0c9012ee3",
    strip_prefix = "zstd-1.5.7",
    urls = [
        "https://github.com/facebook/zstd/archive/refs/tags/v1.5.7.tar.gz",
    ],
)

http_archive(
    name = "nlohmann_json",
    build_file_content = """
cc_library(
    name = "json",
    hdrs = glob(["include/nlohmann/**/*.hpp"]),
    includes = ["include"],
    visibility = ["//visibility:public"],
)
""",
    sha256 = "0d8ef5af7f9794e3263480193c491549b2ba6cc74bb018906202ada498a79406",
    strip_prefix = "json-3.11.3",
    urls = ["https://github.com/nlohmann/json/archive/v3.11.3.tar.gz"],
)

http_archive(
    name = "opentelemetry-cpp",
    build_file_content = """
cc_library(
    name = "api",
    hdrs = glob(["api/include/**/*.h"]),
    includes = ["api/include"],
    visibility = ["//visibility:public"],
)
""",
    sha256 = "b149109d5983cf8290d614654a878899a68b0c8902b64c934d06f47cd50ffe2e",
    strip_prefix = "opentelemetry-cpp-1.18.0",
    urls = ["https://github.com/open-telemetry/opentelemetry-cpp/archive/v1.18.0.tar.gz"],
)

http_archive(
    name = "com_github_googlecloudplatform_google_cloud_cpp",
    repo_mapping = {
        "@com_github_curl_curl": "@curl",
        "@abseil-cpp": "@com_google_absl",
    },
    sha256 = "e868bdb537121d2169fbc1ef69b81f4b4f96e97891c4567a6533d4adf62bffde",
    strip_prefix = "google-cloud-cpp-3.1.0",
    urls = [
        "http://mirror.tensorflow.org/github.com/googleapis/google-cloud-cpp/archive/v3.1.0.tar.gz",
        "https://github.com/googleapis/google-cloud-cpp/archive/v3.1.0.tar.gz",
    ],
)

# XLA uses an old (2019) version of rules_closure, while Tensorboard requires a newer (2024) version.
# rules_closure has added a number of other dependencies, which we disable so that XLA can properly initialize.
http_archive(
    name = "io_bazel_rules_closure",
    patch_args = ["-p1"],
    patches = [
        "//third_party:rules_closure.patch",
    ],
    sha256 = "d413ca7b0e95650efd87d3d030188e5666b10357b2a7e22bd14c042a3e0f6380",
    strip_prefix = "rules_closure-1f6bda75fd129c64a5cdb5535f2265de0eabe8f7",
    urls = [
        "https://github.com/bazelbuild/rules_closure/archive/1f6bda75fd129c64a5cdb5535f2265de0eabe8f7.tar.gz",  # 2024-11-26
    ],
)

http_archive(
    name = "rules_java",
    sha256 = "5449ed36d61269579dd9f4b0e532cd131840f285b389b3795ae8b4d717387dd8",
    url = "https://github.com/bazelbuild/rules_java/releases/download/8.7.0/rules_java-8.7.0.tar.gz",
)

# Toolchains for ML projects
# Details: https://github.com/google-ml-infra/rules_ml_toolchain
http_archive(
    name = "rules_ml_toolchain",
    sha256 = "0f23e98af57de28febbc2ced8685462cf69c1050270b7578af2aaa13fe90764b",
    strip_prefix = "rules_ml_toolchain-c3a7158891712f5dba4a431b435f29f18df3fc67",
    urls = [
        "https://github.com/google-ml-infra/rules_ml_toolchain/archive/c3a7158891712f5dba4a431b435f29f18df3fc67.tar.gz",
    ],
)

http_archive(
    name = "com_googlesource_code_re2",
    repo_mapping = {"@abseil-cpp": "@com_google_absl"},
    sha256 = "87f6029d2f6de8aa023654240a03ada90e876ce9a4676e258dd01ea4c26ffd67",
    strip_prefix = "re2-2025-11-05",
    urls = ["https://github.com/google/re2/archive/2025-11-05.tar.gz"],
)

load(
    "@rules_ml_toolchain//cc/deps:cc_toolchain_deps.bzl",
    "cc_toolchain_deps",
)

cc_toolchain_deps()

register_toolchains("@rules_ml_toolchain//cc:linux_x86_64_linux_x86_64")

register_toolchains("@rules_ml_toolchain//cc:linux_x86_64_linux_x86_64_cuda")

register_toolchains("@rules_ml_toolchain//cc:linux_x86_64_linux_aarch64")

register_toolchains("@rules_ml_toolchain//cc:linux_aarch64_linux_aarch64")

register_toolchains("@rules_ml_toolchain//cc:linux_aarch64_linux_aarch64_cuda")

load("@rules_ml_toolchain//gpu/sycl:sycl_configure.bzl", "sycl_configure")
load("@rules_ml_toolchain//gpu/sycl:sycl_init_repository.bzl", "sycl_init_repository")

http_archive(
    name = "xla",
    patch_args = ["-p1"],
    patches = ["//third_party:xla.patch"],
    sha256 = "16f7702f66152d9317e2576177e11934b703fd5a3eba868243db82e280fd82c1",
    strip_prefix = "xla-24504bfad0744d7f5f016ff038c5ba0ce31a0c60",
    urls = [
        "https://github.com/openxla/xla/archive/24504bfad0744d7f5f016ff038c5ba0ce31a0c60.zip",
    ],
)

# Initialize XLA's external dependencies (phases 4 and 3).
load("@xla//:workspace4.bzl", "xla_workspace4")

xla_workspace4()

load("@xla//:workspace3.bzl", "xla_workspace3")

xla_workspace3()

load("@bazel_features//:deps.bzl", "bazel_features_deps")

bazel_features_deps()

load("@rules_cc//cc:extensions.bzl", "compatibility_proxy_repo")

compatibility_proxy_repo()

_GRPC_PATCHES = [
    "@xla//third_party/grpc:grpc.patch",
]

_GRPC_SHA256 = "c0abd89d9870cb61e3ba83fdd4acf7ab2726156a3975c94689a654a3e0ce9918"

_GRPC_STRIP_PREFIX = "grpc-1.83.2"

_GRPC_URLS = ["https://github.com/grpc/grpc/archive/refs/tags/v1.83.2.tar.gz"]

http_archive(
    name = "com_github_grpc_grpc",
    patch_args = ["-p1"],
    patches = _GRPC_PATCHES,
    sha256 = _GRPC_SHA256,
    strip_prefix = _GRPC_STRIP_PREFIX,
    urls = _GRPC_URLS,
)

http_archive(
    name = "grpc",
    patch_args = ["-p1"],
    patches = _GRPC_PATCHES,
    repo_mapping = {
        "@com_github_grpc_grpc": "@grpc",
    },
    sha256 = _GRPC_SHA256,
    strip_prefix = _GRPC_STRIP_PREFIX,
    urls = _GRPC_URLS,
)

load("@xla//third_party/py:python_init_rules.bzl", "python_init_rules")

python_init_rules()

load("@xla//third_party/py:python_init_repositories.bzl", "python_init_repositories")

python_init_repositories(
    default_python_version = HERMETIC_PYTHON_VERSION,
    requirements = {
        "3.10": "//:requirements_lock_3_10.txt",
        "3.11": "//:requirements_lock_3_11.txt",
        "3.12": "//:requirements_lock_3_12.txt",
        "3.13": "//:requirements_lock_3_13.txt",
    },
)

load("@xla//tools/toolchains/python:python_repo.bzl", "python_repository")

python_repository(name = "python_version_repo")

load("@xla//third_party/py:python_init_toolchains.bzl", "python_init_toolchains")

python_init_toolchains()

load("@python_version_repo//:py_version.bzl", "REQUIREMENTS_WITH_LOCAL_WHEELS")
load("@rules_python//python:pip.bzl", "pip_parse")

pip_parse(
    name = "pypi",
    experimental_requirement_cycles = {
        "fsspec": [
            "fsspec",
            "gcsfs",
        ],
    },
    requirements_lock = REQUIREMENTS_WITH_LOCAL_WHEELS,
)

load("@pypi//:requirements.bzl", "install_deps")

install_deps()

# Initialize XLA's external dependencies (phases 2, 1, 0).
load("@xla//:workspace2.bzl", "xla_workspace2")

xla_workspace2()

load("@xla//:workspace1.bzl", "xla_workspace1")

xla_workspace1()

load("@xla//:workspace0.bzl", "xla_workspace0")

xla_workspace0()

load(
    "@io_bazel_rules_closure//closure:repositories.bzl",
    "rules_closure_dependencies",
    "rules_closure_toolchains",
)

rules_closure_dependencies(
    omit_bazel_skylib = True,
    omit_com_google_protobuf = True,
    omit_rules_cc = True,
    omit_rules_java = True,
    omit_rules_jvm_external = True,
    omit_rules_proto = True,
    omit_rules_python = True,
    omit_zlib = True,
)

rules_closure_toolchains()

load(
    "@xla//third_party/py:python_wheel.bzl",
    "python_wheel_version_suffix_repository",
)

python_wheel_version_suffix_repository(name = "tf_wheel_version_suffix")

load(
    "@rules_ml_toolchain//gpu/cuda:cuda_json_init_repository.bzl",
    "cuda_json_init_repository",
)

cuda_json_init_repository()

load(
    "@cuda_redist_json//:distributions.bzl",
    "CUDA_REDISTRIBUTIONS",
    "CUDNN_REDISTRIBUTIONS",
)
load(
    "@rules_ml_toolchain//gpu/cuda:cuda_redist_init_repositories.bzl",
    "cuda_redist_init_repositories",
    "cudnn_redist_init_repository",
)

cuda_redist_init_repositories(
    cuda_redistributions = CUDA_REDISTRIBUTIONS,
)

cudnn_redist_init_repository(
    cudnn_redistributions = CUDNN_REDISTRIBUTIONS,
)

load(
    "@rules_ml_toolchain//gpu/cuda:cuda_configure.bzl",
    "cuda_configure",
)

cuda_configure(name = "local_config_cuda")

load(
    "@xla//third_party/nccl/hermetic:nccl_redist_init_repository.bzl",
    "nccl_redist_init_repository",
)

nccl_redist_init_repository()

load(
    "@xla//third_party/nccl/hermetic:nccl_configure.bzl",
    "nccl_configure",
)

nccl_configure(name = "local_config_nccl")

http_archive(
    name = "rules_rust",
    sha256 = "08109dccfa5bbf674ff4dba82b15d40d85b07436b02e62ab27e0b894f45bb4a3",
    strip_prefix = "rules_rust-d5ab4143245af8b33d1947813d411a6cae838409",
    urls = [
        # Master branch as of 2022-01-31
        "http://mirror.tensorflow.org/github.com/bazelbuild/rules_rust/archive/d5ab4143245af8b33d1947813d411a6cae838409.tar.gz",
        "https://github.com/bazelbuild/rules_rust/archive/d5ab4143245af8b33d1947813d411a6cae838409.tar.gz",
    ],
)

http_archive(
    name = "six_archive",
    build_file = "@absl_py//third_party:six.BUILD",
    sha256 = "105f8d68616f8248e24bf0e9372ef04d3cc10104f1980f54d57b2ce73a5ad56a",
    strip_prefix = "six-1.10.0",
    urls = [
        "http://mirror.bazel.build/pypi.python.org/packages/source/s/six/six-1.10.0.tar.gz",
        "https://pypi.python.org/packages/source/s/six/six-1.10.0.tar.gz",
    ],
)

load("@rules_java//java:rules_java_deps.bzl", "rules_java_dependencies")

rules_java_dependencies()

http_archive(
    name = "rules_nodejs",
    repo_mapping = {"@bazel_lib": "@bazel_skylib"},
    sha256 = "f87453e0d6a97b4d2e6d22070a447b6d304727bf61ff8e31ce25ded0319005dd",
    strip_prefix = "rules_nodejs-6.7.7",
    urls = ["https://github.com/bazelbuild/rules_nodejs/releases/download/v6.7.7/rules_nodejs-v6.7.7.tar.gz"],
)

http_archive(
    name = "aspect_rules_js",
    sha256 = "75c25a0f15a9e4592bbda45b57aa089e4bf17f9176fd735351e8c6444df87b52",
    strip_prefix = "rules_js-2.1.0",
    url = "https://github.com/aspect-build/rules_js/releases/download/v2.1.0/rules_js-v2.1.0.tar.gz",
)

load("@aspect_rules_js//js:repositories.bzl", "rules_js_dependencies")

rules_js_dependencies()

load("@aspect_bazel_lib//lib:repositories.bzl", "aspect_bazel_lib_dependencies", "aspect_bazel_lib_register_toolchains")

aspect_bazel_lib_dependencies()

aspect_bazel_lib_register_toolchains()

load("@rules_nodejs//nodejs:repositories.bzl", "nodejs_register_toolchains")

nodejs_register_toolchains(
    name = "nodejs",
    node_version = "20.20.2",
)

load("@aspect_rules_js//npm:repositories.bzl", "npm_translate_lock")

npm_translate_lock(
    name = "npm",
    pnpm_lock = "//:pnpm-lock.yaml",
)

load("@npm//:repositories.bzl", "npm_repositories")

npm_repositories()

http_archive(
    name = "org_tensorflow_tensorboard",
    patch_args = ["-p1"],
    patches = ["//third_party:tensorboard.patch"],
    sha256 = "04471935801ccab0bc39951ad84aff61d829f5f5b387f0442a3a143ab58c2dbe",
    strip_prefix = "tensorboard-2.19.0",
    urls = ["https://github.com/tensorflow/tensorboard/archive/refs/tags/2.19.0.tar.gz"],
)

load("@org_tensorflow_tensorboard//third_party:js.bzl", "tensorboard_js_workspace")

tensorboard_js_workspace()

# Required by Perfetto.
http_archive(
    name = "rules_android",
    sha256 = "fe3d8c4955857b44019d83d05a0b15c2a0330a6a0aab990575bb397e9570ff1b",
    strip_prefix = "rules_android-0.6.0-alpha1",
    url = "https://github.com/bazelbuild/rules_android/releases/download/v0.6.0-alpha1/rules_android-v0.6.0-alpha1.tar.gz",
)

http_archive(
    name = "perfetto",
    sha256 = "b25023f3281165a1a7d7cde9f3ed2dfcfce022ffd727e77f6589951e0ba6af9a",
    strip_prefix = "perfetto-53.0",
    urls = ["https://github.com/google/perfetto/archive/refs/tags/v53.0.tar.gz"],
)

http_archive(
    name = "perfetto_cfg",
    build_file_content = "exports_files([\"perfetto_cfg.bzl\"])",
    sha256 = "b25023f3281165a1a7d7cde9f3ed2dfcfce022ffd727e77f6589951e0ba6af9a",
    strip_prefix = "perfetto-53.0/bazel/standalone",
    urls = ["https://github.com/google/perfetto/archive/refs/tags/v53.0.tar.gz"],
)

http_archive(
    name = "emsdk",
    # TODO(b/490301506): Remove this patch once emsdk version is upgraded
    patch_args = ["-p0"],
    patches = ["//third_party:emsdk.patch"],
    sha256 = "2d3292d508b4f5477f490b080b38a34aaefed43e85258a1de72cb8dde3f8f3af",
    strip_prefix = "emsdk-4.0.6/bazel",
    url = "https://github.com/emscripten-core/emsdk/archive/4.0.6.tar.gz",
)

load("@emsdk//:deps.bzl", emsdk_deps = "deps")

emsdk_deps()

load("@emsdk//:emscripten_deps.bzl", emsdk_emscripten_deps = "emscripten_deps")

emsdk_emscripten_deps()

http_archive(
    name = "imgui",
    build_file_content = """
licenses(["notice"])
cc_library(
    name = "imgui",
    srcs = glob(["*.cpp"], exclude=["backends/**", "misc/**"]),
    hdrs = glob(["*.h"]),
    copts = [
        "-I.",
    ],
    includes = ["."],
    visibility = ["//visibility:public"],
)
cc_library(
    name = "imgui_freetype",
    srcs = ["misc/freetype/imgui_freetype.cpp"],
    hdrs = ["misc/freetype/imgui_freetype.h"],
    copts = [
        "-I.",
        "-DFREETYPE_GLYPH_RANGES=1",
    ],
    includes = ["."],
    linkopts = ["-sUSE_FREETYPE=1"],
    visibility = ["//visibility:public"],
    deps = [":imgui"],
)
cc_binary(
    name = "binary_to_compressed_c",
    srcs = ["misc/fonts/binary_to_compressed_c.cpp"],
    visibility = ["//visibility:public"],
)
""",
    sha256 = "c5e2053afc707c70385431ed85c500b108b521784a3f6a7a31ea17583aab89a2",
    strip_prefix = "imgui-1.92.4-docking",
    urls = ["https://github.com/ocornut/imgui/archive/refs/tags/v1.92.4-docking.tar.gz"],
)

# Emdawnwebgpu: Dawn's WebGPU bindings for Emscripten, the same bindings the
# internal build uses. The release package is prebuilt and text-only.
# Releases after v20260423 require C++20 in every file that includes
# webgpu_cpp.h; this workspace now builds with C++20.
http_archive(
    name = "emdawnwebgpu",
    build_file_content = """
licenses(["notice"])

_JS_LIBRARIES = [
    # library_webgpu.js depends on the generated files, so it comes last.
    "webgpu/src/library_webgpu_enum_tables.js",
    "webgpu/src/library_webgpu_generated_struct_info.js",
    "webgpu/src/library_webgpu_generated_sig_info.js",
    "webgpu/src/library_webgpu.js",
]

cc_library(
    name = "webgpu",
    srcs = ["webgpu/src/webgpu.cpp"],
    hdrs = glob([
        "webgpu/include/**/*.h",
        "webgpu_cpp/include/**/*.h",
    ]),
    additional_linker_inputs = _JS_LIBRARIES,
    copts = [
        "-std=c++20",
        "-fno-exceptions",
    ],
    includes = [
        "webgpu/include",
        "webgpu_cpp/include",
    ],
    linkopts = [
        opt
        for js in _JS_LIBRARIES
        for opt in ("--js-library", "$(location %s)" % js)
    ],
    visibility = ["//visibility:public"],
    alwayslink = True,
)
""",
    sha256 = "3ad7ebe95a4a20764df46c5a63b0ad489782aee26804fff8511d9797c10e732f",
    strip_prefix = "emdawnwebgpu_pkg",
    urls = ["https://github.com/google/dawn/releases/download/v20260423.175430/emdawnwebgpu_pkg-v20260423.175430.zip"],
)

load("@emsdk//:toolchains.bzl", "register_emscripten_toolchains")

# TODO(jonahweaver): Remove this once Emscripten toolchains are properly supported by Bazel.

register_emscripten_toolchains()
