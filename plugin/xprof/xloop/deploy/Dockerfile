# syntax=docker/dockerfile:1
# Container image for the XLoop Engine on a TPU host.
#
# Build, with a fixed tag (VERSION, for example the xprof version), never a
# moving tag such as `latest`. Every host of one multi-host run must use the
# same image, or the hosts can run different engine versions:
#   docker build -t xloop:VERSION .
# Run on a TPU VM (see docker_shared_lease.md for several containers per host):
#   docker run --rm --device /dev/vfio --ulimit memlock=-1:-1 --net=host \
#     -v "$PWD:/work" xloop:VERSION run /work/items.json /work/run
#
# Python 3.12, because torch_tpu needs Python 3.11 or newer. The `xloop` extra
# installs JAX and torch_tpu. `jax[tpu]` adds the libtpu runtime. torch_tpu
# needs libtpu 0.0.50 or newer. The extra index gives the CPU build of torch,
# which torch_tpu needs.
#
# Every package is pinned, so that two builds of this file give the same
# engine. Change a version with a build argument, for example
# `--build-arg JAX_VERSION=<version>`. JAX_VERSION decides the libtpu version,
# so keep it at a release whose libtpu torch_tpu accepts.
# To install a locally built wheel, put it in the build context and pass
# `--build-arg XPROF_SPEC="./<wheel file>[xloop]"`.

# Replace with the digest of the base image, from
# `docker buildx imagetools inspect python:3.12-slim`.
FROM python:3.12-slim@sha256:0000000000000000000000000000000000000000000000000000000000000000

ARG PIP_VERSION="24.3.1"
ARG XPROF_VERSION="2.24.3"
ARG JAX_VERSION="0.11.2"
ARG TORCH_VERSION="2.15.0"
ARG TORCH_TPU_VERSION="0.3.0"
ARG XPROF_SPEC="xprof[xloop]==${XPROF_VERSION}"
ARG JAX_SPEC="jax[tpu]==${JAX_VERSION}"
ARG TORCH_INDEX_URL="https://download.pytorch.org/whl/cpu"

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# The build context is mounted only for this step, so that a local wheel can be
# installed without adding the context to the image.
RUN --mount=type=bind,source=.,target=/tmp/xloop_build_context \
    cd /tmp/xloop_build_context \
    && python -m pip install "pip==${PIP_VERSION}" \
    && python -m pip install --extra-index-url "${TORCH_INDEX_URL}" \
         "${XPROF_SPEC}" "${JAX_SPEC}" "torch==${TORCH_VERSION}" \
         "torch_tpu==${TORCH_TPU_VERSION}"

# The engine writes leases, traces and results here unless told otherwise.
WORKDIR /work

# The container runs as root: the TPU device nodes that the platform passes in
# (`/dev/vfio/*`) are usually owned by root.
ENTRYPOINT ["xloop"]
CMD ["doctor"]
