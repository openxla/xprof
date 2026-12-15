# Copyright 2026 The XProf Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""One "host" of the multi-host tests, run as its own process.

`multihost_lib_test` starts several copies of this binary on one machine. The
environment variable `multihost_test_util.WORKER_MODE_ENV` selects the worker,
and `multihost_test_util.WORKER_ARGS_ENV` holds its arguments as JSON. The
worker prints its result as one JSON line that starts with
`multihost_test_util.RESULT_PREFIX`.

Workers:

  * `session`: one host of a multi-host run, without JAX. It takes part in a
    gather, a group lease, the port agreement of a JAX child and of a torch
    child, publishes a synthetic trace, and merges the traces on rank 0.
  * `jax`: one process of a JAX run over two CPU "slices". It builds a hybrid
    mesh, places a sharded input, runs a collective and gathers the output.
  * `engine`: one host of a multi-host engine run (`xloop_lib` with
    `multihost`), whose children join one JAX run over every host.
"""

from collections.abc import Mapping
import json
import os
import tempfile
from typing import Any, TypedDict

from absl import app
import jax
import numpy as np

from xprof.protobuf import xloop_item_pb2
from xprof.xloop import mesh_lib
from xprof.xloop import multihost_lib
from xprof.xloop import multihost_test_util
from xprof.xloop import xloop_lib


class SessionArgs(TypedDict):
  """The arguments of the `session` worker.

  Attributes:
    rank: The rank of this host.
    world: The number of hosts.
    control_port: The port of the rendezvous service.
    output_uri: The shared output directory.
    busy_ranks: The ranks whose lease fails.
  """

  rank: int
  world: int
  control_port: int
  output_uri: str
  busy_ranks: list[int]


class JaxArgs(TypedDict):
  """The arguments of the `jax` worker.

  Attributes:
    rank: The rank of this process.
    world: The number of processes.
    port: The coordinator port of the JAX run.
  """

  rank: int
  world: int
  port: int


class EngineArgs(TypedDict):
  """The arguments of the `engine` worker.

  Attributes:
    rank: The rank of this host.
    world: The number of hosts.
    control_port: The port of the rendezvous service.
    output_uri: The shared output directory.
    output_dir: This host's run directory.
    item_path: A serialized `XLoopItems` with one item.
    lease_timeout_sec: How long a host waits for its chips.
    run_id: The name of the run, the same on every host.
    lease_dir: This host's chip lease directory.
    worker_cmd: The command that starts an engine child.
  """

  rank: int
  world: int
  control_port: int
  output_uri: str
  output_dir: str
  item_path: str
  lease_timeout_sec: float
  run_id: str
  lease_dir: str
  worker_cmd: str


def _session_worker(args: SessionArgs) -> dict[str, Any]:
  """Runs one host of a multi-host run and returns what it saw."""
  cluster = multihost_lib.Cluster(
      process_id=args["rank"],
      num_processes=args["world"],
      coordinator_host="127.0.0.1",
      hostnames=tuple(["127.0.0.1"] * args["world"]),
  )
  session = multihost_lib.MultihostSession(
      cluster,
      args["control_port"],
      args["output_uri"],
      run_id="exp",
      init_timeout_sec=30,
      bind_host="127.0.0.1",
  )
  result: dict[str, Any] = {}
  try:
    result["gathered"] = session.allgather("hello", {"rank": args["rank"]}, 60)
    lease = multihost_test_util.FakeLease()

    def acquire(timeout_sec: float) -> multihost_test_util.FakeLease:
      del timeout_sec
      if args["rank"] in args["busy_ranks"]:
        raise multihost_test_util.BusyError("all chips are in use")
      return lease

    try:
      with session.group_lease(
          acquire, 5.0, "task0", busy_errors=(multihost_test_util.BusyError,)
      ):
        result["leased"] = True
    except multihost_lib.GroupBusyError as e:
      result["busy"] = e.to_dict()
    result["released"] = lease.released
    if "busy" in result:
      return result
    result["child_env"] = session.child_env("task0", "reference", 0, 60)
    result["torch_envs"] = session.torch_child_envs(
        "task0", "reference", 0, 2, topology="2,2,1", timeout_sec=60
    )
    with tempfile.TemporaryDirectory() as local:
      scale = 1.0 + args["rank"]
      multihost_test_util.write_host_trace(
          local,
          {
              "0": multihost_test_util.windows(10.0 * scale, 20.0 * scale),
              "1": multihost_test_util.windows(11.0 * scale, 19.0 * scale),
          },
      )
      result["uri"] = session.publish_trace("task0", "reference", 0, local)
    with tempfile.TemporaryDirectory() as scratch:
      timing = session.merge_role(
          "task0",
          "reference",
          [2],
          multihost_test_util.SEPARATOR,
          expected_device_count=2 * args["world"],
          scratch_dir=scratch,
          timeout_sec=60,
          role_modules={multihost_test_util.ROLE_MODULE},
          engine_module_prefixes=(multihost_test_util.INPUT_MOVE,),
      )
    if timing is not None:
      result["samples_sec"] = timing.samples_sec
      result["timing_device"] = timing.timing_device
      result["failure_reason"] = timing.failure_reason
      result["devices"] = sorted(timing.per_device_sec)
  finally:
    session.close()
  return result


def _hybrid_mesh() -> jax.sharding.Mesh:
  """Builds a data=4 x model=2 mesh whose "data" axis spans two slices."""
  spec = xloop_item_pb2.MeshSpec()
  spec.axes.add(
      name="data", size=4, type=xloop_item_pb2.MeshAxis.TYPE_AUTO, dcn_size=2
  )
  spec.axes.add(name="model", size=2, type=xloop_item_pb2.MeshAxis.TYPE_AUTO)
  declaration = mesh_lib.from_mesh_spec(spec)
  if declaration is None:
    raise ValueError("the mesh spec declares no mesh")
  return mesh_lib.build_mesh(declaration)


def _jax_worker(args: JaxArgs) -> dict[str, Any]:
  """Runs one process of a JAX run over two CPU "slices"."""
  cluster = multihost_lib.Cluster(
      process_id=args["rank"],
      num_processes=args["world"],
      coordinator_host="127.0.0.1",
  )
  joined = mesh_lib.initialize_distributed(
      multihost_lib.jax_child_env(cluster, args["port"], init_timeout_sec=60)
  )
  try:
    mesh = _hybrid_mesh()
    processes = [
        [device.process_index for device in row] for row in mesh.devices
    ]
    generator = mesh_lib.with_placed_inputs(
        lambda key: ((jax.random.normal(key, (8, 6)),), {}),
        mesh,
        {0: ("data", "model")},
    )
    with jax.set_mesh(mesh):
      # The key is made inside the program, so that no input of the program
      # lives on the devices of one process only.
      (x,), _ = jax.jit(lambda: generator(jax.random.key(0)))()
      total = jax.jit(
          jax.shard_map(
              lambda block: jax.lax.psum(block, ("data", "model")),
              in_specs=jax.sharding.PartitionSpec("data", "model"),
              out_specs=jax.sharding.PartitionSpec(),
          )
      )(x)
    host_x = mesh_lib.gather_to_host(x)
    host_total = mesh_lib.gather_to_host(total)
    # The sum of the 8 blocks of 2 x 3: rows split over "data", columns over
    # "model".
    expected = host_x.reshape(4, 2, 2, 3).sum(axis=(0, 2))
    statuses = mesh_lib.process_allgather_json(
        {"rank": args["rank"], "sha": f"s{args['rank']}"}
    )
    return {
        "joined": joined,
        "process_count": jax.process_count(),
        "device_count": jax.device_count(),
        "mesh_shape": dict(mesh.shape),
        "processes": processes,
        "x_sharded_over": len(x.sharding.device_set),
        "x_shape": list(host_x.shape),
        "total_ok": bool(np.allclose(host_total, expected, atol=1e-4)),
        "statuses": statuses,
    }
  finally:
    jax.distributed.shutdown()


def _engine_worker(args: EngineArgs) -> dict[str, Any]:
  """Runs one host of a multi-host engine run, as `xloop run --multihost`."""
  # 4 synthetic chips per "host", each host with its own lease directory, and
  # children started from the worker binary of the test.
  os.environ.update({
      "XLOOP_NUM_CHIPS": "4",
      "XLOOP_LEASE_DIR": args["lease_dir"],
      "XLOOP_WORKER_CMD": args["worker_cmd"],
  })
  batch = xloop_item_pb2.XLoopItems()
  with open(args["item_path"], "rb") as f:
    batch.ParseFromString(f.read())
  config = xloop_lib.XLoopConfig(
      output_dir=args["output_dir"],
      num_warmups=1,
      num_executions=4,
      run_optimized_code=False,
      worker_timeout_sec=300.0,
      lease_timeout_sec=args["lease_timeout_sec"],
      output_uri=args["output_uri"],
      multihost=True,
      coordinator_address=f"127.0.0.1:{args['control_port']}",
      process_id=args["rank"],
      num_processes=args["world"],
      multihost_run_id=args["run_id"],
  )
  outcome = xloop_lib.run_execution_with_outcome(list(batch.items), config)
  [item] = outcome.items
  [result] = item.execution_results.values()
  results_path = os.path.join(
      xloop_lib.task_dir(
          args["output_dir"], xloop_lib.item_label(item, 0), "default"
      ),
      "results.json",
  )
  results: dict[str, Any] = {}
  # A task that fails before its children run writes no results.
  if os.path.exists(results_path):
    with open(results_path) as f:
      results = json.load(f)
  return {
      "status": xloop_item_pb2.CodeStatus.Name(result.execution_status),
      "error_message": result.error_message,
      "busy": outcome.busy,
      "leased_chips": len(result.leased_chips),
      "results": results,
  }


def run_worker(environ: Mapping[str, str]) -> str:
  """Runs the worker that `environ` selects and returns its result line.

  Args:
    environ: The environment of this process.

  Returns:
    The result line to print.

  Raises:
    ValueError: If the worker mode is unknown.
  """
  mode = environ[multihost_test_util.WORKER_MODE_ENV]
  args = json.loads(environ[multihost_test_util.WORKER_ARGS_ENV])
  if mode == "session":
    result = _session_worker(args)
  elif mode == "jax":
    result = _jax_worker(args)
  elif mode == "engine":
    result = _engine_worker(args)
  else:
    raise ValueError(f"unknown worker mode {mode!r}")
  return multihost_test_util.RESULT_PREFIX + json.dumps(result)


def main(argv: list[str]) -> None:
  del argv
  print(run_worker(os.environ), flush=True)


if __name__ == "__main__":
  app.run(main)
