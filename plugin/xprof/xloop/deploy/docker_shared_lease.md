# Several XLoop containers on one TPU VM

The chip broker keeps its leases as `flock` locks on files in one directory.
Processes that share that directory never get the same chip. A container has
its own `/tmp`, so by default each container has its own leases and two
containers can lease the same chip.

To share the chips of one TPU VM between containers, give every container the
same lease directory. Use the host directory that the broker uses by default,
`/tmp/xloop_chips`, so that processes on the host share the same leases
without any setting:

```shell
# Once per host: the shared lease directory. It needs the same mode as /tmp
# (sticky, writable by every user), so that every user and container can
# create lock files in it, and nobody can delete the files of others.
sudo install -d -m 1777 /tmp/xloop_chips

docker run --rm \
  --device /dev/vfio \
  --ulimit memlock=-1:-1 \
  --net=host \
  -v /tmp/xloop_chips:/xloop_chips \
  -e XLOOP_LEASE_DIR=/xloop_chips \
  -v "$PWD:/work" \
  xloop:VERSION run /work/items.json /work/run
```

`xloop:VERSION` is the image that [Dockerfile](Dockerfile) builds, with a
fixed tag. Use the same image in every container.

Run the same command in each container. The flags:

Flag                         | Why
:--------------------------- | :--
`--device /dev/vfio`         | Passes the TPU device nodes in without privileged mode. To give a container only some chips, pass them one by one, for example `--device /dev/vfio/0 --device /dev/vfio/vfio`. The broker leases only chips whose device node it can open.
`--ulimit memlock=-1:-1`     | The TPU runtime locks host memory for DMA buffers. The default limit is too small.
`--net=host`                 | On v6e and TPU7x the TPU runtime connects to an agent on the host, at port 8353, for the links between chips. Without host networking, set `VBAR_CONTROL_SERVICE_URL` to an address of the host that the container can reach, port 8353.
`-v ...:/xloop_chips`        | The shared lease directory, the same host directory in every container.
`-e XLOOP_LEASE_DIR=...`     | Points the broker at the shared directory.

The containers do not need to share a process namespace (`--pid=host`). A
waiter in the queue holds an `flock` on its ticket file, and the broker checks
that lock, not a process ID, to tell whether the waiter is still alive. File
locks work across containers that share the directory.

Check the result with `xloop doctor` in each container: the `lease_dir` check
warns when the lease directory is not on a mount that the host shares, and the
`chips` check lists the chips that the container can open.

Processes that run directly on the host use `/tmp/xloop_chips` when
`XLOOP_LEASE_DIR` is not set, so they share the same leases.
