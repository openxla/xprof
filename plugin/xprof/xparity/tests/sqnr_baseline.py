"""Writes the SQNR leaf report of a fixed set of cases, one line per run.

The output is a parity baseline for `sqnr.py`. Run the tool at two revisions
and compare the two files byte for byte (for example with `cmp`). A change
that must not change behavior gives equal files.

The cases are 78 deterministic (reference, candidate) leaves: casts, spikes,
near-exact candidates, input views, complex, non-finite, DC, macro-window,
sharded, oracle, transposed and all-zero leaves. Each case runs with three
configs: six_gate_v1 at the default floor, six_gate_v1 at 30 dB and the derived
math. Each line holds the case name, the config name and the sorted
`SqnrLeafReport.to_dict()` items, or the exception that the audit raised.
"""

from collections.abc import Iterator, Sequence
from typing import Any

from absl import app
from absl import flags
import ml_dtypes
import numpy as np

from xprof.xparity import sqnr

_OUT = flags.DEFINE_string("out", "", "Path for the report lines.")

_SHAPES = (
    (7,),
    (300,),
    (5000,),
    (64, 64),
    (128, 48),
    (3, 40, 50),
    (2, 3, 33, 70),
    (1, 1),
    (1, 900),
    (900, 1),
    (1500, 1500),
)

Case = tuple[str, list[tuple[np.ndarray, np.ndarray]], dict[str, Any]]


def _bf16(x: np.ndarray) -> np.ndarray:
  """Rounds x to bfloat16 and returns it in the dtype of x."""
  return np.asarray(x).astype(ml_dtypes.bfloat16).astype(x.dtype)


def _f8(x: np.ndarray) -> np.ndarray:
  """Rounds x to float8_e4m3fn and returns it in the dtype of x."""
  return np.asarray(x).astype(ml_dtypes.float8_e4m3fn).astype(x.dtype)


def cases() -> Iterator[Case]:
  """Yields (name, pairs, audit_leaf keyword arguments) for every case."""
  rng = np.random.default_rng(7)
  for shape in _SHAPES:
    r = rng.standard_normal(shape).astype(np.float32)
    yield f"bf16{shape}", [(r, _bf16(r))], {}
    yield f"f8{shape}", [(r, _f8(r))], {}
    c = r.copy()
    c.flat[0] += 0.5
    yield f"spike{shape}", [(r, c)], {}
    yield f"tiny{shape}", [(r, r * np.float32(1 + 1e-6))], {}
    yield f"view{shape}", [(r, _bf16(r))], dict(input_views=[[_bf16(r) + 1e-3]])
    yield (
        f"pass{shape}",
        [(r, r + np.float32(1e-2) * r.mean())],
        dict(input_views=[[r + np.float32(0.3)]]),
    )
  z = rng.standard_normal((96, 96)) + 1j * rng.standard_normal((96, 96))
  z = z.astype(np.complex64)
  yield "cplx", [(z, z + 1e-3 * z.real)], {}
  yield (
      "cplx_bf",
      [(z, (_bf16(z.real) + 1j * _bf16(z.imag)).astype(np.complex64))],
      {},
  )
  yield (
      "cplx_im",
      [(z, (z.real + 1j * (z.imag * 1.01)).astype(np.complex64))],
      {},
  )
  q = z.copy()
  q.imag[:] = 1e-4 * q.real
  yield "cplx_lowim", [(q, (q.real + 1j * q.imag * 2).astype(np.complex64))], {}
  r = rng.standard_normal((200, 130)).astype(np.float32)
  r[3, 4] = np.nan
  r[10, :] = np.inf
  yield "nonfinite", [(r, _bf16(r))], {}
  r = (5 + 0.01 * rng.standard_normal((256, 256))).astype(np.float32)
  yield "dc", [(r, r + np.float32(1e-3))], {}
  yield "dc_corr", [(r, np.full_like(r, r.mean()))], {}
  r = rng.standard_normal((64, 2048)).astype(np.float32)
  c = r.copy()
  c[:, :1024] = _bf16(r[:, :1024])
  c[5, :] = 0.99 * r[5, :]
  yield "macro", [(r, c)], {}
  a = rng.standard_normal((40, 64)).astype(np.float32)
  b = rng.standard_normal((24, 64)).astype(np.float32)
  yield (
      "shards",
      [(a, _bf16(a)), (b, _bf16(b))],
      dict(input_views=[[a + 0.01, b + 0.01]]),
  )
  yield "oracle", [(a, _bf16(a))], dict(oracle_pairs=[a.astype(np.float64)])
  sq = rng.standard_normal((48, 48)).astype(np.float32)
  yield "transp", [(sq.T + 1e-3, sq.T)], dict(input_views=[[sq]])
  zero = np.zeros((30, 30), np.float32)
  yield "zero", [(zero, zero + 1e-9)], dict(atol=1e-8)


def report_lines() -> list[str]:
  """Returns one report line per (case, config)."""
  configs = (
      ("v1", sqnr.SqnrConfig.six_gate_v1()),
      ("v1_30", sqnr.SqnrConfig.six_gate_v1(min_sqnr_db=30.0)),
      ("der", sqnr.SqnrConfig()),
  )
  lines = []
  for name, pairs, kwargs in cases():
    for cfg_name, cfg in configs:
      try:
        rep = sqnr.audit_leaf(pairs, config=cfg, **kwargs).to_dict()
        lines.append(f"{name} {cfg_name} {sorted(rep.items())!r}")
      except Exception as e:  # pylint: disable=broad-exception-caught
        # A raise is part of the behavior that the baseline pins.
        lines.append(f"{name} {cfg_name} EXC {type(e).__name__}: {e}")
  return lines


def main(argv: Sequence[str]) -> None:
  if len(argv) > 1:
    raise app.UsageError(f"Too many positional arguments: {argv[1:]}")
  if not _OUT.value:
    raise app.UsageError("--out is required.")
  lines = report_lines()
  with open(_OUT.value, "w") as f:
    f.write("\n".join(lines) + "\n")
  print(f"Wrote {len(lines)} lines to {_OUT.value}.")


if __name__ == "__main__":
  app.run(main)
