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
"""precision_lint: static precision rules on the jaxpr of a kernel.

The check walks the jaxpr of the kernel wrapper and every nested jaxpr, also
the bodies of `pallas_call`. It runs nothing. The walk that finds where each
value comes from is in `precision_sources`. This module holds the precision
classes, the model of the JAX and Mosaic lowering, and the two rules.

The rules are relative to a reference. A rule hit is a FINDING only where the
kernel uses lower precision than its reference. A hit that the reference has
too is a note with severity WARNING, and notes do not change the verdict.
Without a reference, every hit is a note and the verdict is BOUNDED_PASS.

Rules:

  f32_dot_default_precision
      Each float operand of a `dot_general`, `ragged_dot_general` or
      `conv_general_dilated` gets an effective precision class: bf16_1pass,
      bf16_3pass or f32. The class is the lower of two bounds. The first bound
      is the source cap. The check follows the operand back through ops that
      keep its values (casts, layout ops, selects and `reduce_precision`),
      into the operands of `jit`, `cond`, `scan`, `while`, `checkpoint`,
      `run_scoped` and custom derivative calls, and from a ref read to the
      initial value of the ref, the kernel operand (also through
      `input_output_aliases`), and the stores and copies into the ref. A value
      with at most 8 significant bits (bfloat16, a sub-16-bit float, a bool,
      an integer of 8 bits or less, or a literal such as 0.0) caps at
      bf16_1pass. A value with at most 16 significant bits (float16 or a
      16-bit integer) caps at bf16_3pass. Float32 data has no cap. A value that
      can come from several places (loop carries, cond results, selects, refs
      with several stores) takes the highest cap, and its low bound drops only
      when one of the places narrows data in the program. Arithmetic on
      narrowed data makes new values with a mark, and they keep the channel
      of the data before the narrowing. The second bound is
      the precision entry: DEFAULT or unset is bf16_1pass, HIGH is
      bf16_3pass, and HIGHEST is f32 (the `Precision` docstring in
      jax/_src/lax/lax.py). That docstring says precision affects float32
      only, so a float16 operand at DEFAULT gets bounds from bf16_1pass to its
      cap. Presets whose names say less than their class (tf32 or float16
      types, bfloat16 accumulation, float8 inputs) get a lower low bound. On a
      TPU the MXU rounds a float32 operand at DEFAULT precision to bfloat16
      and runs one pass, which gives about 2e-3 relative error. On a CPU the
      same jaxpr computes full float32, so only a static rule can see this
      before the kernel runs on a TPU.

      The check compares the kernel with the reference one operand at a time,
      in three channels: all float operands, data with at most 16 significant
      bits, and float32 or wider data. An operand that one bfloat16 pass holds
      exactly cannot lose bits, so it is in no channel. A value that the
      program narrows keeps the channel of the data before the narrowing. With
      the same number of operands in a channel, the sorted classes are matched
      one by one, and a kernel operand below its match is a finding. With
      different numbers, a kernel class below every reference class is a
      finding, and a class between the lowest and the highest reference class
      gives UNKNOWN. When the two programs have the same dots in the same order
      (same primitive and contraction size), the dots are also paired in that
      order. A lower kernel operand in that pairing that the sorted match does
      not show gives UNKNOWN, and a marked kernel operand is only explained by
      a marked reference operand at the same place that narrows at least as
      far on every path. A reference without float dots gives UNKNOWN for a
      kernel operand below f32. A kernel dot with a
      float32 or float16 operand at DEFAULT precision that is not lower is a
      note.

      Where a class is not known, the check uses bounds. A finding needs the
      kernel at its high bounds to be lower than the reference at its low
      bounds. A pass needs the kernel at its low bounds to be not lower than
      the reference at its high bounds. Otherwise the verdict is UNKNOWN. These
      cases give bounds: an unrecognized preset or `DotAlgorithm`; the presets
      above; an ANY_F8 preset on operands that are not both float8, which the
      lowering rejects; different `Precision` values for the two operands (the
      open-source XLA TPU path does not show how a TPU combines them); a
      float64 dot (its TPU class is not public); a marked operand; and a
      source that the walk cannot follow. Inside a Mosaic kernel (a
      `pallas_call`, or an `mpmd_map` from `pl.kernel` or `pl.core_map`) the
      Mosaic rules apply: an entry that Mosaic rejects is unknown, a dot with
      no float32 operand runs one pass, and a matrix-vector product runs in
      float32. JAX folds `jax_default_matmul_precision` into the precision
      param at trace time, so a global setting active during the trace is
      respected. The reference is classed by its TPU lowering, also when it
      runs on a CPU, and the check assumes default compiler flags. This rule
      checks the precision of the contraction only. The rounding of the result
      to the output dtype (for example preferred_element_type=bfloat16 against
      a float32-output reference) is the subject of rounding_bound, which
      reports only. TPU targets only.

  low_precision_accumulation
      A sum that is carried from step to step (a value read from a ref and
      written back to it, or a loop carry) adds the result of a `dot_general`
      or `ragged_dot_general`, and either the carried value or the dot output
      is a 16-bit or narrower float (`bfloat16`, `float16`, `float8_*`,
      `float6_*`, or `float4_*`). Each step then rounds the partial sum or the
      partial product to at most 11 significant bits. A one-shot low-precision
      dot that is not accumulated is not flagged by this rule. Inside a Mosaic
      kernel such a dot accumulates in float32 for a bfloat16 output
      (`_dot_general_lowering_rule` in jax/_src/pallas/mosaic/lowering.py).
      A hit is a finding when the reference has no such carried sum and every
      `dot_general`, `ragged_dot_general`, `conv_general_dilated`, and
      `reduce_sum` in the reference returns a float wider than 16 bits. A
      carried sum in the reference makes the hit a note. A one-shot 16-bit
      output in the reference gives UNKNOWN, because its accumulation type
      is not public. The rule follows the carried value and the dot result
      into and out of nested jaxprs (`pl.when` branches, loop bodies, calls
      and `run_scoped`), through selects, through `sub`, and through chains
      of sums such as `acc + dot1 + dot2` or `acc + (dot1 + dot2)`. Where it
      cannot follow the addend of a possible float sum, the verdict is
      UNKNOWN.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import functools
import time
import types
from typing import Any

import jax
import numpy as np

from xprof.xparity.formal import findings
from xprof.xparity.formal import jaxpr_util
from xprof.xparity.formal import precision_sources

CHECK = "precision_lint"

# Dot primitives evaluated by precision rules.
DOT_PRIMITIVES = precision_sources.DOT_PRIMITIVES
# Primitives that take a `precision` param, so they get a precision class.
_PRECISION_PRIMITIVES = precision_sources.CONTRACTION_PRIMITIVES
# Effective precision classes of a float dot operand on a TPU, from lowest to
# highest, and the cap of data wider than float32.
BF16_1PASS = precision_sources.BF16_1PASS
BF16_3PASS = precision_sources.BF16_3PASS
F32 = precision_sources.F32
_F64_CAP = precision_sources.F64_CAP
_LOW_FLOATS = frozenset({"bfloat16", "float16"})
# Marks a precision entry that the TPU lowering cannot use. Its class is
# unknown.
_UNSUPPORTED_ENTRY = object()
# Presets whose lowering raises unless both operands have one of the float8
# dtypes below (`DotAlgorithmPreset._convert_to_hlo_attr` in
# jax/_src/lax/lax.py).
_ANY_F8_PRESETS = frozenset({
    "ANY_F8_ANY_F8_F32",
    "ANY_F8_ANY_F8_F32_FAST_ACCUM",
    "ANY_F8_ANY_F8_ANY",
    "ANY_F8_ANY_F8_ANY_FAST_ACCUM",
})
_ANY_F8_DTYPES = frozenset({
    "float8_e4m3b11fnuz",
    "float8_e4m3fn",
    "float8_e4m3fnuz",
    "float8_e5m2",
    "float8_e5m2fnuz",
    "float8_e3m4",
    "float8_e4m3",
    "float8_e8m0fnu",
    "float8_e5m3fnu",
})
# Presets that Mosaic accepts on a `dot_general` inside a `pallas_call`, only
# with bfloat16 or float32 operands (`_parse_dot_precision_attr` in
# jax/_src/pallas/mosaic/lowering.py).
_MOSAIC_DOT_PRESETS = frozenset(
    {"BF16_BF16_F32_X3", "BF16_BF16_F32_X6", "BF16_BF16_F32_X9"}
)
_MOSAIC_PRESET_DTYPES = frozenset({"bfloat16", "float32"})
# Accumulator dtypes that the Mosaic `dot_general` rule accepts. It uses float32
# for a bfloat16 output and the output dtype otherwise
# (`_dot_general_lowering_rule` in jax/_src/pallas/mosaic/lowering.py).
_MOSAIC_DOT_ACC_FLOATS = frozenset(
    {"float32", "float8_e5m2", "float8_e4m3fn", "float8_e4m3b11fnuz"}
)
# `Precision` values that Mosaic accepts on a convolution inside a
# `pallas_call` (`_parse_precision_attr` in the same file).
_MOSAIC_CONV_PRECISIONS = frozenset({"DEFAULT", "HIGHEST"})
# Float output dtypes that the Mosaic convolution rule accepts. It accumulates
# in the output dtype and raises for any other float output
# (`_conv_lowering_rule` in the same file).
_MOSAIC_CONV_OUT_FLOATS = frozenset({
    "bfloat16",
    "float32",
    "float8_e5m2",
    "float8_e4m3fn",
    "float8_e4m3b11fnuz",
})
# Ops whose 16-bit float outputs make the reference low precision.
_ACCUMULATING_OPS = _PRECISION_PRIMITIVES | frozenset({"reduce_sum"})

# A lower bound for an entry that may lose more bits than one bfloat16 pass.
_BELOW_BF16 = -1
_CLASS_NAMES = ("bf16_1pass", "bf16_3pass", "f32", "f64")
# Presets that split each operand into two scaled float8_e4m3fn terms.
_FP8_SLICE_PRESETS = frozenset(
    {"F8E4M3FN_F8E4M3FN_F32_X3", "F8E4M3FN_F8E4M3FN_F32_X4"}
)
# Presets whose names say bfloat16 accumulation or float8 inputs.
_NARROW_PRESETS = _ANY_F8_PRESETS | frozenset({"BF16_BF16_BF16"})
# Presets whose names say tf32 inputs, and presets with float16 inputs.
_TF32_PRESETS = frozenset({"TF32_TF32_F32", "TENSORFLOAT32"})
_F16_PRESETS = frozenset({"F16_F16_F16", "F16_F16_F32"})
_PRESET_CLASSES = types.MappingProxyType({
    "DEFAULT": BF16_1PASS,
    "BFLOAT16": BF16_1PASS,
    "FASTEST": BF16_1PASS,
    "ANY_F8_ANY_F8_F32": BF16_1PASS,
    "ANY_F8_ANY_F8_F32_FAST_ACCUM": BF16_1PASS,
    "ANY_F8_ANY_F8_ANY": BF16_1PASS,
    "ANY_F8_ANY_F8_ANY_FAST_ACCUM": BF16_1PASS,
    "F8E4M3FN_F8E4M3FN_F32_X3": BF16_1PASS,
    "F8E4M3FN_F8E4M3FN_F32_X4": BF16_1PASS,
    "BF16_BF16_BF16": BF16_1PASS,
    "BF16_BF16_F32": BF16_1PASS,
    "HIGH": BF16_3PASS,
    "BFLOAT16_3X": BF16_3PASS,
    "TENSORFLOAT32": BF16_3PASS,
    "BF16_BF16_F32_X3": BF16_3PASS,
    "F16_F16_F16": BF16_3PASS,
    "F16_F16_F32": BF16_3PASS,
    "TF32_TF32_F32": BF16_3PASS,
    "HIGHEST": F32,
    "FLOAT32": F32,
    "BF16_BF16_F32_X6": F32,
    "BF16_BF16_F32_X9": F32,
    "TF32_TF32_F32_X3": F32,
    "F32_F32_F32": F32,
    "F64_F64_F64": F32,
})
# Pass counts of the `DotAlgorithm` forms that StableHLO knows
# (`getKnownDotAlgorithm` in stablehlo/dialect/Base.cpp). Other counts are
# unknown.
_BF16_PASS_COUNTS = frozenset({1, 3, 6, 9})
_TF32_PASS_COUNTS = frozenset({1, 3})
_NO_REFERENCE = "no reference: absolute rule reported as notes"
_REFERENCE_TRACE_FAILED = (
    "reference trace failed: relative check could not compare"
)
_RELATIVE = (
    "relative rule: a finding only where the kernel uses lower precision than"
    " the reference"
)
_REFERENCE_TPU_MODEL = (
    "reference dots are classed by their TPU lowering, also when the reference"
    " runs on a CPU, where precision has no effect"
)
_REFERENCE_MODEL_REASON = "reference_precision_model=tpu_lowering"
_DEFAULT_FLAGS = "default compiler flags"

# Primitives that add a value to a carried sum.
_SUM_PRIMITIVES = frozenset({"add", "add_any", "sub"})
# Primitives that may scale a carried sum after the add (`_find_add`).
_SCALE_PRIMITIVES = frozenset({"mul", "div"})
# Ops between an accumulation `add` and the value it produces. Selects cover
# `where(k == 0, partial, acc + partial)`. Sums cover chains such as
# `acc + dot1 + dot2` and `acc + dot + bias`.
_ADD_PASS_THROUGH = (
    frozenset({"convert_element_type", "reshape", "copy", "select_n"})
    | _SUM_PRIMITIVES
)
# Ops that keep the identity of a value for the dataflow rules: casts, layout
# changes, scaling and sums. `mul` and `div` let the rules see through
# `alpha * acc + dot(...)` and `dot(...) * scale`. Sums let them see a carried
# value in `(acc + dot1) + dot2` and the dots in `acc + (dot1 + dot2)`.
_PASS_THROUGH = _SUM_PRIMITIVES | frozenset({
    "convert_element_type",
    "reshape",
    "broadcast_in_dim",
    "transpose",
    "squeeze",
    "expand_dims",
    "copy",
    "copy_p",
    "mul",
    "div",
    "neg",
    "reduce_precision",
})


def _entry_name(entry: Any) -> str:
  """Returns the upper-case name of a precision entry or of a string."""
  if isinstance(entry, (jax.lax.Precision, jax.lax.DotAlgorithmPreset)):
    return entry.name
  return str(entry).upper()


def is_default_precision(entry: Any) -> bool:
  """Returns whether a precision entry of a dot op means the default."""
  return entry is None or _entry_name(entry) == "DEFAULT"


def _is_low_float(dtype_name: str) -> bool:
  """True if `dtype_name` is a 16-bit or narrower float dtype."""
  return dtype_name in _LOW_FLOATS or dtype_name.startswith(
      precision_sources.SUB_16BIT_FLOAT_PREFIXES
  )


def _side_type(entry: jax.lax.DotAlgorithm, side: str) -> Any:
  """Returns the precision type of the `side` operand of a `DotAlgorithm`."""
  return entry.lhs_precision_type if side == "lhs" else entry.rhs_precision_type


def _dot_algorithm_class(entry: jax.lax.DotAlgorithm, side: str) -> int | None:
  """Classifies a `jax.lax.DotAlgorithm` NamedTuple for one operand side.

  The JAX lowering casts each operand to its precision type before the dot
  (`_handle_dot_precision` in jax/_src/lax/lax.py). So the class is what one
  value of that type holds, whatever the pass count. A bfloat16 operand gives
  `BF16_1PASS` also for 3, 6 or 9 passes. StableHLO knows only a component
  count of 1, so other counts are unknown.

  Args:
    entry: The `DotAlgorithm`.
    side: `"lhs"` or `"rhs"`.

  Returns:
    The precision class of the side, or None when it is unknown.
  """
  name = precision_sources.raw_dtype_name(_side_type(entry, side)).lower()
  try:
    ops = int(entry.num_primitive_operations)
    lhs_components = int(entry.lhs_component_count)
    rhs_components = int(entry.rhs_component_count)
  except (TypeError, ValueError):
    return None
  if lhs_components != 1 or rhs_components != 1:
    return None
  if name in ("float32", "float64"):
    return F32
  if name == "bfloat16":
    return BF16_1PASS if ops in _BF16_PASS_COUNTS else None
  if name.startswith(precision_sources.SUB_16BIT_FLOAT_PREFIXES):
    # Only one pass, and the float8_e4m3fn X3 and X4 presets, are known. Other
    # multi-pass forms of these narrow floats are unknown.
    if ops == 1 or (name == "float8_e4m3fn" and ops in (3, 4)):
      return BF16_1PASS
    return None
  if name == "float16":
    return BF16_3PASS if ops == 1 else None
  if "tf32" in name or "tfloat32" in name:
    return BF16_3PASS if ops in _TF32_PASS_COUNTS else None
  return None


def precision_class(entry: Any, side: str = "lhs") -> int | None:
  """Returns the precision class of one precision entry of a dot primitive.

  Args:
    entry: A `Precision` value, a `DotAlgorithmPreset`, a `DotAlgorithm`, a
      string, or None.
    side: `"lhs"` or `"rhs"`, used when `entry` is a `DotAlgorithm`.

  Returns:
    `BF16_1PASS`, `BF16_3PASS`, or `F32` when `entry` is recognized, or None
    when the preset name or `DotAlgorithm` operand dtype is unknown.
  """
  if entry is None:
    return BF16_1PASS
  if isinstance(entry, jax.lax.DotAlgorithm):
    return _dot_algorithm_class(entry, side)
  return _PRESET_CLASSES.get(_entry_name(entry))


def per_operand_precisions(precision: Any) -> tuple[Any, Any]:
  """Splits a dot precision param into `(lhs, rhs)` entries."""
  if (
      isinstance(precision, (tuple, list))
      and not isinstance(precision, jax.lax.DotAlgorithm)
      and len(precision) == 2
  ):
    return precision[0], precision[1]
  return precision, precision


# Ops that keep the identity of a carried sum for the accumulation rule.
_CARRY_THROUGH = (
    _PASS_THROUGH
    | precision_sources.LOSSLESS
    | frozenset(precision_sources.SELECTING)
)


def _is_preset(entry: Any) -> bool:
  """True if `entry` is a `DotAlgorithmPreset`, including its DEFAULT."""
  return isinstance(entry, jax.lax.DotAlgorithmPreset)


def _is_dot_algorithm(entry: Any) -> bool:
  """True if `entry` is a `DotAlgorithm` or a `DotAlgorithmPreset`."""
  return isinstance(entry, (jax.lax.DotAlgorithm, jax.lax.DotAlgorithmPreset))


def _is_plain_precision(entry: Any) -> bool:
  """True if `entry` is None or a `Precision` value, not a dot algorithm."""
  return entry is None or isinstance(entry, jax.lax.Precision)


def _mosaic_accepts(
    primitive: str,
    lhs_prec: Any,
    rhs_prec: Any,
    lhs_dtype: str,
    rhs_dtype: str,
    out_dtype: str,
) -> bool:
  """True if Mosaic lowers `primitive` with these precision entries.

  Follows `_parse_dot_precision_attr` and `_parse_precision_attr` in
  jax/_src/pallas/mosaic/lowering.py. Both match the entry against `Precision`
  values and presets, so they raise for any other entry, and both reject
  different entries for the two operands. A `dot_general` takes DEFAULT, HIGH,
  HIGHEST, or a preset in `_MOSAIC_DOT_PRESETS` on bfloat16 or float32
  operands, and its accumulator must be in `_MOSAIC_DOT_ACC_FLOATS` or an
  integer type. A convolution takes DEFAULT or HIGHEST, and its output must be
  in `_MOSAIC_CONV_OUT_FLOATS` or an integer type. Mosaic has no lowering for
  other primitives.

  Args:
    primitive: The primitive name.
    lhs_prec: The precision entry of the left operand.
    rhs_prec: The precision entry of the right operand.
    lhs_dtype: The dtype name of the left operand.
    rhs_dtype: The dtype name of the right operand.
    out_dtype: The dtype name of the output.

  Returns:
    True if Mosaic accepts the entries, False if it raises for them.
  """
  if lhs_prec != rhs_prec:
    return False
  if primitive == "dot_general":
    acc_dtype = "float32" if out_dtype == "bfloat16" else out_dtype
    is_float = acc_dtype.startswith("float")
    if is_float and acc_dtype not in _MOSAIC_DOT_ACC_FLOATS:
      return False
  if primitive == "conv_general_dilated":
    if _is_float_dtype(out_dtype) and out_dtype not in _MOSAIC_CONV_OUT_FLOATS:
      return False
  if lhs_prec is None:
    return primitive in ("dot_general", "conv_general_dilated")
  is_precision = isinstance(lhs_prec, jax.lax.Precision)
  if primitive == "dot_general":
    if is_precision:
      return True
    return (
        _is_preset(lhs_prec)
        and lhs_prec.name in _MOSAIC_DOT_PRESETS
        and {lhs_dtype, rhs_dtype} <= _MOSAIC_PRESET_DTYPES
    )
  if primitive == "conv_general_dilated":
    return is_precision and lhs_prec.name in _MOSAIC_CONV_PRECISIONS
  return False


def _is_mosaic_matvec(eqn: Any) -> bool:
  """True if Mosaic lowers this `dot_general` as a matrix-vector product.

  `_dot_general_lowering_rule` in jax/_src/pallas/mosaic/lowering.py takes
  this path when both operands have rank 2, both contract dimension 1, the rhs
  has one row, and the operands are not both float32. It casts both operands to
  the float32 accumulator, then multiplies and adds in float32. It does not use
  the precision attribute.

  Args:
    eqn: A `dot_general` equation inside a Mosaic kernel.

  Returns:
    True if the equation has the matrix-vector shapes and dtypes above.
  """
  if eqn.primitive.name != "dot_general":
    return False
  try:
    (lhs_contract, rhs_contract), _ = eqn.params["dimension_numbers"]
    lhs_shape = tuple(eqn.invars[0].aval.shape)
    rhs_shape = tuple(eqn.invars[1].aval.shape)
  except (AttributeError, KeyError, TypeError, ValueError):
    return False
  dtypes = (
      precision_sources.dtype_name(eqn.invars[0]),
      precision_sources.dtype_name(eqn.invars[1]),
  )
  return (
      tuple(lhs_contract) == (1,)
      and tuple(rhs_contract) == (1,)
      and len(lhs_shape) == 2
      and len(rhs_shape) == 2
      and rhs_shape[0] == 1
      and dtypes != ("float32", "float32")
      and precision_sources.dtype_name(eqn.outvars[0])
      in ("float32", "bfloat16")
  )


def _float64_class(entry: Any, side: str) -> int | None:
  """Returns the class of a dot algorithm on a float64 operand.

  `get_algorithm_compute_types` in jax/_src/lax/lax.py casts the operand to the
  algorithm type. A preset with no supported types keeps float64, which the
  algorithm then does not describe, so the class is unknown.

  Args:
    entry: A dot algorithm, or an entry that `precision_class` may not know.
    side: `"lhs"` or `"rhs"`.

  Returns:
    The class, or None when it is unknown.
  """
  if _is_preset(entry):
    supported = (
        entry.supported_lhs_types
        if side == "lhs"
        else entry.supported_rhs_types
    )
    if supported is None:
      return None
  return precision_class(entry, side=side)


def _casts_to_float64(entry: Any, side: str) -> bool:
  """True if the dot algorithm `entry` casts the `side` operand to float64."""
  if isinstance(entry, jax.lax.DotAlgorithm):
    return (
        precision_sources.raw_dtype_name(_side_type(entry, side)).lower()
        == "float64"
    )
  return _entry_name(entry) == "F64_F64_F64"


def _xla_rejects(
    primitive: str, entry: Any, lhs_dtype: str, rhs_dtype: str
) -> bool:
  """True if the XLA lowering of `primitive` raises for the entry `entry`.

  The lowering of `dot_general` and `ragged_dot_general` turns a preset into a
  dot algorithm attribute (`_handle_dot_precision` in jax/_src/lax/lax.py). For
  an ANY_F8 preset this raises unless both operands are float8
  (`DotAlgorithmPreset._convert_to_hlo_attr`). The lowering of
  `conv_general_dilated` drops the preset, so it does not raise.

  Args:
    primitive: The primitive name.
    entry: The precision entry. Presets apply to both operands.
    lhs_dtype: The dtype name of the left operand.
    rhs_dtype: The dtype name of the right operand.

  Returns:
    True if the lowering raises for these operands.
  """
  return (
      primitive in ("dot_general", "ragged_dot_general")
      and _is_preset(entry)
      and entry.name in _ANY_F8_PRESETS
      and not {lhs_dtype, rhs_dtype} <= _ANY_F8_DTYPES
  )


def _is_mismatched_tuple(lhs_prec: Any, rhs_prec: Any) -> bool:
  """True if the two operands have different `Precision` values.

  The open-source XLA TPU path does not show how a TPU combines different
  operand precisions. The GPU path takes the higher one (`GetComputePrecision`
  in xla/backends/gpu/libraries/cublas/gemm_config.cc).

  Args:
    lhs_prec: The precision entry of the left operand.
    rhs_prec: The precision entry of the right operand.

  Returns:
    True if both entries are plain `Precision` values with different names.
  """
  if not (_is_plain_precision(lhs_prec) and _is_plain_precision(rhs_prec)):
    return False
  lhs_name = "DEFAULT" if lhs_prec is None else _entry_name(lhs_prec)
  rhs_name = "DEFAULT" if rhs_prec is None else _entry_name(rhs_prec)
  return lhs_name != rhs_name


def _lowered_entry(primitive: str, entry: Any, side: str) -> Any:
  """Returns the precision entry that the XLA TPU lowering of `primitive` uses.

  `DotAlgorithmPreset.DEFAULT` adds no algorithm, so it is DEFAULT precision.
  `dot_general` keeps a dot algorithm. The lowering of `conv_general_dilated`
  drops it and uses DEFAULT precision with no operand cast
  (`_conv_general_dilated_lower` and `_full_precision` in jax/_src/lax). The
  TPU lowering of `ragged_dot_general` drops it when the
  `jax_ragged_dot_use_ragged_dot_instruction` flag is set, and keeps it when the
  flag is not set. This module does not read the flag, so the class is unknown,
  except for an operand that the algorithm casts to float64. Equations inside a
  Mosaic kernel use `_pallas_entry` instead.

  Args:
    primitive: The primitive name.
    entry: The precision entry of one operand.
    side: `"lhs"` or `"rhs"`.

  Returns:
    `entry`, None for DEFAULT precision, or `_UNSUPPORTED_ENTRY` when the
    class is unknown.
  """
  if entry is None or not _is_dot_algorithm(entry):
    return entry
  if _is_preset(entry) and _entry_name(entry) == "DEFAULT":
    return None
  if primitive == "conv_general_dilated":
    return None
  if primitive == "ragged_dot_general" and not _casts_to_float64(entry, side):
    return _UNSUPPORTED_ENTRY
  return entry


def _pallas_entry(
    primitive: str, entry: Any, lhs_dtype: str, rhs_dtype: str
) -> Any:
  """Returns the entry that Mosaic uses for an entry that it accepts.

  For a `dot_general` with no float32 operand, Mosaic drops the contract
  precision and runs one pass (`_parse_dot_precision_attr`).

  Args:
    primitive: The primitive name.
    entry: An entry that `_mosaic_accepts`.
    lhs_dtype: The dtype name of the left operand.
    rhs_dtype: The dtype name of the right operand.

  Returns:
    `entry`, or None for DEFAULT precision.
  """
  if primitive == "dot_general" and "float32" not in (lhs_dtype, rhs_dtype):
    return None
  return entry


def _entry_bounds(lowered: Any, side: str, dtype_name: str) -> tuple[int, int]:
  """Returns the lowest and highest class that a lowered entry may give.

  Args:
    lowered: The entry that the lowering uses (`_lowered_entry` or
      `_pallas_entry`).
    side: `"lhs"` or `"rhs"`.
    dtype_name: The dtype name of the operand.

  Returns:
    `(low, high)`. A known entry gives its class twice. Entries whose names
    (`DotAlgorithmPreset` in jax/_src/lax/lax.py) say less than their class
    get a lower low bound:

    - The float8 slice presets split each operand into two scaled
      float8_e4m3fn terms (their docstrings). Two terms hold at most 8
      significant bits, but the shared scale can drop bits of small elements.
    - BF16_BF16_BF16 accumulates in bfloat16, and the ANY_F8 presets take
      float8 inputs. Both may lose more than one bfloat16 pass.
    - A tf32 type holds 11 significant bits, between one bfloat16 pass and
      `BF16_3PASS`.
    - A float16 type holds 11 significant bits with a smaller exponent range
      than float32, so a cast from wider data may lose more than one bfloat16
      pass. F16_F16_F16 also accumulates in float16.
    - A raw `DotAlgorithm` gets the same low bounds from its types. A cast to
      float16 or to a float8 or narrower type from other data, a split into
      float8 terms, and a 16-bit or narrower accumulator each give
      `_BELOW_BF16`.

    Any other unknown entry gives `(_BELOW_BF16, _F64_CAP)`.
  """
  if lowered is _UNSUPPORTED_ENTRY:
    return _BELOW_BF16, _F64_CAP
  name = _entry_name(lowered)
  if name in _FP8_SLICE_PRESETS or name in _NARROW_PRESETS:
    return _BELOW_BF16, BF16_1PASS
  if name in _TF32_PRESETS:
    return BF16_1PASS, BF16_3PASS
  if name == "F16_F16_F32" and dtype_name == "float16":
    return BF16_3PASS, BF16_3PASS
  if name in _F16_PRESETS:
    return _BELOW_BF16, BF16_3PASS
  low = None
  if dtype_name == "float64" and not _is_plain_precision(lowered):
    cls = _float64_class(lowered, side)
  else:
    cls = precision_class(lowered, side=side)
  if cls is None:
    return _BELOW_BF16, _F64_CAP
  if isinstance(lowered, jax.lax.DotAlgorithm):
    # `precision_class` has checked the counts and the types. A narrow cast
    # type or a narrow accumulator can still lose more than its class says.
    ptype = precision_sources.raw_dtype_name(_side_type(lowered, side)).lower()
    accumulation = precision_sources.raw_dtype_name(
        lowered.accumulation_type
    ).lower()
    if "tf32" in ptype or "tfloat32" in ptype:
      low = BF16_1PASS
    if ptype == "float16" and dtype_name != "float16":
      low = _BELOW_BF16
    if ptype.startswith(precision_sources.SUB_16BIT_FLOAT_PREFIXES) and (
        dtype_name != ptype or lowered.num_primitive_operations in (3, 4)
    ):
      # A cast from other data to a float8 or narrower type, and a split into
      # scaled float8 terms, can drop bits of small elements.
      low = _BELOW_BF16
    if _is_low_float(accumulation):
      low = _BELOW_BF16
  return (cls if low is None else min(low, cls)), cls


@dataclasses.dataclass(frozen=True)
class _Operand:
  """The precision bounds of one float operand of a dot.

  Attributes:
    side: `"lhs"` or `"rhs"`.
    channel: `"f16"` for data with at most 16 significant bits, `"f32"` for
      float32 or wider data, or None for data that one bfloat16 pass holds
      exactly. A value that the program narrows keeps the channel of the data
      before the narrowing.
    low: The lowest class that the operand may have.
    high: The highest class that the operand may have.
    float64_dot: Whether the operand is a float64 operand of a dot without a
      cast, or another operand of such a dot. The class of a float64 dot on a
      TPU is not public. The operand then has `min(high, v)` for one unknown
      class `v` that every float64 dot shares.
    upstream: Whether arithmetic made the operand from data that the program
      narrowed (`precision_sources.Source.upstream`).
    narrowed: Whether the program narrows wider data on the way to the operand
      (`precision_sources.Source.narrowed`), for example a float64 input cast to
      float32.
    upstream_low: The lowest cap of that narrowed data over all paths, or None
      (`precision_sources.Source.upstream_low`).
    upstream_shallow: The highest cap of that narrowed data over all paths, or
      None when some path is not narrowed
      (`precision_sources.Source.upstream_shallow`).
  """

  side: str
  channel: str | None
  low: int
  high: int
  float64_dot: bool = False
  upstream: bool = False
  narrowed: bool = False
  upstream_low: int | None = None
  upstream_shallow: int | None = None

  @property
  def exact(self) -> bool:
    """Whether one bfloat16 pass holds the operand and its entry keeps it."""
    return self.channel is None and self.low >= BF16_1PASS


def _known_min(operands: Sequence[_Operand], channel: str | None) -> int | None:
  """Returns the lowest class of the operands in `channel`.

  Args:
    operands: The operands of a dot.
    channel: A channel, or None for all operands.

  Returns:
    The class, or None when no operand is in the channel or a class is not
    known.
  """
  chosen = [o for o in operands if channel is None or o.channel == channel]
  if not chosen or any(o.float64_dot or o.low != o.high for o in chosen):
    return None
  return min(o.high for o in chosen)


@dataclasses.dataclass(frozen=True)
class _FloatDot:
  """A precision primitive with float inputs, and the bounds of its operands.

  Attributes:
    site: Where the equation is.
    operands: The float operands, with the sources that the walk follows. An
      unknown source has the cap of its own dtype.
    narrowed_operands: The same operands, with an unknown source taken as
      float32 data that the program narrowed to bfloat16.
    default_sides: Float operands (`lhs`, `rhs`) at DEFAULT precision whose
      source values need more than one bfloat16 pass.
    default_dtypes: Ordered unique dtype names for `default_sides`.
    unknown_precisions: Descriptions of the precision entries whose class is not
      known.
  """

  site: jaxpr_util.Site
  operands: tuple[_Operand, ...]
  narrowed_operands: tuple[_Operand, ...]
  default_sides: tuple[str, ...]
  default_dtypes: tuple[str, ...]
  unknown_precisions: tuple[str, ...] = ()

  @property
  def precision_class(self) -> int | None:
    """The lowest class of all float operands, or None if not known."""
    return _known_min(self.operands, None)

  @property
  def f16_class(self) -> int | None:
    """The lowest class of the float16-width data, or None."""
    return _known_min(self.operands, "f16")

  @property
  def f32_class(self) -> int | None:
    """The lowest class of the float32 or wider data, or None."""
    return _known_min(self.operands, "f32")

  @property
  def lowest_class(self) -> int | None:
    """The lowest class when unknown sources are narrowed, or None."""
    return _known_min(self.narrowed_operands, None)


def _operand(
    side: str,
    source: precision_sources.Source,
    bounds: tuple[int, int],
    float64_dot: bool,
) -> _Operand:
  """Returns the bounds of one operand from its source and entry bounds."""
  if source.origin <= BF16_1PASS:
    channel = None
  elif source.origin == BF16_3PASS:
    channel = "f16"
  else:
    channel = "f32"
  return _Operand(
      side=side,
      channel=channel,
      low=min(source.low, bounds[0]),
      high=min(source.cap, bounds[1]),
      float64_dot=float64_dot,
      upstream=source.upstream,
      narrowed=source.narrowed,
      upstream_low=source.upstream_low,
      upstream_shallow=source.upstream_shallow,
  )


def _is_float_dtype(name: str) -> bool:
  return name.startswith("float") or name in _LOW_FLOATS


@dataclasses.dataclass(frozen=True)
class _DotLowering:
  """How the lowering uses the precision entries of one precision primitive.

  Attributes:
    mosaic: Whether the equation is inside a Mosaic kernel.
    lowered: The entry that the lowering uses for each side (`_lowered_entry`,
      or `_pallas_entry` in a Mosaic kernel).
    keeps_float64: For each side, whether a float64 operand stays float64.
    rejected: Whether the lowering raises for the entries (`_mosaic_accepts` or
      `_xla_rejects`).
    matvec: Whether Mosaic computes the equation as a matrix-vector product
      (`_is_mosaic_matvec`).
    mismatched: Whether the two sides have different `Precision` values on the
      XLA path (`_is_mismatched_tuple`).
    float64_dot: Whether the XLA path keeps a float64 operand.
  """

  mosaic: bool
  lowered: Mapping[str, Any]
  keeps_float64: Mapping[str, bool]
  rejected: bool
  matvec: bool
  mismatched: bool
  float64_dot: bool

  def on_float64_dot(self, side: str) -> bool:
    """True if the `side` operand is a float64 operand of a float64 dot."""
    return self.float64_dot and self.keeps_float64[side]

  def bounds(self, side: str, dtype_name: str) -> tuple[int, int]:
    """Returns the class bounds that the entry gives one float operand.

    Args:
      side: `"lhs"` or `"rhs"`.
      dtype_name: The dtype name of the operand.

    Returns:
      `(low, high)` before the source cap of the operand applies.
    """
    lowered = self.lowered[side]
    if self.rejected:
      return _BELOW_BF16, _F64_CAP
    if self.matvec or self.on_float64_dot(side):
      return _F64_CAP, _F64_CAP
    if self.mismatched:
      return BF16_1PASS, _F64_CAP
    if (
        not self.mosaic
        and dtype_name == "float16"
        and _is_plain_precision(lowered)
        and is_default_precision(lowered)
    ):
      # The Precision docstring says precision affects float32 only, so the
      # class of a float16 operand at DEFAULT is not public.
      return BF16_1PASS, BF16_3PASS
    return _entry_bounds(lowered, side, dtype_name)

  def is_default(self, side: str, dtype_name: str) -> bool:
    """True if a float32 or float16 operand runs at DEFAULT precision.

    Args:
      side: `"lhs"` or `"rhs"`.
      dtype_name: The dtype name of the operand.

    Returns:
      True if the lowering uses DEFAULT precision for the operand. False for
      other dtypes, and for rejected, matrix-vector, mismatched and float64
      dots, which get their bounds from other rules.
    """
    return (
        dtype_name in ("float32", "float16")
        and is_default_precision(self.lowered[side])
        and not (
            self.rejected
            or self.matvec
            or self.mismatched
            or self.on_float64_dot(side)
        )
    )


def _dot_lowering(level: precision_sources.Level, eqn: Any) -> _DotLowering:
  """Returns how the lowering uses the precision entries of `eqn`.

  Args:
    level: The jaxpr that holds the equation.
    eqn: A precision primitive.

  Returns:
    The lowering facts of the equation.
  """
  lhs_prec, rhs_prec = per_operand_precisions(eqn.params.get("precision"))
  primitive = eqn.primitive.name
  lhs_dtype = precision_sources.dtype_name(eqn.invars[0])
  rhs_dtype = precision_sources.dtype_name(eqn.invars[1])
  entries = {"lhs": lhs_prec, "rhs": rhs_prec}
  if level.mosaic:
    rejected = not _mosaic_accepts(
        primitive,
        lhs_prec,
        rhs_prec,
        lhs_dtype,
        rhs_dtype,
        precision_sources.dtype_name(eqn.outvars[0]),
    )
    lowered = {
        side: _pallas_entry(primitive, entry, lhs_dtype, rhs_dtype)
        for side, entry in entries.items()
    }
  else:
    rejected = _xla_rejects(primitive, lhs_prec, lhs_dtype, rhs_dtype)
    lowered = {
        side: _lowered_entry(primitive, entry, side)
        for side, entry in entries.items()
    }
  keeps_float64 = {
      side: _is_plain_precision(entry) or _casts_to_float64(entry, side)
      for side, entry in lowered.items()
  }
  return _DotLowering(
      mosaic=level.mosaic,
      lowered=lowered,
      keeps_float64=keeps_float64,
      rejected=rejected,
      matvec=level.mosaic and not rejected and _is_mosaic_matvec(eqn),
      mismatched=not level.mosaic and _is_mismatched_tuple(lhs_prec, rhs_prec),
      float64_dot=not level.mosaic
      and (
          (lhs_dtype == "float64" and keeps_float64["lhs"])
          or (rhs_dtype == "float64" and keeps_float64["rhs"])
      ),
  )


def _classify_float_dot(
    sources: precision_sources.Sources,
    index: int,
    position: int,
) -> _FloatDot | None:
  """Classifies one precision primitive with float operands.

  Each operand gets a source cap (`precision_sources.Sources`) and the class
  bounds of the entry that the lowering uses (`_DotLowering.bounds`). The
  operand class is the
  lower of the two. An entry that the lowering rejects gives unknown bounds. A
  Mosaic matrix-vector product keeps each operand at its cap. Different
  `Precision` values for the two operands on the XLA path give bounds from one
  bfloat16 pass up to the cap. A float64 dot without a cast has a class that
  is not public (`_Operand.float64_dot`).

  Args:
    sources: The source walker of the program.
    index: The level that holds the equation.
    position: The position of the equation in the level.

  Returns:
    The classified dot, or None when no operand is a float.
  """
  level = sources.levels[index]
  eqn = level.jaxpr.eqns[position]
  lowering = _dot_lowering(level, eqn)
  lhs_prec, rhs_prec = per_operand_precisions(eqn.params.get("precision"))
  operands: list[_Operand] = []
  narrowed: list[_Operand] = []
  default_sides: list[str] = []
  default_dtypes: list[str] = []
  unknown: list[str] = []
  for side, atom, prec in (
      ("lhs", eqn.invars[0], lhs_prec),
      ("rhs", eqn.invars[1], rhs_prec),
  ):
    name = precision_sources.dtype_name(atom)
    if not _is_float_dtype(name):
      continue
    bounds = lowering.bounds(side, name)
    on_float64_dot = lowering.on_float64_dot(side)
    followed = sources.source(index, atom)
    operands.append(_operand(side, followed, bounds, on_float64_dot))
    narrowed.append(
        _operand(
            side,
            sources.source(index, atom, narrowed=True),
            bounds,
            on_float64_dot,
        )
    )
    if operands[-1].low != operands[-1].high:
      unknown.append(f"{side}:{prec}")
    if followed.cap > BF16_1PASS and lowering.is_default(side, name):
      default_sides.append(side)
      if name not in default_dtypes:
        default_dtypes.append(name)
  if not operands:
    return None
  return _FloatDot(
      site=precision_sources.site(level, position, eqn),
      operands=tuple(operands),
      narrowed_operands=tuple(narrowed),
      default_sides=tuple(default_sides),
      default_dtypes=tuple(default_dtypes),
      unknown_precisions=tuple(unknown),
  )


def _collect_float_dots(sources: precision_sources.Sources) -> list[_FloatDot]:
  """Returns the float dots of a traced program.

  Args:
    sources: The source walker of the program. Its `unmapped` set then names the
      primitives where the walk could not follow a value.

  Returns:
    The classified float dots, in level and equation order.
  """
  out = []
  for index, level in enumerate(sources.levels):
    for position, eqn in enumerate(level.jaxpr.eqns):
      if eqn.primitive.name not in _PRECISION_PRIMITIVES:
        continue
      dot = _classify_float_dot(sources, index, position)
      if dot is not None:
        out.append(dot)
  return out


def _lowest(classes: Sequence[int | None]) -> int | None:
  """Lowest of `classes`, `F32` if empty, or None if an unknown may be lower."""
  known_min = min((c for c in classes if c is not None), default=F32)
  if any(c is None for c in classes):
    return None
  return known_min


def _class_label(cls: int | None) -> str:
  """Returns the name of a precision class, or `unknown` for None."""
  return "unknown" if cls is None else _CLASS_NAMES[cls]


def _rank_label(rank: int) -> str:
  """Returns the name of a class on the doubled scale of `_compare_dots`."""
  if rank < 0:
    return "below_bf16_1pass"
  if rank % 2:
    return "float64_dot"
  return _CLASS_NAMES[min(rank // 2, _F64_CAP)]


def _channel_label(dots: Sequence[_FloatDot], channel: str) -> str:
  """Returns the lowest class label of the dots that have `channel` data."""
  classes = []
  for dot in dots:
    if any(o.channel == channel for o in dot.operands):
      classes.append(_known_min(dot.operands, channel))
  if not classes:
    return "none"
  return _class_label(_lowest(classes))


def _summarize_dots(
    sources: precision_sources.Sources, role: str
) -> tuple[list[_FloatDot], list[str]]:
  """Returns the float dots of a program and the reason tokens for them.

  Args:
    sources: The source walker of the program.
    role: `kernel` or `reference`, used in the reason tokens.

  Returns:
    `(dots, reasons)`. The reasons are `<role>_min_dot_precision=...`,
    `<role>_min_f16_source_precision=...`,
    `<role>_min_f32_source_precision=...`, one
    `unknown_<role>_dot_precision=...` per dot with an unknown entry, and one
    `unmapped_<role>_source=...` per primitive where the source walk stopped.
  """
  dots = _collect_float_dots(sources)
  unmapped = sources.unmapped
  reasons = [
      (
          f"{role}_min_dot_precision="
          f"{_class_label(_lowest([d.precision_class for d in dots]))}"
      ),
      f"{role}_min_f16_source_precision={_channel_label(dots, 'f16')}",
      f"{role}_min_f32_source_precision={_channel_label(dots, 'f32')}",
  ]
  for dot in dots:
    if dot.unknown_precisions:
      reasons.append(
          f"unknown_{role}_dot_precision=" + ",".join(dot.unknown_precisions)
      )
  reasons.extend(f"unmapped_{role}_source={p}" for p in sorted(unmapped))
  return dots, reasons


# Channels of `_compare_dots`: all float operands, float16-width data, and
# float32 or wider data.
_CHANNELS = (None, "f16", "f32")


def _channel_ranks(
    dots: Sequence[_FloatDot],
    channel: str | None,
    *,
    narrowed: bool,
    high: bool,
    shared: int | None,
    explained: frozenset[tuple[int, str]] | None = None,
) -> list[tuple[int, int]]:
  """Returns `(dot index, rank)` for each operand in `channel`.

  A rank is a class on a doubled scale, so that the shared float64 class can
  sit between two classes. Each operand is its own entry, so that a low
  operand of a dot does not hide a higher operand of the same dot. An operand
  that one bfloat16 pass holds exactly cannot lose bits, so it is in no
  channel.

  Args:
    dots: The dots of one program.
    channel: A channel of `_CHANNELS`.
    narrowed: Whether to use the operands with narrowed unknown sources.
    high: Whether to use the high bound of each operand.
    shared: The rank of the float64 dot class, or None without float64 dots.
    explained: When set, an operand made by arithmetic from narrowed data gets
      at most one bfloat16 pass, unless `(dot index, side)` is in the set.

  Returns:
    `(dot index, rank)` pairs, one per operand in the channel.
  """
  out = []
  for i, dot in enumerate(dots):
    for op in dot.narrowed_operands if narrowed else dot.operands:
      if op.exact or (channel is not None and op.channel != channel):
        continue
      rank = _class_rank(op.high if high else op.low)
      if op.float64_dot and shared is not None:
        rank = min(rank, shared)
      if (
          explained is not None
          and op.upstream
          and (i, op.side) not in explained
      ):
        rank = min(rank, _class_rank(BF16_1PASS))
      out.append((i, rank))
  return out


def _lower_pairs(
    kernel: Sequence[tuple[int, int]],
    reference: Sequence[int],
    *,
    empty_top: int | None,
) -> tuple[dict[int, tuple[int, int]], bool]:
  """Matches the kernel operand ranks with the reference operand ranks.

  With the same number of entries, the sorted ranks are matched one by one. A
  kernel entry is lower when its rank is below the rank it is matched with.
  With different numbers, a kernel entry is lower only below every reference
  rank, and a kernel rank between the lowest and the highest reference rank is
  undecided.

  Args:
    kernel: `(dot index, rank)` of the kernel entries.
    reference: The ranks of the reference entries.
    empty_top: When the reference has no entries, a kernel rank below this rank
      is undecided. None makes an empty reference decide nothing.

  Returns:
    `(lower, undecided)`. `lower` maps the dot of each lower kernel entry to
    its rank and the reference rank that it is compared with.
  """
  if not kernel:
    return {}, False
  if not reference:
    return {}, empty_top is not None and any(r < empty_top for _, r in kernel)
  # A dot can have more than one entry. Keep its lowest lower entry, so that
  # the finding shows its most severe operand.
  lower = {}
  if len(kernel) == len(reference):
    ordered = sorted(kernel, key=lambda item: (item[1], item[0]))
    for (i, k), r in zip(ordered, sorted(reference)):
      if k < r:
        # The ranks go up, so the first lower entry of a dot is its lowest.
        lower.setdefault(i, (k, r))
    return lower, False
  low, high = min(reference), max(reference)
  for i, k in kernel:
    if k < low and (i not in lower or k < lower[i][0]):
      lower[i] = (k, low)
  return lower, any(low <= k < high for _, k in kernel)


@dataclasses.dataclass(frozen=True)
class _Comparison:
  """The result of `_compare_dots`.

  Attributes:
    lower: Maps each kernel dot index that is lower than the reference in every
      case to its rank and the reference rank that it is compared with. When the
      float64 class changes the pair, it is the pair with the smallest gap.
    unknown: Whether the comparison is not decided.
    float64_dependent: The kernel dots that are lower for some float64 class,
      when the kernel is lower for every float64 class but no one dot is.
  """

  lower: dict[int, tuple[int, int]]
  unknown: bool
  float64_dependent: tuple[int, ...] = ()


def _has_float64_dot(dots: Sequence[_FloatDot]) -> bool:
  """True if a narrowed operand of one of `dots` is on a float64 dot.

  Args:
    dots: Float dots of one or more programs.

  Returns:
    True if some narrowed operand has `float64_dot` set.
  """
  for dot in dots:
    for op in dot.narrowed_operands:
      if op.float64_dot:
        return True
  return False


def _class_rank(cls: int) -> int:
  """Returns the rank of a class on the doubled scale of `_compare_dots`.

  The scale is doubled so that the shared float64 class can take an odd rank
  between two classes.

  Args:
    cls: A class.

  Returns:
    The rank.
  """
  return 2 * cls


def _float64_ranks() -> range:
  """Returns every rank that the shared float64 class may take."""
  return range(_class_rank(_BELOW_BF16), _class_rank(_F64_CAP) + 1)


def _compare_at_rank(
    kernel: Sequence[_FloatDot],
    reference: Sequence[_FloatDot],
    shared: int | None,
    explained: frozenset[tuple[int, str]],
) -> tuple[dict[int, tuple[int, int]], bool]:
  """Compares the dots for one rank of the shared float64 class.

  Args:
    kernel: The float dots of the kernel.
    reference: The float dots of the reference.
    shared: The rank of the float64 class, or None without float64 dots.
    explained: The marked kernel operands that a marked reference operand at the
      same place explains (`_explains`).

  Returns:
    `(lower, passes)`. `lower` maps each kernel dot that is lower with the
    kernel at its high bounds and the reference at its low bounds to its pair.
    `passes` is True when no dot is lower or undecided with the kernel at its
    low bounds and the reference at its high bounds.
  """
  lower: dict[int, tuple[int, int]] = {}
  passes = True
  for channel in _CHANNELS:
    top = _class_rank(F32) if channel is None else None
    found, _ = _lower_pairs(
        _channel_ranks(
            kernel, channel, narrowed=False, high=True, shared=shared
        ),
        [
            r
            for _, r in _channel_ranks(
                reference, channel, narrowed=True, high=False, shared=shared
            )
        ],
        empty_top=top,
    )
    for i, pair in found.items():
      lower.setdefault(i, pair)
    found, undecided = _lower_pairs(
        _channel_ranks(
            kernel,
            channel,
            narrowed=True,
            high=False,
            shared=shared,
            explained=explained,
        ),
        [
            r
            for _, r in _channel_ranks(
                reference, channel, narrowed=False, high=True, shared=shared
            )
        ],
        empty_top=top,
    )
    if found or undecided:
      passes = False
  return lower, passes


def _explains(ref_operand: _Operand, kernel_operand: _Operand) -> bool:
  """True if a marked reference operand explains a marked kernel operand.

  Both operands must be on the same side and made by arithmetic from narrowed
  data. The reference must narrow at least as far as the kernel on every path:
  its shallowest narrowing is at or below the deepest narrowing of the
  kernel. When a path is not known, the operand is not explained.

  Args:
    ref_operand: An operand of the paired reference dot.
    kernel_operand: An operand of the kernel dot.

  Returns:
    True if the reference operand explains the kernel operand.
  """
  return (
      ref_operand.side == kernel_operand.side
      and kernel_operand.upstream
      and ref_operand.upstream
      and kernel_operand.upstream_low is not None
      and ref_operand.upstream_shallow is not None
      and ref_operand.upstream_shallow <= kernel_operand.upstream_low
  )


def _weaker_pair(
    first: tuple[int, int], second: tuple[int, int]
) -> tuple[int, int]:
  """Returns the pair with the smaller gap, then the higher kernel rank."""
  return min(first, second, key=lambda pair: (pair[1] - pair[0], -pair[0]))


def _compare_dots(
    kernel: Sequence[_FloatDot], reference: Sequence[_FloatDot]
) -> _Comparison:
  """Compares the float dots of the kernel with the float dots of the reference.

  Each channel of `_CHANNELS` is compared on its own (`_compare_at_rank`), with
  one entry per float operand. A kernel dot is lower only when it is lower with
  the kernel at its high bounds and the reference at its low bounds. The kernel
  passes only when no dot is lower or undecided with the kernel at its low
  bounds and the reference at its high bounds. The shared float64 class takes
  each possible rank, and a result must hold for every rank. A dot is lower
  only when it is lower at every rank. When the kernel is lower at every rank
  but no one dot is, the dots that are lower at some rank are float64
  dependent. A reference without float dots leaves each kernel dot below `F32`
  undecided.

  Args:
    kernel: The float dots of the kernel.
    reference: The float dots of the reference.

  Returns:
    The comparison.
  """
  pairs = _ordered_pairs(kernel, reference)
  explained_pairs: set[tuple[int, str]] = set()
  for i, j in pairs:
    # The pass check reads the operands with unknown sources narrowed, so the
    # explanation reads the same fill.
    for k in kernel[i].narrowed_operands:
      if any(_explains(r, k) for r in reference[j].operands):
        explained_pairs.add((i, k.side))
  explained = frozenset(explained_pairs)
  shared_ranks: Sequence[int | None] = (
      _float64_ranks() if _has_float64_dot((*kernel, *reference)) else (None,)
  )
  common: dict[int, tuple[int, int]] | None = None
  some_rank: set[int] = set()
  always_lower = True
  passes = True
  for shared in shared_ranks:
    lower, rank_passes = _compare_at_rank(kernel, reference, shared, explained)
    passes = passes and rank_passes
    if not lower:
      always_lower = False
    some_rank.update(lower)
    if common is None:
      common = dict(lower)
    else:
      common = {
          i: _weaker_pair(pair, lower[i])
          for i, pair in common.items()
          if i in lower
      }
  if always_lower and common:
    return _Comparison(lower=common, unknown=False)
  if always_lower:
    return _Comparison(
        lower={}, unknown=False, float64_dependent=tuple(sorted(some_rank))
    )
  return _Comparison(
      lower={},
      unknown=not passes
      or _lower_in_order(kernel, reference, pairs, explained),
  )


def _contraction_size(dot: _FloatDot) -> int | None:
  """Returns the contraction size of a `dot_general`, or None for others."""
  eqn = dot.site.eqn
  if eqn.primitive.name != "dot_general":
    return None
  try:
    (lhs_contract, _), _ = eqn.params["dimension_numbers"]
    shape = tuple(eqn.invars[0].aval.shape)
    return int(np.prod([shape[d] for d in lhs_contract], dtype=np.int64))
  except (AttributeError, IndexError, KeyError, TypeError, ValueError):
    return None


def _ordered_pairs(
    kernel: Sequence[_FloatDot], reference: Sequence[_FloatDot]
) -> list[tuple[int, int]]:
  """Pairs the dots in program order when the two programs match.

  The programs match when they have the same number of dots and each pair has
  the same primitive and the same contraction size.

  Args:
    kernel: The float dots of the kernel.
    reference: The float dots of the reference.

  Returns:
    `(kernel index, reference index)` pairs, or an empty list.
  """
  if len(kernel) != len(reference):
    return []
  for k, r in zip(kernel, reference):
    if k.site.eqn.primitive.name != r.site.eqn.primitive.name:
      return []
    if _contraction_size(k) != _contraction_size(r):
      return []
  return [(i, i) for i in range(len(kernel))]


def _lower_in_order(
    kernel: Sequence[_FloatDot],
    reference: Sequence[_FloatDot],
    pairs: Sequence[tuple[int, int]],
    explained: frozenset[tuple[int, str]],
) -> bool:
  """True if a kernel operand may be lower than its pair in program order.

  The sorted match of `_lower_pairs` can hide a swap of precisions between two
  dots. The pairing in program order shows it. This guards a pass, so it uses
  the pass bounds of `_compare_at_rank`: the kernel at its low bounds with
  unknown sources narrowed, against the reference at its high bounds.

  Args:
    kernel: The float dots of the kernel.
    reference: The float dots of the reference.
    pairs: The pairs of `_ordered_pairs`.
    explained: The marked kernel operands that a marked reference operand at the
      same place explains (`_explains`).

  Returns:
    True if some kernel operand may be below its pair in program order.
  """
  for i, j in pairs:
    for k in kernel[i].narrowed_operands:
      if k.exact or k.float64_dot:
        continue
      low = k.low
      if k.upstream and (i, k.side) not in explained:
        low = min(low, BF16_1PASS)
      for r in reference[j].operands:
        if r.side == k.side and not r.float64_dot and low < r.high:
          return True
  return False


def _dot_message(
    dot: _FloatDot,
    match: tuple[int, int] | None,
    *,
    has_reference: bool,
    comparison_unknown: bool,
    missing_ref_note: str,
    float64_dependent: bool = False,
) -> str:
  """Returns the message of a finding or note for one kernel dot."""
  prim = dot.site.eqn.primitive.name
  if float64_dependent:
    return (
        f"A {prim} may run below the matching float dot of the reference on a"
        " TPU. The kernel is lower than the reference for each float64 dot"
        " class, but which dot is lower depends on that class, which is not"
        " public. Use the precision and operand dtypes the reference uses."
    )
  if match is not None:
    return (
        f"A {prim} runs at {_rank_label(match[0])} on a TPU, but the"
        f" matching float dot of the reference runs at {_rank_label(match[1])}."
        " Use the precision and operand dtypes the reference uses, for"
        " example precision=HIGHEST on float32 operands."
    )
  dtype_desc = "/".join(dot.default_dtypes) or "float"
  prefix = f"Note: a {dtype_desc} {prim} runs at DEFAULT precision."
  if not has_reference:
    return (
        f"{prefix} On a TPU the MXU rounds the operand to bfloat16 (about"
        f" 2e-3 relative error). {missing_ref_note}"
    )
  if comparison_unknown:
    return (
        f"{prefix} An unrecognized or unknown dot precision decides the"
        " comparison with the reference, so this could not be compared."
    )
  return (
      f"{prefix} The reference uses the same precision or lower, so this is"
      " not a finding."
  )


def _build_dot_finding(
    dot: _FloatDot,
    match: tuple[int, int] | None,
    scope: findings.Scope,
    *,
    kernel_min: int | None,
    reference_min: int | None,
    has_reference: bool,
    comparison_unknown: bool,
    missing_ref_note: str,
    float64_dependent: bool = False,
) -> tuple[findings.Finding, bool] | None:
  """Builds the finding or note for one kernel dot.

  Args:
    dot: The kernel dot.
    match: The ranks of the dot and of its reference match when the dot is lower
      than the reference, else None.
    scope: The scope of the findings.
    kernel_min: The lowest class of the kernel dots, or None if unknown.
    reference_min: The lowest class of the reference dots, or None.
    has_reference: Whether the reference was traced.
    comparison_unknown: Whether the comparison with the reference is not
      decided.
    missing_ref_note: Sentence appended to notes without a reference.
    float64_dependent: Whether the dot is lower for some float64 class in a
      kernel that is lower for every float64 class
      (`_Comparison.float64_dependent`).

  Returns:
    `(finding, is_lower)`, or None when the dot is neither lower than the
    reference nor at DEFAULT precision on a float32 or float16 operand.
  """
  lower = match is not None or float64_dependent
  if not lower and not dot.default_sides:
    return None
  eqn = dot.site.eqn
  witness = {
      "lhs": jaxpr_util.shape_string(eqn.invars[0].aval),
      "rhs": jaxpr_util.shape_string(eqn.invars[1].aval),
      "precision": str(eqn.params.get("precision")),
      "default_precision_operands": list(dot.default_sides),
      "kernel_precision_class": _class_label(dot.precision_class),
      "kernel_f16_source_class": _class_label(dot.f16_class),
      "kernel_f32_source_class": _class_label(dot.f32_class),
      "kernel_min_precision_class": _class_label(kernel_min),
      # An omitted or failed reference stays None, not "unknown".
      "reference_min_precision_class": (
          _class_label(reference_min) if has_reference else None
      ),
      "matched_reference_class": (
          _rank_label(match[1]) if match is not None else None
      ),
      "lower_depends_on_float64_class": float64_dependent,
  }
  finding = findings.Finding(
      check=CHECK,
      rule="f32_dot_default_precision",
      severity=findings.Severity.ERROR if lower else findings.Severity.WARNING,
      scope=scope,
      location=_location(dot.site.path, dot.site.eqn),
      message=_dot_message(
          dot,
          match,
          has_reference=has_reference,
          comparison_unknown=comparison_unknown,
          missing_ref_note=missing_ref_note,
          float64_dependent=float64_dependent,
      ),
      witness=witness,
  )
  return finding, lower


def _has_narrowed_operand(dot: _FloatDot) -> bool:
  """True if an operand comes from narrowed data, directly or by arithmetic."""
  return any(op.upstream or op.narrowed for op in dot.narrowed_operands)


def _f32_dot_results(
    kernel: precision_sources.Sources,
    reference: precision_sources.Sources | None,
    scope: findings.Scope,
    *,
    missing_ref_note: str,
) -> tuple[
    list[findings.Finding],
    list[findings.Finding],
    list[str],
    int | None,
    bool,
    bool,
]:
  """Compares the float dot precision of the kernel with the reference.

  Args:
    kernel: The source walker of the traced kernel.
    reference: The source walker of the traced reference, or None without one.
    scope: The scope of the findings.
    missing_ref_note: Sentence appended to note messages when `reference` is
      None, distinguishing trace failure from an omitted reference.

  Returns:
    `(findings, notes, reasons, kernel_min, has_unknown_precision,
    has_narrowed_input)`. A kernel dot is a finding when `_compare_dots` finds
    it lower than the reference. A kernel dot with a `float32` or `float16`
    operand at `DEFAULT` precision that is not lower is a note.
    `has_unknown_precision` is True when the comparison is not decided.
    `kernel_min` is the lowest kernel class with unknown sources narrowed.
    `has_narrowed_input` is True when a kernel operand comes from narrowed
    data, directly or through arithmetic.
  """
  kernel_dots, reasons = _summarize_dots(kernel, "kernel")
  kernel_min = _lowest([d.lowest_class for d in kernel_dots])
  has_narrowed_input = any(_has_narrowed_operand(dot) for dot in kernel_dots)
  has_reference = reference is not None
  comparison = _Comparison(lower={}, unknown=False)
  reference_min = None
  if reference is not None:
    reference_dots, ref_reasons = _summarize_dots(reference, "reference")
    reasons.extend(ref_reasons)
    reasons.append(_REFERENCE_MODEL_REASON)
    reference_min = _lowest([d.precision_class for d in reference_dots])
    comparison = _compare_dots(kernel_dots, reference_dots)
  found, notes = [], []
  for i, dot in enumerate(kernel_dots):
    built = _build_dot_finding(
        dot,
        comparison.lower.get(i),
        scope,
        kernel_min=kernel_min,
        reference_min=reference_min,
        has_reference=has_reference,
        comparison_unknown=comparison.unknown,
        missing_ref_note=missing_ref_note,
        float64_dependent=i in comparison.float64_dependent,
    )
    if built is None:
      continue
    finding, lower = built
    (found if lower else notes).append(finding)
  return (
      found,
      notes,
      reasons,
      kernel_min,
      comparison.unknown,
      has_narrowed_input,
  )


def _location(path: str, eqn: Any) -> str:
  """Returns `path` with the source line of `eqn`, if the line is known."""
  line = jaxpr_util.source_line(eqn)
  return f"{path} ({line})" if line else path


def _accumulation_finding(
    site_path: str,
    eqn: Any,
    dot: Any,
    carried_dtype: str,
    how: str,
    scope: findings.Scope,
) -> findings.Finding | None:
  """Builds an accumulation finding, or None for operands wider than 16 bits."""
  dot_dtype = precision_sources.dtype_name(dot.outvars[0])
  if not _is_low_float(carried_dtype) and not _is_low_float(dot_dtype):
    return None
  dot_prim = dot.primitive.name
  return findings.Finding(
      check=CHECK,
      rule="low_precision_accumulation",
      severity=findings.Severity.ERROR,
      scope=scope,
      location=_location(site_path, eqn),
      message=(
          f"A {how} adds a {dot_prim} result each step, with the carried sum"
          f" in {carried_dtype} and the {dot_prim} result in {dot_dtype}."
          " Accumulate in float32: set preferred_element_type=float32 and keep"
          " the accumulator in float32."
      ),
      witness={
          "carried_dtype": carried_dtype,
          "dot_dtype": dot_dtype,
          "dot_lhs": jaxpr_util.shape_string(dot.invars[0].aval),
          "dot_rhs": jaxpr_util.shape_string(dot.invars[1].aval),
          "preferred_element_type": str(
              dot.params.get("preferred_element_type")
          ),
      },
  )


def _dots_feeding(
    sources: precision_sources.Sources, index: int, atom: Any
) -> tuple[list[Any], bool]:
  """Returns `(dots, untraced)` for the dots that feed `atom`.

  Args:
    sources: The source walker of the program.
    index: The level of `atom`.
    atom: A variable.

  Returns:
    `(dots, untraced)`. `dots` holds each dot equation that the walk through
    `_PASS_THROUGH` ops reaches. `untraced` is True when the walk could not
    follow a value, so more dots may exist.
  """
  walk = sources.walk_back(index, atom, _PASS_THROUGH)
  dots = [eqn for _, eqn in walk.eqns if eqn.primitive.name in DOT_PRIMITIVES]
  return dots, walk.untraced


def _accumulated_dots(
    sources: precision_sources.Sources,
    index: int,
    add: Any,
    is_carried: Callable[[Any], tuple[bool, bool]],
) -> tuple[list[Any], Any | None, bool]:
  """Returns the dots that `add` adds to a carried value.

  The walk from each operand crosses into the jaxprs that hold the `add`, so a
  dot outside a `pl.when` branch or a loop body is found.

  Args:
    sources: The source walker of the program.
    index: The level of `add`.
    add: An `add` or `sub` equation.
    is_carried: Returns `(carried, untraced)` for an operand of `add`.

  Returns:
    `(dots, other, untraced)`. `dots` feed the operand that is not carried.
    `other` is that operand, or None when neither operand is carried.
    `untraced` is True when a walk could not follow a value, so a dot may
    exist.
  """
  lhs, rhs = add.invars[0], add.invars[1]
  lhs_carried, lhs_lost = is_carried(lhs)
  rhs_carried, rhs_lost = (False, False) if lhs_carried else is_carried(rhs)
  if lhs_carried:
    other = rhs
  elif rhs_carried:
    other = lhs
  else:
    return [], None, lhs_lost or rhs_lost
  dots, untraced = _dots_feeding(sources, index, other)
  return dots, other, untraced


def _find_add(
    sources: precision_sources.Sources,
    index: int,
    atom: Any,
    is_carried: Callable[[int, Any], tuple[bool, bool]] | None = None,
) -> tuple[list[tuple[int, Any]], bool]:
  """Returns `(sums, untraced)` for the sums that may produce `atom`.

  A sum is an `add` or a `sub` (`acc -= dot(...)`). The walk passes
  `_ADD_PASS_THROUGH` ops, inputs of nested jaxprs, and results of calls,
  conds and loops. Each branch of a cond is a different path, so the walk can
  reach more than one sum, and the caller checks each of them.

  With `is_carried`, the walk also passes a `mul` or `div` that scales the
  carried value, as in `(acc * alpha + pv) * inv_l`. One operand (the
  dividend for `div`) must come from the carry, and the other must be a scale
  (`_is_scale`). Any other `mul` or `div` with an operand from the carry makes
  the result untraced.

  Args:
    sources: The source walker of the program.
    index: The level of `atom`.
    atom: A variable.
    is_carried: Returns `(carried, untraced)` for a level and a variable, or
      None to stop at every `mul` and `div`.

  Returns:
    `(sums, untraced)`. `sums` holds `(level, sum equation)` for each sum that
    the walk reaches, in walk order. `untraced` is True when the walk could
    not follow a value, so more sums may exist.
  """
  sums: list[tuple[int, Any]] = []
  untraced = False
  seen: set[tuple[int, int]] = set()
  todo = [(index, atom)]
  while todo:
    level, value = todo.pop()
    if (level, id(value)) in seen:
      continue
    seen.add((level, id(value)))
    walk = sources.walk_back(level, value, _ADD_PASS_THROUGH)
    untraced = untraced or walk.untraced
    for i, eqn in walk.eqns:
      name = eqn.primitive.name
      if name in _SUM_PRIMITIVES:
        if (i, eqn) not in sums:
          sums.append((i, eqn))
      elif name in _SCALE_PRIMITIVES and is_carried is not None:
        scaled, lost = _scaled_carry(sources, i, eqn, is_carried)
        untraced = untraced or lost
        if scaled is not None:
          todo.append((i, scaled))
  return sums, untraced


def _is_scale(
    sources: precision_sources.Sources, index: int, atom: Any
) -> bool:
  """True if `atom` is a scale factor: no dot feeds it on a traced path.

  The shape does not matter. A per-row factor is often tiled to the full
  block shape before the product.

  Args:
    sources: The source walker of the program.
    index: The level of `atom`.
    atom: A variable or a literal.

  Returns:
    True if the walk follows every path of `atom` and reaches no dot.
  """
  dots, untraced = _dots_feeding(sources, index, atom)
  return not dots and not untraced


def _scaled_carry(
    sources: precision_sources.Sources,
    index: int,
    eqn: Any,
    is_carried: Callable[[int, Any], tuple[bool, bool]],
) -> tuple[Any | None, bool]:
  """Returns the carried operand of a `mul` or `div` that scales the carry.

  Args:
    sources: The source walker of the program.
    index: The level of `eqn`.
    eqn: A `mul` or `div` equation.
    is_carried: Returns `(carried, untraced)` for a level and a variable.

  Returns:
    `(operand, untraced)`. `operand` is the operand that comes from the carry
    when the other operand is a scale, else None. `untraced` is True when an
    operand comes from the carry but the shape is not a scale of it, or when
    the carry walk could not follow a value.
  """
  lhs, rhs = eqn.invars[0], eqn.invars[1]
  lhs_carried, lhs_lost = is_carried(index, lhs)
  rhs_carried, rhs_lost = is_carried(index, rhs)
  if not lhs_carried and not rhs_carried:
    # A product of other values. It is not on the carry path.
    return None, lhs_lost or rhs_lost
  if lhs_carried and rhs_carried:
    return None, True
  if eqn.primitive.name == "div" and not lhs_carried:
    # `scale / acc` is not a scale of the carry.
    return None, True
  carried, other = (lhs, rhs) if lhs_carried else (rhs, lhs)
  if not _is_scale(sources, index, other):
    return None, True
  return carried, False


def _summed_dots(
    sources: precision_sources.Sources,
    sums: Sequence[tuple[int, Any]],
    is_carried: Callable[[int, Any], tuple[bool, bool]],
) -> tuple[list[tuple[Any, Any]], list[Any], bool]:
  """Returns the dots that the sums from `_find_add` add to a carried value.

  Args:
    sources: The source walker of the program.
    sums: `(level, sum equation)` pairs from `_find_add`.
    is_carried: Returns `(carried, untraced)` for a level and an operand of a
      sum at that level.

  Returns:
    `(hits, others, untraced)`. `hits` holds `(sum, dot)` for each dot of each
    sum. `others` holds the operands that are not carried. `untraced` is True
    when a walk could not follow a value.
  """
  hits, others, untraced = [], [], False
  for add_index, add in sums:
    dots, other, lost = _accumulated_dots(
        sources, add_index, add, functools.partial(is_carried, add_index)
    )
    hits.extend((add, dot) for dot in dots)
    if other is not None:
      others.append(other)
    untraced = untraced or lost
  return hits, others, untraced


def _first_accumulation_finding(
    site_path: str,
    hits: Sequence[tuple[Any, Any]],
    carried_dtype: str,
    how: str,
    scope: findings.Scope,
) -> findings.Finding | None:
  """Returns the first finding of `_accumulation_finding` over `hits`.

  Args:
    site_path: The path of the accumulation site.
    hits: `(equation, dot)` pairs. The equation gives the source line.
    carried_dtype: The dtype name of the carried sum.
    how: The kind of accumulator, for the message.
    scope: The scope of the finding.

  Returns:
    The finding of the first pair that gives one, or None.
  """
  for eqn, dot in hits:
    finding = _accumulation_finding(
        site_path, eqn, dot, carried_dtype, how, scope
    )
    if finding is not None:
      return finding
  return None


def _reads_root(
    sources: precision_sources.Sources,
    index: int,
    atom: Any,
    *,
    root: tuple[int, int],
) -> tuple[bool, bool]:
  """Returns `(reads, untraced)`: whether `atom` comes from a read of `root`.

  The walk also passes selects and other ops that keep values, so
  `jnp.where(k == 0, 0, acc) + partial` is seen as a carried sum.

  Args:
    sources: The source walker of the program.
    index: The level of `atom`.
    atom: An operand of a sum.
    root: The key of the ref root (`precision_sources.Sources.root_key`).

  Returns:
    `(reads, untraced)`. `untraced` is True when `reads` is False and the
    walk could not follow a value.
  """
  walk = sources.walk_back(index, atom, _CARRY_THROUGH)
  for i, eqn in walk.eqns:
    if (
        eqn.primitive.name in precision_sources.REF_READS
        and sources.root_key(i, eqn.invars[0]) == root
    ):
      return True, False
  return False, walk.untraced


def _derives_from(
    sources: precision_sources.Sources,
    index: int,
    atom: Any,
    *,
    var_key: tuple[int, int],
) -> tuple[bool, bool]:
  """Returns `(derives, untraced)`: whether `atom` comes from a variable.

  Args:
    sources: The source walker of the program.
    index: The level of `atom`.
    atom: An operand of a sum.
    var_key: `(level, id(variable))` of the loop carry.

  Returns:
    `(derives, untraced)`. `untraced` is True when `derives` is False and
    the walk could not follow a value.
  """
  walk = sources.walk_back(index, atom, _CARRY_THROUGH)
  if var_key in walk.reached:
    return True, False
  return False, walk.untraced


def _may_be_low(carried: str, others: Sequence[Any]) -> bool:
  """True if an accumulation with an unknown addend may be low precision.

  A float32 sum can add a 16-bit dot result that was cast to float32, so any
  float carry or float addend counts. Integer carries, such as loop
  counters, do not.

  Args:
    carried: The dtype name of the carried sum.
    others: The operands of the sums that are not carried.

  Returns:
    True if the carry or some addend is a float.
  """
  return _is_float_dtype(carried) or any(
      _is_float_dtype(precision_sources.dtype_name(other)) for other in others
  )


def _ref_accumulations(
    sources: precision_sources.Sources,
    index: int,
    scope: findings.Scope,
    untraced: list[str],
) -> list[findings.Finding]:
  """Finds `ref[...] = ref[...] + dot(...)` and `ref[...] += dot(...)`.

  Args:
    sources: The source walker of the program.
    index: The level to search.
    scope: The scope of the findings.
    untraced: Collects the paths of possible accumulations whose addend the walk
      could not follow.

  Returns:
    The hits.
  """
  level = sources.levels[index]
  out = []
  for i, eqn in enumerate(level.jaxpr.eqns):
    prim = eqn.primitive.name
    if (
        prim not in precision_sources.REF_WRITES
        and prim not in precision_sources.REF_ADDS
    ):
      continue
    ref = eqn.invars[0]
    path = precision_sources.site(level, i, eqn).path
    if prim in precision_sources.REF_ADDS:
      value = eqn.invars[1]
    else:
      value = precision_sources.ref_write_value(eqn)
    if value is None:
      # The stored value is not known, so it may add a dot.
      untraced.append(path)
      continue
    # Use the written value's dtype so dtype-changing ref transforms (for
    # example `BitcastTransform`) reflect the actual accumulated view dtype.
    carried = precision_sources.dtype_name(value)
    if prim in precision_sources.REF_ADDS:
      dots, lost = _dots_feeding(sources, index, value)
      hits, others = [(eqn, dot) for dot in dots], [value]
    else:
      sums, lost = _find_add(
          sources,
          index,
          value,
          functools.partial(
              _reads_root, sources, root=sources.root_key(index, ref)
          ),
      )
      hits, others, sum_lost = _summed_dots(
          sources,
          sums,
          functools.partial(
              _reads_root, sources, root=sources.root_key(index, ref)
          ),
      )
      lost = lost or sum_lost
      # The finding points at the write, which is the accumulation site.
      hits = [(eqn, dot) for _, dot in hits]
    finding = _first_accumulation_finding(
        path, hits, carried, "ref accumulator", scope
    )
    if finding is not None:
      out.append(finding)
    elif lost and _may_be_low(carried, others):
      untraced.append(path)
  return out


def _loop_carry_accumulations(
    sources: precision_sources.Sources,
    index: int,
    position: int,
    scope: findings.Scope,
    untraced: list[str],
) -> list[findings.Finding]:
  """Finds loop carries that add a dot result each iteration.

  Args:
    sources: The source walker of the program.
    index: The level of the loop equation.
    position: The position of the loop equation in the level.
    scope: The scope of the findings.
    untraced: Collects the paths of possible accumulations whose addend the walk
      could not follow.

  Returns:
    The hits.
  """
  levels = sources.levels
  level = levels[index]
  eqn = level.jaxpr.eqns[position]
  prim = eqn.primitive.name
  key = {"scan": "jaxpr", "while": "body_jaxpr"}.get(prim)
  body_index = None if key is None else sources.child(index, eqn, key)
  if body_index is None:
    return []
  body = levels[body_index].jaxpr
  if prim == "scan":
    layout = precision_sources.scan_carry_layout(eqn, body)
    if layout is None:
      # The carries are not known, so any of them may accumulate a dot.
      untraced.append(precision_sources.site(level, position, eqn).path)
      return []
    first, count = layout
  else:
    first, count = eqn.params["body_nconsts"], len(body.outvars)
  path = precision_sources.site(level, position, eqn).path
  out = []
  for k in range(count):
    carry_in = body.invars[first + k]
    carried = precision_sources.dtype_name(carry_in)
    sums, lost = _find_add(
        sources,
        body_index,
        body.outvars[k],
        functools.partial(
            _derives_from, sources, var_key=(body_index, id(carry_in))
        ),
    )
    hits, others, sum_lost = _summed_dots(
        sources,
        sums,
        functools.partial(
            _derives_from, sources, var_key=(body_index, id(carry_in))
        ),
    )
    finding = _first_accumulation_finding(
        f"{path}/carry{k}", hits, carried, "loop carry", scope
    )
    if finding is not None:
      out.append(finding)
    elif (lost or sum_lost) and _may_be_low(carried, others):
      untraced.append(f"{path}/carry{k}")
  return out


def _accumulation_hits(
    sources: precision_sources.Sources,
    scope: findings.Scope,
) -> tuple[list[findings.Finding], list[str]]:
  """Returns the low-precision accumulation hits of one traced function.

  Args:
    sources: The source walker of the traced function.
    scope: The scope of the findings.

  Returns:
    `(hits, untraced)`. `untraced` lists the paths of possible low-precision
    accumulations whose addend the walk could not follow.
  """
  out: list[findings.Finding] = []
  untraced: list[str] = []
  for index in range(len(sources.levels)):
    out.extend(_ref_accumulations(sources, index, scope, untraced))
  for index, level in enumerate(sources.levels):
    for position in range(len(level.jaxpr.eqns)):
      out.extend(
          _loop_carry_accumulations(sources, index, position, scope, untraced)
      )
  return out, untraced


def _low_precision_outputs(sites: Sequence[jaxpr_util.Site]) -> list[str]:
  """Returns the 16-bit or narrower float outputs of dot/sum ops."""
  dtypes = set()
  for site in sites:
    if site.eqn.primitive.name not in _ACCUMULATING_OPS:
      continue
    for var in site.eqn.outvars:
      name = precision_sources.dtype_name(var)
      if _is_low_float(name):
        dtypes.add(name)
  return sorted(dtypes)


def _as_note(finding: findings.Finding, reason: str) -> findings.Finding:
  """Turns a rule hit into a note with severity WARNING."""
  return dataclasses.replace(
      finding,
      severity=findings.Severity.WARNING,
      message=f"Note: {finding.message} {reason}",
  )


def _accumulation_results(
    kernel_hits: Sequence[findings.Finding],
    kernel_untraced: Sequence[str],
    reference: (
        tuple[precision_sources.Sources, Sequence[jaxpr_util.Site]] | None
    ),
    scope: findings.Scope,
    *,
    missing_ref_note: str,
) -> tuple[list[findings.Finding], list[findings.Finding], bool]:
  """Splits low-precision accumulation hits into findings and notes.

  Args:
    kernel_hits: The hits in the kernel.
    kernel_untraced: The possible kernel accumulations whose addend the walk
      could not follow.
    reference: (source walker, sites) of the reference, or None without one.
    scope: The scope of the findings.
    missing_ref_note: Sentence explaining why no reference is available.

  Returns:
    `(findings, notes, unknown)`. A carried low-precision sum in the
    reference makes each hit a note. A 16-bit or narrower float output of a
    `dot_general`, `ragged_dot_general`, `conv_general_dilated` or
    `reduce_sum` in the reference makes the result unknown, and so does an
    accumulation that the walk could not follow. Otherwise hits are findings.
  """
  if reference is None:
    return [], [_as_note(h, missing_ref_note) for h in kernel_hits], False
  if not kernel_hits and not kernel_untraced:
    # Nothing in the reference can change the result.
    return [], [], False
  reference_hits, reference_untraced = _accumulation_hits(reference[0], scope)
  low_outputs = _low_precision_outputs(reference[1])
  extra = {
      "reference_low_precision_accumulations": len(reference_hits),
      "reference_low_precision_reduction_outputs": low_outputs,
  }
  hits = [
      dataclasses.replace(h, witness={**h.witness, **extra})
      for h in kernel_hits
  ]
  if reference_hits:
    return (
        [],
        [
            _as_note(
                h,
                "The reference also carries a sum in a 16-bit or narrower"
                " float, so this is not a finding.",
            )
            for h in hits
        ],
        False,
    )
  if low_outputs:
    # The accumulation type of a one-shot dot or sum with a 16-bit output is
    # not public (the lax.dot_general docstring gives "the default
    # accumulation type for the input types").
    return (
        [],
        [
            _as_note(
                h,
                "The reference has a dot or sum with a 16-bit or narrower"
                " output whose accumulation type is not known, so this could"
                " not be compared.",
            )
            for h in hits
        ],
        True,
    )
  if reference_untraced:
    return (
        [],
        [
            _as_note(
                h,
                "The reference has a sum that this check could not follow, so"
                " this could not be compared.",
            )
            for h in hits
        ],
        True,
    )
  return hits, [], bool(kernel_untraced)


def _build_run_scope(
    scope: findings.Scope,
    *,
    is_tpu_target: bool,
    has_reference: bool,
    reference_error: str,
) -> tuple[findings.Scope, str]:
  """Returns the scope of a run and the note for hits without a reference.

  Args:
    scope: Shapes, target and assumptions of the run.
    is_tpu_target: Whether the target is a TPU.
    has_reference: Whether a traced reference is available.
    reference_error: Why the reference could not be traced, or empty.

  Returns:
    `(run_scope, missing_ref_note)`. `run_scope` adds the assumptions of this
    check to `scope`. `missing_ref_note` explains why no reference is
    available, and is empty when there is one.
  """
  if has_reference:
    ref_assumption = _RELATIVE
    missing_ref_note = ""
  elif reference_error:
    ref_assumption = _REFERENCE_TRACE_FAILED
    missing_ref_note = (
        "The reference failed to trace, so this could not be compared."
    )
  else:
    ref_assumption = _NO_REFERENCE
    missing_ref_note = "There is no reference to compare with."
  assumptions = (ref_assumption,)
  if is_tpu_target:
    assumptions += (_DEFAULT_FLAGS,)
  if has_reference and is_tpu_target:
    assumptions += (_REFERENCE_TPU_MODEL,)
  run_scope = dataclasses.replace(
      scope,
      assumptions=scope.assumptions + assumptions,
  )
  return run_scope, missing_ref_note


def _resolve_verdict(
    *,
    has_findings: bool,
    has_notes: bool,
    has_unknown_precision: bool,
    accumulation_unknown: bool,
    has_untraced_accumulation: bool,
    reference_error: str,
    is_tpu_target: bool,
    kernel_min: int | None,
    has_narrowed_input: bool = False,
) -> findings.Verdict:
  """Returns the verdict of a run from the results of both rules.

  Args:
    has_findings: Whether a rule gave a finding.
    has_notes: Whether a rule gave a note.
    has_unknown_precision: Whether a dot comparison depends on an unknown entry.
    accumulation_unknown: Whether the accumulation rule could not compare.
    has_untraced_accumulation: Whether the kernel has an accumulation whose
      addend the walk could not follow.
    reference_error: Why the reference could not be traced, or empty.
    is_tpu_target: Whether the target is a TPU.
    kernel_min: The lowest dot class of the kernel, or None if unknown.
    has_narrowed_input: Whether a kernel dot operand comes from data that the
      program narrows, directly (for example float64 to float32) or through
      arithmetic. `kernel_min` does not show this.

  Returns:
    `FINDING` for any finding. `UNKNOWN` when a comparison is unknown, or when
    the reference failed to trace and the kernel has notes, an untraced
    accumulation, or (on TPU) a dot below `F32`, of unknown class, or with a
    narrowed input. Otherwise `BOUNDED_PASS`.
  """
  if has_findings:
    return findings.Verdict.FINDING
  if has_unknown_precision or accumulation_unknown:
    return findings.Verdict.UNKNOWN
  if reference_error and (
      has_notes
      or has_untraced_accumulation
      or (
          is_tpu_target
          and (kernel_min is None or kernel_min < F32 or has_narrowed_input)
      )
  ):
    return findings.Verdict.UNKNOWN
  return findings.Verdict.BOUNDED_PASS


def run(
    closed_jaxpr: Any,
    scope: findings.Scope,
    *,
    is_tpu_target: bool,
    reference_jaxpr: Any | None = None,
    reference_error: str = "",
) -> findings.CheckResult:
  """Runs the precision rules on a traced kernel.

  Args:
    closed_jaxpr: The traced kernel wrapper (`jaxpr_util.trace`).
    scope: Shapes, target and assumptions of the run.
    is_tpu_target: Whether the target is a TPU. The float dot precision rule
      runs only for TPU targets.
    reference_jaxpr: The traced reference on the same inputs, or None. Without
      it every rule hit is a note.
    reference_error: Why the reference could not be traced, or empty. When set,
      the verdict becomes `UNKNOWN` if there are any notes or (on TPU targets)
      if the kernel has any sub-f32 or unrecognized-precision dot (`kernel_min`
      is `None` or `< F32`), even when there are no notes.

  Returns:
    `FINDING` if the kernel uses lower precision than the reference, `UNKNOWN`
    if the reference failed to trace and the kernel has rule hits or (on TPU)
    any sub-f32/unrecognized dot, `UNKNOWN` if a dot precision comparison
    depends on an unrecognized preset or `DotAlgorithm`, else `BOUNDED_PASS`.
    Hits that are not findings are notes.
  """
  start = time.monotonic()
  run_scope, missing_ref_note = _build_run_scope(
      scope,
      is_tpu_target=is_tpu_target,
      has_reference=reference_jaxpr is not None,
      reference_error=reference_error,
  )
  levels = precision_sources.levels_of(closed_jaxpr)
  sites = precision_sources.sites_from_levels(levels)
  # One walker per program serves both rules.
  kernel = precision_sources.Sources(levels)
  reference = None
  if reference_jaxpr is not None:
    reference_levels = precision_sources.levels_of(reference_jaxpr)
    reference = (
        precision_sources.Sources(reference_levels),
        precision_sources.sites_from_levels(reference_levels),
    )
  found: list[findings.Finding] = []
  notes: list[findings.Finding] = []
  reasons: list[str] = []
  if reference_error:
    reasons.append(reference_error)
  kernel_min: int | None = F32
  has_unknown_precision = False
  has_narrowed_input = False
  if is_tpu_target:
    (
        dot_found,
        dot_notes,
        dot_reasons,
        kernel_min,
        has_unknown_precision,
        has_narrowed_input,
    ) = _f32_dot_results(
        kernel,
        None if reference is None else reference[0],
        run_scope,
        missing_ref_note=missing_ref_note,
    )
    found.extend(dot_found)
    notes.extend(dot_notes)
    reasons.extend(dot_reasons)
  else:
    reasons.append("f32_dot_default_precision_skipped_non_tpu_target")
  acc_hits, acc_untraced = _accumulation_hits(kernel, run_scope)
  acc_found, acc_notes, acc_unknown = _accumulation_results(
      acc_hits,
      acc_untraced,
      reference,
      run_scope,
      missing_ref_note=missing_ref_note,
  )
  found.extend(acc_found)
  notes.extend(acc_notes)
  reasons.extend(f"untraced_kernel_accumulation={p}" for p in acc_untraced)
  dots = sum(1 for s in sites if s.eqn.primitive.name in DOT_PRIMITIVES)
  reasons.append(f"dot_general_count={dots}")
  verdict = _resolve_verdict(
      has_findings=bool(found),
      has_notes=bool(notes),
      has_unknown_precision=has_unknown_precision,
      accumulation_unknown=acc_unknown,
      has_untraced_accumulation=bool(acc_untraced),
      reference_error=reference_error,
      is_tpu_target=is_tpu_target,
      kernel_min=kernel_min,
      has_narrowed_input=has_narrowed_input,
  )
  return findings.CheckResult(
      check=CHECK,
      verdict=verdict,
      scope=run_scope,
      findings=tuple(found),
      reasons=tuple(reasons),
      elapsed_s=time.monotonic() - start,
      notes=tuple(notes),
  )
