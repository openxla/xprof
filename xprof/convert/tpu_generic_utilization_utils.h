#ifndef THIRD_PARTY_XPROF_CONVERT_TPU_GENERIC_UTILIZATION_UTILS_H_
#define THIRD_PARTY_XPROF_CONVERT_TPU_GENERIC_UTILIZATION_UTILS_H_

#include "xprof/convert/tpu_counter_util.h"

namespace xprof {

struct TpuGenericUtilizationOptions {
  int num_mxu_per_tensor_core = 0;
  int cycles_per_xlu_instruction = 0;
  bool is_tpu6e = false;
  double frequency_hz = 0.0;
  double peak_hbm_bw_bps = 0.0;
  double pstate_normalized_frequency_hz = 0.0;
  double peak_ici_bw_bps = 0.0;
};

void ComputeTpuGenericTcUnitUtilization(
    const TpuCounterUtil& counters, const TpuGenericUtilizationOptions& options,
    int core, UtilizationCounters* utilization);

void ComputeTpuGenericBandwidthUtilization(
    const TpuCounterUtil& counters, const TpuGenericUtilizationOptions& options,
    int core, UtilizationCounters* utilization);

// Emits chip-level ICI read/write byte metrics whenever cycles > 0 (skipping
// cycles == 0), leaving peak at 0.0 if frequency_hz or peak_ici_bw_bps <= 0.
void ComputeTpuGenericIciBandwidthUtilization(
    const TpuCounterUtil& counters, const TpuGenericUtilizationOptions& options,
    UtilizationCounters* utilization);

void ComputeTpuv7xScUnitUtilization(const TpuCounterUtil& counters, int die,
                                    int core, UtilizationCounters* utilization);

void ComputeTpuv6eScUnitUtilization(const TpuCounterUtil& counters, int die,
                                    int core, UtilizationCounters* utilization);

}  // namespace xprof

#endif  // THIRD_PARTY_XPROF_CONVERT_TPU_GENERIC_UTILIZATION_UTILS_H_
