/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
    http://www.apache.org/licenses/LICENSE-2.0
Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "xprof/convert/events_db/python/gpu_cost_analysis_factory.h"

#include <memory>
#include <utility>
#include <vector>

#include "xla/service/hlo_cost_analysis.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xla/tsl/profiler/utils/xplane_utils.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/events_db/hlo_op_meta_parser.h"
#include "plugin/xprof/protobuf/hardware_types.pb.h"
#include "xprof/utils/device_caps_utils.h"
#include "xprof/utils/hlo_cost_analysis_wrapper.h"
#include "xprof/utils/xprof_gpu_cost_analysis.h"

namespace xprof::events_db {

HloCostAnalysisFactory CreateGpuHloCostAnalysisFactory(
    const tensorflow::profiler::XSpace& xspace) {
  const std::vector<const tensorflow::profiler::XPlane*> gpu_planes =
      tsl::profiler::FindPlanesWithPrefix(xspace,
                                          tsl::profiler::kGpuPlanePrefix);
  if (gpu_planes.empty()) {
    return HloCostAnalysisFactory();
  }
  tensorflow::profiler::DeviceCapabilities device_caps =
      tensorflow::profiler::GetDeviceCaps(*gpu_planes.front());
  return [device_caps = std::move(device_caps)]()
             -> std::unique_ptr<tensorflow::profiler::HloCostAnalysisWrapper> {
    return tensorflow::profiler::CreateXprofGpuCostAnalysis(
        xla::HloCostAnalysis::Options(), device_caps);
  };
}

}  // namespace xprof::events_db
