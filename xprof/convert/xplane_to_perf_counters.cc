#include "xprof/convert/xplane_to_perf_counters.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <variant>

#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "google/protobuf/arena.h"
#include "xla/tsl/profiler/utils/tf_xplane_visitor.h"
#include "xla/tsl/profiler/utils/trace_utils.h"
#include "xla/tsl/profiler/utils/xplane_schema.h"
#include "xla/tsl/profiler/utils/xplane_visitor.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/data_table_utils.h"
#include "xprof/convert/tool_options.h"
#include "xprof/convert/unified_session_snapshot.h"
#ifdef EMBEDDED_FEATURES_ENABLED
#include "xprof/embedded/perf_counters/perf_counters_db.h"
#endif

namespace tensorflow {
namespace profiler {

namespace {
using ::tsl::profiler::CreateTfXPlaneVisitor;
using ::tsl::profiler::kGpuPlanePrefix;
using ::tsl::profiler::kTpuPlanePrefix;
using ::tsl::profiler::StatType;
using ::tsl::profiler::XEventVisitor;
using ::tsl::profiler::XLineVisitor;
using ::tsl::profiler::XPlaneVisitor;
using ::tsl::profiler::XStatVisitor;

constexpr double kUint64OverflowDouble = 0x1p64;

using CounterValue = std::variant<uint64_t, int64_t, double>;

// Extracts numeric counter stat values (`double`, `uint64_t`, or `int64_t`),
// returning `std::nullopt` for unset or non-numeric `XStat` values so callers
// skip them instead of coercing them to zero.
std::optional<CounterValue> ExtractCounterValue(
    const XStatVisitor& counter_value_stat) {
  switch (counter_value_stat.ValueCase()) {
    case XStat::kDoubleValue:
      return counter_value_stat.DoubleValue();
    case XStat::kUint64Value:
      return counter_value_stat.UintValue();
    case XStat::kInt64Value:
      return counter_value_stat.IntValue();
    default:
      return std::nullopt;
  }
}

bool IsZeroCounterValue(const CounterValue& value) {
  return std::visit([](auto v) { return v == decltype(v){0}; }, value);
}

// Appends the numeric value cell for `counter_value`. JSON `"v"` supplies the
// `Value (Dec)` view column and `"f"` supplies the `Value (Hex)` view column:
// non-finite doubles emit a null numeric cell formatted as `"N/A"`;
// non-negative `uint64_t`-representable integers (including exact integral
// doubles in `[0, 2^64)`) format as lowercase hex; fractional, negative, or
// out-of-range doubles format with `%.15g`; and negative `int64_t` values
// format as signed decimal to avoid unsigned wraparound.
void AddCounterValueCell(const CounterValue& counter_value, TableRow* row) {
  if (const auto* value = std::get_if<double>(&counter_value)) {
    if (!std::isfinite(*value)) {
      row->AddNullNumberCell("N/A");
    } else if (*value >= 0.0 && *value < kUint64OverflowDouble &&
               std::trunc(*value) == *value) {
      row->AddHexCell(static_cast<uint64_t>(*value));
    } else {
      row->AddFormattedNumberCell(*value, absl::StrFormat("%.15g", *value));
    }
  } else if (const auto* value = std::get_if<uint64_t>(&counter_value)) {
    row->AddHexCell(*value);
  } else if (const auto* value = std::get_if<int64_t>(&counter_value)) {
    if (*value >= 0) {
      row->AddHexCell(static_cast<uint64_t>(*value));
    } else {
      row->AddFormattedNumberCell(static_cast<double>(*value),
                                  absl::StrCat(*value));
    }
  }
}

}  // namespace

void ConvertXSpaceToPerfCounters(const XSpace* space,
                                 absl::string_view hostname,
                                 DataTable* data_table, bool show_zeros) {
  if (data_table->GetColumns().empty()) {
    data_table->AddColumn(TableColumn("Host", "string", "Host"));
    data_table->AddColumn(TableColumn("Chip", "number", "Chip"));
    data_table->AddColumn(TableColumn("Kernel", "string", "Kernel"));
    data_table->AddColumn(TableColumn("Sample", "number", "Sample"));
    data_table->AddColumn(TableColumn("Counter", "string", "Counter"));
    // Keep the `"Value (Hex)"` label for frontend column lookup compatibility;
    // non-hex values (fractional, negative, out-of-range, or `"N/A"`) are
    // formatted in `"f"` by `AddCounterValueCell`.
    data_table->AddColumn(TableColumn("Value", "number", "Value (Hex)"));
    data_table->AddColumn(TableColumn("Description", "string", "Description"));
    data_table->AddColumn(TableColumn("Set", "string", "Set"));
  }

  for (const XPlane& plane : space->planes()) {
    if (!absl::StartsWith(plane.name(), kTpuPlanePrefix) &&
        !absl::StartsWith(plane.name(), kGpuPlanePrefix)) {
      continue;
    }

    XPlaneVisitor visitor = CreateTfXPlaneVisitor(&plane);
    int64_t global_chip_id = -1;
    int64_t device_id = -1;
    absl::string_view device_type;
    visitor.ForEachStat([&](const XStatVisitor& stat) {
      if (stat.Type() == StatType::kGlobalChipId) {
        global_chip_id = stat.IntOrUintValue();
      } else if (stat.Type() == StatType::kDeviceId) {
        device_id = stat.IntOrUintValue();
      } else if (stat.Type() == StatType::kDeviceTypeString) {
        device_type = absl::string_view(stat.StrOrRefValue());
      }
    });
    int64_t chip_id = global_chip_id != -1 ? global_chip_id : device_id;
    if (chip_id == -1) {
      if (std::optional<uint32_t> ordinal =
              tsl::profiler::ParseDeviceOrdinal(plane.name())) {
        chip_id = *ordinal;
      }
    }
    if (chip_id == -1) continue;

#ifdef EMBEDDED_FEATURES_ENABLED
    const xprof::embedded::PerfCounterMap& counter_map =
        xprof::embedded::GetPerfCounterMapForDevice(device_type);
#endif

    visitor.ForEachLine([&](const XLineVisitor& line) {
      line.ForEachEvent([&](const XEventVisitor& event) {
        std::optional<XStatVisitor> counter_value_stat =
            event.GetEventOrMetadataStat(StatType::kCounterValue);
        if (!counter_value_stat) {
          return;
        }
        std::optional<CounterValue> counter_value =
            ExtractCounterValue(*counter_value_stat);
        if (!counter_value ||
            (!show_zeros && IsZeroCounterValue(*counter_value))) {
          return;
        }

        std::optional<XStatVisitor> id_stat =
            event.GetEventOrMetadataStat(StatType::kPerformanceCounterId);

        absl::string_view description;
        absl::string_view counter_sets;
        absl::string_view counter_name = event.Name();
#ifdef EMBEDDED_FEATURES_ENABLED
        if (id_stat) {
          uint64_t counter_id =
              static_cast<uint64_t>(id_stat->IntOrUintValue());
          if (auto it = counter_map.find(counter_id); it != counter_map.end()) {
            description = it->second.description;
            counter_sets = it->second.counter_sets;
          }
        }
        // Fallback to read the XStats for the description and counter sets
        // if they are not found in the embedded database. We can safely
        // deprecate this in the future.
#endif
        if (description.empty()) {
          if (std::optional<XStatVisitor> description_stat =
                  event.GetEventOrMetadataStat(
                      StatType::kPerformanceCounterDescription)) {
            description = description_stat->StrOrRefValue();
          }
        }
        if (counter_sets.empty()) {
          if (std::optional<XStatVisitor> set_stat =
                  event.GetEventOrMetadataStat(
                      StatType::kPerformanceCounterSets)) {
            counter_sets = set_stat->StrOrRefValue();
          }
        }

        TableRow* row = data_table->AddRow();
        row->AddTextCell(hostname)
            .AddNumberCell(chip_id)
            .AddTextCell(line.Name())
            .AddNumberCell(line.Id())
            .AddTextCell(absl::AsciiStrToLower(counter_name));
        AddCounterValueCell(*counter_value, row);
        row->AddTextCell(description).AddTextCell(counter_sets);
      });
    });
  }
}

absl::StatusOr<std::string> ConvertMultiXSpacesToPerfCounters(
    const xprof::XprofSessionSnapshot& session_snapshot,
    const ToolOptions& options) {
  const bool show_zeros =
      GetParamWithDefault<bool>(options, "show_zeros", true);
  DataTable data_table;

  // Ensure columns are added even if there are no XSpaces.
  if (data_table.GetColumns().empty()) {
    data_table.AddColumn(TableColumn("Host", "string", "Host"));
    data_table.AddColumn(TableColumn("Chip", "number", "Chip"));
    data_table.AddColumn(TableColumn("Kernel", "string", "Kernel"));
    data_table.AddColumn(TableColumn("Sample", "number", "Sample"));
    data_table.AddColumn(TableColumn("Counter", "string", "Counter"));
    data_table.AddColumn(TableColumn("Value", "number", "Value (Hex)"));
    data_table.AddColumn(TableColumn("Description", "string", "Description"));
    data_table.AddColumn(TableColumn("Set", "string", "Set"));
  }

  for (size_t i = 0; i < session_snapshot.XSpaceSize(); ++i) {
    google::protobuf::Arena arena;
    auto xspace_or = session_snapshot.GetXSpace(i, &arena);
    if (!xspace_or.ok()) continue;
    XSpace* space = xspace_or.value();
    std::string hostname = session_snapshot.GetHostname(i);

    ConvertXSpaceToPerfCounters(space, hostname, &data_table, show_zeros);
  }

  return data_table.ToJson();
}

}  // namespace profiler
}  // namespace tensorflow
