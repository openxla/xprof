#include "xprof/convert/streaming_trace_viewer_processor.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/no_destructor.h"
#include "absl/container/flat_hash_map.h"
#include "absl/functional/function_ref.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/strings/strip.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "google/protobuf/arena.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/errors.h"
#include "xla/tsl/platform/file_system.h"
#include "xla/tsl/platform/statusor.h"
#include "xla/tsl/profiler/utils/xplane_visitor.h"
#include "tsl/platform/cpu_info.h"
#include "tsl/platform/path.h"
#include "tsl/profiler/protobuf/xplane.pb.h"
#include "xprof/convert/file_utils.h"
#include "xprof/convert/preprocess_single_host_xplane.h"
#include "xprof/convert/profile_processor_factory.h"
#include "xprof/convert/repository.h"
#include "xprof/convert/tool_options.h"
#include "xprof/convert/trace_view_options.h"
#include "xprof/convert/trace_viewer/delta_series/trace_data_to_compressed_delta_series_proto.h"
#include "xprof/convert/trace_viewer/lite_trace_events.h"
#include "xprof/convert/trace_viewer/trace_events.h"
#include "xprof/convert/trace_viewer/trace_events_to_json.h"
#include "xprof/convert/trace_viewer/trace_options.h"
#include "xprof/convert/unified_session_snapshot.h"
#include "xprof/convert/xplane_to_trace_container.h"
#include "xprof/convert/xprof_thread_pool_executor.h"

namespace xprof {

using ::tensorflow::profiler::GetTraceViewOption;
using ::tensorflow::profiler::ConvertLiteTraceEventToFullTraceEvent;
using ::tensorflow::profiler::IOBufferAdapter;
using ::tensorflow::profiler::JsonTraceOptions;
using ::tensorflow::profiler::RawData;
using ::tensorflow::profiler::SessionSnapshot;
using ::tensorflow::profiler::StoreLiteEventsAsLevelDbTables;
using ::tensorflow::profiler::ToolOptions;
using ::tensorflow::profiler::TraceDeviceType;
using ::tensorflow::profiler::TraceEventLiteContainer;
using ::tensorflow::profiler::TraceEventsContainer;
using ::tensorflow::profiler::TraceEventsLevelDbFilePaths;
using ::tensorflow::profiler::TraceOptionsFromToolOptions;
using ::tensorflow::profiler::TraceViewOption;
using ::tensorflow::profiler::XprofThreadPoolExecutor;
using ::tensorflow::profiler::XSpace;

namespace {

absl::Mutex& GetSstableGenerationMutex(absl::string_view sstable_path) {
  static absl::NoDestructor<std::array<absl::Mutex, 256>> stripes;
  const size_t idx =
      std::hash<absl::string_view>{}(sstable_path) % stripes->size();
  return (*stripes)[idx];
}

bool HasCompleteTraceSstables(tsl::Env* env, absl::string_view events_path,
                              absl::string_view metadata_path,
                              absl::string_view trie_path) {
  // Check auxiliary tables before the primary .SSTABLE sentinel (which is
  // deleted first and renamed last during WriteLiteEventsAtomically) so a
  // lock-free reader cannot observe a stale primary table before delete and
  // newly published auxiliary tables after rename.
  return env->FileExists(metadata_path).ok() &&
         env->FileExists(trie_path).ok() &&
         env->FileExists(events_path).ok();
}

absl::Status WriteLiteEventsAtomically(
    absl::string_view host_name, const XSpace& preprocessed_xspace,
    absl::string_view trace_events_sstable_path,
    absl::string_view trace_events_metadata_sstable_path,
    absl::string_view trace_events_prefix_trie_sstable_path) {
  TraceEventLiteContainer lite_container;
  ConvertXSpaceToLiteTraceEventsContainer(host_name, preprocessed_xspace,
                                          &lite_container);
  tsl::Env* env = tsl::Env::Default();
  static const uint64_t proc_salt =
      static_cast<uint64_t>(env->NowNanos()) ^
      reinterpret_cast<uintptr_t>(&proc_salt);
  static std::atomic<uint64_t> tmp_seq{0};
  const uint64_t nonce = tmp_seq.fetch_add(1, std::memory_order_relaxed);
  const std::string suffix = absl::StrCat(
      ".tmp.", env->GetProcessId(), ".", absl::Hex(proc_salt), ".",
      env->NowMicros(), ".", nonce);
  const std::string events_tmp =
      absl::StrCat(trace_events_sstable_path, suffix);
  const std::string metadata_tmp =
      absl::StrCat(trace_events_metadata_sstable_path, suffix);
  const std::string trie_tmp =
      absl::StrCat(trace_events_prefix_trie_sstable_path, suffix);

  std::unique_ptr<tsl::WritableFile> trace_events_file;
  std::unique_ptr<tsl::WritableFile> trace_events_metadata_file;
  std::unique_ptr<tsl::WritableFile> trace_events_prefix_trie_file;
  auto cleanup_tmp = [&]() {
    trace_events_file.reset();
    trace_events_metadata_file.reset();
    trace_events_prefix_trie_file.reset();
    env->DeleteFile(events_tmp).IgnoreError();
    env->DeleteFile(metadata_tmp).IgnoreError();
    env->DeleteFile(trie_tmp).IgnoreError();
  };

  if (absl::Status s = env->NewWritableFile(events_tmp, &trace_events_file);
      !s.ok()) {
    cleanup_tmp();
    return s;
  }
  if (absl::Status s =
          env->NewWritableFile(metadata_tmp, &trace_events_metadata_file);
      !s.ok()) {
    cleanup_tmp();
    return s;
  }
  if (absl::Status s =
          env->NewWritableFile(trie_tmp, &trace_events_prefix_trie_file);
      !s.ok()) {
    cleanup_tmp();
    return s;
  }
  auto converter_fn =
      [&](const tsl::profiler::XEventVisitor& event_visitor,
          const tensorflow::profiler::TraceEventLite& lite_event,
          absl::flat_hash_map<uint64_t, std::string>* local_name_table,
          tensorflow::profiler::TraceEvent* full_event,
          google::protobuf::Arena* arena) -> absl::Status {
    ConvertLiteTraceEventToFullTraceEvent(event_visitor, lite_event,
                                          lite_container, local_name_table,
                                          full_event, arena);
    return absl::OkStatus();
  };
  if (absl::Status s = StoreLiteEventsAsLevelDbTables(
          &lite_container, converter_fn, trace_events_file,
          trace_events_metadata_file, trace_events_prefix_trie_file);
      !s.ok()) {
    cleanup_tmp();
    return s;
  }
  trace_events_file.reset();
  trace_events_metadata_file.reset();
  trace_events_prefix_trie_file.reset();

  // Delete any stale primary .SSTABLE sentinel before publishing new auxiliary
  // tables so lock-free readers checking HasCompleteTraceSstables cannot
  // observe a stale primary table alongside newly published metadata/trie
  // tables during partial-table regeneration.
  if (absl::Status s = env->DeleteFile(std::string(trace_events_sstable_path));
      !s.ok() && !absl::IsNotFound(s)) {
    cleanup_tmp();
    return s;
  }

  // Publish auxiliary tables before the primary .SSTABLE sentinel path so
  // lock-free FileExists(trace_events_sstable_path) readers only observe a
  // complete, closed set of all three LevelDB tables. If a later rename fails,
  // remove already-published tables so mismatched generations cannot survive.
  auto rollback_published = [&](bool metadata_published, bool trie_published) {
    if (trie_published) {
      env->DeleteFile(std::string(trace_events_prefix_trie_sstable_path))
          .IgnoreError();
    }
    if (metadata_published) {
      env->DeleteFile(std::string(trace_events_metadata_sstable_path))
          .IgnoreError();
    }
    env->DeleteFile(std::string(trace_events_sstable_path)).IgnoreError();
    cleanup_tmp();
  };
  if (absl::Status s = env->RenameFile(
          metadata_tmp, std::string(trace_events_metadata_sstable_path));
      !s.ok()) {
    cleanup_tmp();
    return s;
  }
  if (absl::Status s = env->RenameFile(
          trie_tmp, std::string(trace_events_prefix_trie_sstable_path));
      !s.ok()) {
    rollback_published(/*metadata_published=*/true, /*trie_published=*/false);
    return s;
  }
  if (absl::Status s =
          env->RenameFile(events_tmp, std::string(trace_events_sstable_path));
      !s.ok()) {
    rollback_published(/*metadata_published=*/true, /*trie_published=*/true);
    return s;
  }
  return absl::OkStatus();
}

absl::StatusOr<TraceEventsLevelDbFilePaths> ResolveTraceEventsLevelDbFilePaths(
    const SessionSnapshot& session_snapshot, absl::string_view hostname) {
  std::optional<std::string> trace_events_sstable_path =
      session_snapshot.MakeHostDataFilePath(
          tensorflow::profiler::StoredDataType::TRACE_LEVELDB, hostname);
  std::optional<std::string> trace_events_metadata_sstable_path =
      session_snapshot.MakeHostDataFilePath(
          tensorflow::profiler::StoredDataType::TRACE_EVENTS_METADATA_LEVELDB,
          hostname);
  std::optional<std::string> trace_events_prefix_trie_sstable_path =
      session_snapshot.MakeHostDataFilePath(
          tensorflow::profiler::StoredDataType::
              TRACE_EVENTS_PREFIX_TRIE_LEVELDB,
          hostname);
  if (!trace_events_sstable_path || !trace_events_metadata_sstable_path ||
      !trace_events_prefix_trie_sstable_path) {
    return absl::UnimplementedError(
        "streaming trace viewer hasn't been supported in Cloud AI");
  }
  TraceEventsLevelDbFilePaths file_paths;
  file_paths.trace_events_file_path = std::move(*trace_events_sstable_path);
  file_paths.trace_events_metadata_file_path =
      std::move(*trace_events_metadata_sstable_path);
  file_paths.trace_events_prefix_trie_file_path =
      std::move(*trace_events_prefix_trie_sstable_path);
  return file_paths;
}

}  // namespace

absl::Status EnsureTraceEventsSstables(
    absl::string_view host_name, absl::string_view trace_events_sstable_path,
    absl::string_view trace_events_metadata_sstable_path,
    absl::string_view trace_events_prefix_trie_sstable_path,
    absl::FunctionRef<absl::StatusOr<const XSpace*>(google::protobuf::Arena* arena)>
        load_preprocessed_xspace) {
  if (HasCompleteTraceSstables(tsl::Env::Default(), trace_events_sstable_path,
                               trace_events_metadata_sstable_path,
                               trace_events_prefix_trie_sstable_path)) {
    return absl::OkStatus();
  }
  absl::MutexLock host_lock(
      GetSstableGenerationMutex(trace_events_sstable_path));
  if (HasCompleteTraceSstables(tsl::Env::Default(), trace_events_sstable_path,
                               trace_events_metadata_sstable_path,
                               trace_events_prefix_trie_sstable_path)) {
    return absl::OkStatus();
  }
  google::protobuf::Arena arena;
  TF_ASSIGN_OR_RETURN(const XSpace* xspace, load_preprocessed_xspace(&arena));
  if (xspace == nullptr) {
    return absl::InternalError("Loaded XSpace must not be null.");
  }
  return SanitizeFilesystemStatus(
      WriteLiteEventsAtomically(host_name, *xspace, trace_events_sstable_path,
                                trace_events_metadata_sstable_path,
                                trace_events_prefix_trie_sstable_path),
      "Failed to write trace cache files.");
}

absl::StatusOr<TraceEventsLevelDbFilePaths> EnsureTraceEventsSstablesForHost(
    const SessionSnapshot& session_snapshot, int host_index) {
  if (host_index < 0 ||
      static_cast<size_t>(host_index) >= session_snapshot.XSpaceSize()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "Host index ", host_index, " out of range for session with ",
        session_snapshot.XSpaceSize(), " hosts."));
  }
  std::string host_name = session_snapshot.GetHostname(host_index);
  TF_ASSIGN_OR_RETURN(
      TraceEventsLevelDbFilePaths file_paths,
      ResolveTraceEventsLevelDbFilePaths(session_snapshot, host_name));
  absl::string_view session_id = session_snapshot.GetSessionRunDir();
  TF_RETURN_IF_ERROR(EnsureTraceEventsSstables(
      host_name, file_paths.trace_events_file_path,
      file_paths.trace_events_metadata_file_path,
      file_paths.trace_events_prefix_trie_file_path,
      [&](google::protobuf::Arena* arena) -> absl::StatusOr<const XSpace*> {
        absl::Time preprocess_start_time = absl::Now();
        LOG(INFO) << "Preprocessing XSpace for host " << host_index
                  << " session_id: " << session_id;
        TF_ASSIGN_OR_RETURN(XSpace * xspace,
                            tensorflow::profiler::GetSanitizedXSpace(
                                session_snapshot, host_index, arena));
        PreprocessSingleHostXSpace(xspace, /*step_grouping=*/true,
                                   /*derived_timeline=*/true);
        LOG(INFO) << "Preprocessing done for host " << host_index
                  << ". Duration: " << absl::Now() - preprocess_start_time
                  << " session_id: " << session_id;
        return xspace;
      }));
  return file_paths;
}

absl::Status StreamingTraceViewerProcessor::ProcessSession(
    const SessionSnapshot& session_snapshot, const ToolOptions& options) {
  absl::string_view session_id = session_snapshot.GetSessionRunDir();
  LOG(INFO)
      << "StreamingTraceViewerProcessor::ProcessSession started session_id: "
      << session_id;
  absl::Time start_time = absl::Now();
  TraceEventsContainer merged_trace_container;

  TF_ASSIGN_OR_RETURN(TraceViewOption trace_option,
                      GetTraceViewOption(options));
  tensorflow::profiler::TraceOptions profiler_trace_options =
      TraceOptionsFromToolOptions(options);

  // TODO: b/452217676 - Optimize this to process hosts in parallel.
  for (int i = 0; i < session_snapshot.XSpaceSize(); ++i) {
    TF_ASSIGN_OR_RETURN(TraceEventsLevelDbFilePaths file_paths,
                        EnsureTraceEventsSstablesForHost(session_snapshot, i));

    TraceEventsContainer trace_container;
    absl::Time load_start_time = absl::Now();
    TF_RETURN_IF_ERROR(LoadTraceEventsContainer(
        file_paths, trace_option, profiler_trace_options, &trace_container));
    LOG(INFO) << "Loaded trace container for host " << i
              << ". Duration: " << absl::Now() - load_start_time
              << " session_id: " << session_id;
    absl::Time merge_start_time = absl::Now();
    merged_trace_container.Merge(std::move(trace_container), i + 1);
    LOG(INFO) << "Merged trace container for host " << i
              << ". Duration: " << absl::Now() - merge_start_time
              << " session_id: " << session_id;
  }

  TF_RETURN_IF_ERROR(SerializeAndSetOutput(merged_trace_container, trace_option,
                                           profiler_trace_options, session_id));

  LOG(INFO)
      << "StreamingTraceViewerProcessor::ProcessSession done. Total Duration: "
      << absl::Now() - start_time << " session_id: " << session_id;
  return absl::OkStatus();
}

absl::StatusOr<std::string> StreamingTraceViewerProcessor::Map(
    const std::string& xspace_path) {
  std::vector<std::string> xspace_paths = {xspace_path};
  TF_ASSIGN_OR_RETURN(
      SessionSnapshot session_snapshot,
      SessionSnapshot::Create(xspace_paths, /*xspaces=*/std::nullopt));
  TF_ASSIGN_OR_RETURN(
      TraceEventsLevelDbFilePaths file_paths,
      EnsureTraceEventsSstablesForHost(session_snapshot, /*host_index=*/0));
  return file_paths.trace_events_file_path;
}

absl::StatusOr<std::string> StreamingTraceViewerProcessor::Map(
    const SessionSnapshot& session_snapshot, const std::string& hostname,
    const XSpace& xspace) {
  TF_ASSIGN_OR_RETURN(
      TraceEventsLevelDbFilePaths file_paths,
      ResolveTraceEventsLevelDbFilePaths(session_snapshot, hostname));

  TF_RETURN_IF_ERROR(EnsureTraceEventsSstables(
      hostname, file_paths.trace_events_file_path,
      file_paths.trace_events_metadata_file_path,
      file_paths.trace_events_prefix_trie_file_path,
      [&](google::protobuf::Arena* arena) -> absl::StatusOr<const XSpace*> {
        XSpace* temp_xspace = google::protobuf::Arena::Create<XSpace>(arena);
        *temp_xspace = xspace;
        tensorflow::profiler::PreprocessSingleHostXSpace(
            temp_xspace, /*step_grouping=*/true, /*derived_timeline=*/true);
        return temp_xspace;
      }));
  return file_paths.trace_events_file_path;
}

namespace {

absl::StatusOr<TraceEventsContainer> LoadTraceContainerForHost(
    const SessionSnapshot& session_snapshot,
    const std::string& trace_events_sstable_path,
    const TraceViewOption& trace_option,
    const tensorflow::profiler::TraceOptions& profiler_trace_options) {
  absl::string_view filename = tsl::io::Basename(trace_events_sstable_path);
  absl::ConsumeSuffix(&filename, ".SSTABLE");
  std::string hostname = std::string(filename);

  TraceEventsLevelDbFilePaths file_paths;
  file_paths.trace_events_file_path = trace_events_sstable_path;
  // These should exist as they were created in the Map phase.
  std::optional<std::string> metadata_path =
      session_snapshot.MakeHostDataFilePath(
          tensorflow::profiler::StoredDataType::TRACE_EVENTS_METADATA_LEVELDB,
          hostname);
  std::optional<std::string> trie_path = session_snapshot.MakeHostDataFilePath(
      tensorflow::profiler::StoredDataType::TRACE_EVENTS_PREFIX_TRIE_LEVELDB,
      hostname);
  if (!metadata_path.has_value() ||
      !tsl::Env::Default()->FileExists(*metadata_path).ok()) {
    LOG(WARNING) << "Could not find metadata file for host: " << hostname
                 << ", path: " << metadata_path.value_or("");
    return absl::InternalError(
        absl::StrCat("Could not find metadata file for host: ", hostname));
  }
  if (!trie_path.has_value() ||
      !tsl::Env::Default()->FileExists(*trie_path).ok()) {
    LOG(WARNING) << "Could not find trie file for host: " << hostname
                 << ", path: " << trie_path.value_or("");
    return absl::InternalError(
        absl::StrCat("Could not find trie file for host: ", hostname));
  }
  file_paths.trace_events_metadata_file_path = *metadata_path;
  file_paths.trace_events_prefix_trie_file_path = *trie_path;

  TraceEventsContainer trace_container;
  TF_RETURN_IF_ERROR(LoadTraceEventsContainer(
      file_paths, trace_option, profiler_trace_options, &trace_container));
  return trace_container;
}

}  // namespace

absl::Status StreamingTraceViewerProcessor::Reduce(
    const SessionSnapshot& session_snapshot,
    const std::vector<std::string>& map_output_files) {
  absl::string_view session_id = session_snapshot.GetSessionRunDir();
  LOG(INFO) << "StreamingTraceViewerProcessor::Reduce started session_id: "
            << session_id;
  absl::Time start_time = absl::Now();
  if (map_output_files.empty()) {
    return absl::InvalidArgumentError("map_output_files cannot be empty");
  }

  TF_ASSIGN_OR_RETURN(TraceViewOption trace_option,
                      GetTraceViewOption(options_));
  tensorflow::profiler::TraceOptions profiler_trace_options =
      TraceOptionsFromToolOptions(options_);

  int num_hosts = map_output_files.size();
  int num_threads = std::min(num_hosts, tsl::port::MaxParallelism());
  std::vector<absl::StatusOr<TraceEventsContainer>> trace_containers(num_hosts);

  {
    XprofThreadPoolExecutor executor("StreamingTraceViewerReduce", num_threads);
    for (int i = 0; i < num_hosts; ++i) {
      executor.Execute([&session_snapshot, &map_output_files, &trace_option,
                        &profiler_trace_options, &trace_containers, i]() {
        trace_containers[i] =
            LoadTraceContainerForHost(session_snapshot, map_output_files[i],
                                      trace_option, profiler_trace_options);
      });
    }
    executor.JoinAll();
  }

  TraceEventsContainer merged_trace_container;
  int successful_hosts = 0;
  for (int i = 0; i < num_hosts; ++i) {
    if (!trace_containers[i].ok()) {
      LOG(ERROR) << "Skipping host " << i
                 << " due to failure: " << trace_containers[i].status();
      continue;
    }

    TF_ASSIGN_OR_RETURN(TraceEventsContainer trace_container,
                        std::move(trace_containers[i]));

    merged_trace_container.Merge(std::move(trace_container), i + 1);
    successful_hosts++;
  }

  if (successful_hosts == 0) {
    return absl::InternalError("No hosts with valid trace data.");
  }

  TF_RETURN_IF_ERROR(SerializeAndSetOutput(merged_trace_container, trace_option,
                                           profiler_trace_options, session_id));

  LOG(INFO) << "StreamingTraceViewerProcessor::Reduce done. Total Duration: "
            << absl::Now() - start_time << " session_id: " << session_id;
  return absl::OkStatus();
}

absl::Status StreamingTraceViewerProcessor::SerializeAndSetOutput(
    const TraceEventsContainer& merged_trace_container,
    const TraceViewOption& trace_option,
    const tensorflow::profiler::TraceOptions& profiler_trace_options,
    absl::string_view session_id) {
  if (trace_option.format == "pb") {
    tensorflow::profiler::TraceDeviceType device_type =
        tensorflow::profiler::TraceDeviceType::kUnknownDevice;
    if (IsTpuTrace(merged_trace_container.trace())) {
      device_type = TraceDeviceType::kTpu;
    }
    tensorflow::profiler::DeltaSeriesProtoConversionOptions proto_options;
    proto_options.mpmd_pipeline_view =
        profiler_trace_options.mpmd_pipeline_view;
    proto_options.mpmd_single_device_per_stage =
        profiler_trace_options.mpmd_single_device_per_stage;
    proto_options.details =
        TraceOptionsToDetails(device_type, profiler_trace_options);
    absl::StatusOr<std::string> compressed_result =
        tensorflow::profiler::ConvertTraceDataToCompressedDeltaSeriesProto(
            proto_options, merged_trace_container);
    if (compressed_result.ok()) {
      SetOutput(*compressed_result, "application/octet-stream");
    } else {
      LOG(ERROR) << "Failed to convert trace data: "
                 << compressed_result.status();
      return compressed_result.status();
    }
  } else {
    std::string trace_viewer_json;
    JsonTraceOptions json_trace_options;

    tensorflow::profiler::TraceDeviceType device_type =
        tensorflow::profiler::TraceDeviceType::kUnknownDevice;
    if (IsTpuTrace(merged_trace_container.trace())) {
      device_type = TraceDeviceType::kTpu;
    }
    json_trace_options.details =
        TraceOptionsToDetails(device_type, profiler_trace_options);
    json_trace_options.mpmd_pipeline_view =
        profiler_trace_options.mpmd_pipeline_view;
    json_trace_options.mpmd_single_device_per_stage =
        profiler_trace_options.mpmd_single_device_per_stage;
    IOBufferAdapter adapter(&trace_viewer_json);
    absl::Time json_start_time = absl::Now();
    TraceEventsToJson<IOBufferAdapter, TraceEventsContainer, RawData>(
        json_trace_options, merged_trace_container, &adapter);
    LOG(INFO) << "TraceEventsToJson done. Duration: "
              << absl::Now() - json_start_time << " session_id: " << session_id;

    absl::Time set_output_start_time = absl::Now();
    SetOutput(trace_viewer_json, "application/json");
    LOG(INFO) << "SetOutput done. Duration: "
              << absl::Now() - set_output_start_time
              << " session_id: " << session_id;
  }
  return absl::OkStatus();
}

// NOTE: We use "trace_viewer@" to distinguish from the non-streaming
// trace_viewer. The "@" suffix is used to indicate that this tool
// supports streaming.
REGISTER_PROFILE_PROCESSOR("trace_viewer@", StreamingTraceViewerProcessor);

}  // namespace xprof
