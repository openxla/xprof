import {CommonModule} from '@angular/common';
import {inject, NgModule} from '@angular/core';
import {MatIconModule} from '@angular/material/icon';
import {MatProgressBarModule} from '@angular/material/progress-bar';
import {MatSidenavModule} from '@angular/material/sidenav';
import {MatToolbarModule} from '@angular/material/toolbar';
import {
  Params,
  RedirectFunction,
  Router,
  RouterModule,
  Routes,
} from '@angular/router';
import {
  normalizeToolTag,
  stripToolSuffix,
} from 'org_xprof/frontend/app/common/constants/constants';
import {DiagnosticsViewModule} from 'org_xprof/frontend/app/components/diagnostics_view/diagnostics_view_module';
import {EmptyPage} from 'org_xprof/frontend/app/components/empty_page/empty_page';
import {EmptyPageModule} from 'org_xprof/frontend/app/components/empty_page/empty_page_module';
import {EventsDb} from 'org_xprof/frontend/app/components/events_db/events_db';
import {
  FrameworkOpStatsAdapter,
  FrameworkOpStatsAdapterModule,
} from 'org_xprof/frontend/app/components/framework_op_stats/framework_op_stats_adapter';
import {GraphViewer} from 'org_xprof/frontend/app/components/graph_viewer/graph_viewer';
import {GraphViewerModule} from 'org_xprof/frontend/app/components/graph_viewer/graph_viewer_module';
import {HloStats} from 'org_xprof/frontend/app/components/hlo_stats/hlo_stats';
import {HloStatsModule} from 'org_xprof/frontend/app/components/hlo_stats/hlo_stats_module';
import {InferenceProfile} from 'org_xprof/frontend/app/components/inference_profile/inference_profile';
import {InferenceProfileModule} from 'org_xprof/frontend/app/components/inference_profile/inference_profile_module';
import {InputPipeline} from 'org_xprof/frontend/app/components/input_pipeline/input_pipeline';
import {InputPipelineModule} from 'org_xprof/frontend/app/components/input_pipeline/input_pipeline_module';
import {
  KernelStatsAdapter,
  KernelStatsAdapterModule,
} from 'org_xprof/frontend/app/components/kernel_stats/kernel_stats_adapter';
import {MegascalePerfetto} from 'org_xprof/frontend/app/components/megascale_perfetto/megascale_perfetto';
import {MegascalePerfettoModule} from 'org_xprof/frontend/app/components/megascale_perfetto/megascale_perfetto_module';
import {MegascaleStats} from 'org_xprof/frontend/app/components/megascale_stats/megascale_stats';
import {MegascaleStatsModule} from 'org_xprof/frontend/app/components/megascale_stats/megascale_stats_module';
import {MemoryProfile} from 'org_xprof/frontend/app/components/memory_profile/memory_profile';
import {MemoryProfileModule} from 'org_xprof/frontend/app/components/memory_profile/memory_profile_module';
import {MemoryViewer} from 'org_xprof/frontend/app/components/memory_viewer/memory_viewer';
import {MemoryViewerModule} from 'org_xprof/frontend/app/components/memory_viewer/memory_viewer_module';
import {OpProfile} from 'org_xprof/frontend/app/components/op_profile/op_profile';
import {OpProfileModule} from 'org_xprof/frontend/app/components/op_profile/op_profile_module';
import {
  OverviewPage,
  OverviewPageModule,
} from 'org_xprof/frontend/app/components/overview_page/overview_page_module';
import {PerfCounters} from 'org_xprof/frontend/app/components/perf_counters/perf_counters';
import {PerfCountersModule} from 'org_xprof/frontend/app/components/perf_counters/perf_counters_module';
import {PodViewer} from 'org_xprof/frontend/app/components/pod_viewer/pod_viewer';
import {PodViewerModule} from 'org_xprof/frontend/app/components/pod_viewer/pod_viewer_module';
import {
  RackNavigationDrawer,
  RackNavigationGroup,
  RackNavigationItem,
} from 'org_xprof/frontend/app/components/rack/navigation/index';
import {RooflineModel} from 'org_xprof/frontend/app/components/roofline_model/roofline_model';
import {RooflineModelModule} from 'org_xprof/frontend/app/components/roofline_model/roofline_model_module';
import {SideNavModule} from 'org_xprof/frontend/app/components/sidenav/sidenav_module';
import {StackTracePage} from 'org_xprof/frontend/app/components/stack_trace_page/stack_trace_page';
import {StackTracePageModule} from 'org_xprof/frontend/app/components/stack_trace_page/stack_trace_page_module';
import {StaticKernelViewer} from 'org_xprof/frontend/app/components/static_kernel_viewer/static_kernel_viewer';
import {StaticKernelViewerModule} from 'org_xprof/frontend/app/components/static_kernel_viewer/static_kernel_viewer_module';
import {TraceViewer} from 'org_xprof/frontend/app/components/trace_viewer/trace_viewer';
import {TraceViewerModule} from 'org_xprof/frontend/app/components/trace_viewer/trace_viewer_module';
import {UtilizationViewer} from 'org_xprof/frontend/app/components/utilization_viewer/utilization_viewer';
import {UtilizationViewerModule} from 'org_xprof/frontend/app/components/utilization_viewer/utilization_viewer_module';

import {MainPage} from './main_page';

function extractTagParam(tagParam: unknown): string {
  if (Array.isArray(tagParam)) {
    return String(tagParam[tagParam.length - 1] ?? '').trim();
  }
  return tagParam != null ? String(tagParam).trim() : '';
}

function redirectToCanonicalTool(canonicalTool: string): RedirectFunction {
  return ({queryParams, fragment}) => {
    const rawTag = extractTagParam(queryParams['tag']);
    const normalizedTag = rawTag ? normalizeToolTag(rawTag) : '';
    const nextTag =
      stripToolSuffix(normalizedTag) === canonicalTool
        ? normalizedTag
        : canonicalTool;
    const nextQueryParams: Params = {
      ...queryParams,
      'tag': nextTag,
    };
    return inject(Router).createUrlTree([`/${canonicalTool}`], {
      queryParams: nextQueryParams,
      fragment: fragment ?? undefined,
    });
  };
}

/** The list of all routes available in the application. */
export const routes: Routes = [
  {path: 'empty', component: EmptyPage},
  {path: 'overview_page', component: OverviewPage},
  {path: 'input_pipeline_analyzer', component: InputPipeline},
  {
    path: 'input_pipeline',
    redirectTo: redirectToCanonicalTool('input_pipeline_analyzer'),
    pathMatch: 'full',
  },
  {path: 'kernel_stats', component: KernelStatsAdapter},
  {path: 'kernel_viewer', component: StaticKernelViewer},
  {path: 'kernel_viewer/:sessionId', component: StaticKernelViewer},
  {path: 'memory_profile', component: MemoryProfile},
  {path: 'memory_viewer', component: MemoryViewer},
  {path: 'op_profile', component: OpProfile},
  {
    path: 'hlo_op_profile',
    redirectTo: redirectToCanonicalTool('op_profile'),
    pathMatch: 'full',
  },
  {path: 'pod_viewer', component: PodViewer},
  {path: 'framework_op_stats', component: FrameworkOpStatsAdapter},
  {
    path: 'tensorflow_stats',
    redirectTo: redirectToCanonicalTool('framework_op_stats'),
    pathMatch: 'full',
  },
  {path: 'trace_viewer', component: TraceViewer},
  {path: 'trace_viewer@', component: TraceViewer},
  {path: 'utilization_viewer', component: UtilizationViewer},
  {path: 'kernel_utilization', component: UtilizationViewer},
  {path: 'graph_viewer', component: GraphViewer},
  {path: 'megascale_perfetto', component: MegascalePerfetto},
  {path: 'megascale_perfetto/:sessionId', component: MegascalePerfetto},
  {path: 'megascale_stats', component: MegascaleStats},
  {path: 'perf_counters', component: PerfCounters},
  {path: 'inference_profile', component: InferenceProfile},
  {path: 'hlo_stats', component: HloStats},
  {
    path: 'hlo_op_stats',
    redirectTo: redirectToCanonicalTool('hlo_stats'),
    pathMatch: 'full',
  },
  {path: 'roofline_model', component: RooflineModel},
  {path: 'roofline_model/:sessionId', component: RooflineModel},
  {path: 'events_db', component: EventsDb},
  {path: 'events_db/:sessionId', component: EventsDb},
  {path: 'stack_trace_page', component: StackTracePage},
  {path: 'stack_trace_page/:sessionId', component: StackTracePage},
  {path: '**', component: EmptyPage},
];

/** A main page module. */
@NgModule({
  declarations: [MainPage],
  imports: [
    CommonModule,
    MatProgressBarModule,
    MatSidenavModule,
    MatToolbarModule,
    MatIconModule,
    EmptyPageModule,
    EventsDb,
    SideNavModule,
    TraceViewerModule,
    OverviewPageModule,
    InputPipelineModule,
    KernelStatsAdapterModule,
    StaticKernelViewerModule,
    MemoryProfileModule,
    MemoryViewerModule,
    OpProfileModule,
    PodViewerModule,
    RackNavigationDrawer,
    RackNavigationGroup,
    RackNavigationItem,
    GraphViewerModule,
    FrameworkOpStatsAdapterModule,
    MegascaleStatsModule,
    MegascalePerfettoModule,
    PerfCountersModule,
    HloStatsModule,
    RooflineModelModule,
    InferenceProfileModule,
    DiagnosticsViewModule,
    UtilizationViewerModule,
    RouterModule.forRoot(routes),
    StackTracePageModule,
  ],
  exports: [MainPage],
})
export class MainPageModule {}
