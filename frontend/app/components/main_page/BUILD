load("//defs:defs.bzl", "sass_binary", "xprof_ng_module")

package(default_visibility = ["//frontend:internal"])

xprof_ng_module(
    name = "dark_mode_toggle",
    srcs = ["dark_mode_toggle.ts"],
    assets = [":dark_mode_toggle_css"],
    deps = [
        "//:node_modules/@angular/core",
        "@org_xprof//frontend/app/common/angular:angular_material_button",
        "@org_xprof//frontend/app/common/angular:angular_material_icon",
        "@org_xprof//frontend/app/common/angular:angular_material_tooltip",
    ],
)

xprof_ng_module(
    name = "main_page",
    srcs = [
        "main_page.ts",
        "main_page_module.ts",
    ],
    assets = [
        ":main_page_css",
        "main_page.ng.html",
    ],
    deps = [
        ":dark_mode_toggle",
        "//:node_modules/@angular/common",
        "//:node_modules/@angular/core",
        "//:node_modules/@angular/router",
        "//:node_modules/@ngrx/store",
        "//:node_modules/rxjs",
        "@org_xprof//frontend/app/common/angular:angular_material_icon",
        "@org_xprof//frontend/app/common/angular:angular_material_progress_bar",
        "@org_xprof//frontend/app/common/angular:angular_material_sidenav",
        "@org_xprof//frontend/app/common/angular:angular_material_toolbar",
        "@org_xprof//frontend/app/common/constants",
        "@org_xprof//frontend/app/common/interfaces",
        "@org_xprof//frontend/app/common/utils:dark_theme_preference",
        "@org_xprof//frontend/app/common/utils:gm3_flag",
        "@org_xprof//frontend/app/components/diagnostics_view",
        "@org_xprof//frontend/app/components/empty_page",
        "@org_xprof//frontend/app/components/events_db",
        "@org_xprof//frontend/app/components/framework_op_stats:framework_op_stats_adapter",
        "@org_xprof//frontend/app/components/graph_viewer",
        "@org_xprof//frontend/app/components/hlo_stats",
        "@org_xprof//frontend/app/components/inference_profile",
        "@org_xprof//frontend/app/components/input_pipeline",
        "@org_xprof//frontend/app/components/kernel_stats:kernel_stats_adapter",
        "@org_xprof//frontend/app/components/megascale_perfetto",
        "@org_xprof//frontend/app/components/megascale_stats",
        "@org_xprof//frontend/app/components/memory_profile",
        "@org_xprof//frontend/app/components/memory_viewer",
        "@org_xprof//frontend/app/components/op_profile",
        "@org_xprof//frontend/app/components/overview_page",
        "@org_xprof//frontend/app/components/perf_counters",
        "@org_xprof//frontend/app/components/pod_viewer",
        "@org_xprof//frontend/app/components/rack/navigation",
        "@org_xprof//frontend/app/components/roofline_model",
        "@org_xprof//frontend/app/components/sidenav",
        "@org_xprof//frontend/app/components/stack_trace_page",
        "@org_xprof//frontend/app/components/static_kernel_viewer",
        "@org_xprof//frontend/app/components/trace_viewer",
        "@org_xprof//frontend/app/components/utilization_viewer",
        "@org_xprof//frontend/app/services/communication_service",
        "@org_xprof//frontend/app/services/dark_theme_service",
        "@org_xprof//frontend/app/services/data_service_v2",
        "@org_xprof//frontend/app/services/data_service_v2:data_service_v2_interface",
        "@org_xprof//frontend/app/services/webmcp",
        "@org_xprof//frontend/app/store",
    ],
)

sass_binary(
    name = "main_page_css",
    src = "main_page.scss",
    # stack = False,
    sourcemap = False,
    deps = [
        "@org_xprof//frontend/app/styles:common",
    ],
)

sass_binary(
    name = "dark_mode_toggle_css",
    src = "dark_mode_toggle.scss",
    # stack = False,
    sourcemap = False,
)
