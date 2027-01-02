load("//defs:defs.bzl", "sass_binary", "xprof_ng_module")

package(default_visibility = ["//frontend:internal"])

xprof_ng_module(
    name = "canvas_match",
    srcs = ["canvas_match.ts"],
)

xprof_ng_module(
    name = "time_utils",
    srcs = ["time_utils.ts"],
)

xprof_ng_module(
    name = "trace_metadata_snapshot",
    srcs = ["trace_metadata_snapshot.ts"],
    deps = [
        ":time_utils",
        "@org_xprof//frontend/app/common/interfaces",
        "@org_xprof//frontend/app/components/trace_viewer_v2:app_bundle_ts",
    ],
)

xprof_ng_module(
    name = "trace_metadata_dialog",
    srcs = ["trace_metadata_dialog.ts"],
    assets = [
        ":trace_metadata_dialog_css",
        "trace_metadata_dialog.ng.html",
    ],
    deps = [
        ":trace_metadata_snapshot",
        "//:node_modules/@angular/core",
        "@org_xprof//frontend/app/common/angular:angular_material_button",
        "@org_xprof//frontend/app/common/angular:angular_material_dialog",
        "@org_xprof//frontend/app/common/angular:angular_material_icon",
    ],
)

xprof_ng_module(
    name = "comments_panel",
    srcs = [
        "button_keyboard_activation.ts",
        "comments_json_codec.ts",
        "comments_panel.ts",
        "comments_store.ts",
        "comments_validation.ts",
    ],
    assets = [
        ":comments_panel_css",
        "comments_panel.ng.html",
    ],
    deps = [
        ":canvas_match",
        ":time_utils",
        "//:node_modules/@angular/core",
        "//:node_modules/@angular/forms",
        "//:node_modules/rxjs",
        "//:node_modules/safevalues",  # Provides safevalues/dom in OSS.
        "@org_xprof//frontend/app/common/angular:angular_material_button",
        "@org_xprof//frontend/app/common/angular:angular_material_icon",
        "@org_xprof//frontend/app/common/angular:angular_material_menu",
        "@org_xprof//frontend/app/common/angular:angular_material_tooltip",
    ],
)

xprof_ng_module(
    name = "trace_viewer_container",
    srcs = [
        "duration_histogram.ts",
        "empty_drawer_state.ts",
        "feature_onboarding_tour.ts",
        "hlo_mini_graph.ts",
        "hlo_pretty_printer.ts",
        "multi_select_occurrences.ts",
        "right_side_panel_rail.ts",
        "selected_event_occurrence.ts",
        "trace_undo_stack.ts",
        "trace_viewer_container.ts",
        "trace_viewer_utils.ts",
    ],
    assets = [
        ":duration_histogram_css",
        ":empty_drawer_state_css",
        ":feature_onboarding_tour_css",
        ":multi_select_occurrences_css",
        ":right_side_panel_rail_css",
        ":trace_viewer_container_css",
        "duration_histogram.ng.html",
        "empty_drawer_state.ng.html",
        "feature_onboarding_tour.ng.html",
        "multi_select_occurrences.ng.html",
        "right_side_panel_rail.ng.html",
        "trace_viewer_container.ng.html",
    ],
    deps = [
        ":comments_panel",
        ":time_utils",
        "//:node_modules/@angular/common",
        "//:node_modules/@angular/core",
        "//:node_modules/@angular/forms",
        "//:node_modules/@angular/router",
        "//:node_modules/angular-split",
        "//:node_modules/ngx-json-viewer",
        "//:node_modules/rxjs",
        "@org_xprof//frontend/app/common/angular:angular_material_button",
        "@org_xprof//frontend/app/common/angular:angular_material_checkbox",
        "@org_xprof//frontend/app/common/angular:angular_material_form_field",
        "@org_xprof//frontend/app/common/angular:angular_material_icon",
        "@org_xprof//frontend/app/common/angular:angular_material_input",
        "@org_xprof//frontend/app/common/angular:angular_material_menu",
        "@org_xprof//frontend/app/common/angular:angular_material_progress_bar",
        "@org_xprof//frontend/app/common/angular:angular_material_progress_spinner",
        "@org_xprof//frontend/app/common/angular:angular_material_sidenav",
        "@org_xprof//frontend/app/common/angular:angular_material_sort",
        "@org_xprof//frontend/app/common/angular:angular_material_table",
        "@org_xprof//frontend/app/common/angular:angular_material_tabs",
        "@org_xprof//frontend/app/common/angular:angular_material_tooltip",
        "@org_xprof//frontend/app/common/constants",
        "@org_xprof//frontend/app/common/interfaces",
        "@org_xprof//frontend/app/components/static_kernel_viewer:kernel_minimap",
        "@org_xprof//frontend/app/components/timeline_player",
        "@org_xprof//frontend/app/components/trace_viewer_v2:app_bundle_ts",
        "@org_xprof//frontend/app/pipes",
    ],
)

sass_binary(
    name = "comments_panel_css",
    src = "comments_panel.scss",
    # stack = True,
    sourcemap = False,
)

sass_binary(
    name = "duration_histogram_css",
    src = "duration_histogram.scss",
    sourcemap = False,
)

sass_binary(
    name = "empty_drawer_state_css",
    src = "empty_drawer_state.scss",
    sourcemap = False,
)

sass_binary(
    name = "feature_onboarding_tour_css",
    src = "feature_onboarding_tour.scss",
    # stack = True,
    sourcemap = False,
)

sass_binary(
    name = "multi_select_occurrences_css",
    src = "multi_select_occurrences.scss",
    sourcemap = False,
)

sass_binary(
    name = "right_side_panel_rail_css",
    src = "right_side_panel_rail.scss",
    # stack = True,
    sourcemap = False,
)

sass_binary(
    name = "trace_metadata_dialog_css",
    src = "trace_metadata_dialog.scss",
    # stack = True,
    sourcemap = False,
)

sass_binary(
    name = "trace_viewer_container_css",
    src = "trace_viewer_container.scss",
    sourcemap = False,
)
