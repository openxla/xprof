load("//defs:defs.bzl", "sass_binary", "xprof_ng_module")

package(default_visibility = [
    "@org_xprof//frontend:__subpackages__",
    "@org_xprof//labs:__subpackages__",
])

xprof_ng_module(
    name = "searchable_dropdown",
    srcs = [
        "searchable_dropdown.ts",
    ],
    assets = [
        ":searchable_dropdown_css",
        "searchable_dropdown.ng.html",
    ],
    deps = [
        "//:node_modules/@angular/core",
        "@org_xprof//frontend/app/common/angular:angular_material_core",
        "@org_xprof//frontend/app/common/angular:angular_material_form_field",
        "@org_xprof//frontend/app/common/angular:angular_material_icon",
        "@org_xprof//frontend/app/common/angular:angular_material_select",
        "@org_xprof//frontend/app/common/angular:angular_material_tooltip",
    ],
)

sass_binary(
    name = "searchable_dropdown_css",
    src = "searchable_dropdown.scss",
    # stack = True,
    sourcemap = False,
)
