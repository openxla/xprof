load("//defs:defs.bzl", "xprof_ng_module")

xprof_ng_module(
    name = "execution_preview",
    srcs = ["execution_preview.component.ts"],
    assets = [
        "execution_preview.component.css",
        "execution_preview.component.html",
    ],
    visibility = ["@org_xprof//frontend/app/components/kernel_analysis:__pkg__"],
    deps = [
        "//:node_modules/@angular/common",
        "//:node_modules/@angular/core",
        "//:node_modules/safevalues",
        "@org_xprof//frontend/app/common/angular:angular_material_button",
        "@org_xprof//frontend/app/common/angular:angular_material_form_field",
        "@org_xprof//frontend/app/common/angular:angular_material_icon",
        "@org_xprof//frontend/app/common/angular:angular_material_input",
        "@org_xprof//frontend/app/common/angular:angular_material_select",
        "@org_xprof//frontend/app/common/utils",
        "@org_xprof//frontend/app/components/kernel_analysis/data",
    ],
)
