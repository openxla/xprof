load("//defs:defs.bzl", "sass_binary", "xprof_ng_module")

package(default_visibility = ["//frontend:internal"])

licenses(["notice"])

xprof_ng_module(
    name = "value_chip",
    srcs = [
        "index.ts",
        "value_chip.ts",
    ],
    assets = [
        ":value_chip_css",
    ],
    deps = [
        "//:node_modules/@angular/core",
        "@org_xprof//frontend/app/common/angular:angular_material_icon",
    ],
)

sass_binary(
    name = "value_chip_css",
    src = "value_chip.scss",
    # stack = True,
    sourcemap = False,
)
