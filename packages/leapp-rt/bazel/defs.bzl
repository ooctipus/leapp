# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Helpers for compiling native plugins with their own compiler and STL ABI flags."""

load("@rules_cc//cc:defs.bzl", "cc_binary")

def native_backend_plugin(name, srcs, deps = [], copts = [], **kwargs):
    """Build a shared backend, compiling the adapter with the plugin's flags.

    Args:
        name: Shared-library target name (for example, libleapp_example.so).
        srcs: Plugin implementation sources.
        deps: Additional plugin dependencies, including its model SDK.
        copts: Plugin compiler flags, including any STL ABI definition.
        **kwargs: Additional cc_binary attributes except linkshared.
    """
    cc_binary(
        name = name,
        srcs = srcs + [Label("//:native_backend_adapter")],
        deps = deps + [Label("//:native_backend")],
        copts = ["-std=c++20"] + copts,
        linkshared = True,
        **kwargs
    )

def tensorrt_backend_plugin(name, tensorrt, cuda_runtime, **kwargs):
    """Build the native TensorRT backend against consumer-provided SDK targets.

    Install the result as tensorrt/libleapp_tensorrt_backend.so under the
    LEAPP_NATIVE_BACKENDS directory.

    Args:
        name: Shared-library target name, normally libleapp_tensorrt_backend.so.
        tensorrt: cc_library providing NvInferRuntime.h and libnvinfer.
        cuda_runtime: cc_library providing cuda_runtime_api.h and libcudart.
        **kwargs: Additional native_backend_plugin attributes.
    """
    native_backend_plugin(
        name = name,
        srcs = [Label("//:tensorrt_backend_sources")],
        deps = [tensorrt, cuda_runtime],
        **kwargs
    )
