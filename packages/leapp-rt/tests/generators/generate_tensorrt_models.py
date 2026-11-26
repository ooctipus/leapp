# Copyright 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build TensorRT engines and bundles for engine tests on the target GPU."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from onnx import helper, numpy_helper

from generate_models import generate as generate_onnx, port, save_model


def generate(root, trtexec):
    root = root.resolve()
    source = root / "onnx"
    generate_onnx(source)

    engines = {}
    for name in ["preprocess", "policy", "accumulator", "dynamic"]:
        directory = root / name
        directory.mkdir(parents=True, exist_ok=True)
        engine = directory / ("policy.engine" if name == "policy" else "model.plan")
        command = [
            trtexec,
            f"--onnx={source / name / 'model.onnx'}",
            f"--saveEngine={engine}",
            "--skipInference",
            "--noTF32",
            "--builderOptimizationLevel=0",
            "--profilingVerbosity=none",
        ]
        if name == "dynamic":
            command += [
                "--minShapes=input:1",
                "--optShapes=input:2",
                "--maxShapes=input:4",
            ]
        subprocess.run(command, check=True)
        engines[name] = engine.relative_to(root).as_posix()

    def write(name, original, converted):
        bundle = json.loads((source / f"{original}.yaml").read_text())
        for node, model in bundle["models"].items():
            parameters = model["parameters"]
            if node in converted:
                parameters.update(backend="trt", model_path=engines[node])
            else:
                parameters["model_path"] = "onnx/" + parameters["model_path"]
        (root / f"{name}.yaml").write_text(json.dumps(bundle, indent=2) + "\n")

    # Native-engine cases: a [1, 3] integer shape input selecting between two
    # optimization profiles, and an output whose shape depends on input values.
    shape_inputs = save_model(
        source,
        "shape_inputs",
        [port("data", [-1]), port("grid", [1, 3], "int64")],
        [port("output", [-1, -1, -1])],
        [
            helper.make_node("Reshape", ["grid", "minus_one"], ["target"]),
            helper.make_node("Reshape", ["data", "target"], ["output"]),
        ],
        [numpy_helper.from_array(np.array([-1], dtype=np.int64), "minus_one")],
    )
    nonzero = save_model(
        source,
        "nonzero",
        [port("input", [8])],
        [port("indices", [1, -1], "int64")],
        [helper.make_node("NonZero", ["input"], ["indices"])],
    )
    profiles = [
        ("data:1,grid:1x1x1", "data:32,grid:1x4x8"),
        ("data:17,grid:1x1x17", "data:204,grid:1x12x17"),
    ]
    for name, model, shapes in [
        (
            "shape_inputs",
            shape_inputs,
            [
                flag
                for index, (low, high) in enumerate(profiles)
                for flag in (
                    f"--profile={index}",
                    f"--minShapes={low}",
                    f"--optShapes={high}",
                    f"--maxShapes={high}",
                )
            ],
        ),
        ("nonzero", nonzero, []),
    ]:
        directory = root / name
        directory.mkdir(parents=True, exist_ok=True)
        engine = directory / "model.plan"
        subprocess.run(
            [
                trtexec,
                f"--onnx={source / name / 'model.onnx'}",
                f"--saveEngine={engine}",
                "--skipInference",
                "--noTF32",
                "--builderOptimizationLevel=0",
                "--profilingVerbosity=none",
                *shapes,
            ],
            check=True,
        )
        model["parameters"].update(
            backend="trt", model_path=engine.relative_to(root).as_posix()
        )
        bundle = {
            "models": {name: model},
            "pipeline": {
                "data_flow": {},
                "feedback_flow": {},
                "inputs": {name: [spec["name"] for spec in model["inputs"]]},
                "outputs": {name: [spec["name"] for spec in model["outputs"]]},
                "configs": {},
            },
            "system information": {"leapp config version": "1.3"},
        }
        (root / f"{name}.yaml").write_text(json.dumps(bundle, indent=2) + "\n")

    write("policy", "policy", {"preprocess", "policy"})
    write("mixed", "policy", {"policy"})
    write("feedback", "feedback", {"accumulator"})
    write("dynamic", "dynamic", {"dynamic"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--trtexec", default="trtexec")
    args = parser.parse_args()
    generate(args.output, args.trtexec)
