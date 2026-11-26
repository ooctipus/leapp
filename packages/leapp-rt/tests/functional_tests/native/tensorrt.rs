// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native TensorRT engine nodes. These need the plugin under
//! LEAPP_NATIVE_BACKENDS and engines from generate_tensorrt_models.py built on
//! this GPU. The Triton engine runs the same fixtures in session/tensorrt.rs.

use super::*;

const CUDA: MemoryLocation = MemoryLocation::Cuda { device_id: 0 };

fn tensorrt_root() -> PathBuf {
    std::env::var_os("LEAPP_TENSORRT_FIXTURES")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/tensorrt-fixtures")
        })
}

/// Bundle JSON with absolute engine paths, for editing in a temporary directory.
fn tensorrt_fixture(name: &str) -> Value {
    let root = tensorrt_root();
    let mut data: Value =
        serde_json::from_slice(&fs::read(root.join(format!("{name}.yaml"))).unwrap()).unwrap();
    for model in data["models"].as_object_mut().unwrap().values_mut() {
        model["parameters"]["model_path"] =
            json!(root.join(model["parameters"]["model_path"].as_str().unwrap()));
    }
    data
}

fn tensorrt_options() -> SessionOptions {
    SessionOptions {
        engine: crate::EngineKind::Native,
        device: ExecutionDevice::Cuda { device_id: 0 },
        ..Default::default()
    }
}

#[test]
#[ignore = "requires the native TensorRT backend, GPU, and generated engines"]
fn tensorrt_engines_run_prepared_peers_and_streams() {
    let directory = tempfile::tempdir().unwrap();
    let bundle = write_bundle(&tensorrt_fixture("policy"), directory.path());
    let owner = crate::engines::memory::cuda::HandoffStream::new(0).unwrap();
    let stream = unsafe { crate::CudaStream::from_raw(owner.address() as *mut _) };
    // Fixed shapes take the prepared path, binding CUDA inputs directly. Peers
    // own execution contexts; either a caller-owned or an internal stream runs them.
    for streams in [vec![], vec![(0, stream)]] {
        let mut options = tensorrt_options();
        options.cuda_streams = streams.into_iter().collect();
        let mut session = Session::open(&bundle, options).unwrap();
        let mut peer = session.new_session().unwrap();
        let observation = placed(&[1f32, 2., 3., 4.], &[4], CUDA).unwrap();
        let bias = placed(&[10f32, 20., 30., 40.], &[4], CUDA).unwrap();
        let inputs = HashMap::from([
            ("preprocess/observation", observation.view()),
            ("policy/bias", bias.view()),
        ]);
        let expected = [14f32, 29., 46., 65.];
        // Alternating caller-owned destinations are bound per call, not prepared.
        let targets = [(); 2].map(|_| placed(&[0f32; 4], &[4], CUDA).unwrap());
        for target in &targets {
            for session in [&mut session, &mut peer] {
                let result = session.run(&inputs).unwrap();
                assert_eq!(
                    result
                        .get("policy/action")
                        .unwrap()
                        .to_cpu_vec::<f32>()
                        .unwrap(),
                    expected
                );
                let descriptor = *target.view().descriptor();
                session
                    .run_into(
                        &inputs,
                        &mut HashMap::from([(
                            "policy/action",
                            // SAFETY: this exclusive target is disjoint and alive through execution.
                            unsafe { OutputBuffer::new(&descriptor).unwrap() },
                        )]),
                    )
                    .unwrap();
                assert_eq!(target.to_cpu_vec::<f32>().unwrap(), expected);
            }
        }
    }
}

#[test]
#[ignore = "requires the native TensorRT backend, GPU, and generated engines"]
fn tensorrt_shape_inputs_select_optimization_profiles() {
    let bundle = Bundle::open(tensorrt_root().join("shape_inputs.yaml")).unwrap();
    let mut session = Session::open(&bundle, tensorrt_options()).unwrap();
    // Profile 0 accepts grids up to [1, 4, 8]; profile 1 needs a width of 17.
    let run = |session: &mut Session, grid: [i64; 3]| {
        let count = grid.iter().product::<i64>();
        let data: Vec<f32> = (0..count).map(|value| value as f32 + 0.5).collect();
        let data_tensor = placed(&data, &[count], CUDA).unwrap();
        let grid_tensor = placed(&grid, &[1, 3], CUDA).unwrap();
        session
            .run(&HashMap::from([
                ("shape_inputs/data", data_tensor.view()),
                ("shape_inputs/grid", grid_tensor.view()),
            ]))
            .map(|result| {
                let output = result.get("shape_inputs/output").unwrap();
                assert_eq!(output.shape(), grid);
                assert_eq!(output.to_cpu_vec::<f32>().unwrap(), data);
            })
    };
    for grid in [[1, 2, 6], [1, 2, 17], [1, 3, 4], [1, 12, 17], [1, 4, 8]] {
        run(&mut session, grid).unwrap();
    }
    let error = run(&mut session, [1, 13, 13]).err().unwrap();
    assert_eq!(error.code(), ErrorCode::InvalidArgument);
    assert!(
        error.to_string().contains("optimization profile"),
        "{error}"
    );
    let mut fresh = Session::open(&bundle, tensorrt_options()).unwrap();
    run(&mut fresh, [1, 2, 6]).unwrap();
}

#[test]
#[ignore = "requires the native TensorRT backend, GPU, and generated engines"]
fn tensorrt_data_dependent_outputs_are_sized_after_execution() {
    let bundle = Bundle::open(tensorrt_root().join("nonzero.yaml")).unwrap();
    let mut session = Session::open(&bundle, tensorrt_options()).unwrap();
    for input in [
        [0f32, 3., 0., 5., 0., 0., 7., 0.],
        [0.; 8],
        [1.; 8],
        [0., 0., 0., 0., 0., 0., 0., 2.],
    ] {
        let tensor = placed(&input, &[8], CUDA).unwrap();
        let result = session
            .run(&HashMap::from([("nonzero/input", tensor.view())]))
            .unwrap();
        let indices = result.get("nonzero/indices").unwrap();
        let expected: Vec<i64> = (0..8)
            .filter(|&i| input[i] != 0.)
            .map(|i| i as i64)
            .collect();
        assert_eq!(indices.shape(), [1, expected.len() as i64]);
        assert_eq!(indices.to_cpu_vec::<i64>().unwrap(), expected);
    }
}

#[test]
#[ignore = "requires the native TensorRT backend, GPU, and generated engines"]
fn tensorrt_engines_must_match_declared_ports() {
    let directory = tempfile::tempdir().unwrap();
    let mut renamed = tensorrt_fixture("policy");
    renamed["models"]["preprocess"]["inputs"][0]["name"] = json!("renamed");
    renamed["pipeline"]["inputs"]["preprocess"] = json!(["renamed"]);
    let mut retyped = tensorrt_fixture("policy");
    for input in retyped["models"]["policy"]["inputs"]
        .as_array_mut()
        .unwrap()
    {
        if input["name"] == "bias" {
            input["dtype"] = json!("float16");
        }
    }
    let mut corrupt = tensorrt_fixture("policy");
    let engine = directory.path().join("corrupt.plan");
    fs::write(&engine, b"not a TensorRT engine").unwrap();
    corrupt["models"]["policy"]["parameters"]["model_path"] = json!(engine);
    for (data, code, message) in [
        (renamed, ErrorCode::InvalidArgument, "has no input"),
        (retyped, ErrorCode::InvalidArgument, "dtype"),
        (
            corrupt,
            ErrorCode::InvalidArgument,
            "deserialize TensorRT engine",
        ),
    ] {
        let bundle = write_bundle(&data, directory.path());
        let error = Session::open(&bundle, tensorrt_options()).err().unwrap();
        assert_eq!(error.phase(), "load", "{error}");
        assert_eq!(error.code(), code, "{error}");
        assert!(error.to_string().contains(message), "{error}");
    }
}
