// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::{DataType, ErrorCode, MetadataValue as Value};
use proto::model_config::{model_instance_group::Kind, DataType as TritonDataType};
use std::fs;
use tempfile::TempDir;

struct Fixture {
    directory: TempDir,
    value: Value,
}

impl Fixture {
    fn new() -> Self {
        let directory = tempfile::tempdir().unwrap();
        fs::write(directory.path().join("model.bin"), b"abc").unwrap();
        let mut value: Value =
            yaml_serde::from_str(include_str!("../../fixtures/pipeline.yaml")).unwrap();
        for model in value["models"].as_mapping_mut().unwrap().values_mut() {
            model["parameters"]["backend"] = yaml("onnx");
        }
        Self { directory, value }
    }

    fn open(&self) -> Bundle {
        let path = self.directory.path().join("pipeline.yaml");
        fs::write(&path, yaml_serde::to_string(&self.value).unwrap()).unwrap();
        Bundle::open(path).unwrap()
    }

    fn convert(&self) -> TritonPipeline {
        convert_bundle(&self.open(), ExecutionDevice::Cpu).unwrap()
    }

    fn unsupported(&self, message: &str) {
        let bundle = self.open();
        let error = convert_bundle(&bundle, ExecutionDevice::Cpu).unwrap_err();
        assert_eq!(error.phase(), "convert");
        assert_eq!(error.code(), ErrorCode::Unsupported);
        assert!(error.to_string().contains(message), "{error}");
        assert_eq!(
            bundle.model_names().len(),
            self.value["models"].as_mapping().unwrap().len()
        );
    }
}

fn yaml(text: &str) -> Value {
    yaml_serde::from_str(text).unwrap()
}

/// Session options on `device` with these node options.
fn session(
    device: ExecutionDevice,
    node_options: HashMap<String, HashMap<String, String>>,
) -> crate::SessionOptions {
    crate::SessionOptions {
        device,
        node_options,
        ..Default::default()
    }
}

/// The TensorRT accelerator's parameters, or `None` without an accelerator.
fn accelerator(pipeline: &TritonPipeline, index: usize) -> Option<HashMap<String, String>> {
    let accelerators = &pipeline.models[index]
        .config
        .optimization
        .as_ref()?
        .execution_accelerators
        .as_ref()?
        .gpu_execution_accelerator;
    assert_eq!(accelerators.len(), 1);
    assert_eq!(accelerators[0].name, "tensorrt");
    Some(accelerators[0].parameters.clone())
}

#[test]
fn onnx_tensorrt_defaults_and_per_node_triton_parameters() {
    let cuda = ExecutionDevice::Cuda { device_id: 0 };
    let map = |entries: &[(&str, &str)]| -> HashMap<String, String> {
        entries
            .iter()
            .map(|&(key, value)| (key.into(), value.into()))
            .collect()
    };
    // Values are Triton's to check, so invalid ones pass through too.
    let tensorrt = map(&[
        ("trt_fp16_enable", "invalid"),
        ("trt_max_workspace_size", "1048576"),
        ("trt_engine_cache_path", "cache/policy"),
        ("trt_profile_min_shapes", "features:1x3"),
        ("trt_profile_opt_shapes", "features:4x3"),
        ("trt_profile_max_shapes", "features:8x3"),
        ("trt_op_types_to_exclude", "Identity"),
        ("unknown_option", ""),
    ]);
    let mut cached = tensorrt.clone();
    cached.insert("trt_engine_cache_enable".into(), "1".into());
    let disabled = map(&[("trt_engine_cache_enable", "False")]);
    // Triton receives `ort.tensorrt.*` without the prefix or translation. The
    // engine cache defaults fill only the keys a node leaves unset.
    for (provider, options, expected) in [
        (Some("tensorrt"), tensorrt, Some(cached)),
        (None, HashMap::new(), None),
        (None, disabled.clone(), Some(disabled)),
        (Some("cuda"), HashMap::new(), None),
    ] {
        let fixture = Fixture::new();
        let bundle = fixture.open();
        let root = fixture.directory.path().join("leapp-cache");
        let mut node: HashMap<_, _> = options
            .iter()
            .map(|(key, value)| (format!("ort.tensorrt.{key}"), value.clone()))
            .collect();
        if let Some(provider) = provider {
            node.insert("execution_provider".into(), provider.into());
        }
        let mut pipeline = convert_bundle(&bundle, cuda).unwrap();
        configure_tensorrt(
            &mut pipeline,
            &bundle,
            &session(cuda, HashMap::from([("a_policy".into(), node)])),
        )
        .unwrap();
        // The other ONNX node has no options, so it gets every default:
        // caching in leapp-cache/<node>/tensorrt, recorded for its model.
        let defaults = accelerator(&pipeline, 0).unwrap();
        assert_eq!(defaults.len(), 2, "{defaults:?}");
        assert_eq!(defaults["trt_engine_cache_enable"], "1");
        let folder = root.join(bundle.model_names()[0]).join("tensorrt");
        assert_eq!(defaults["trt_engine_cache_path"], folder.to_str().unwrap());
        let stamp = fs::read_to_string(folder.join("MODEL.txt")).unwrap();
        assert!(stamp.contains("model.bin"), "{stamp}");
        assert!(fs::read_to_string(root.join("README.txt"))
            .unwrap()
            .contains("safe"));
        // Each node keeps its own folder, even when nodes share an artifact.
        let policy = root.join("a_policy/tensorrt");
        let expected = match provider {
            Some("cuda") => None,
            _ => expected.or(Some(map(&[
                ("trt_engine_cache_enable", "1"),
                ("trt_engine_cache_path", policy.to_str().unwrap()),
            ]))),
        };
        assert_eq!(accelerator(&pipeline, 1), expected);
    }

    // ONNX Runtime names engines without hashing weights. Rewriting the
    // artifact or a file beside it, such as external weights, clears the
    // node's engines, so a re-exported bundle never loads a stale engine.
    let fixture = Fixture::new();
    let bundle = fixture.open();
    let folder = fixture
        .directory
        .path()
        .join("leapp-cache")
        .join(bundle.model_names()[0])
        .join("tensorrt");
    let engine = folder.join("cached.engine");
    let configure = || {
        let mut pipeline = convert_bundle(&bundle, cuda).unwrap();
        configure_tensorrt(&mut pipeline, &bundle, &session(cuda, HashMap::new())).unwrap();
        fs::read_to_string(folder.join("MODEL.txt")).unwrap()
    };
    let first = configure();
    fs::write(&engine, b"engine").unwrap();
    assert_eq!(configure(), first);
    assert!(engine.exists(), "an unchanged model keeps its engines");
    for (file, contents) in [("model.bin.data", &b"weights"[..]), ("model.bin", b"abcd")] {
        fs::write(&engine, b"engine").unwrap();
        fs::write(fixture.directory.path().join(file), contents).unwrap();
        assert_ne!(configure(), first);
        assert!(!engine.exists(), "rewriting {file} keeps a stale engine");
    }

    // CPU execution keeps ONNX Runtime's CPU provider and creates no cache.
    let fixture = Fixture::new();
    let bundle = fixture.open();
    let mut pipeline = convert_bundle(&bundle, ExecutionDevice::Cpu).unwrap();
    configure_tensorrt(
        &mut pipeline,
        &bundle,
        &session(ExecutionDevice::Cpu, HashMap::new()),
    )
    .unwrap();
    assert_eq!(accelerator(&pipeline, 0), None);
    assert!(!fixture.directory.path().join("leapp-cache").exists());

    // A default cache folder that can't be created fails, even as root; a
    // node that sets its own cache path or disables caching still loads.
    fs::write(fixture.directory.path().join("leapp-cache"), b"").unwrap();
    let mut pipeline = convert_bundle(&bundle, cuda).unwrap();
    let error =
        configure_tensorrt(&mut pipeline, &bundle, &session(cuda, HashMap::new())).unwrap_err();
    let message = format!("{error:#}");
    assert!(
        message.contains("create TensorRT engine cache")
            && message.contains("trt_engine_cache_path"),
        "{message}"
    );
    let overrides = HashMap::from([
        (
            "z_observation".into(),
            map(&[("ort.tensorrt.trt_engine_cache_path", "/tmp/elsewhere")]),
        ),
        (
            "a_policy".into(),
            map(&[("ort.tensorrt.trt_engine_cache_enable", "0")]),
        ),
    ]);
    configure_tensorrt(&mut pipeline, &bundle, &session(cuda, overrides)).unwrap();

    // `options` reach every ONNX node under its own keys, and a node that
    // selects the CUDA provider skips inherited TensorRT options.
    let off = ("ort.tensorrt.trt_engine_cache_enable", "0");
    let fp16 = ("ort.tensorrt.precision_mode", "FP16");
    let tensorrt = |entries: &[(&str, &str)]| {
        Some(
            map(entries)
                .into_iter()
                .map(|(key, value)| (key.strip_prefix("ort.tensorrt.").unwrap().to_owned(), value))
                .collect::<HashMap<_, _>>(),
        )
    };
    for (defaults, policy, expected) in [
        (
            &[off, fp16][..],
            &[("ort.tensorrt.precision_mode", "FP32")][..],
            [
                tensorrt(&[off, fp16]),
                tensorrt(&[off, ("ort.tensorrt.precision_mode", "FP32")]),
            ],
        ),
        (
            &[off, fp16],
            &[("execution_provider", "cuda")],
            [tensorrt(&[off, fp16]), None],
        ),
        (
            &[("execution_provider", "cuda")],
            &[("execution_provider", "tensorrt"), off],
            [None, tensorrt(&[off])],
        ),
    ] {
        let mut pipeline = convert_bundle(&bundle, cuda).unwrap();
        let options = crate::SessionOptions {
            options: map(defaults),
            ..session(cuda, HashMap::from([("a_policy".into(), map(policy))]))
        };
        configure_tensorrt(&mut pipeline, &bundle, &options).unwrap();
        assert_eq!(
            [accelerator(&pipeline, 0), accelerator(&pipeline, 1)],
            expected,
            "{defaults:?} {policy:?}"
        );
    }
}

#[test]
fn node_options_reject_invalid_selection_before_loading_sdks() {
    use crate::EngineKind::{Native, Triton};
    let cuda = ExecutionDevice::Cuda { device_id: 0 };
    let trt = ("execution_provider", "tensorrt");
    for (node, engine, device, parameters, expected) in [
        ("missing", Native, cuda, &[trt][..], "unknown node"),
        (
            "a_policy",
            Native,
            ExecutionDevice::Cpu,
            &[trt],
            "require CUDA",
        ),
        (
            "a_policy",
            Native,
            cuda,
            &[("execution_provider", "cpu")],
            "execution_provider must be",
        ),
        (
            "a_policy",
            Native,
            cuda,
            &[("trt_fp16_enable", "1")],
            "unknown ONNX node option",
        ),
        (
            "a_policy",
            Native,
            cuda,
            &[("ort.openvino.device_type", "CPU")],
            "unknown ONNX node option namespace",
        ),
        (
            "a_policy",
            Native,
            cuda,
            &[
                ("execution_provider", "cuda"),
                ("ort.tensorrt.trt_fp16_enable", "1"),
            ],
            "requires the tensorrt execution provider",
        ),
        (
            "a_policy",
            Native,
            cuda,
            &[("ort.cuda.user_compute_stream", "1")],
            "controlled by SessionOptions",
        ),
        (
            "a_policy",
            Native,
            cuda,
            &[trt, ("ort.tensorrt.trt_cuda_graph_enable", "1")],
            "controlled by SessionOptions::cuda_graph_replay",
        ),
        (
            "a_policy",
            Native,
            cuda,
            &[trt, ("ort.tensorrt.trt_engine_cache_path", "a\0b")],
            "must not contain NUL",
        ),
        (
            "a_policy",
            Triton,
            cuda,
            &[("ort.cuda.use_tf32", "1")],
            "requires native execution",
        ),
    ] {
        let fixture = Fixture::new();
        let parameters = parameters
            .iter()
            .map(|&(key, value)| (key.to_owned(), value.to_owned()))
            .collect();
        let error = crate::Session::open(
            &fixture.open(),
            crate::SessionOptions {
                engine,
                device,
                node_options: [(node.into(), parameters)].into(),
                ..Default::default()
            },
        )
        .err()
        .unwrap();
        assert_eq!(error.phase(), "configure");
        assert_eq!(error.code(), ErrorCode::InvalidArgument);
        assert!(error.to_string().contains(expected), "{error}");
    }
    // Replay selections follow the same engine, device and node-name rules.
    for (node, engine, device, expected) in [
        (
            "missing",
            Native,
            cuda,
            "CUDA graph replay for unknown node",
        ),
        (
            "a_policy",
            Native,
            ExecutionDevice::Cpu,
            "requires CUDA execution",
        ),
        ("a_policy", Triton, cuda, "requires native execution"),
    ] {
        let fixture = Fixture::new();
        let error = crate::Session::open(
            &fixture.open(),
            crate::SessionOptions {
                engine,
                device,
                cuda_graph_replay: [node.into()].into(),
                ..Default::default()
            },
        )
        .err()
        .unwrap();
        assert_eq!(error.phase(), "configure");
        assert_eq!(error.code(), ErrorCode::InvalidArgument);
        assert!(error.to_string().contains(expected), "{error}");
    }
    // Default options follow the same engine and device rules under their own
    // context, and a node's own keys need the provider it inherits.
    let fp16 = ("ort.tensorrt.precision_mode", "FP16");
    let cuda_provider = ("execution_provider", "cuda");
    for (engine, device, defaults, policy, expected) in [
        (
            Native,
            cuda,
            &[("trt_fp16_enable", "1")][..],
            &[][..],
            "options: unknown option trt_fp16_enable",
        ),
        (
            Native,
            cuda,
            &[("execution_provider", "cpu")],
            &[],
            "options: execution_provider must be",
        ),
        (
            Native,
            ExecutionDevice::Cpu,
            &[trt],
            &[],
            "options: ONNX options require CUDA",
        ),
        (
            Triton,
            cuda,
            &[("ort.cuda.use_tf32", "1")],
            &[],
            "options: ort.cuda.* requires native execution",
        ),
        (
            Native,
            cuda,
            &[cuda_provider],
            &[fp16],
            "node a_policy: ort.tensorrt.precision_mode requires the tensorrt",
        ),
    ] {
        let fixture = Fixture::new();
        let pairs = |entries: &[(&str, &str)]| -> HashMap<String, String> {
            entries
                .iter()
                .map(|&(key, value)| (key.into(), value.into()))
                .collect()
        };
        let error = crate::Session::open(
            &fixture.open(),
            crate::SessionOptions {
                engine,
                device,
                options: pairs(defaults),
                node_options: [("a_policy".into(), pairs(policy))].into(),
                ..Default::default()
            },
        )
        .err()
        .unwrap();
        assert_eq!(error.phase(), "configure");
        assert_eq!(error.code(), ErrorCode::InvalidArgument);
        assert!(error.to_string().contains(expected), "{error}");
    }
    // Defaults are checked even when no node takes them.
    let mut fixture = Fixture::new();
    for model in fixture.value["models"]
        .as_mapping_mut()
        .unwrap()
        .values_mut()
    {
        model["parameters"]["backend"] = yaml("jit");
    }
    let bundle = fixture.open();
    for (device, defaults, expected) in [
        (
            cuda,
            ("trt_fp16_enable", "1"),
            "options: unknown option trt_fp16_enable",
        ),
        (
            ExecutionDevice::Cpu,
            cuda_provider,
            "options: ONNX options require CUDA",
        ),
    ] {
        let options = crate::SessionOptions {
            device,
            options: [defaults].map(|(k, v)| (k.into(), v.into())).into(),
            ..Default::default()
        };
        let error = crate::Session::open(&bundle, options).err().unwrap();
        assert_eq!(error.phase(), "configure");
        assert!(error.to_string().contains(expected), "{error}");
    }
    // Backends without options or replay reject both.
    let mut fixture = Fixture::new();
    fixture.value["models"]["a_policy"]["parameters"]["backend"] = yaml("jit");
    let bundle = fixture.open();
    for (options, expected) in [
        (
            crate::SessionOptions {
                node_options: [(
                    "a_policy".into(),
                    [trt].map(|(k, v)| (k.into(), v.into())).into(),
                )]
                .into(),
                ..Default::default()
            },
            "jit nodes accept no node options",
        ),
        (
            crate::SessionOptions {
                cuda_graph_replay: ["a_policy".into()].into(),
                ..Default::default()
            },
            "jit nodes do not support CUDA graph replay",
        ),
    ] {
        let options = crate::SessionOptions {
            device: cuda,
            ..options
        };
        let error = crate::Session::open(&bundle, options).err().unwrap();
        assert!(error.to_string().contains(expected), "{error}");
    }
    // Default options a node doesn't take pass the checks: a jit node takes
    // none, and an ONNX node selecting the CUDA provider skips TensorRT ones.
    // These fake bundles can fail only when loading.
    let onnx = Fixture::new();
    for (bundle, defaults, policy) in [
        (bundle, cuda_provider, None),
        (onnx.open(), fp16, Some(cuda_provider)),
    ] {
        let options = crate::SessionOptions {
            device: cuda,
            options: [defaults].map(|(k, v)| (k.into(), v.into())).into(),
            node_options: policy
                .map(|(k, v)| ("a_policy".into(), [(k.into(), v.into())].into()))
                .into_iter()
                .collect(),
            ..Default::default()
        };
        if let Err(error) = crate::Session::open(&bundle, options) {
            assert_ne!(error.phase(), "configure", "{error}");
        }
    }
}

#[test]
fn converts_native_configs_and_preserves_qualified_tensor_names() {
    let f = Fixture::new();
    let p = f.convert();
    assert_eq!(p.models.len(), 2);
    let model = &p.models[0];
    assert_eq!(model.config.name, "leapp_node_0");
    assert_eq!(model.config.backend, "onnxruntime");
    assert_eq!(model.config.default_model_filename, "model.bin");
    assert_eq!(model.model_path, f.directory.path().join("model.bin"));
    assert_eq!(model.version, 1);
    assert_eq!(
        model
            .config
            .version_policy
            .as_ref()
            .unwrap()
            .specific()
            .versions,
        [1]
    );
    assert_eq!(model.config.max_batch_size, 0);
    assert_eq!(
        model.config.instance_group[0].kind.enum_value().unwrap(),
        Kind::KIND_CPU
    );
    assert_eq!(model.config.input[0].name, "joint_pos");
    assert_eq!(model.config.input[0].dims, [3]);
    assert_eq!(
        model.config.input[0].data_type.enum_value().unwrap(),
        TritonDataType::TYPE_FP32
    );
    assert_eq!(p.ensemble.platform, "ensemble");
    assert_eq!(p.ensemble.max_batch_size, 0);
    assert_eq!(p.inputs[0].port.name(), "z_observation/joint_pos");
    assert_eq!(p.inputs[0].tensor_name, "z_observation/joint_pos");
    assert_eq!(
        p.ensemble
            .output
            .iter()
            .map(|b| b.name.as_str())
            .collect::<Vec<_>>(),
        [
            "a_policy/next_state",
            "a_policy/actions",
            "z_observation/features"
        ]
    );
    let steps = &p.ensemble.ensemble_scheduling().step;
    assert_eq!(steps[0].output_map["features"], "z_observation/features");
    assert_eq!(steps[1].input_map["features"], "z_observation/features");
    assert!(steps.iter().all(|step| step.model_version == 1));
}

#[test]
fn conversion_only_uses_the_bundle_snapshot() {
    let f = Fixture::new();
    let bundle = f.open();
    fs::remove_file(bundle.yaml_path()).unwrap();
    fs::remove_file(f.directory.path().join("model.bin")).unwrap();
    assert_eq!(
        convert_bundle(&bundle, ExecutionDevice::Cpu)
            .unwrap()
            .models
            .len(),
        2
    );
}

#[test]
fn resolves_edges_without_reordering_models() {
    let mut f = Fixture::new();
    let models = f.value["models"].as_mapping_mut().unwrap();
    let first = models.shift_remove("z_observation").unwrap();
    models.insert(yaml("z_observation"), first);
    let p = f.convert();
    assert_eq!(p.models[0].config.input[0].name, "features");
    assert_eq!(
        p.ensemble.ensemble_scheduling().step[0].input_map["features"],
        "z_observation/features"
    );
}

#[test]
fn exposes_feedback_and_default_inputs_with_logical_bindings() {
    let mut f = Fixture::new();
    let mut port = f.value["models"]["a_policy"]["inputs"][0].clone();
    port["name"] = yaml("bias");
    f.value["models"]["a_policy"]["inputs"]
        .as_sequence_mut()
        .unwrap()
        .push(port);
    let p = f.convert();
    assert_eq!(
        p.inputs.iter().map(|b| b.port.name()).collect::<Vec<_>>(),
        ["z_observation/joint_pos", "a_policy/state", "a_policy/bias"]
    );
    assert_eq!(p.inputs[1].tensor_name, "a_policy/state");
    assert_eq!(p.inputs[2].tensor_name, "a_policy/bias");
    assert!(p
        .ensemble
        .output
        .iter()
        .any(|p| p.name == "a_policy/next_state"));
}

#[test]
fn duplicate_boundaries_and_edges_share_their_bindings() {
    let mut f = Fixture::new();
    f.value["pipeline"]["inputs"]["z_observation"] = yaml("[joint_pos, joint_pos]");
    f.value["pipeline"]["outputs"]["a_policy"] = yaml("[actions, actions, next_state]");
    f.value["pipeline"]["data_flow"]["z_observation/features"] =
        yaml("[a_policy/features, a_policy/features]");
    f.value["pipeline"]["feedback_flow"]["a_policy/next_state"] =
        yaml("[a_policy/state, a_policy/state]");
    let p = f.convert();
    assert_eq!(p.inputs.len(), 3);
    assert_eq!(p.inputs[0].tensor_name, p.inputs[1].tensor_name);
    assert_eq!(p.ensemble.input.len(), 2);
    assert_eq!(p.ensemble.output.len(), 3);
    assert_eq!(
        p.ensemble
            .output
            .iter()
            .filter(|p| p.name == "a_policy/actions")
            .count(),
        1
    );
}

#[test]
fn requests_terminal_outputs_without_publishing_them() {
    let mut f = Fixture::new();
    f.value["pipeline"]["outputs"]["a_policy"] = yaml("[next_state]");
    f.value["pipeline"]["data_flow"]["a_policy/actions"] = yaml("[]");
    let p = f.convert();
    assert!(!f
        .open()
        .pipeline_outputs()
        .iter()
        .any(|p| p.name() == "a_policy/actions"));
    assert!(p
        .ensemble
        .output
        .iter()
        .any(|p| p.name == "a_policy/actions"));
}

#[test]
fn rejects_cycles_and_competing_producers_only_during_conversion() {
    let mut f = Fixture::new();
    f.value["pipeline"]["inputs"] = yaml("{}");
    f.value["pipeline"]["data_flow"]["a_policy/actions"] = yaml("[z_observation/joint_pos]");
    f.unsupported("cycle");
    let mut f = Fixture::new();
    f.value["pipeline"]["inputs"]["a_policy"] = yaml("[features]");
    f.unsupported("multiple sources");
    let mut f = Fixture::new();
    f.value["pipeline"]["data_flow"]["z_observation/features"] =
        yaml("[a_policy/features, a_policy/state]");
    f.unsupported("multiple sources");
    let mut f = Fixture::new();
    f.value["pipeline"]["data_flow"]["a_policy/actions"] = yaml("[a_policy/features]");
    f.unsupported("multiple sources");
}

#[test]
fn reports_unresolved_public_inputs() {
    let mut f = Fixture::new();
    f.value["pipeline"]["inputs"]["missing"] = yaml("[port]");
    let error = convert_bundle(&f.open(), ExecutionDevice::Cpu).unwrap_err();
    assert_eq!(error.phase(), "convert");
    assert!(error.to_string().contains("missing/port"));
}

#[test]
fn rejects_ambiguous_model_ports() {
    for direction in ["inputs", "outputs"] {
        let mut f = Fixture::new();
        let port = f.value["models"]["a_policy"][direction][0].clone();
        f.value["models"]["a_policy"][direction]
            .as_sequence_mut()
            .unwrap()
            .push(port);
        f.unsupported("duplicate");
    }
}

#[test]
fn keeps_generated_model_paths_separate_from_user_names() {
    let mut f = Fixture::new();
    let model = f.value["models"]["z_observation"].clone();
    f.value["models"] = yaml("{}");
    f.value["models"]["../outside"] = model;
    f.value["pipeline"] =
        yaml("{inputs: {'../outside': [joint_pos]}, outputs: {'../outside': [features]}}");
    let p = f.convert();
    assert_eq!(p.models[0].config.name, "leapp_node_0");
    assert_eq!(p.ensemble.output[0].name, "../outside/features");
}

#[test]
fn distinguishes_input_and_output_tensors_with_the_same_name() {
    let mut f = Fixture::new();
    f.value["models"]["a_policy"]["outputs"][0]["name"] = yaml("state");
    f.value["pipeline"]["outputs"]["a_policy"] = yaml("[state, next_state]");
    let p = f.convert();
    let feedback = p
        .inputs
        .iter()
        .find(|b| b.port.name() == "a_policy/state")
        .unwrap();
    assert_ne!(feedback.tensor_name, "a_policy/state");
    assert_eq!(p.ensemble.output[0].name, "a_policy/state");
    let all_inputs: HashSet<_> = p.ensemble.input.iter().map(|p| &p.name).collect();
    assert!(p
        .ensemble
        .output
        .iter()
        .all(|p| !all_inputs.contains(&p.name)));
    assert_eq!(
        p.ensemble.ensemble_scheduling().step[1].input_map["state"],
        feedback.tensor_name
    );
}

#[test]
fn preserves_dynamic_shapes_and_selects_cuda_without_loading_it() {
    let mut f = Fixture::new();
    for model in f.value["models"].as_mapping_mut().unwrap().values_mut() {
        for direction in ["inputs", "outputs"] {
            for port in model[direction].as_sequence_mut().unwrap() {
                port["shape"] = yaml("[-1, 3]");
            }
        }
    }
    let device = ExecutionDevice::Cuda { device_id: 2 };
    let p = convert_bundle(&f.open(), device).unwrap();
    assert_eq!(p.models[0].config.input[0].dims, [-1, 3]);
    let group = &p.models[0].config.instance_group[0];
    assert_eq!(group.kind.enum_value().unwrap(), Kind::KIND_GPU);
    assert_eq!(group.gpus, [2]);
    assert_eq!(group.count, 1);
    let invalid = ExecutionDevice::Cuda {
        device_id: u32::MAX,
    };
    assert_eq!(
        convert_bundle(&f.open(), invalid).unwrap_err().code(),
        ErrorCode::InvalidArgument
    );
}

#[test]
fn reports_unsupported_shapes_and_empty_graphs() {
    for shape in ["[]", "[0]"] {
        let mut f = Fixture::new();
        for model in f.value["models"].as_mapping_mut().unwrap().values_mut() {
            for direction in ["inputs", "outputs"] {
                for port in model[direction].as_sequence_mut().unwrap() {
                    port["shape"] = yaml(shape);
                }
            }
        }
        f.unsupported("shape");
    }
    // Bundle validation rejects a fixed edge with a negative size, so use an
    // external input to reach Triton's "positive or -1" rule.
    let mut f = Fixture::new();
    f.value["models"]["z_observation"]["inputs"][0]["shape"] = yaml("[-2]");
    f.unsupported("shape");
    let mut f = Fixture::new();
    f.value = yaml("models: {}\npipeline: {inputs: {}, outputs: {}}\nsystem information: {}\n");
    f.unsupported("require a model");
}

#[test]
fn maps_every_bundle_dtype_to_its_native_triton_enum() {
    for (dtype, native) in [
        (DataType::Bool, TritonDataType::TYPE_BOOL),
        (DataType::Uint8, TritonDataType::TYPE_UINT8),
        (DataType::Uint16, TritonDataType::TYPE_UINT16),
        (DataType::Uint32, TritonDataType::TYPE_UINT32),
        (DataType::Uint64, TritonDataType::TYPE_UINT64),
        (DataType::Int8, TritonDataType::TYPE_INT8),
        (DataType::Int16, TritonDataType::TYPE_INT16),
        (DataType::Int32, TritonDataType::TYPE_INT32),
        (DataType::Int64, TritonDataType::TYPE_INT64),
        (DataType::Float16, TritonDataType::TYPE_FP16),
        (DataType::Float32, TritonDataType::TYPE_FP32),
        (DataType::Float64, TritonDataType::TYPE_FP64),
        (DataType::Bfloat16, TritonDataType::TYPE_BF16),
    ] {
        let port = PortSpec {
            name: "p".into(),
            dtype,
            shape: vec![3],
            tensor_type: "tensor".into(),
            metadata: Default::default(),
        };
        assert_eq!(
            config::input(&port, "node/p")
                .data_type
                .enum_value()
                .unwrap(),
            native
        );
        assert_eq!(
            config::output(&port, "node/p")
                .data_type
                .enum_value()
                .unwrap(),
            native
        );
    }
}

#[test]
fn forward_fanout_keeps_one_producer_tensor() {
    let mut f = Fixture::new();
    let mut input = f.value["models"]["a_policy"]["inputs"][0].clone();
    input["name"] = yaml("extra");
    f.value["models"]["a_policy"]["inputs"]
        .as_sequence_mut()
        .unwrap()
        .push(input);
    f.value["pipeline"]["data_flow"]["z_observation/features"] =
        yaml("[a_policy/features, a_policy/extra]");
    let p = f.convert();
    let step = &p.ensemble.ensemble_scheduling().step[1];
    assert_eq!(step.input_map["features"], step.input_map["extra"]);
    assert_eq!(p.inputs.len(), 2);
}

#[test]
fn qualified_names_cannot_alias_different_outputs() {
    let mut f = Fixture::new();
    let mut other = f.value["models"]["z_observation"].clone();
    other["outputs"][0]["name"] = yaml("port");
    f.value["models"] = yaml("{}");
    f.value["models"]["node/part"] = other.clone();
    other["outputs"][0]["name"] = yaml("part/port");
    f.value["models"]["node"] = other;
    f.value["pipeline"] = yaml("{inputs: {}, outputs: {'node/part': [port], node: ['part/port']}}");
    f.unsupported("ambiguous qualified output name");
}

#[test]
fn rejects_nul_tensor_names_and_models_without_outputs() {
    let mut f = Fixture::new();
    f.value["models"]["z_observation"]["inputs"][0]["name"] = Value::String("input\0name".into());
    f.value["pipeline"]["inputs"]["z_observation"] =
        Value::Sequence(vec![Value::String("input\0name".into())]);
    f.unsupported("invalid Triton tensor name");
    let mut f = Fixture::new();
    let mut model = f.value["models"]["z_observation"].clone();
    model["outputs"] = yaml("[]");
    f.value["models"]["side_effect"] = model;
    f.unsupported("requires an output");
}

#[test]
fn qualified_names_cannot_alias_different_inputs() {
    let mut f = Fixture::new();
    let mut other = f.value["models"]["z_observation"].clone();
    other["inputs"][0]["name"] = yaml("port");
    f.value["models"] = yaml("{}");
    f.value["models"]["node/part"] = other.clone();
    other["inputs"][0]["name"] = yaml("part/port");
    f.value["models"]["node"] = other;
    f.value["pipeline"] =
        yaml("{inputs: {}, outputs: {'node/part': [features], node: [features]}}");
    f.unsupported("ambiguous qualified input name");
}

#[cfg(unix)]
#[test]
fn repository_serializes_configs_and_links_original_artifact_directories() {
    use super::repository::ModelRepository;

    let f = Fixture::new();
    let pipeline = f.convert();
    let weights = f.directory.path().join("weights");
    fs::create_dir(&weights).unwrap();
    fs::write(weights.join("parameters.bin"), b"external weights").unwrap();
    let repository = ModelRepository::create(&pipeline).unwrap();
    let root = repository.path().to_owned();
    for model in &pipeline.models {
        let directory = root.join(&model.config.name);
        let version = directory.join(model.version.to_string());
        assert!(fs::symlink_metadata(&version)
            .unwrap()
            .file_type()
            .is_symlink());
        assert_eq!(fs::read_link(&version).unwrap(), f.directory.path());
        assert_eq!(
            fs::read(version.join(&model.config.default_model_filename)).unwrap(),
            b"abc"
        );
        assert_eq!(
            fs::read(version.join("weights/parameters.bin")).unwrap(),
            b"external weights"
        );
        let text = fs::read_to_string(directory.join("config.pbtxt")).unwrap();
        let decoded: ModelConfig = protobuf::text_format::parse_from_str(&text).unwrap();
        assert_eq!(decoded, model.config);
    }
    let ensemble = root.join(&pipeline.ensemble.name);
    let text = fs::read_to_string(ensemble.join("config.pbtxt")).unwrap();
    let decoded: ModelConfig = protobuf::text_format::parse_from_str(&text).unwrap();
    assert_eq!(decoded, pipeline.ensemble);
    assert!(ensemble.join("1").is_dir());
    assert!(!fs::symlink_metadata(ensemble.join("1"))
        .unwrap()
        .file_type()
        .is_symlink());
    assert_eq!(fs::read_dir(ensemble.join("1")).unwrap().count(), 0);
    assert!(!f.directory.path().join("config.pbtxt").exists());
    drop(repository);
    assert!(!root.exists());
    assert_eq!(
        fs::read(f.directory.path().join("model.bin")).unwrap(),
        b"abc"
    );
    assert_eq!(
        fs::read(weights.join("parameters.bin")).unwrap(),
        b"external weights"
    );
}

#[cfg(unix)]
#[test]
fn repositories_are_independent_and_use_the_selected_model_version() {
    use super::repository::ModelRepository;

    let f = Fixture::new();
    let mut pipeline = f.convert();
    pipeline.models[0].version = 7;
    pipeline.models[0]
        .config
        .version_policy
        .as_mut()
        .unwrap()
        .mut_specific()
        .versions = vec![7];
    pipeline.ensemble.mut_ensemble_scheduling().step[0].model_version = 7;
    let first = ModelRepository::create(&pipeline).unwrap();
    let second = ModelRepository::create(&pipeline).unwrap();
    assert_ne!(first.path(), second.path());
    let model = first.path().join(&pipeline.models[0].config.name);
    assert!(model.join("7").is_dir());
    assert!(!model.join("1").exists());
    drop(first);
    assert!(second
        .path()
        .join(&pipeline.ensemble.name)
        .join("config.pbtxt")
        .is_file());
}

#[cfg(unix)]
#[test]
fn repository_errors_identify_the_phase_and_reject_escaping_names() {
    use super::repository::ModelRepository;

    let f = Fixture::new();
    for name in [
        "",
        ".",
        "..",
        "../outside",
        "nested/model",
        "model/",
        "/absolute",
    ] {
        let mut pipeline = f.convert();
        pipeline.models[0].config.name = name.into();
        let error = ModelRepository::create(&pipeline).unwrap_err();
        assert_eq!(error.phase(), "repository");
        assert_eq!(error.code(), ErrorCode::InvalidArgument);
        assert!(error
            .to_string()
            .contains("invalid Triton model directory name"));
    }
    let mut pipeline = f.convert();
    pipeline.models[1].config.name = pipeline.models[0].config.name.clone();
    let error = ModelRepository::create(&pipeline).unwrap_err();
    assert_eq!(error.phase(), "repository");
    assert_eq!(error.code(), ErrorCode::Io);
    assert!(error.to_string().contains("create model directory"));
    for version in [0, -1] {
        pipeline.models[0].version = version;
        let error = ModelRepository::create(&pipeline).unwrap_err();
        assert_eq!(error.code(), ErrorCode::InvalidArgument);
        assert!(error.to_string().contains("invalid Triton model version"));
    }
}

#[test]
fn converts_pt2_and_alias_with_onnx_in_one_ensemble() {
    for backend in ["pt2", "exported-program"] {
        let mut f = Fixture::new();
        f.value["models"]["a_policy"]["parameters"]["backend"] = yaml(backend);
        let p = f.convert();
        let backends: Vec<_> = p.models.iter().map(|m| m.config.backend.as_str()).collect();
        assert!(backends.contains(&"leapp_pt2"));
        assert!(backends.contains(&"onnxruntime"));
        assert_eq!(p.ensemble.ensemble_scheduling().step.len(), 2);
    }
}

#[test]
fn converts_tensorrt_aliases_with_gpu_placement() {
    for backend in ["trt", "tensorrt"] {
        let mut f = Fixture::new();
        let parameters = &mut f.value["models"]["a_policy"]["parameters"];
        parameters["backend"] = yaml(backend);
        parameters["model_path"] = yaml("policy.engine");
        fs::copy(
            f.directory.path().join("model.bin"),
            f.directory.path().join("policy.engine"),
        )
        .unwrap();
        f.unsupported("TensorRT requires CUDA execution");
        let device = ExecutionDevice::Cuda { device_id: 2 };
        let p = convert_bundle(&f.open(), device).unwrap();
        let config = &p
            .models
            .iter()
            .find(|m| m.config.backend == "tensorrt")
            .unwrap()
            .config;
        assert_eq!(config.platform, "tensorrt_plan");
        assert_eq!(config.default_model_filename, "policy.engine");
        assert_eq!(config.max_batch_size, 0);
        assert_eq!(
            config.instance_group[0].kind.enum_value().unwrap(),
            Kind::KIND_GPU
        );
        assert_eq!(config.instance_group[0].gpus, [2]);
        assert!(config.instance_group[0].profile.is_empty());
        assert!(p.models.iter().any(|m| m.config.backend == "onnxruntime"));
        assert_eq!(p.ensemble.ensemble_scheduling().step.len(), 2);
    }
}

#[test]
fn torchscript_ports_use_ordinals_without_changing_public_or_feedback_names() {
    for backend in ["jit", "jit-script", "jit-trace"] {
        for device in [ExecutionDevice::Cpu, ExecutionDevice::Cuda { device_id: 2 }] {
            let mut f = Fixture::new();
            f.value["models"]["a_policy"]["parameters"]["backend"] = yaml(backend);
            let p = convert_bundle(&f.open(), device).unwrap();
            let config = &p.models[1].config;
            assert_eq!(config.backend, "leapp_torchscript");
            assert!(config.platform.is_empty());
            assert_eq!(config.default_model_filename, "model.bin");
            assert_eq!(config.max_batch_size, 0);
            assert_eq!(
                config
                    .input
                    .iter()
                    .map(|p| p.name.as_str())
                    .collect::<Vec<_>>(),
                ["INPUT__0", "INPUT__1"]
            );
            assert_eq!(
                config
                    .output
                    .iter()
                    .map(|p| p.name.as_str())
                    .collect::<Vec<_>>(),
                ["OUTPUT__0", "OUTPUT__1"]
            );
            assert!(config.parameters.is_empty());
            assert!(config.model_operations.is_none());
            let step = &p.ensemble.ensemble_scheduling().step[1];
            assert_eq!(step.input_map["INPUT__0"], "z_observation/features");
            assert_eq!(
                step.input_map["INPUT__1"],
                p.inputs
                    .iter()
                    .find(|b| b.port.name() == "a_policy/state")
                    .unwrap()
                    .tensor_name
            );
            assert_eq!(step.output_map["OUTPUT__0"], "a_policy/actions");
            assert_eq!(step.output_map["OUTPUT__1"], "a_policy/next_state");
            assert_eq!(p.ensemble.output[0].name, "a_policy/next_state");
            assert_eq!(
                p.ensemble.ensemble_scheduling().step[0].output_map["features"],
                "z_observation/features"
            );
            match device {
                ExecutionDevice::Cpu => assert_eq!(
                    config.instance_group[0].kind.enum_value().unwrap(),
                    Kind::KIND_CPU
                ),
                ExecutionDevice::Cuda { .. } => assert_eq!(config.instance_group[0].gpus, [2]),
            }
        }
    }
}

#[test]
fn configures_installed_warp_adapters_only_for_used_backends() {
    let mut f = Fixture::new();
    f.value["models"]["a_policy"]["parameters"]["backend"] = yaml("pt2");
    let backends = tempfile::tempdir().unwrap();
    let mut pipeline = f.convert();
    configure_plugins(&mut pipeline, backends.path()).unwrap();
    assert!(pipeline.models[0].config.model_operations.is_none());
    assert!(!pipeline.models[1]
        .config
        .parameters
        .contains_key("custom_op_library"));
    for (backend, name) in [
        ("onnxruntime", "libleapp_wrp_onnx_custom_op.so"),
        ("leapp_pt2", "libleapp_wrp_torch_custom_op.so"),
    ] {
        fs::create_dir(backends.path().join(backend)).unwrap();
        fs::write(backends.path().join(backend).join(name), b"library").unwrap();
    }
    configure_plugins(&mut pipeline, backends.path()).unwrap();
    assert_eq!(
        pipeline.models[0]
            .config
            .model_operations
            .as_ref()
            .unwrap()
            .op_library_filename,
        [backends
            .path()
            .join("onnxruntime/libleapp_wrp_onnx_custom_op.so")
            .canonicalize()
            .unwrap()
            .to_str()
            .unwrap()]
    );
    assert_eq!(
        pipeline.models[1].config.parameters["custom_op_library"].string_value,
        backends
            .path()
            .join("leapp_pt2/libleapp_wrp_torch_custom_op.so")
            .canonicalize()
            .unwrap()
            .to_str()
            .unwrap()
    );
}

#[test]
fn rejects_broken_warp_installations_but_ignores_unused_backends() {
    let f = Fixture::new();
    let backends = tempfile::tempdir().unwrap();
    let pt2 = backends
        .path()
        .join("leapp_pt2/libleapp_wrp_torch_custom_op.so");
    fs::create_dir_all(&pt2).unwrap();
    configure_plugins(&mut f.convert(), backends.path()).unwrap();
    let onnx = backends
        .path()
        .join("onnxruntime/libleapp_wrp_onnx_custom_op.so");
    fs::create_dir_all(&onnx).unwrap();
    let error = configure_plugins(&mut f.convert(), backends.path()).unwrap_err();
    assert!(error.to_string().contains("not a file"), "{error}");
    fs::remove_dir(&onnx).unwrap();
    std::os::unix::fs::symlink("missing.so", &onnx).unwrap();
    let error = configure_plugins(&mut f.convert(), backends.path()).unwrap_err();
    assert!(
        error.to_string().contains("resolve Warp adapter"),
        "{error}"
    );
}
