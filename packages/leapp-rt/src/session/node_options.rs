// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-node session options, checked before any model loads.
//!
//! `SessionOptions::node_options` maps bundle node names to string options that
//! only that node's backend interprets, so session options never name a backend.
//! Keys are `name` or `namespace.name`: bare keys are settings the backend
//! interprets, and namespaces group options for its SDK. `SessionOptions::options`
//! holds defaults for every node: each node takes the keys its backend defines,
//! as the backend's registration decides, under its own entry. This module checks
//! node names, and the selected engine checks the defaults and each node's
//! options with the node's backend. Only ONNX accepts options so far; its schema
//! lives in the ONNX backend. Rust backends receive their node's validated
//! options when loading, and C++ plugins receive them in `LoadContext::options`.
//!
//! `SessionOptions::cuda_graph_replay` is typed instead because replay changes
//! the session contract for any backend: the engine requires fixed bindings and
//! caller-owned outputs for those nodes. Each backend's registration states
//! whether it can replay, and loading passes the selection to the backend.

use crate::{bundle::schema::NodeSpec, Bundle, SessionOptions};
use anyhow::{Context, Result};

pub(crate) fn validate(bundle: &Bundle, options: &SessionOptions) -> Result<()> {
    let model = |node: &str, option: &str| -> Result<&NodeSpec> {
        bundle
            .0
            .description
            .models
            .get(node)
            .with_context(|| format!("{option} for unknown node {node}"))
    };
    crate::engines::validate_default_options(options).context("options")?;
    for node in options.node_options.keys() {
        model(node, "node options")?;
    }
    for (node, spec) in &bundle.0.description.models {
        // A node without options uses its backend's defaults.
        let parameters = crate::engines::node_options(spec, options, node);
        if !parameters.is_empty() {
            crate::engines::validate_node_options(spec, options, &parameters)
                .with_context(|| format!("node {node}"))?;
        }
    }
    for node in &options.cuda_graph_replay {
        crate::engines::validate_replay(model(node, "CUDA graph replay")?, options)
            .with_context(|| format!("node {node}"))?;
    }
    Ok(())
}
