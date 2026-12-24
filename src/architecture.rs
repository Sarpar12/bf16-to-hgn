use std::collections::BTreeMap;
use std::fs;
use std::io::ErrorKind;
use std::path::PathBuf;

use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;

use crate::codec::Encoding;
use crate::hf::{Dtype, TensorInfo};
use crate::manifest::{Options, OutputProfile};
use crate::source::{SourceKind, TensorSource};
use crate::{ContainerPlan, ConversionPlan, Origin, Rotation, TensorPlan};

// hgn-spec 1.1.0, 79e75fd4ae7642478823525b0a3212951f584af5:
// TENSORS.md and GGUF-IMPORT.md (the latter supplies ordering, not HF transforms).
//
// Two size contracts share the same hybrid MoE+PLE+QSA+GDN layout:
// Flash-Next (`qwen4_exp`) and Qwen4-35B-A3B (`qwen4_moe`).

const STREAMS: u64 = 4;
const VOCAB: u64 = 248320;
const NGRAM_PARTS: u64 = 128;
const VISION_BLOCKS: u64 = 27;
const VISION_WIDTH: u64 = 1152;
const VISION_INTERMEDIATE: u64 = 4304;
const VISION_MERGED: u64 = 4608;
const HEAD_DIM: u64 = 256;
const LINEAR_DIM: u64 = 128;
const LINEAR_KEY_HEADS: u64 = 16;
const INDEXER_QK_OUT: u64 = 640;
const VISION_COUNT: usize = 333;

// Flash-Next inventory locks (regression tests).
const FLASH_SOURCE_COUNT: usize = 1658;
const FLASH_MAIN_SOURCE_COUNT: usize = 1197;
const FLASH_MAIN_COUNT: usize = 2015;
// Qwen4-35B-A3B source inventory (HF index).
const A3B_SOURCE_COUNT: usize = 1466;

const HF_LANGUAGE_PREFIX: &str = "model.language_model.";
const HF_NGRAM_PREFIX: &str =
    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_";

const REQUIRED_ASSETS: &[&str] = &[
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "merges.txt",
    "generation_config.json",
];
const OPTIONAL_ASSETS: &[&str] = &[
    "vocab.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
];

const BOOL_CONFIG: &[(&str, bool)] = &[
    ("/language_model_only", false),
    ("/tie_word_embeddings", false),
    ("/text_config/attention_bias", false),
    ("/text_config/mtp/hybrid", true),
    ("/text_config/mtp_use_dedicated_embeddings", false),
    ("/text_config/output_router_logits", false),
    ("/text_config/rope_parameters/mrope_interleaved", true),
    ("/text_config/tie_word_embeddings", false),
    ("/text_config/use_cache", true),
];
const FLOAT_CONFIG: &[(&str, f64)] = &[
    ("/text_config/attention_dropout", 0.0),
    ("/text_config/initializer_range", 0.02),
    ("/text_config/partial_rotary_factor", 0.25),
    ("/text_config/rms_norm_eps", 1e-6),
    ("/text_config/rope_parameters/partial_rotary_factor", 0.25),
    ("/text_config/router_aux_loss_coef", 0.001),
    ("/vision_config/initializer_range", 0.02),
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum ModelFamily {
    FlashNext,
    Qwen4A3b,
}

#[derive(Clone, Copy)]
struct SizeSpec {
    family: ModelFamily,
    layers: u64,
    hidden: u64,
    hc_rank: u64,
    experts: u64,
    expert_width: u64,
    ngram_rows: u64,
    ngram_width: u64,
    num_attention_heads: u64,
    num_key_value_heads: u64,
    linear_value_heads: u64,
    make_ngram_divisible_by: u64,
    max_position_embeddings: u64,
    ngram_vocab_size_base: u64,
    num_experts_per_tok: u64,
}

impl SizeSpec {
    const fn flash_next() -> Self {
        Self {
            family: ModelFamily::FlashNext,
            layers: 48,
            hidden: 2560,
            hc_rank: 320,
            experts: 512,
            expert_width: 640,
            ngram_rows: 2500012,
            ngram_width: 160,
            num_attention_heads: 24,
            num_key_value_heads: 2,
            linear_value_heads: 48,
            make_ngram_divisible_by: 128,
            max_position_embeddings: 262144,
            ngram_vocab_size_base: 20_000_000,
            num_experts_per_tok: 10,
        }
    }

    const fn qwen4_a3b() -> Self {
        Self {
            family: ModelFamily::Qwen4A3b,
            layers: 40,
            hidden: 2048,
            hc_rank: 256,
            experts: 256,
            expert_width: 512,
            ngram_rows: 1_250_028,
            ngram_width: 128,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            linear_value_heads: 32,
            make_ngram_divisible_by: 512,
            max_position_embeddings: 1_048_576,
            ngram_vocab_size_base: 10_000_000,
            num_experts_per_tok: 8,
        }
    }

    fn hc_width(self) -> u64 {
        STREAMS * self.hidden
    }
    fn q_out(self) -> u64 {
        2 * self.num_attention_heads * HEAD_DIM
    }
    fn kv_out(self) -> u64 {
        self.num_key_value_heads * HEAD_DIM
    }
    fn o_in(self) -> u64 {
        self.num_attention_heads * HEAD_DIM
    }
    fn linear_qkv(self) -> u64 {
        (2 * LINEAR_KEY_HEADS + self.linear_value_heads) * LINEAR_DIM
    }
    fn linear_z(self) -> u64 {
        self.linear_value_heads * LINEAR_DIM
    }

    fn architecture_name(self) -> &'static str {
        match self.family {
            ModelFamily::FlashNext => "qwen4_exp",
            ModelFamily::Qwen4A3b => "qwen4_moe",
        }
    }

    fn main_identity(self, profile: OutputProfile) -> Result<&'static str> {
        Ok(match (self.family, profile) {
            (ModelFamily::FlashNext, OutputProfile::V2) => "qwen3.8-flash-next-v2",
            (ModelFamily::FlashNext, OutputProfile::Ht43) => "qwen3.8-flash-next-ht43",
            (ModelFamily::FlashNext, OutputProfile::Ht4) => "qwen3.8-flash-next-ht4",
            (ModelFamily::FlashNext, OutputProfile::Ht32) => "qwen3.8-flash-next-ht32",
            (ModelFamily::Qwen4A3b, OutputProfile::V2) => "qwen4-35b-a3b-v2",
            (ModelFamily::Qwen4A3b, OutputProfile::Ht43) => "qwen4-35b-a3b-ht43",
            (ModelFamily::Qwen4A3b, OutputProfile::Ht4) => "qwen4-35b-a3b-ht4",
            (ModelFamily::Qwen4A3b, OutputProfile::Ht32) => "qwen4-35b-a3b-ht32",
            (ModelFamily::Qwen4A3b, OutputProfile::Ht5) => "qwen4-35b-a3b-ht5",
            (ModelFamily::FlashNext, OutputProfile::Ht5) => {
                bail!("HT5 is only supported for Qwen4-35B-A3B")
            }
        })
    }

    fn ngram_identity(self, profile: OutputProfile) -> &'static str {
        match (self.family, profile) {
            (ModelFamily::FlashNext, _) => "qwen3.8-flash-next-ngram",
            (ModelFamily::Qwen4A3b, OutputProfile::Ht5) => "qwen4-35b-a3b-ht4-ngram",
            (ModelFamily::Qwen4A3b, _) => "qwen4-35b-a3b-ngram",
        }
    }

    fn vision_identity(self) -> &'static str {
        match self.family {
            ModelFamily::FlashNext => "qwen3.8-flash-next-vision",
            ModelFamily::Qwen4A3b => "qwen4-35b-a3b-vision",
        }
    }

    fn ngram_filename(self, profile: OutputProfile) -> String {
        if self.family == ModelFamily::FlashNext {
            "qwen38-flash-next-ngram.hgn".into()
        } else {
            format!("{}.hgn", self.ngram_identity(profile))
        }
    }

    fn vision_filename(self) -> &'static str {
        match self.family {
            ModelFamily::FlashNext => "qwen38-flash-next-vision.hgn",
            ModelFamily::Qwen4A3b => "qwen4-35b-a3b-vision.hgn",
        }
    }

    fn integer_config(self) -> Vec<(&'static str, u64)> {
        vec![
            ("/image_token_id", 248056),
            ("/video_token_id", 248057),
            ("/vision_end_token_id", 248054),
            ("/vision_start_token_id", 248053),
            ("/text_config/bos_token_id", 248044),
            ("/text_config/eos_token_id", 248044),
            ("/text_config/full_attention_interval", 4),
            ("/text_config/hc_count", STREAMS),
            ("/text_config/hc_lowrank", self.hc_rank),
            ("/text_config/head_dim", HEAD_DIM),
            ("/text_config/heads_per_ngram", 8),
            ("/text_config/hidden_size", self.hidden),
            ("/text_config/indexer_budget", 2048),
            ("/text_config/indexer_compress_ratio", 4),
            ("/text_config/indexer_head_dim", 128),
            ("/text_config/indexer_kv_heads", 1),
            ("/text_config/indexer_n_heads", 4),
            ("/text_config/linear_conv_kernel_dim", 4),
            ("/text_config/linear_key_head_dim", LINEAR_DIM),
            ("/text_config/linear_num_key_heads", LINEAR_KEY_HEADS),
            ("/text_config/linear_num_value_heads", self.linear_value_heads),
            ("/text_config/linear_value_head_dim", LINEAR_DIM),
            (
                "/text_config/make_ngram_vocab_size_divisible_by",
                self.make_ngram_divisible_by,
            ),
            ("/text_config/max_position_embeddings", self.max_position_embeddings),
            ("/text_config/moe_intermediate_size", self.expert_width),
            ("/text_config/mtp/num_hidden_layers", 1),
            ("/text_config/mtp/rope_theta", 10000000),
            ("/text_config/mtp_num_hidden_layers", 1),
            ("/text_config/ngram_size", 3),
            ("/text_config/ngram_vocab_size_base", self.ngram_vocab_size_base),
            ("/text_config/num_attention_heads", self.num_attention_heads),
            ("/text_config/num_experts", self.experts),
            ("/text_config/num_experts_per_tok", self.num_experts_per_tok),
            ("/text_config/num_hidden_layers", self.layers),
            ("/text_config/num_key_value_heads", self.num_key_value_heads),
            ("/text_config/ple_conv_kernel_size", 4),
            ("/text_config/ple_embed_dim", self.hidden),
            ("/text_config/rope_parameters/rope_theta", 10000000),
            ("/text_config/shared_expert_intermediate_size", self.expert_width),
            ("/text_config/split_ngram_parts", NGRAM_PARTS),
            ("/text_config/vocab_size", VOCAB),
            ("/vision_config/depth", VISION_BLOCKS),
            ("/vision_config/hidden_size", VISION_WIDTH),
            ("/vision_config/in_channels", 3),
            ("/vision_config/intermediate_size", VISION_INTERMEDIATE),
            ("/vision_config/num_heads", 16),
            ("/vision_config/num_position_embeddings", 2304),
            ("/vision_config/out_hidden_size", self.hidden),
            ("/vision_config/patch_size", 16),
            ("/vision_config/spatial_merge_size", 2),
            ("/vision_config/temporal_patch_size", 2),
        ]
    }

    fn string_config(self) -> Vec<(&'static str, &'static str)> {
        let (model, text, vision) = match self.family {
            ModelFamily::FlashNext => ("qwen4_exp", "qwen4_exp_text", "qwen4_exp"),
            ModelFamily::Qwen4A3b => ("qwen4_moe", "qwen4_moe_text", "qwen4_moe_vision"),
        };
        vec![
            ("/model_type", model),
            ("/text_config/dtype", "bfloat16"),
            ("/text_config/hidden_act", "silu"),
            ("/text_config/mamba_ssm_dtype", "float32"),
            ("/text_config/model_type", text),
            ("/text_config/output_gate_type", "sigmoid"),
            ("/text_config/rope_parameters/rope_type", "default"),
            ("/vision_config/hidden_act", "gelu_pytorch_tanh"),
            ("/vision_config/model_type", vision),
        ]
    }

    fn architecture_label(self) -> &'static str {
        match self.family {
            ModelFamily::FlashNext => "Qwen4ExpForConditionalGeneration",
            ModelFamily::Qwen4A3b => "Qwen4MoeForConditionalGeneration",
        }
    }
}

pub(crate) fn is_deltanet_scalar(name: &str) -> bool {
    name.ends_with(".linear_attn.A_log") || name.ends_with(".linear_attn.dt_bias")
}

fn detect_size(config: &Value) -> Result<SizeSpec> {
    let arch = config
        .pointer("/architectures/0")
        .and_then(Value::as_str)
        .unwrap_or("");
    match arch {
        "Qwen4ExpForConditionalGeneration" => Ok(SizeSpec::flash_next()),
        "Qwen4MoeForConditionalGeneration" => Ok(SizeSpec::qwen4_a3b()),
        other => anyhow::bail!(
            "unsupported /architectures[0] {other:?}; expected Qwen4Exp or Qwen4Moe Flash-family"
        ),
    }
}

pub fn plan(snapshot: &dyn TensorSource, options: &Options) -> Result<ConversionPlan> {
    let mut result = plan_contract(
        snapshot.config(),
        snapshot.tensors(),
        snapshot.kind(),
        options.profile,
    )?;
    result.assets = plan_assets(|name| snapshot.asset_path(name))?;
    Ok(result)
}

fn validate_config(config: &Value, size: SizeSpec) -> Result<()> {
    require_strings(config, "/architectures", &[size.architecture_label()])?;
    for (path, expected) in size.integer_config() {
        ensure!(
            config.pointer(path).and_then(Value::as_u64) == Some(expected),
            "config {path} must be the integer {expected}"
        );
    }
    for (path, expected) in size.string_config() {
        ensure!(
            config.pointer(path).and_then(Value::as_str) == Some(expected),
            "config {path} must be {expected:?}"
        );
    }
    for &(path, expected) in BOOL_CONFIG {
        ensure!(
            config.pointer(path).and_then(Value::as_bool) == Some(expected),
            "config {path} must be {expected}"
        );
    }
    for &(path, expected) in FLOAT_CONFIG {
        ensure!(
            config.pointer(path).and_then(Value::as_f64) == Some(expected),
            "config {path} must be {expected}"
        );
    }
    for path in [
        "/text_config/pad_token_id",
        "/text_config/mtp/mtp_use_hidden_state_from_layer",
    ] {
        ensure!(
            config.pointer(path) == Some(&Value::Null),
            "config {path} must be null"
        );
    }
    require_integers(config, "/text_config/ple_layer_ids", &[2])?;
    require_integers(
        config,
        "/text_config/rope_parameters/mrope_section",
        &[11, 11, 10],
    )?;
    require_integers(config, "/vision_config/deepstack_visual_indexes", &[])?;
    require_strings(config, "/text_config/mtp/layer_types", &["full_attention"])?;
    let layer_types = config
        .pointer("/text_config/layer_types")
        .and_then(Value::as_array)
        .context("config /text_config/layer_types must be an array")?;
    ensure!(
        layer_types.len() == size.layers as usize,
        "config /text_config/layer_types must have {} entries",
        size.layers
    );
    for (layer, actual) in layer_types.iter().enumerate() {
        let expected = if layer % 4 == 3 {
            "full_attention"
        } else {
            "linear_attention"
        };
        ensure!(
            actual.as_str() == Some(expected),
            "config /text_config/layer_types/{layer} must be {expected:?}"
        );
    }
    for path in [
        "/quantization_config",
        "/text_config/quantization_config",
        "/text_config/rope_scaling",
    ] {
        if let Some(value) = config.pointer(path) {
            ensure!(value.is_null(), "unsupported config override {path}");
        }
    }
    Ok(())
}

fn require_strings(config: &Value, path: &str, expected: &[&str]) -> Result<()> {
    let values = config.pointer(path).and_then(Value::as_array);
    ensure!(
        values.is_some_and(|values| {
            values.len() == expected.len()
                && values
                    .iter()
                    .zip(expected)
                    .all(|(value, expected)| value.as_str() == Some(*expected))
        }),
        "config {path} must be {expected:?}"
    );
    Ok(())
}

fn require_integers(config: &Value, path: &str, expected: &[u64]) -> Result<()> {
    let values = config.pointer(path).and_then(Value::as_array);
    ensure!(
        values.is_some_and(|values| {
            values.len() == expected.len()
                && values
                    .iter()
                    .zip(expected)
                    .all(|(value, expected)| value.as_u64() == Some(*expected))
        }),
        "config {path} must be {expected:?}"
    );
    Ok(())
}

fn plan_assets(asset_path: impl Fn(&str) -> Result<PathBuf>) -> Result<Vec<String>> {
    let mut assets = Vec::with_capacity(REQUIRED_ASSETS.len() + OPTIONAL_ASSETS.len());
    for (names, required) in [(REQUIRED_ASSETS, true), (OPTIONAL_ASSETS, false)] {
        for &name in names {
            match fs::symlink_metadata(asset_path(name)?) {
                Ok(metadata) => {
                    ensure!(
                        metadata.file_type().is_file(),
                        "asset {name} must be a regular file, not a symlink or directory"
                    );
                    assets.push(name.to_owned());
                }
                Err(error) if error.kind() == ErrorKind::NotFound && !required => {}
                Err(error) => return Err(error).with_context(|| format!("required asset {name}")),
            }
        }
    }
    assets.sort_unstable();
    Ok(assets)
}

#[derive(Clone, Copy)]
enum SourceDtype {
    Bf16,
    Bf16OrF32,
    I64,
}

struct SourceRequirement {
    shape: Vec<u64>,
    dtype: SourceDtype,
}


struct Contract {
    size: SizeSpec,
    sources: BTreeMap<String, SourceRequirement>,
    main: Vec<TensorPlan>,
    vision: Vec<TensorPlan>,
    ngram_shards: Vec<String>,
    profile: OutputProfile,
}

impl Contract {
    fn add_source(&mut self, name: String, shape: &[u64], dtype: SourceDtype) {
        let previous = self.sources.insert(
            name,
            SourceRequirement {
                shape: shape.to_vec(),
                dtype,
            },
        );
        assert!(
            previous.is_none(),
            "duplicate name in fixed source contract"
        );
    }

    fn add_main(&mut self, name: String, shape: &[u64], encoding: Encoding) {
        let source_suffix = if name.ends_with(".mlp.experts.gate_up_proj.weight")
            || name.ends_with(".mlp.experts.down_proj.weight")
        {
            name.strip_suffix(".weight").unwrap()
        } else {
            &name
        };
        let source = if name.starts_with("mtp.") || name == "lm_head.weight" {
            source_suffix.to_owned()
        } else {
            format!("{HF_LANGUAGE_PREFIX}{source_suffix}")
        };
        let dtype = if encoding == Encoding::I64 {
            SourceDtype::I64
        } else if is_deltanet_scalar(&name) {
            SourceDtype::Bf16OrF32
        } else {
            SourceDtype::Bf16
        };
        self.add_source(source.clone(), shape, dtype);
        let rotation = match encoding {
            Encoding::Ht
            | Encoding::Ht3
            | Encoding::Ht2
            | Encoding::HtPk16
            | Encoding::Ht3Pk16
            | Encoding::Ht5Pk16
            | Encoding::I4r => {
                let base = name.strip_suffix(".weight").unwrap();
                let experts = shape.len() == 3;
                let su = if experts && base.ends_with(".gate_up_proj") {
                    format!("{}.su", base.strip_suffix(".gate_up_proj").unwrap())
                } else {
                    format!("{base}.suh")
                };
                let sv = format!("{base}.svh");
                let rows = shape[shape.len() - 2];
                let cols = shape[shape.len() - 1];
                let per_expert = experts && encoding.ht_bits().is_some();
                let su_shape = if per_expert && base.ends_with(".down_proj") {
                    vec![shape[0], cols]
                } else {
                    vec![cols]
                };
                let mut input_signs = signs(&su, su_shape.iter().product());
                input_signs.shape = su_shape;
                self.main.push(input_signs);
                self.main.push(TensorPlan {
                    name: sv.clone(),
                    shape: if per_expert {
                        vec![shape[0], rows]
                    } else {
                        vec![rows]
                    },
                    encoding: Encoding::F16,
                    origin: if encoding.ht_bits().is_some() {
                        Origin::HtScales {
                            tensor: source.clone(),
                            signs_key: sv.clone(),
                        }
                    } else {
                        Origin::Signs { key: sv.clone() }
                    },
                    rotation: None,
                });
                Some(Rotation { su, sv })
            }
            _ => None,
        };
        self.main.push(TensorPlan {
            name,
            shape: shape.to_vec(),
            encoding,
            origin: Origin::Tensor { name: source },
            rotation,
        });
    }

    fn add_main_group(&mut self, prefix: &str, specs: &[(&str, &[u64], Encoding)]) {
        for &(suffix, shape, encoding) in specs {
            self.add_main(format!("{prefix}{suffix}"), shape, encoding);
        }
    }

    fn add_mixer(&mut self, prefix: &str, encoding: Encoding, block_inject: bool) {
        let hc = self.size.hc_width();
        let rank = self.size.hc_rank;
        self.add_main_group(
            prefix,
            &[
                ("hc_norm.weight", &[hc], Encoding::Bf16),
                ("input_mix_weight_down.weight", &[rank, hc], encoding),
                ("input_mix_weight_up.weight", &[hc, rank], encoding),
            ],
        );
        if block_inject {
            self.add_main(
                format!("{prefix}block_inject_weight.weight"),
                &[STREAMS, hc],
                encoding,
            );
        }
    }

    fn trunk_ht(&self) -> Encoding {
        match (self.size.family, self.profile) {
            (ModelFamily::Qwen4A3b, OutputProfile::Ht5) => Encoding::Ht5Pk16,
            (ModelFamily::Qwen4A3b, _) => Encoding::HtPk16,
            (ModelFamily::FlashNext, _) => Encoding::Ht,
        }
    }

    fn ht3(&self) -> Encoding {
        match self.size.family {
            ModelFamily::Qwen4A3b => Encoding::Ht3Pk16,
            ModelFamily::FlashNext => Encoding::Ht3,
        }
    }

    fn add_layer(&mut self, prefix: &str, full_attention: bool, mtp: bool, layer: u64) {
        let s = self.size;
        let h = s.hidden;
        let dense = if mtp { Encoding::Q8G64 } else { self.trunk_ht() };
        let hyper = if mtp || self.profile.uses_q8_hyper() {
            Encoding::Q8G64
        } else {
            Encoding::Q6G64
        };
        self.add_mixer(&format!("{prefix}attn_hyper_connection."), hyper, true);
        self.add_mixer(&format!("{prefix}mlp_hyper_connection."), hyper, true);
        if full_attention {
            let kv_indexer = if !mtp && self.profile == OutputProfile::Ht5 {
                Encoding::Q8S32
            } else {
                dense
            };
            self.add_main_group(
                &format!("{prefix}self_attn."),
                &[
                    ("q_proj.weight", &[s.q_out(), h], dense),
                    ("k_proj.weight", &[s.kv_out(), h], kv_indexer),
                    ("v_proj.weight", &[s.kv_out(), h], kv_indexer),
                    ("o_proj.weight", &[h, s.o_in()], dense),
                    ("q_norm.weight", &[HEAD_DIM], Encoding::Bf16),
                    ("k_norm.weight", &[HEAD_DIM], Encoding::Bf16),
                    ("indexer.index_qk_proj.weight", &[INDEXER_QK_OUT, h], kv_indexer),
                    ("indexer.q_layernorm.weight", &[128], Encoding::Bf16),
                    ("indexer.k_layernorm.weight", &[128], Encoding::Bf16),
                ],
            );
        } else {
            let qkv = s.linear_qkv();
            let z = s.linear_z();
            let vh = s.linear_value_heads;
            self.add_main_group(
                &format!("{prefix}linear_attn."),
                &[
                    ("in_proj_qkv.weight", &[qkv, h], dense),
                    ("in_proj_z.weight", &[z, h], dense),
                    ("in_proj_a.weight", &[vh, h], Encoding::Q4Cp),
                    ("in_proj_b.weight", &[vh, h], Encoding::Q4Cp),
                    ("out_proj.weight", &[h, z], dense),
                    ("conv1d.weight", &[qkv, 1, 4], Encoding::Bf16),
                    ("norm.weight", &[LINEAR_DIM], Encoding::Bf16),
                    ("A_log", &[vh], Encoding::Bf16),
                    ("dt_bias", &[vh], Encoding::Bf16),
                ],
            );
        }
        let expert = if mtp {
            Encoding::Q4Cp
        } else if self.profile == OutputProfile::V2 {
            Encoding::I4r
        } else if matches!(self.profile, OutputProfile::Ht4 | OutputProfile::Ht5) {
            self.trunk_ht()
        } else if self.profile == OutputProfile::Ht32 {
            if layer % 2 == 0 {
                self.ht3()
            } else {
                // HT2 remains mul1-only experimental; A3B uses HT3 pk16 on even layers.
                Encoding::Ht2
            }
        } else if layer % 2 == 0 {
            self.trunk_ht()
        } else {
            self.ht3()
        };
        let e = s.experts;
        let w = s.expert_width;
        self.add_main_group(
            &format!("{prefix}mlp."),
            &[
                ("gate.weight", &[e, h], Encoding::Bf16),
                ("shared_expert.gate_proj.weight", &[w, h], dense),
                ("shared_expert.up_proj.weight", &[w, h], dense),
                ("shared_expert.down_proj.weight", &[h, w], dense),
                ("shared_expert_gate.weight", &[1, h], Encoding::Q4Cp),
                ("experts.gate_up_proj.weight", &[e, 2 * w, h], expert),
                ("experts.down_proj.weight", &[e, h, w], expert),
            ],
        );
    }

    fn add_vision(&mut self, name: String, shape: &[u64]) {
        let source = format!("model.{name}");
        let source_shape: &[u64] = if name == "visual.patch_embed.proj.weight" {
            &[VISION_WIDTH, 3, 2, 16, 16]
        } else {
            shape
        };
        self.add_source(source.clone(), source_shape, SourceDtype::Bf16);
        self.vision.push(TensorPlan {
            name,
            shape: shape.to_vec(),
            encoding: Encoding::Bf16,
            origin: Origin::Tensor { name: source },
            rotation: None,
        });
    }
}

fn signs(name: &str, count: u64) -> TensorPlan {
    TensorPlan {
        name: name.to_owned(),
        shape: vec![count],
        encoding: Encoding::F16,
        origin: Origin::Signs {
            key: name.to_owned(),
        },
        rotation: None,
    }
}

// Construct from model constants only, never from the input's names or count.
fn expected_contract(profile: OutputProfile, size: SizeSpec) -> Contract {
    let mut contract = Contract {
        size,
        sources: BTreeMap::new(),
        main: Vec::new(),
        vision: Vec::with_capacity(VISION_COUNT),
        ngram_shards: Vec::with_capacity(NGRAM_PARTS as usize),
        profile,
    };
    let h = size.hidden;
    let hc = size.hc_width();
    let embedding = if profile == OutputProfile::Ht5 {
        Encoding::Bf16
    } else {
        Encoding::Q4Cp
    };
    contract.add_main("embed_tokens.weight".into(), &[VOCAB, h], embedding);
    contract.add_main("lm_head.weight".into(), &[VOCAB, h], contract.trunk_ht());
    let hyper = if profile.uses_q8_hyper() {
        Encoding::Q8G64
    } else {
        Encoding::Q6G64
    };
    contract.add_mixer("hyper_connection_mixer.", hyper, false);
    for layer in 0..size.layers {
        contract.add_layer(&format!("layers.{layer}."), layer % 4 == 3, false, layer);
    }
    contract.add_main_group(
        "layers.1.ple.",
        &[
            ("key_proj.weight", &[hc, h], Encoding::Bf16),
            ("value_proj.weight", &[h, h], Encoding::Bf16),
            ("conv1d.weight", &[hc, 1, 4], Encoding::Bf16),
            ("norm_key.weight", &[hc], Encoding::Bf16),
            ("norm_query.weight", &[hc], Encoding::Bf16),
            ("norm_conv.weight", &[hc], Encoding::Bf16),
            ("ple_embedding.layer_multipliers", &[3], Encoding::I64),
            ("ple_embedding.ngram_heads_offsets", &[16], Encoding::I64),
            (
                "ple_embedding.ngram_heads_vocab_sizes",
                &[16],
                Encoding::I64,
            ),
        ],
    );
    for shard in 0..NGRAM_PARTS {
        let source = format!("{HF_NGRAM_PREFIX}{shard}.weight");
        contract.add_source(
            source.clone(),
            &[size.ngram_rows, size.ngram_width],
            SourceDtype::Bf16,
        );
        contract.ngram_shards.push(source);
    }
    contract.add_main_group(
        "mtp.",
        &[
            ("fc_embedding.weight", &[h, h], Encoding::Q8G64),
            ("fc_hidden.weight", &[h, h], Encoding::Q8G64),
            ("pre_fc_norm_embedding.weight", &[h], Encoding::Bf16),
            ("pre_fc_norm_hidden.weight", &[hc], Encoding::Bf16),
        ],
    );
    contract.add_mixer("mtp.hyper_connection_mixer.", Encoding::Q8G64, false);
    contract.add_layer("mtp.layers.0.", true, true, 0);
    for (name, shape) in [
        ("visual.patch_embed.proj.weight", &[VISION_WIDTH, 1536][..]),
        ("visual.patch_embed.proj.bias", &[VISION_WIDTH][..]),
        ("visual.pos_embed.weight", &[2304, VISION_WIDTH][..]),
        ("visual.merger.norm.weight", &[VISION_WIDTH][..]),
        ("visual.merger.norm.bias", &[VISION_WIDTH][..]),
        (
            "visual.merger.linear_fc1.weight",
            &[VISION_MERGED, VISION_MERGED][..],
        ),
        ("visual.merger.linear_fc1.bias", &[VISION_MERGED][..]),
        (
            "visual.merger.linear_fc2.weight",
            &[h, VISION_MERGED][..],
        ),
        ("visual.merger.linear_fc2.bias", &[h][..]),
    ] {
        contract.add_vision(name.into(), shape);
    }
    for block in 0..VISION_BLOCKS {
        for (suffix, shape) in [
            ("norm1.weight", &[VISION_WIDTH][..]),
            ("norm1.bias", &[VISION_WIDTH][..]),
            ("attn.qkv.weight", &[3 * VISION_WIDTH, VISION_WIDTH][..]),
            ("attn.qkv.bias", &[3 * VISION_WIDTH][..]),
            ("attn.proj.weight", &[VISION_WIDTH, VISION_WIDTH][..]),
            ("attn.proj.bias", &[VISION_WIDTH][..]),
            ("norm2.weight", &[VISION_WIDTH][..]),
            ("norm2.bias", &[VISION_WIDTH][..]),
            (
                "mlp.linear_fc1.weight",
                &[VISION_INTERMEDIATE, VISION_WIDTH][..],
            ),
            ("mlp.linear_fc1.bias", &[VISION_INTERMEDIATE][..]),
            (
                "mlp.linear_fc2.weight",
                &[VISION_WIDTH, VISION_INTERMEDIATE][..],
            ),
            ("mlp.linear_fc2.bias", &[VISION_WIDTH][..]),
        ] {
            contract.add_vision(format!("visual.blocks.{block}.{suffix}"), shape);
        }
    }
    contract
}

fn plan_contract(
    config: &Value,
    tensors: &BTreeMap<String, TensorInfo>,
    kind: SourceKind,
    profile: OutputProfile,
) -> Result<ConversionPlan> {
    let size = detect_size(config)?;
    let identity = size.main_identity(profile)?;
    validate_config(config, size)?;
    let mut contract = expected_contract(profile, size);
    let main_sources = contract
        .main
        .iter()
        .filter(|tensor| matches!(&tensor.origin, Origin::Tensor { .. }))
        .count();
    match size.family {
        ModelFamily::FlashNext => ensure!(
            contract.sources.len() == FLASH_SOURCE_COUNT
                && contract.main.len() == FLASH_MAIN_COUNT
                && contract.vision.len() == VISION_COUNT
                && contract.ngram_shards.len() == NGRAM_PARTS as usize
                && main_sources == FLASH_MAIN_SOURCE_COUNT,
            "internal fixed architecture contract is inconsistent"
        ),
        ModelFamily::Qwen4A3b => ensure!(
            contract.sources.len() == A3B_SOURCE_COUNT
                && contract.vision.len() == VISION_COUNT
                && contract.ngram_shards.len() == NGRAM_PARTS as usize,
            "internal Qwen4-35B-A3B architecture contract is inconsistent \
             (sources {}, expected {A3B_SOURCE_COUNT})",
            contract.sources.len()
        ),
    }
    for (name, expected) in &contract.sources {
        let actual = tensors
            .get(name)
            .with_context(|| format!("missing source tensor {name}"))?;
        ensure!(
            actual.name == *name,
            "source tensor name mismatch for {name}"
        );
        ensure!(
            actual.shape == expected.shape,
            "source tensor {name} has shape {:?}; expected {:?}",
            actual.shape,
            expected.shape
        );
        let allowed = match expected.dtype {
            SourceDtype::Bf16 => {
                actual.dtype == Dtype::Bf16
                    || (kind != SourceKind::Hf && actual.dtype == Dtype::F32)
            }
            SourceDtype::Bf16OrF32 => matches!(actual.dtype, Dtype::Bf16 | Dtype::F32),
            SourceDtype::I64 => actual.dtype == Dtype::I64,
        };
        ensure!(
            allowed,
            "source tensor {name} has unsupported dtype {:?}",
            actual.dtype
        );
    }
    for name in tensors.keys() {
        ensure!(
            contract.sources.contains_key(name),
            "unexpected source tensor {name}"
        );
    }
    // The published HT5 layout keeps DeltaNet's scalar parameters in BF16.
    if profile != OutputProfile::Ht5 {
        for tensor in &mut contract.main {
            if let Origin::Tensor { name } = &tensor.origin {
                if tensors[name].dtype == Dtype::F32 && is_deltanet_scalar(name) {
                    tensor.encoding = Encoding::F32;
                }
            }
        }
    }
    canonical_sort(&mut contract.main);
    canonical_sort(&mut contract.vision);
    Ok(ConversionPlan {
        architecture: size.architecture_name().into(),
        files: vec![
            ContainerPlan {
                filename: "model.hgn".into(),
                identity: identity.into(),
                tensors: contract.main,
            },
            ContainerPlan {
                filename: size.ngram_filename(profile),
                identity: size.ngram_identity(profile).into(),
                tensors: vec![TensorPlan {
                    name: "layers.1.ple.ngram_embedding.weight".into(),
                    shape: vec![NGRAM_PARTS, size.ngram_rows, size.ngram_width],
                    encoding: Encoding::Fp8G128,
                    origin: Origin::Ngram {
                        shards: contract.ngram_shards,
                    },
                    rotation: None,
                }],
            },
            ContainerPlan {
                filename: size.vision_filename().into(),
                identity: size.vision_identity().into(),
                tensors: contract.vision,
            },
        ],
        assets: Vec::new(),
    })
}


fn numbered_suffix(name: &str) -> Option<(u64, &str)> {
    let (number, suffix) = name.split_once('.')?;
    Some((number.parse().ok()?, suffix))
}

fn sublayer_index(suffix: &str) -> u8 {
    match suffix.split_once('.').map(|(sublayer, _)| sublayer) {
        Some("ple") => 0,
        Some("attn_hyper_connection") => 1,
        Some("linear_attn") => 2,
        Some("self_attn") => 3,
        Some("mlp_hyper_connection") => 4,
        Some("mlp") => 5,
        _ => 6,
    }
}

fn canonical_key(name: &str) -> (u8, u8, u64, u8, &str) {
    if name.starts_with("embed_tokens.") {
        (0, 0, 0, 0, name)
    } else if let Some((layer, suffix)) = name.strip_prefix("layers.").and_then(numbered_suffix) {
        (1, 0, layer, sublayer_index(suffix), suffix)
    } else if name.starts_with("hyper_connection_mixer.") {
        (2, 0, 0, 0, name)
    } else if name.starts_with("lm_head.") {
        (3, 0, 0, 0, name)
    } else if let Some(mtp) = name.strip_prefix("mtp.") {
        match mtp.strip_prefix("layers.").and_then(numbered_suffix) {
            Some((layer, suffix)) => (4, 1, layer, sublayer_index(suffix), suffix),
            None => (4, 0, 0, 0, mtp),
        }
    } else if let Some((block, suffix)) = name
        .strip_prefix("visual.blocks.")
        .and_then(numbered_suffix)
    {
        (5, 0, block, 0, suffix)
    } else if name.starts_with("visual.") {
        (5, 1, 0, 0, name)
    } else {
        (6, 0, 0, 0, name)
    }
}

pub fn canonical_sort(tensors: &mut [TensorPlan]) {
    tensors.sort_unstable_by(|a, b| {
        canonical_key(&a.name)
            .cmp(&canonical_key(&b.name))
            .then_with(|| a.name.cmp(&b.name))
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::BTreeSet;

    fn config() -> Value {
        let mut value: Value = serde_json::from_str(
            r#"{
                "architectures": ["Qwen4ExpForConditionalGeneration"],
                "model_type": "qwen4_exp", "language_model_only": false,
                "tie_word_embeddings": false, "image_token_id": 248056,
                "video_token_id": 248057, "vision_end_token_id": 248054,
                "vision_start_token_id": 248053,
                "text_config": {
                    "attention_bias": false, "attention_dropout": 0.0,
                    "bos_token_id": 248044, "eos_token_id": 248044, "dtype": "bfloat16",
                    "full_attention_interval": 4, "hc_count": 4, "hc_lowrank": 320,
                    "head_dim": 256, "heads_per_ngram": 8, "hidden_act": "silu",
                    "hidden_size": 2560, "indexer_budget": 2048,
                    "indexer_compress_ratio": 4, "indexer_head_dim": 128,
                    "indexer_kv_heads": 1, "indexer_n_heads": 4, "initializer_range": 0.02,
                    "layer_types": [],
                    "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128,
                    "linear_num_key_heads": 16, "linear_num_value_heads": 48,
                    "linear_value_head_dim": 128, "make_ngram_vocab_size_divisible_by": 128,
                    "mamba_ssm_dtype": "float32", "max_position_embeddings": 262144,
                    "model_type": "qwen4_exp_text", "moe_intermediate_size": 640,
                    "mtp": {
                        "hybrid": true, "layer_types": ["full_attention"],
                        "mtp_use_hidden_state_from_layer": null,
                        "num_hidden_layers": 1, "rope_theta": 10000000
                    },
                    "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": false,
                    "ngram_size": 3, "ngram_vocab_size_base": 20000000,
                    "num_attention_heads": 24, "num_experts": 512,
                    "num_experts_per_tok": 10, "num_hidden_layers": 48,
                    "num_key_value_heads": 2, "output_gate_type": "sigmoid",
                    "output_router_logits": false, "pad_token_id": null,
                    "partial_rotary_factor": 0.25, "ple_conv_kernel_size": 4,
                    "ple_embed_dim": 2560, "ple_layer_ids": [2], "rms_norm_eps": 1e-6,
                    "rope_parameters": {
                        "mrope_interleaved": true, "mrope_section": [11, 11, 10],
                        "partial_rotary_factor": 0.25, "rope_theta": 10000000,
                        "rope_type": "default"
                    },
                    "router_aux_loss_coef": 0.001, "shared_expert_intermediate_size": 640,
                    "split_ngram_parts": 128, "tie_word_embeddings": false,
                    "use_cache": true, "vocab_size": 248320
                },
                "vision_config": {
                    "deepstack_visual_indexes": [], "depth": 27,
                    "hidden_act": "gelu_pytorch_tanh", "hidden_size": 1152,
                    "in_channels": 3, "initializer_range": 0.02, "intermediate_size": 4304,
                    "model_type": "qwen4_exp", "num_heads": 16,
                    "num_position_embeddings": 2304, "out_hidden_size": 2560,
                    "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2
                }
            }"#,
        )
        .unwrap();
        value["text_config"]["layer_types"] = json!((0..48)
            .map(|layer| if layer % 4 == 3 {
                "full_attention"
            } else {
                "linear_attention"
            })
            .collect::<Vec<_>>());
        value
    }

    fn metadata() -> BTreeMap<String, TensorInfo> {
        metadata_for(SizeSpec::flash_next())
    }

    fn metadata_for(size: SizeSpec) -> BTreeMap<String, TensorInfo> {
        expected_contract(OutputProfile::V2, size)
            .sources
            .into_iter()
            .map(|(name, expected)| {
                let dtype = match expected.dtype {
                    SourceDtype::I64 => Dtype::I64,
                    SourceDtype::Bf16 | SourceDtype::Bf16OrF32 => Dtype::Bf16,
                };
                let size = expected.shape.iter().product::<u64>() * dtype.byte_width();
                let tensor = TensorInfo {
                    name: name.clone(),
                    shard: "model.safetensors".into(),
                    dtype,
                    shape: expected.shape,
                    offset: 8,
                    size,
                };
                (name, tensor)
            })
            .collect()
    }

    fn count_store(tensors: &[TensorPlan], encoding: Encoding) -> usize {
        tensors
            .iter()
            .filter(|tensor| tensor.encoding == encoding)
            .count()
    }

    fn tensor<'a>(tensors: &'a [TensorPlan], name: &str) -> &'a TensorPlan {
        tensors.iter().find(|tensor| tensor.name == name).unwrap()
    }

    #[test]
    fn exact_source_and_v2_store_contract() {
        let source = metadata();
        assert_eq!(source.len(), 1658);
        let result = plan_contract(&config(), &source, SourceKind::Hf, OutputProfile::V2).unwrap();
        assert_eq!(result.architecture, "qwen4_exp");
        assert_eq!(result.files.len(), 3);
        let main = &result.files[0];
        assert_eq!(main.filename, "model.hgn");
        assert_eq!(main.identity, "qwen3.8-flash-next-v2");
        assert_eq!(main.tensors.len(), 2015);
        for (encoding, count) in [
            (Encoding::Ht, 313),
            (Encoding::Q6G64, 290),
            (Encoding::I4r, 96),
            (Encoding::Q4Cp, 124),
            (Encoding::Q8G64, 18),
            (Encoding::Bf16, 353),
            (Encoding::F16, 818),
            (Encoding::I64, 3),
            (Encoding::F32, 0),
        ] {
            assert_eq!(count_store(&main.tensors, encoding), count, "{encoding:?}");
        }
        assert_eq!(
            main.tensors
                .iter()
                .filter(|t| t.name.starts_with("mtp."))
                .count(),
            31
        );
        let vision = &result.files[2];
        assert_eq!(vision.filename, "qwen38-flash-next-vision.hgn");
        assert_eq!(vision.identity, "qwen3.8-flash-next-vision");
        assert_eq!(vision.tensors.len(), 333);
        assert_eq!(count_store(&vision.tensors, Encoding::Bf16), 333);
        let patch = tensor(&vision.tensors, "visual.patch_embed.proj.weight");
        assert_eq!(patch.shape, [1152, 1536]);
        assert_eq!(
            patch.origin,
            Origin::Tensor {
                name: "model.visual.patch_embed.proj.weight".into()
            }
        );
        assert_eq!(
            source["model.visual.patch_embed.proj.weight"].shape,
            [1152, 3, 2, 16, 16]
        );
        let table = &result.files[1];
        assert_eq!(table.filename, "qwen38-flash-next-ngram.hgn");
        assert_eq!(table.identity, "qwen3.8-flash-next-ngram");
        assert_eq!(table.tensors.len(), 1);
        assert_eq!(table.tensors[0].shape, [128, 2500012, 160]);
        assert_eq!(table.tensors[0].encoding, Encoding::Fp8G128);
        let Origin::Ngram { shards } = &table.tensors[0].origin else {
            panic!("table must stack HF shards");
        };
        assert_eq!(shards.len(), 128);
        for (index, name) in shards.iter().enumerate() {
            assert_eq!(name, &format!("{HF_NGRAM_PREFIX}{index}.weight"));
        }
        let mut coverage = BTreeSet::new();
        for file in &result.files {
            let mut target_names = BTreeSet::new();
            for planned in &file.tensors {
                assert!(target_names.insert(&planned.name));
                match &planned.origin {
                    Origin::Tensor { name } => assert!(coverage.insert(name.as_str())),
                    Origin::Ngram { shards } => {
                        for name in shards {
                            assert!(coverage.insert(name.as_str()));
                        }
                    }
                    Origin::Signs { .. } | Origin::HtScales { .. } => {}
                }
            }
        }
        assert_eq!(coverage, source.keys().map(String::as_str).collect());
    }

    #[test]
    fn ht43_matches_exact_published_profile_and_preserves_mtp() {
        let source = metadata();
        let v2 = plan_contract(&config(), &source, SourceKind::Hf, OutputProfile::V2).unwrap();
        let ht43 = plan_contract(&config(), &source, SourceKind::Hf, OutputProfile::Ht43).unwrap();
        let main = &ht43.files[0];
        assert_eq!(main.identity, "qwen3.8-flash-next-ht43");
        assert_eq!(main.tensors.len(), 2015);
        for (encoding, expected) in [
            (Encoding::Ht, 361),
            (Encoding::Ht3, 48),
            (Encoding::Q8G64, 308),
            (Encoding::Q4Cp, 124),
            (Encoding::Bf16, 353),
            (Encoding::F16, 818),
            (Encoding::I64, 3),
            (Encoding::Q6G64, 0),
            (Encoding::I4r, 0),
        ] {
            assert_eq!(
                count_store(&main.tensors, encoding),
                expected,
                "{encoding:?}"
            );
        }
        for layer in 0..48 {
            let prefix = format!("layers.{layer}.mlp.experts");
            let expected = if layer % 2 == 0 {
                Encoding::Ht
            } else {
                Encoding::Ht3
            };
            for projection in ["gate_up_proj", "down_proj"] {
                let weight = tensor(&main.tensors, &format!("{prefix}.{projection}.weight"));
                assert_eq!(weight.encoding, expected);
                let rotation = weight.rotation.as_ref().unwrap();
                assert_eq!(
                    rotation.su,
                    if projection == "gate_up_proj" {
                        format!("{prefix}.su")
                    } else {
                        format!("{prefix}.down_proj.suh")
                    }
                );
                let scales = tensor(&main.tensors, &rotation.sv);
                assert_eq!(scales.shape, [512, weight.shape[1]]);
                let Origin::HtScales {
                    tensor: source,
                    signs_key,
                } = &scales.origin
                else {
                    panic!("HT expert output vectors require row scales");
                };
                let Origin::Tensor { name } = &weight.origin else {
                    unreachable!()
                };
                assert_eq!(source, name);
                assert_eq!(signs_key, &scales.name);
            }
            assert_eq!(tensor(&main.tensors, &format!("{prefix}.su")).shape, [2560]);
            assert_eq!(
                tensor(&main.tensors, &format!("{prefix}.down_proj.suh")).shape,
                [512, 640]
            );
        }
        assert_eq!(
            main.tensors
                .iter()
                .filter(|t| t.name.starts_with("mtp."))
                .collect::<Vec<_>>(),
            v2.files[0]
                .tensors
                .iter()
                .filter(|t| t.name.starts_with("mtp."))
                .collect::<Vec<_>>(),
        );
        assert_eq!(ht43.files[1..], v2.files[1..]);
        // Only profile-defined tensors/rotations change. Every other plan
        // entry retains the exact V2 encoder policy and source origin.
        for old in &v2.files[0].tensors {
            if old.name.contains(".experts.") || old.encoding == Encoding::Q6G64 {
                continue;
            }
            assert_eq!(old, tensor(&main.tensors, &old.name));
        }
        crate::container::layout(main).unwrap();
    }

    #[test]
    fn imported_float32_keeps_quantization_and_dense_output_boundaries() {
        let mut imported = metadata();
        for info in imported
            .values_mut()
            .filter(|info| info.dtype != Dtype::I64)
        {
            info.dtype = Dtype::F32;
            info.size = crate::numel(&info.shape).unwrap() * 4;
        }
        for kind in [SourceKind::Hgn, SourceKind::Gguf] {
            let planned = plan_contract(&config(), &imported, kind, OutputProfile::Ht43).unwrap();
            let main = &planned.files[0].tensors;
            assert_eq!(tensor(main, "lm_head.weight").encoding, Encoding::Ht);
            assert_eq!(
                tensor(main, "layers.1.mlp.experts.gate_up_proj.weight").encoding,
                Encoding::Ht3
            );
            assert_eq!(
                tensor(main, "layers.0.mlp.gate.weight").encoding,
                Encoding::Bf16
            );
            assert_eq!(
                tensor(main, "layers.0.linear_attn.A_log").encoding,
                Encoding::F32
            );
            assert_eq!(
                tensor(main, "layers.0.linear_attn.dt_bias").encoding,
                Encoding::F32
            );
            assert!(planned.files[2]
                .tensors
                .iter()
                .all(|t| t.encoding == Encoding::Bf16));
            assert_eq!(planned.files[1].tensors[0].encoding, Encoding::Fp8G128);
        }
        assert!(plan_contract(&config(), &imported, SourceKind::Hf, OutputProfile::Ht43).is_err());
    }

    #[test]
    fn expert_origins_and_rotations_are_exact() {
        let result =
            plan_contract(&config(), &metadata(), SourceKind::Hf, OutputProfile::V2).unwrap();
        let main = &result.files[0].tensors;
        for layer in 0..48 {
            let prefix = format!("layers.{layer}.mlp.experts");
            for (projection, shape, su, sv) in [
                (
                    "gate_up_proj",
                    vec![512, 1280, 2560],
                    format!("{prefix}.su"),
                    format!("{prefix}.gate_up_proj.svh"),
                ),
                (
                    "down_proj",
                    vec![512, 2560, 640],
                    format!("{prefix}.down_proj.suh"),
                    format!("{prefix}.down_proj.svh"),
                ),
            ] {
                let weight = tensor(main, &format!("{prefix}.{projection}.weight"));
                assert_eq!(weight.shape, shape);
                assert_eq!(weight.encoding, Encoding::I4r);
                assert_eq!(
                    weight.origin,
                    Origin::Tensor {
                        name: format!("model.language_model.{prefix}.{projection}")
                    }
                );
                assert_eq!(
                    weight.rotation,
                    Some(Rotation {
                        su: su.clone(),
                        sv: sv.clone()
                    })
                );
                for (name, count) in [(&su, shape[2]), (&sv, shape[1])] {
                    let vector = tensor(main, name);
                    assert_eq!(vector.shape, [count]);
                    assert_eq!(vector.encoding, Encoding::F16);
                    assert_eq!(vector.origin, Origin::Signs { key: name.clone() });
                }
            }
        }
        for weight in main.iter().filter(|t| t.encoding == Encoding::Ht) {
            let rotation = weight.rotation.as_ref().unwrap();
            let Origin::Tensor { name } = &weight.origin else {
                panic!("HT input must name an HF matrix");
            };
            let su = tensor(main, &rotation.su);
            let sv = tensor(main, &rotation.sv);
            assert_eq!(su.shape, [weight.shape[1]]);
            assert_eq!(sv.shape, [weight.shape[0]]);
            assert_eq!(
                su.origin,
                Origin::Signs {
                    key: rotation.su.clone()
                }
            );
            assert_eq!(
                sv.origin,
                Origin::HtScales {
                    tensor: name.clone(),
                    signs_key: rotation.sv.clone()
                }
            );
        }
        for projection in ["gate_up_proj", "down_proj"] {
            let name = format!("mtp.layers.0.mlp.experts.{projection}");
            let weight = tensor(main, &format!("{name}.weight"));
            assert_eq!(weight.origin, Origin::Tensor { name });
            assert_eq!(weight.encoding, Encoding::Q4Cp);
            assert!(weight.rotation.is_none());
        }
    }

    #[test]
    fn f32_is_preserved_only_for_deltanet_parameters() {
        let mut source = metadata();
        for (name, info) in &mut source {
            if name.ends_with(".linear_attn.A_log") || name.ends_with(".linear_attn.dt_bias") {
                info.dtype = Dtype::F32;
                info.size *= 2;
            }
        }
        let result = plan_contract(&config(), &source, SourceKind::Hf, OutputProfile::V2).unwrap();
        assert_eq!(count_store(&result.files[0].tensors, Encoding::F32), 72);
        assert_eq!(count_store(&result.files[0].tensors, Encoding::Bf16), 281);
        for name in [
            "model.language_model.layers.0.linear_attn.norm.weight",
            "model.visual.patch_embed.proj.weight",
            "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
        ] {
            let mut invalid = source.clone();
            invalid.get_mut(name).unwrap().dtype = Dtype::F32;
            assert!(
                plan_contract(&config(), &invalid, SourceKind::Hf, OutputProfile::V2).is_err(),
                "{name}"
            );
        }
    }

    #[test]
    fn missing_unexpected_and_wrong_source_contracts_are_rejected() {
        let source = metadata();
        for name in [
            "lm_head.weight",
            "model.language_model.layers.47.self_attn.indexer.index_qk_proj.weight",
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_127.weight",
            "model.visual.blocks.26.norm1.bias",
            "mtp.layers.0.mlp.experts.gate_up_proj",
        ] {
            let mut invalid = source.clone();
            invalid.remove(name);
            assert!(
                plan_contract(&config(), &invalid, SourceKind::Hf, OutputProfile::V2).is_err(),
                "missing {name}"
            );
        }
        let expert = "model.language_model.layers.0.mlp.experts.gate_up_proj";
        let mut invalid = source.clone();
        let mut renamed = invalid.remove(expert).unwrap();
        renamed.name = format!("{expert}.weight");
        invalid.insert(renamed.name.clone(), renamed);
        assert_eq!(invalid.len(), 1658);
        assert!(plan_contract(&config(), &invalid, SourceKind::Hf, OutputProfile::V2).is_err());
        let mut invalid = source.clone();
        let mut extra = invalid["lm_head.weight"].clone();
        extra.name = "unmapped.weight".into();
        invalid.insert(extra.name.clone(), extra);
        assert!(plan_contract(&config(), &invalid, SourceKind::Hf, OutputProfile::V2).is_err());
        for name in [
            "model.visual.patch_embed.proj.weight",
            "model.language_model.layers.0.linear_attn.conv1d.weight",
            "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets",
            expert,
        ] {
            let mut invalid = source.clone();
            invalid.get_mut(name).unwrap().shape[0] += 1;
            assert!(
                plan_contract(&config(), &invalid, SourceKind::Hf, OutputProfile::V2).is_err(),
                "shape {name}"
            );
        }
        let mut invalid = source.clone();
        invalid
            .get_mut("model.visual.patch_embed.proj.weight")
            .unwrap()
            .shape = vec![1152, 1536];
        assert!(plan_contract(&config(), &invalid, SourceKind::Hf, OutputProfile::V2).is_err());
        let mut invalid = source;
        invalid.get_mut("lm_head.weight").unwrap().name = "different.weight".into();
        assert!(plan_contract(&config(), &invalid, SourceKind::Hf, OutputProfile::V2).is_err());
    }

    #[test]
    fn every_fixed_configuration_value_is_required() {
        let valid = config();
        validate_config(&valid, SizeSpec::flash_next()).unwrap();
        let flash = SizeSpec::flash_next();
        for (path, value) in flash.integer_config() {
            let mut invalid = valid.clone();
            *invalid.pointer_mut(path).unwrap() = json!(value + 1);
            assert!(validate_config(&invalid, flash).is_err(), "{path}");
            *invalid.pointer_mut(path).unwrap() = Value::Null;
            assert!(validate_config(&invalid, flash).is_err(), "missing {path}");
        }
        for (path, _) in flash.string_config() {
            let mut invalid = valid.clone();
            *invalid.pointer_mut(path).unwrap() = json!("unsupported");
            assert!(validate_config(&invalid, flash).is_err(), "{path}");
        }
        for &(path, value) in BOOL_CONFIG {
            let mut invalid = valid.clone();
            *invalid.pointer_mut(path).unwrap() = json!(!value);
            assert!(validate_config(&invalid, SizeSpec::flash_next()).is_err(), "{path}");
        }
        for &(path, value) in FLOAT_CONFIG {
            let mut invalid = valid.clone();
            *invalid.pointer_mut(path).unwrap() = json!(value + 1.0);
            assert!(validate_config(&invalid, SizeSpec::flash_next()).is_err(), "{path}");
        }
        for (path, wrong) in [
            ("/architectures", json!(["Qwen3_5ForConditionalGeneration"])),
            ("/text_config/ple_layer_ids", json!([1])),
            ("/text_config/layer_types/3", json!("linear_attention")),
            ("/text_config/mtp/layer_types", json!(["linear_attention"])),
            (
                "/text_config/rope_parameters/mrope_section",
                json!([10, 11, 11]),
            ),
            ("/vision_config/deepstack_visual_indexes", json!([1])),
            (
                "/text_config/mtp/mtp_use_hidden_state_from_layer",
                json!(47),
            ),
            ("/text_config/pad_token_id", json!(0)),
        ] {
            let mut invalid = valid.clone();
            *invalid.pointer_mut(path).unwrap() = wrong;
            assert!(validate_config(&invalid, SizeSpec::flash_next()).is_err(), "{path}");
        }
        let mut invalid = valid.clone();
        invalid["text_config"]["layer_types"]
            .as_array_mut()
            .unwrap()
            .pop();
        assert!(validate_config(&invalid, SizeSpec::flash_next()).is_err());
        let mut invalid = valid;
        invalid["quantization_config"] = json!({"quant_method": "awq"});
        assert!(validate_config(&invalid, SizeSpec::flash_next()).is_err());
    }

    #[test]
    fn canonical_order_is_numeric_and_sublayer_aware() {
        let expected = [
            "embed_tokens.weight",
            "layers.1.ple.key_proj.weight",
            "layers.1.attn_hyper_connection.hc_norm.weight",
            "layers.1.linear_attn.A_log",
            "layers.1.self_attn.k_proj.weight",
            "layers.1.mlp_hyper_connection.hc_norm.weight",
            "layers.1.mlp.gate.weight",
            "layers.2.mlp.gate.weight",
            "layers.10.mlp.gate.weight",
            "hyper_connection_mixer.hc_norm.weight",
            "lm_head.suh",
            "lm_head.svh",
            "lm_head.weight",
            "mtp.fc_embedding.weight",
            "mtp.pre_fc_norm_hidden.weight",
            "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
            "mtp.layers.0.self_attn.k_proj.weight",
            "mtp.layers.0.mlp.gate.weight",
            "mtp.layers.2.mlp.gate.weight",
            "mtp.layers.10.mlp.gate.weight",
            "visual.blocks.2.attn.proj.weight",
            "visual.blocks.2.norm1.weight",
            "visual.blocks.10.attn.proj.weight",
            "visual.merger.norm.weight",
        ];
        let mut tensors: Vec<_> = expected.iter().rev().map(|name| signs(name, 1)).collect();
        canonical_sort(&mut tensors);
        assert_eq!(
            tensors.iter().map(|t| t.name.as_str()).collect::<Vec<_>>(),
            expected
        );
    }

    #[test]
    fn a3b_ht4_trunk_and_experts_use_pk16_variants() {
        assert_eq!(Encoding::HtPk16.variant(), 0x1308);
        assert_eq!(Encoding::Ht3Pk16.variant(), 0x1306);
        assert_eq!(
            Encoding::HtPk16.ht_codebook_table().unwrap().len(),
            65536
        );
        let contract = expected_contract(OutputProfile::Ht4, SizeSpec::qwen4_a3b());
        assert_eq!(
            tensor(&contract.main, "lm_head.weight").encoding,
            Encoding::HtPk16
        );
        assert_eq!(
            tensor(&contract.main, "layers.0.mlp.experts.down_proj.weight").encoding,
            Encoding::HtPk16
        );
        assert_eq!(
            tensor(
                &contract.main,
                "layers.0.mlp.experts.gate_up_proj.weight"
            )
            .encoding,
            Encoding::HtPk16
        );
        assert!(contract
            .main
            .iter()
            .filter(|t| t.encoding.ht_bits() == Some(4))
            .all(|t| t.encoding == Encoding::HtPk16));
        assert_eq!(
            OutputProfile::Ht4.policy_for_architecture("qwen4_moe"),
            "bf16-hgn-ht4-pk16-rtn-nf4-signed-rms-trellis-v1"
        );
    }

    #[test]
    fn a3b_ht5_plan_matches_published_tensor_policy_and_file_sizes() {
        let size = SizeSpec::qwen4_a3b();
        let mut qwen = config();
        qwen["architectures"] = json!(["Qwen4MoeForConditionalGeneration"]);
        for (path, value) in size.integer_config() {
            *qwen.pointer_mut(path).unwrap() = json!(value);
        }
        for (path, value) in size.string_config() {
            *qwen.pointer_mut(path).unwrap() = json!(value);
        }
        qwen["text_config"]["layer_types"].as_array_mut().unwrap().truncate(40);
        let mut source = metadata_for(size);
        for (name, info) in &mut source {
            if is_deltanet_scalar(name) {
                info.dtype = Dtype::F32;
                info.size *= 2;
            }
        }
        let plan = plan_contract(&qwen, &source, SourceKind::Hf, OutputProfile::Ht5).unwrap();
        let previous = plan_contract(&qwen, &source, SourceKind::Hf, OutputProfile::Ht4).unwrap();
        let main = &plan.files[0];
        assert_eq!(main.identity, "qwen4-35b-a3b-ht5");
        assert_eq!(main.tensors.len(), 1627);
        for (encoding, count) in [
            (Encoding::Ht5Pk16, 311),
            (Encoding::Q8S32, 30),
            (Encoding::Bf16, 298),
            (Encoding::F16, 622),
            (Encoding::I64, 3),
            (Encoding::Q4Cp, 103),
            (Encoding::Q8G64, 260),
        ] {
            assert_eq!(count_store(&main.tensors, encoding), count, "{encoding:?}");
        }
        assert_eq!(tensor(&main.tensors, "embed_tokens.weight").encoding, Encoding::Bf16);
        for layer in 0..40 {
            let prefix = format!("layers.{layer}");
            let expert = tensor(&main.tensors, &format!("{prefix}.mlp.experts.gate_up_proj.weight"));
            assert_eq!(expert.encoding, Encoding::Ht5Pk16);
            assert_eq!(expert.shape, [256, 1024, 2048]);
            if layer % 4 == 3 {
                for name in ["k_proj", "v_proj", "indexer.index_qk_proj"] {
                    let stem = format!("{prefix}.self_attn.{name}");
                    let weight = tensor(&main.tensors, &format!("{stem}.weight"));
                    assert_eq!(weight.encoding, Encoding::Q8S32);
                    assert!(weight.rotation.is_none());
                    assert!(!main.tensors.iter().any(|t| {
                        t.name == format!("{stem}.suh") || t.name == format!("{stem}.svh")
                    }));
                }
            }
        }
        assert!(main
            .tensors
            .iter()
            .filter(|t| t.name.starts_with("mtp."))
            .all(|t| t == tensor(&previous.files[0].tensors, &t.name)));
        assert_eq!(plan.files[1].filename, "qwen4-35b-a3b-ht4-ngram.hgn");
        for (file, bytes) in plan.files.iter().zip([23_409_033_216, 20_480_459_076, 893_196_800]) {
            assert_eq!(crate::container::layout(file).unwrap().file_size, bytes);
        }
        let rejected = plan_contract(&config(), &metadata(), SourceKind::Hf, OutputProfile::Ht5);
        assert!(rejected.unwrap_err().to_string().contains("only supported for Qwen4-35B-A3B"));
    }

    #[test]
    fn assets_are_required_flat_allowlisted_regular_files() {
        let temp = tempfile::tempdir().unwrap();
        for name in REQUIRED_ASSETS {
            fs::write(temp.path().join(name), []).unwrap();
        }
        fs::write(temp.path().join("vocab.json"), []).unwrap();
        fs::write(temp.path().join("auth.json"), b"do not copy").unwrap();
        fs::create_dir(temp.path().join(".cache")).unwrap();
        let assets = plan_assets(|name| Ok(temp.path().join(name))).unwrap();
        assert_eq!(assets.len(), 7);
        assert!(assets.iter().any(|name| name == "vocab.json"));
        assert!(!assets
            .iter()
            .any(|name| name == "auth.json" || name == ".cache"));
        fs::remove_file(temp.path().join("merges.txt")).unwrap();
        assert!(plan_assets(|name| Ok(temp.path().join(name))).is_err());
        fs::create_dir(temp.path().join("merges.txt")).unwrap();
        assert!(plan_assets(|name| Ok(temp.path().join(name))).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn optional_and_required_asset_symlinks_are_rejected() {
        use std::os::unix::fs::symlink;

        let temp = tempfile::tempdir().unwrap();
        for name in REQUIRED_ASSETS {
            fs::write(temp.path().join(name), []).unwrap();
        }
        symlink("not-present", temp.path().join("vocab.json")).unwrap();
        assert!(plan_assets(|name| Ok(temp.path().join(name))).is_err());
        fs::remove_file(temp.path().join("vocab.json")).unwrap();
        fs::remove_file(temp.path().join("tokenizer.json")).unwrap();
        symlink("config.json", temp.path().join("tokenizer.json")).unwrap();
        assert!(plan_assets(|name| Ok(temp.path().join(name))).is_err());
    }
}
