use std::{collections::BTreeMap, fs, path::Path};

use crate::config::AppConfig;
use crate::now_ms;

use super::{
    bundle::{
        build_converter_status, install_extracted_bundle, normalize_version_str,
        resolve_custom_install_dir,
    },
    convert::parse_tensor_progress_line,
    effective_converter_repo, exe_install_dir,
    inspect::{
        extract_model_repo_from_url, inspect_gguf_for_ninfer_impl, recommend_qwen_aux_repo,
        GgufScalar, ParsedGgufHeader,
    },
    normalize_github_repo, DEFAULT_CONVERTER_REPO,
};

fn write_test_gguf(
    path: &Path,
    arch: &str,
    kv_u32: &[(&str, u32)],
    tensors: &[(&str, &[u64], u32)],
) {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    let total_kv = 2 + kv_u32.len();
    buf.extend_from_slice(&(total_kv as u64).to_le_bytes());

    let push_str = |out: &mut Vec<u8>, s: &str| {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    };

    push_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut buf, arch);

    push_str(&mut buf, "tokenizer.ggml.tokens");
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&2u64.to_le_bytes());
    push_str(&mut buf, "<|endoftext|>");
    push_str(&mut buf, "<|im_end|>");

    for (k, v) in kv_u32 {
        push_str(&mut buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    }

    for (name, dims_row_major, type_id) in tensors {
        push_str(&mut buf, name);
        buf.extend_from_slice(&(dims_row_major.len() as u32).to_le_bytes());
        for d in dims_row_major.iter().rev() {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&type_id.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
    }

    fs::write(path, buf).unwrap();
}

#[test]
fn exe_install_dir_resolves_parent_of_current_exe() {
    let dir = exe_install_dir().expect("exe install dir");
    let exe = std::env::current_exe().unwrap();
    assert_eq!(dir, exe.parent().unwrap());
    assert_eq!(
        dir.join("ninfer_converter").file_name().unwrap(),
        "ninfer_converter"
    );
}

#[test]
fn install_extracted_bundle_and_custom_dir_resolution_work() {
    let root = std::env::temp_dir().join(format!("cookllm-bundle-test-{}", now_ms()));
    let extracted = root.join("extract");
    let py_dir = extracted.join("python");
    let tools_dir = extracted.join("tools").join("convert");
    fs::create_dir_all(&py_dir).unwrap();
    fs::create_dir_all(&tools_dir).unwrap();
    let py_name = if cfg!(windows) { "python.exe" } else { "python3" };
    fs::write(py_dir.join(py_name), b"stub").unwrap();
    fs::write(extracted.join("cookllm_convert.py"), b"# stub").unwrap();

    let target = root.join("ninfer_converter");
    install_extracted_bundle(&extracted, &target, Some("v1.0.0")).unwrap();
    assert!(target.join("cookllm_convert.py").is_file());
    assert!(target.join("version.txt").is_file());

    // Custom install dir keeps existing ninfer_converter name or nests under non-empty dir
    assert_eq!(resolve_custom_install_dir(&target), target);
    let non_empty_parent = root.join("non_empty");
    fs::create_dir_all(&non_empty_parent).unwrap();
    fs::write(non_empty_parent.join("existing.txt"), b"keep").unwrap();
    assert_eq!(
        resolve_custom_install_dir(&non_empty_parent),
        non_empty_parent.join("ninfer_converter")
    );

    // UTF-8 BOM in bundle-manifest.json and leading 'v' normalization
    fs::write(
        target.join("bundle-manifest.json"),
        "\u{feff}{\"version\":\"v1.0.1\",\"upstreamCommit\":\"5fe3107abcdef\"}",
    )
    .unwrap();
    let st = build_converter_status(&target, DEFAULT_CONVERTER_REPO.into());
    assert!(st.ready);
    assert!(!st.supports_basalt);
    assert_eq!(st.local_version.as_deref(), Some("v1.0.1"));
    assert_eq!(normalize_version_str("v1.0.1"), normalize_version_str("1.0.1"));

    // Adding basalt converter files sets supports_basalt = true
    let basalt_conv = target.join("basalt").join("tools").join("convert");
    fs::create_dir_all(&basalt_conv).unwrap();
    fs::write(target.join("cookllm_convert_basalt.py"), b"# stub").unwrap();
    fs::write(basalt_conv.join("convert.py"), b"# stub").unwrap();
    let st2 = build_converter_status(&target, DEFAULT_CONVERTER_REPO.into());
    assert!(st2.supports_basalt);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn recommend_qwen_aux_repo_detects_38_and_swift() {
    assert_eq!(
        extract_model_repo_from_url("https://huggingface.co/Qwen/Qwen3.8-27B/"),
        Some("Qwen/Qwen3.8-27B".into())
    );
    assert_eq!(
        extract_model_repo_from_url("https://modelscope.cn/models/ukisai/Swift-1.5-Qwen3.8-27b?tab=files"),
        Some("ukisai/Swift-1.5-Qwen3.8-27b".into())
    );
    assert_eq!(extract_model_repo_from_url("https://huggingface.co/ISTA-DASLab"), None);

    let mut hdr_base = ParsedGgufHeader {
        kv_scalars: BTreeMap::new(),
        kv_array_lens: BTreeMap::new(),
        tensors: Vec::new(),
    };
    hdr_base.kv_scalars.insert(
        "general.base_model.0.repo_url".into(),
        GgufScalar::Str("https://huggingface.co/Qwen/Qwen3.8-27B".into()),
    );
    assert_eq!(
        recommend_qwen_aux_repo(&hdr_base, "foo.gguf", 5120, 64).as_deref(),
        Some("Qwen/Qwen3.8-27B")
    );

    let mut hdr_swift = ParsedGgufHeader {
        kv_scalars: BTreeMap::new(),
        kv_array_lens: BTreeMap::new(),
        tensors: Vec::new(),
    };
    hdr_swift.kv_scalars.insert(
        "general.name".into(),
        GgufScalar::Str("Swift-1.5-Qwen3.8-27B-GSQ-RCO".into()),
    );
    assert_eq!(
        recommend_qwen_aux_repo(&hdr_swift, "Swift-1.5-Qwen3.8-27B.gguf", 5120, 64).as_deref(),
        Some("ukisai/Swift-1.5-Qwen3.8-27b")
    );
}

#[test]
fn normalize_github_repo_accepts_slug_and_url() {
    assert_eq!(
        normalize_github_repo("Crvesoft/cookllm-converter").unwrap(),
        "Crvesoft/cookllm-converter"
    );
    assert_eq!(
        normalize_github_repo("https://github.com/Crvesoft/my-conv.git/").unwrap(),
        "Crvesoft/my-conv"
    );
    assert!(normalize_github_repo("invalid").is_err());
    assert!(normalize_github_repo("a/b/c").is_err());

    // Legacy default repo auto-migrates to Crvesoft/cookllm-converter
    let mut cfg = AppConfig::default();
    cfg.ninfer_converter_repo = Some("Crvesoft/cookllm-ninfer-converter".into());
    assert_eq!(effective_converter_repo(&cfg), "Crvesoft/cookllm-converter");
    cfg.ninfer_converter_repo = Some("custom/my-converter".into());
    assert_eq!(effective_converter_repo(&cfg), "custom/my-converter");
}

#[test]
fn inspect_gguf_for_ninfer_accepts_valid_qwen35_dense() {
    let p = std::env::temp_dir().join("cookllm-test-qwen35-dense.gguf");
    write_test_gguf(
        &p,
        "qwen35",
        &[
            ("qwen35.embedding_length", 2560),
            ("qwen35.feed_forward_length", 9216),
            ("qwen35.block_count", 33), // 32 text layers + blk.32.nextn MTP layer
            ("qwen35.attention.head_count", 16),
            ("qwen35.attention.head_count_kv", 4),
            ("qwen35.attention.key_length", 256),
            ("qwen35.ssm.group_count", 16),
            ("qwen35.ssm.time_step_rank", 32),
            ("qwen35.ssm.state_size", 128),
            ("qwen35.ssm.conv_kernel", 4),
            ("qwen35.full_attention_interval", 4),
        ],
        &[
            ("token_embd.weight", &[248320, 2560], 12), // Q4_K
            ("blk.32.nextn.eh_proj.weight", &[2560, 5120], 21), // IQ3_S
        ],
    );
    let res = inspect_gguf_for_ninfer_impl(&p.to_string_lossy()).unwrap();
    let _ = fs::remove_file(&p);
    assert!(res.compatible, "unexpected block: {:?}", res.block_reason);
    assert!(!res.basalt_compatible);
    assert_eq!(res.block_count, 32);
    assert!(res.has_mtp);
    assert!(res.has_tokenizer_kv);
    assert_eq!(res.recommended_hf_repo.as_deref(), Some("Qwen/Qwen3.5-4B"));
}

#[test]
fn inspect_gguf_for_ninfer_rejects_moe_and_unsupported_arch() {
    let p_moe = std::env::temp_dir().join("cookllm-test-qwen35-moe.gguf");
    write_test_gguf(
        &p_moe,
        "qwen35moe",
        &[("qwen35moe.expert_count", 256)],
        &[("token_embd.weight", &[248320, 2048], 12)],
    );
    let res_moe = inspect_gguf_for_ninfer_impl(&p_moe.to_string_lossy()).unwrap();
    let _ = fs::remove_file(&p_moe);
    assert!(!res_moe.compatible);
    assert!(res_moe.block_reason.unwrap_or_default().contains("MoE"));

    let p_llama = std::env::temp_dir().join("cookllm-test-llama.gguf");
    write_test_gguf(&p_llama, "llama", &[], &[("token_embd.weight", &[128256, 4096], 12)]);
    let res_llama = inspect_gguf_for_ninfer_impl(&p_llama.to_string_lossy()).unwrap();
    let _ = fs::remove_file(&p_llama);
    assert!(!res_llama.compatible);
}

#[test]
fn inspect_gguf_for_ninfer_rejects_unsupported_quant_type() {
    let p = std::env::temp_dir().join("cookllm-test-q4_1.gguf");
    write_test_gguf(
        &p,
        "qwen35",
        &[
            ("qwen35.embedding_length", 5120),
            ("qwen35.feed_forward_length", 17408),
            ("qwen35.block_count", 64),
            ("qwen35.attention.head_count", 24),
            ("qwen35.attention.head_count_kv", 4),
            ("qwen35.attention.key_length", 256),
            ("qwen35.ssm.group_count", 16),
            ("qwen35.ssm.time_step_rank", 48),
            ("qwen35.ssm.state_size", 128),
            ("qwen35.ssm.conv_kernel", 4),
            ("qwen35.full_attention_interval", 4),
        ],
        &[("token_embd.weight", &[248320, 5120], 3)], // Q4_1 unsupported
    );
    let res = inspect_gguf_for_ninfer_impl(&p.to_string_lossy()).unwrap();
    let _ = fs::remove_file(&p);
    assert!(!res.compatible);
    assert_eq!(res.unsupported_tensors.len(), 1);
}

#[test]
fn inspect_gguf_for_ninfer_accepts_qwen4exp_moe_and_detects_ngram() {
    let root = std::env::temp_dir().join(format!("cookllm-test-qwen4-moe-{}", now_ms()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();

    let shard1 = root.join("Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf");
    let ngram = root.join("Qwen4-35B-A3B-ngram-BF16.gguf");

    write_test_gguf(
        &shard1,
        "qwen4exp",
        &[
            ("qwen4exp.embedding_length", 2048),
            ("qwen4exp.expert_feed_forward_length", 512),
            ("qwen4exp.block_count", 41), // 40 text layers + 1 MTP layer
            ("qwen4exp.nextn_predict_layers", 1),
            ("qwen4exp.attention.head_count", 16),
            ("qwen4exp.attention.head_count_kv", 2),
            ("qwen4exp.attention.key_length", 256),
            ("qwen4exp.ssm.group_count", 16),
            ("qwen4exp.ssm.time_step_rank", 32),
            ("qwen4exp.ssm.state_size", 128),
            ("qwen4exp.ssm.conv_kernel", 4),
            ("qwen4exp.full_attention_interval", 4),
            ("qwen4exp.expert_count", 256),
            ("qwen4exp.ple.ngram_size", 3),
        ],
        &[
            ("token_embd.weight", &[248320, 2048], 8),          // Q8_0
            ("blk.2.ple.conv1d.weight", &[4, 2048], 30),        // BF16
            ("blk.40.nextn.eh_proj.weight", &[2048, 4096], 21), // IQ3_S
        ],
    );
    write_test_gguf(
        &ngram,
        "qwen4exp",
        &[],
        &[("per_layer_token_embd.weight", &[10000384, 128], 30)],
    );

    // 仅缺少第 2 卷（N-gram 表）时应放行，并自动发现同目录独立的 ngram-BF16.gguf
    let res = inspect_gguf_for_ninfer_impl(&shard1.to_string_lossy()).unwrap();
    assert!(res.compatible, "unexpected block: {:?}", res.block_reason);
    assert!(res.basalt_compatible, "unexpected basalt block: {:?}", res.basalt_block_reason);
    assert!(res.is_moe);
    assert_eq!(res.expert_count, 256);
    assert_eq!(res.block_count, 40);
    assert!(res.has_mtp);
    assert!(res.requires_ngram);
    assert_eq!(res.recommended_recipe.as_deref(), Some("qwen4_gguf"));
    assert_eq!(res.recommended_hf_repo.as_deref(), Some("Qwen/Qwen4-35B-A3B"));
    assert_eq!(
        res.recommended_dflash2_repo.as_deref(),
        Some("RadixArk/Qwen4-35B-A3B-Dflash2")
    );
    assert_eq!(
        res.detected_ngram_path.as_deref(),
        Some(ngram.to_string_lossy().as_ref())
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn inspect_gguf_recognizes_basalt_only_architectures() {
    let p_ds = std::env::temp_dir().join("cookllm-test-deepseek41.gguf");
    write_test_gguf(
        &p_ds,
        "deepseek41",
        &[
            ("deepseek41.embedding_length", 2048),
            ("deepseek41.block_count", 40),
            ("deepseek41.expert_count", 384),
            ("deepseek41.ple.ngram_size", 3),
        ],
        &[
            ("token_embd.weight", &[129280, 2048], 8),
            ("per_layer_token_embd.weight", &[1000000, 256], 20),
        ],
    );
    let res_ds = inspect_gguf_for_ninfer_impl(&p_ds.to_string_lossy()).unwrap();
    let _ = fs::remove_file(&p_ds);
    assert!(!res_ds.compatible);
    assert!(res_ds.basalt_compatible, "unexpected basalt block: {:?}", res_ds.basalt_block_reason);
    assert!(res_ds.is_moe);
    assert_eq!(res_ds.expert_count, 384);
    assert!(res_ds.requires_ngram);
    assert!(!res_ds.basalt_needs_hf_dir);

    let p_hy = std::env::temp_dir().join("cookllm-test-hy4flash.gguf");
    write_test_gguf(
        &p_hy,
        "hy_v4_flash",
        &[
            ("hy_v4_flash.embedding_length", 2048),
            ("hy_v4_flash.block_count", 42),
            ("hy_v4_flash.nextn_predict_layers", 1),
        ],
        &[("token_embd.weight", &[128000, 2048], 8)],
    );
    let res_hy = inspect_gguf_for_ninfer_impl(&p_hy.to_string_lossy()).unwrap();
    let _ = fs::remove_file(&p_hy);
    assert!(!res_hy.compatible);
    assert!(res_hy.basalt_compatible);
    assert!(res_hy.basalt_needs_hf_dir);
    assert_eq!(res_hy.recommended_hf_repo.as_deref(), Some("tencent/Hy4-flash"));
}

#[test]
fn parse_tensor_progress_line_tracks_progress_from_stdout() {
    let p1 = parse_tensor_progress_line("[1/1176] text/token_embd/weight: gguf_q4_k (248320, 5120)")
        .expect("first tensor line should parse");
    assert_eq!(p1.0, 1);
    assert_eq!(p1.1, 1176);
    assert_eq!(p1.2, 10);
    assert_eq!(p1.3, "[1/1176] text/token_embd/weight");

    let p_mid = parse_tensor_progress_line("[589/1176] text/layers/32/attn/q_proj: q3_s");
    assert_eq!(p_mid.expect("mid line").2, 53);

    let p_last = parse_tensor_progress_line("[1175/1176] proposal/head: gguf_q4_k (131072, 5120)")
        .expect("last tensor line should parse");
    assert_eq!(p_last.2, 96);
    assert_eq!(p_last.3, "[1175/1176] proposal/head");

    assert!(parse_tensor_progress_line("[COOKLLM_PROGRESS] {}").is_none());
    assert!(parse_tensor_progress_line("wrote out.ninfer: 100 objects").is_none());
    assert!(parse_tensor_progress_line("[0/10] bad").is_none());
    assert!(parse_tensor_progress_line("[11/10] bad").is_none());
}

#[test]
fn converter_version_comparison_avoids_downgrade_prompt() {
    use super::bundle::is_converter_up_to_date;
    assert!(is_converter_up_to_date("v1.2.4", "v1.2.4"));
    assert!(is_converter_up_to_date("1.2.4", "v1.2.3"));
    assert!(is_converter_up_to_date("v1.10.0", "v1.2.9"));
    assert!(!is_converter_up_to_date("v1.2.3", "v1.2.4"));
    assert!(!is_converter_up_to_date("", "v1.2.4"));
}
