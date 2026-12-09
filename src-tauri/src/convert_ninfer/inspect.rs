//! GGUF 深度预检（转换前门禁）与 HF / ModelScope 轻量辅助配置拉取。

use std::{
    collections::BTreeMap,
    fs,
    io::{BufReader, Read, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    time::Duration,
};
use tauri::{AppHandle, Emitter};

use crate::config::{is_ngram_aux_filename, read_config, AppConfig};
use crate::find_split_group_impl;
use crate::now_ms;
use crate::system::{build_net_client, hf_mirror_url, with_ms_net_fallback, with_net_fallback, HF_UA};

use super::{
    cookllm_install_dir, ensure_dir_writable, NinferAuxConfigFetchResult,
    NinferConvertInspection, NinferConverterDownloadProgress, AUX_OPTIONAL_FILES,
    AUX_REQUIRED_FILES, DFLASH2_ACTIVE_CANCEL,
};

#[derive(Debug, Clone)]
pub(super) enum GgufScalar {
    U32(u32),
    U64(u64),
    Str(String),
}

pub(super) struct ParsedGgufHeader {
    pub(super) kv_scalars: BTreeMap<String, GgufScalar>,
    pub(super) kv_array_lens: BTreeMap<String, u64>,
    pub(super) tensors: Vec<(String, Vec<u64>, u32)>,
}

fn ggml_type_name(id: u32) -> &'static str {
    match id {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        24 => "I8",
        25 => "I16",
        26 => "I32",
        27 => "I64",
        28 => "F64",
        29 => "IQ1_M",
        30 => "BF16",
        39 => "MXFP4",
        40 => "NVFP4",
        42 => "Q2_0",
        142 => "PQ2_0",
        143 => "PTQ1_0",
        _ => "UNKNOWN",
    }
}

fn is_supported_gguf_blocks_type(id: u32) -> bool {
    matches!(
        id,
        0 | 1 | 2 | 6 | 8 | 10 | 11 | 12 | 13 | 14 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 29 | 30 | 39 | 40 | 42 | 142 | 143
    )
}

fn parse_gguf_header(path: &Path) -> Result<ParsedGgufHeader, String> {
    let file = fs::File::open(path).map_err(|e| format!("无法打开 GGUF 文件：{e}"))?;
    let mut reader = BufReader::with_capacity(256 * 1024, file);
    let mut header = [0u8; 24];
    reader
        .read_exact(&mut header)
        .map_err(|_| "读取 GGUF 文件头失败（文件已截断）".to_string())?;
    if &header[0..4] != b"GGUF" {
        return Err("不是有效的 GGUF 文件".into());
    }
    let version = u32::from_le_bytes(header[4..8].try_into().unwrap_or([0; 4]));
    if version < 2 {
        return Err(format!("不支持的 GGUF 版本 v{version}（需 v2/v3）"));
    }
    let tensor_count = u64::from_le_bytes(header[8..16].try_into().unwrap_or([0; 8]));
    let kv_count = u64::from_le_bytes(header[16..24].try_into().unwrap_or([0; 8]));
    if tensor_count > 1_000_000 || kv_count > 100_000 {
        return Err("GGUF 文件头条目数异常".into());
    }

    fn read_exact_vec(r: &mut impl Read, len: usize) -> Result<Vec<u8>, String> {
        if len > 64 * 1024 * 1024 {
            return Err("GGUF 字符串字段过大".into());
        }
        let mut buf = vec![0u8; len];
        r.read_exact(&mut buf).map_err(|_| "GGUF 头部读取意外结束".to_string())?;
        Ok(buf)
    }
    fn skip_n(r: &mut impl Read, len: usize) -> Result<(), String> {
        let copied = std::io::copy(&mut r.by_ref().take(len as u64), &mut std::io::sink())
            .map_err(|e| format!("跳过 GGUF 字段失败：{e}"))?;
        if copied != len as u64 {
            return Err("GGUF 头部读取意外结束".into());
        }
        Ok(())
    }
    fn read_u32(r: &mut impl Read) -> Result<u32, String> {
        let b = read_exact_vec(r, 4)?;
        Ok(u32::from_le_bytes(b.try_into().unwrap_or([0; 4])))
    }
    fn read_u64(r: &mut impl Read) -> Result<u64, String> {
        let b = read_exact_vec(r, 8)?;
        Ok(u64::from_le_bytes(b.try_into().unwrap_or([0; 8])))
    }
    fn read_str(r: &mut impl Read) -> Result<String, String> {
        let len = read_u64(r)? as usize;
        let b = read_exact_vec(r, len)?;
        Ok(String::from_utf8_lossy(&b).to_string())
    }
    fn skip_str(r: &mut impl Read) -> Result<(), String> {
        let len = read_u64(r)? as usize;
        skip_n(r, len)
    }

    let mut kv_scalars = BTreeMap::new();
    let mut kv_array_lens = BTreeMap::new();

    for _ in 0..kv_count {
        let key = read_str(&mut reader)?;
        let vtype = read_u32(&mut reader)?;
        match vtype {
            8 => {
                const WANTED_STR_KEYS: &[&str] = &[
                    "general.architecture",
                    "general.name",
                    "general.basename",
                    "general.repo_url",
                    "general.url",
                    "general.base_model.0.repo_url",
                    "general.base_model.0.name",
                    "general.base_model.1.repo_url",
                    "tokenizer.chat_template",
                ];
                if WANTED_STR_KEYS.contains(&key.as_str()) {
                    let s = read_str(&mut reader)?;
                    kv_scalars.insert(key, GgufScalar::Str(s));
                } else {
                    skip_str(&mut reader)?;
                }
            }
            4 | 5 => {
                let v = read_u32(&mut reader)?;
                kv_scalars.insert(key, GgufScalar::U32(v));
            }
            10 | 11 => {
                let v = read_u64(&mut reader)?;
                kv_scalars.insert(key, GgufScalar::U64(v));
            }
            0 | 1 | 7 => skip_n(&mut reader, 1)?,
            2 | 3 => skip_n(&mut reader, 2)?,
            6 => skip_n(&mut reader, 4)?,
            12 => skip_n(&mut reader, 8)?,
            9 => {
                let arr_type = read_u32(&mut reader)?;
                let len = read_u64(&mut reader)?;
                if len > 2_000_000 {
                    return Err("GGUF 数组长度异常".into());
                }
                kv_array_lens.insert(key, len);
                for _ in 0..len {
                    if arr_type == 8 {
                        skip_str(&mut reader)?;
                    } else {
                        let elem_size = match arr_type {
                            0 | 1 | 7 => 1,
                            2 | 3 => 2,
                            4 | 5 | 6 => 4,
                            10 | 11 | 12 => 8,
                            _ => return Err(format!("不支持的 GGUF 数组元素类型 {arr_type}")),
                        };
                        skip_n(&mut reader, elem_size)?;
                    }
                }
            }
            _ => return Err(format!("不支持的 GGUF 值类型 {vtype}")),
        }
    }

    let mut tensors = Vec::with_capacity(tensor_count as usize);
    for _ in 0..tensor_count {
        let name = read_str(&mut reader)?;
        let rank = read_u32(&mut reader)?;
        if rank > 8 {
            return Err(format!("张量 {name} 维度异常：{rank}"));
        }
        let mut dims = Vec::with_capacity(rank as usize);
        for _ in 0..rank {
            dims.push(read_u64(&mut reader)?);
        }
        // GGUF 维度倒序为行优先
        dims.reverse();
        let type_id = read_u32(&mut reader)?;
        let _offset = read_u64(&mut reader)?;
        tensors.push((name, dims, type_id));
    }

    Ok(ParsedGgufHeader {
        kv_scalars,
        kv_array_lens,
        tensors,
    })
}

pub(super) fn extract_model_repo_from_url(raw: &str) -> Option<String> {
    let mut text = raw.trim();
    if text.is_empty() {
        return None;
    }
    if let Some((head, _)) = text.split_once(['?', '#']) {
        text = head;
    }
    text = text.trim_end_matches('/');
    for prefix in [
        "https://huggingface.co/",
        "http://huggingface.co/",
        "https://hf-mirror.com/",
        "http://hf-mirror.com/",
        "https://modelscope.cn/models/",
        "http://modelscope.cn/models/",
        "https://www.modelscope.cn/models/",
    ] {
        if let Some(rest) = text.strip_prefix(prefix) {
            text = rest;
            break;
        }
    }
    let parts: Vec<&str> = text.split('/').filter(|s| !s.is_empty()).collect();
    if parts.len() < 2 {
        return None;
    }
    // 忽略如 owner/repo/tree/main 或 ModelScope /files 之后的路径片段，仅提取两段 owner/repo
    if parts.len() > 2 && !matches!(parts[2], "tree" | "blob" | "resolve" | "files" | "summary") {
        return None;
    }
    let owner = parts[0];
    let repo = parts[1].trim_end_matches(".git");
    let valid_seg = |seg: &str| {
        !seg.is_empty()
            && seg != "."
            && seg != ".."
            && seg
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.')
    };
    if !valid_seg(owner) || !valid_seg(repo) {
        return None;
    }
    Some(format!("{owner}/{repo}"))
}

fn is_quant_only_repo(repo_id: &str) -> bool {
    let lower = repo_id.to_ascii_lowercase();
    lower.ends_with("-gguf") || lower.ends_with("_gguf")
}

pub(super) fn recommend_qwen_aux_repo(
    header: &ParsedGgufHeader,
    file_name: &str,
    hidden: u32,
    text_layers: u32,
) -> Option<String> {
    let get_str = |key: &str| match header.kv_scalars.get(key) {
        Some(GgufScalar::Str(s)) => s.trim(),
        _ => "",
    };

    // 1. 优先读取 GGUF 元数据写入的上游基座仓库 URL（如 Qwen/Qwen4-35B-A3B、Qwen/Qwen3.8-27B、ukisai/Swift-1.5-Qwen3.8-27b）
    for key in ["general.base_model.0.repo_url", "general.base_model.1.repo_url"] {
        if let Some(repo) = extract_model_repo_from_url(get_str(key)) {
            if !is_quant_only_repo(&repo) {
                return Some(repo);
            }
        }
    }

    let arch_lower = get_str("general.architecture").to_ascii_lowercase();
    // 2. 结合文件名与 GGUF 名称字段识别社区常见变体（Qwen4-35B-A3B / Swift-1.5 / Qwen3.8）
    let hint = format!(
        "{file_name} {} {} {} {}",
        get_str("general.name"),
        get_str("general.basename"),
        get_str("general.base_model.0.name"),
        get_str("general.repo_url"),
    )
    .to_ascii_lowercase();
    let tpl = get_str("tokenizer.chat_template");

    if arch_lower == "qwen4exp" {
        if (hidden, text_layers) == (2048, 40)
            || (hint.contains("qwen4") && (hint.contains("35b") || hint.contains("a3b")))
        {
            return Some("Qwen/Qwen4-35B-A3B".into());
        }
    }
    if arch_lower == "hy_v4_flash" {
        return Some("tencent/Hy4-flash".into());
    }

    if (hidden, text_layers) == (5120, 64) {
        if hint.contains("swift-1.5") || hint.contains("swift1.5") || hint.contains("swift_1.5") || hint.contains("swift") {
            return Some("ukisai/Swift-1.5-Qwen3.8-27b".into());
        }
        if hint.contains("qwen3.8")
            || hint.contains("qwen3_8")
            || hint.contains("qwen-3.8")
            || tpl.contains("resolved_reasoning_effort")
        {
            return Some("Qwen/Qwen3.8-27B".into());
        }
    }

    for key in ["general.repo_url", "general.url"] {
        if let Some(repo) = extract_model_repo_from_url(get_str(key)) {
            if !is_quant_only_repo(&repo) {
                return Some(repo);
            }
        }
    }

    // 3. 回退到按几何规模匹配的官方基座系列
    if arch_lower == "qwen4exp" && (hidden, text_layers) == (2048, 40) {
        return Some("Qwen/Qwen4-35B-A3B".into());
    }
    match (hidden, text_layers) {
        (1024, 24) => Some("Qwen/Qwen3.5-0.8B".into()),
        (2048, 24) => Some("Qwen/Qwen3.5-2B".into()),
        (2560, 32) => Some("Qwen/Qwen3.5-4B".into()),
        (4096, 32) => Some("Qwen/Qwen3.5-9B".into()),
        (5120, 64) => Some("Qwen/Qwen3.5-27B".into()),
        _ => None,
    }
}

pub(crate) fn inspect_gguf_for_ninfer_impl(path: &str) -> Result<NinferConvertInspection, String> {
    let target = Path::new(path);
    if !target.is_file() {
        return Err(format!("GGUF 文件不存在：{path}"));
    }

    let split_info = find_split_group_impl(target);
    let primary_path = split_info
        .as_ref()
        .map(|g| PathBuf::from(&g.primary_path))
        .unwrap_or_else(|| target.to_path_buf());

    let header = parse_gguf_header(&primary_path)?;
    let mut all_tensors = header.tensors.clone();
    let mut detected_ngram_path: Option<String> = None;
    if header
        .tensors
        .iter()
        .any(|(name, _, _)| name == "per_layer_token_embd.weight")
    {
        detected_ngram_path = Some(primary_path.to_string_lossy().to_string());
    }

    if let Some(ref group) = split_info {
        for part in &group.parts {
            let p = Path::new(part);
            if p != primary_path {
                if let Ok(part_hdr) = parse_gguf_header(p) {
                    if detected_ngram_path.is_none()
                        && part_hdr
                            .tensors
                            .iter()
                            .any(|(name, _, _)| name == "per_layer_token_embd.weight")
                    {
                        detected_ngram_path = Some(part.clone());
                    }
                    all_tensors.extend(part_hdr.tensors);
                }
            }
        }
    }

    let get_u32 = |keys: &[&str]| -> u32 {
        for k in keys {
            if let Some(val) = header.kv_scalars.get(*k) {
                match val {
                    GgufScalar::U32(v) => return *v,
                    GgufScalar::U64(v) => return *v as u32,
                    GgufScalar::Str(_) => {}
                }
            }
        }
        0
    };

    let raw_arch = match header.kv_scalars.get("general.architecture") {
        Some(GgufScalar::Str(s)) => s.clone(),
        _ => String::new(),
    };
    let arch_lower = raw_arch.to_lowercase();
    let is_qwen4 = arch_lower == "qwen4exp";

    let params_str = header
        .kv_scalars
        .get("general.parameter_count")
        .and_then(|v| match v {
            GgufScalar::U64(n) => Some(*n as f64),
            GgufScalar::U32(n) => Some(*n as f64),
            _ => None,
        })
        .map(|n| {
            if n >= 1e9 {
                format!("{:.1}B", n / 1e9)
            } else if n >= 1e6 {
                format!("{:.0}M", n / 1e6)
            } else {
                format!("{n:.0}")
            }
        })
        .unwrap_or_default();

    let hidden_size = get_u32(&[
        "qwen4exp.embedding_length",
        "qwen35.embedding_length",
        "qwen3_5.embedding_length",
        "deepseek41.embedding_length",
        "hy_v4_flash.embedding_length",
        "glm5-next.embedding_length",
        "inkling2_loop.embedding_length",
        "inkling2.embedding_length",
    ]);
    let intermediate_size = get_u32(&[
        "qwen4exp.expert_feed_forward_length",
        "qwen4exp.feed_forward_length",
        "qwen35.feed_forward_length",
        "qwen3_5.feed_forward_length",
        "deepseek41.expert_feed_forward_length",
        "hy_v4_flash.expert_feed_forward_length",
        "glm5-next.expert_feed_forward_length",
        "inkling2_loop.expert_feed_forward_length",
    ]);
    let block_count = get_u32(&[
        "qwen4exp.block_count",
        "qwen35.block_count",
        "qwen3_5.block_count",
        "deepseek41.block_count",
        "hy_v4_flash.block_count",
        "glm5-next.block_count",
        "inkling2_loop.block_count",
        "inkling2.block_count",
    ]);
    let attention_heads = get_u32(&[
        "qwen4exp.attention.head_count",
        "qwen35.attention.head_count",
        "qwen3_5.attention.head_count",
        "deepseek41.attention.head_count",
        "hy_v4_flash.attention.head_count",
        "glm5-next.attention.head_count",
        "inkling2_loop.attention.head_count",
    ]);
    let kv_heads = get_u32(&[
        "qwen4exp.attention.head_count_kv",
        "qwen35.attention.head_count_kv",
        "qwen3_5.attention.head_count_kv",
        "deepseek41.attention.head_count_kv",
        "hy_v4_flash.attention.head_count_kv",
        "glm5-next.attention.head_count_kv",
        "inkling2_loop.attention.head_count_kv",
    ]);
    let head_dim = get_u32(&[
        "qwen4exp.attention.key_length",
        "qwen35.attention.key_length",
        "qwen3_5.attention.key_length",
        "deepseek41.attention.key_length",
        "hy_v4_flash.attention.key_length",
        "glm5-next.attention.key_length",
        "inkling2_loop.attention.key_length",
    ]);
    let key_heads = get_u32(&[
        "qwen4exp.ssm.group_count",
        "qwen35.ssm.group_count",
        "qwen3_5.ssm.group_count",
    ]);
    let value_heads = get_u32(&[
        "qwen4exp.ssm.time_step_rank",
        "qwen35.ssm.time_step_rank",
        "qwen3_5.ssm.time_step_rank",
    ]);
    let state_size = get_u32(&[
        "qwen4exp.ssm.state_size",
        "qwen35.ssm.state_size",
        "qwen3_5.ssm.state_size",
    ]);
    let conv_kernel = get_u32(&[
        "qwen4exp.ssm.conv_kernel",
        "qwen35.ssm.conv_kernel",
        "qwen3_5.ssm.conv_kernel",
    ]);
    let interval = get_u32(&[
        "qwen4exp.full_attention_interval",
        "qwen35.full_attention_interval",
        "qwen3_5.full_attention_interval",
    ]);
    let expert_count = get_u32(&[
        "qwen4exp.expert_count",
        "qwen35.expert_count",
        "qwen3_5.expert_count",
        "qwen35moe.expert_count",
        "deepseek41.expert_count",
        "hy_v4_flash.expert_count",
        "glm5-next.expert_count",
        "inkling2_loop.expert_count",
    ]);
    let nextn_predict_layers = get_u32(&[
        "qwen4exp.nextn_predict_layers",
        "hy_v4_flash.nextn_predict_layers",
        "glm5-next.nextn_predict_layers",
    ]);
    let has_ple_kv = get_u32(&[
        "qwen4exp.ple.ngram_size",
        "qwen4exp.embedding_length_per_layer_input",
        "deepseek41.ple.ngram_size",
        "deepseek41.embedding_length_per_layer_input",
        "hy_v4_flash.ple.ngram_size",
        "hy_v4_flash.embedding_length_per_layer_input",
    ]) > 0;
    let has_ple_tensor = all_tensors.iter().any(|(n, _, _)| {
        n == "per_layer_token_embd.weight" || (n.starts_with("blk.") && n.contains(".ple."))
    });
    let is_engram_arch = matches!(arch_lower.as_str(), "deepseek41" | "hy_v4_flash");
    let requires_ngram =
        ((is_qwen4 && expert_count > 0) || is_engram_arch) && (has_ple_kv || has_ple_tensor);

    // 若模型需要 N-gram/Engram 表但同组未包含第 2 卷，顺手扫描同目录及其 ngram/、engram/ 子目录预填
    if requires_ngram && detected_ngram_path.is_none() {
        if let Some(parent) = primary_path.parent() {
            let mut search_dirs = vec![parent.to_path_buf()];
            if let Ok(entries) = fs::read_dir(parent) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.is_dir() {
                        if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                            let low = name.to_ascii_lowercase();
                            if low.contains("ngram") || low.contains("engram") || low == "ple" {
                                search_dirs.push(p);
                            }
                        }
                    }
                }
            }
            let mut ngram_cands: Vec<PathBuf> = Vec::new();
            for dir in search_dirs {
                if let Ok(entries) = fs::read_dir(dir) {
                    for entry in entries.flatten() {
                        let p = entry.path();
                        if p.is_file()
                            && p.file_name()
                                .and_then(|n| n.to_str())
                                .map(is_ngram_aux_filename)
                                .unwrap_or(false)
                        {
                            ngram_cands.push(p);
                        }
                    }
                }
            }
            ngram_cands.sort();
            if let Some(found) = ngram_cands.first() {
                detected_ngram_path = Some(found.to_string_lossy().to_string());
            }
        }
    }

    let vocab_size = all_tensors
        .iter()
        .find(|(name, _, _)| name == "token_embd.weight")
        .and_then(|(_, dims, _)| dims.first().copied())
        .unwrap_or(0) as u32;

    // -mtp 导出格式会把额外 MTP 块计入 block_count（如 Qwen3.5 64+1=65，Qwen4-35B-A3B 40+1=41），需还原真实文本层数
    let has_nextn_at = |idx: u32| {
        let prefix = format!("blk.{idx}.nextn.");
        all_tensors.iter().any(|(n, _, _)| n.starts_with(&prefix))
    };
    let mtp_at_last = block_count > 0 && has_nextn_at(block_count - 1);
    let mtp_at_next = block_count > 0 && has_nextn_at(block_count);
    let text_layers = if mtp_at_last {
        block_count.saturating_sub(nextn_predict_layers.max(1))
    } else {
        block_count
    };
    let has_mtp = mtp_at_last
        || mtp_at_next
        || all_tensors.iter().any(|(n, _, _)| n.contains(".nextn."));
    let has_chat_template = matches!(
        header.kv_scalars.get("tokenizer.chat_template"),
        Some(GgufScalar::Str(s)) if !s.trim().is_empty()
    );
    let has_tokenizer_kv = header
        .kv_array_lens
        .get("tokenizer.ggml.tokens")
        .copied()
        .unwrap_or(0)
        > 0;

    let mut unsupported_tensors = Vec::new();
    let mut has_ternary = false;
    for (name, _, type_id) in &all_tensors {
        if *type_id == 142 || *type_id == 143 {
            has_ternary = true;
        }
        if !is_supported_gguf_blocks_type(*type_id) {
            unsupported_tensors.push(format!("{name} ({})", ggml_type_name(*type_id)));
        }
    }

    let mut warnings = Vec::new();
    let mut block_reason: Option<String> = None;
    let mut split_block_reason: Option<String> = None;

    if let Some(ref group) = split_info {
        if !group.missing_parts.is_empty() {
            // Qwen4 MoE / DeepSeek41 / Hy4-flash 仅缺最后一卷时，最后一卷往往是共享 N-gram/Engram 表，允许在弹窗中手动指定外部文件
            let only_missing_last_ngram =
                requires_ngram && group.missing_parts.len() == 1 && group.missing_parts[0] == group.total;
            if only_missing_last_ngram {
                if detected_ngram_path.is_none() {
                    warnings.push(
                        "检测到第 2 卷（N-gram / Engram 嵌入表）不在当前分卷组内，请在下方手动指定本地 *-ngram-*.gguf 或另一套模型的 00002-of-00002.gguf".into(),
                    );
                }
            } else {
                let missing = group
                    .missing_parts
                    .iter()
                    .map(u32::to_string)
                    .collect::<Vec<_>>()
                    .join(", ");
                let msg = format!(
                    "分卷 GGUF 不完整：共 {} 卷，缺失第 {} 卷，请补齐后再转换",
                    group.total, missing
                );
                split_block_reason = Some(msg.clone());
                block_reason = Some(msg);
            }
        }
    }

    let mut recommended_recipe: Option<String> = None;

    if block_reason.is_none() {
        if is_qwen4 {
            if expert_count == 0 {
                block_reason = Some(
                    "检测到 Qwen4 稠密架构：上游 NInfer 仅支持 Qwen4 MoE GGUF（如 Qwen4-35B-A3B）直装，稠密 Qwen4 需从 Safetensors 权重转换".into(),
                );
            } else if hidden_size == 0 || text_layers == 0 || attention_heads == 0 || kv_heads == 0 {
                block_reason = Some(format!(
                    "Qwen4 MoE 几何元数据不完整（hidden={hidden_size}, layers={text_layers}, heads={attention_heads}/{kv_heads}）"
                ));
            } else if !unsupported_tensors.is_empty() {
                let sample = unsupported_tensors
                    .iter()
                    .take(3)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join("、");
                block_reason = Some(format!(
                    "包含 NInfer 暂不支持的张量格式（共 {} 个，如 {sample}）",
                    unsupported_tensors.len()
                ));
            } else {
                recommended_recipe = Some("qwen4_gguf".into());
            }
        } else if arch_lower == "qwen35moe" || expert_count > 0 {
            block_reason = Some(
                "检测到 Qwen3.5 MoE 混合专家架构：NInfer GGUF 直装暂仅支持 Qwen4 MoE（qwen4exp）与 Qwen3.5/3.6/3.8 稠密模型；该 GGUF 可直接使用 PolyStrata 或 llama.cpp 引擎运行"
                    .into(),
            );
        } else if arch_lower != "qwen35" && arch_lower != "qwen3_5" {
            block_reason = Some(format!(
                "当前架构「{}」暂不支持直转为 NInfer v3（当前支持 Qwen4 MoE `qwen4exp` 与 Qwen3.5 / Qwen3.6 / Qwen3.8 稠密架构 `qwen35`）",
                if raw_arch.is_empty() { "未知" } else { &raw_arch }
            ));
        } else {
            let valid_heads = matches!((attention_heads, kv_heads), (8, 2) | (16, 4) | (24, 4));
            let valid_value_heads = matches!(value_heads, 16 | 32 | 48);
            if !valid_heads
                || head_dim != 256
                || state_size != 128
                || conv_kernel != 4
                || key_heads != 16
                || !valid_value_heads
                || hidden_size == 0
                || hidden_size % 128 != 0
                || interval != 4
            {
                block_reason = Some(format!(
                    "模型几何参数与 Qwen3.5 稠密 NInfer 内核要求不匹配（heads={attention_heads}/{kv_heads}, head_dim={head_dim}, ssm={key_heads}/{value_heads}/{state_size}, interval={interval}）"
                ));
            } else if !unsupported_tensors.is_empty() {
                let sample = unsupported_tensors
                    .iter()
                    .take(3)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join("、");
                block_reason = Some(format!(
                    "包含 NInfer gguf_blocks_v1 暂不支持的张量格式（共 {} 个，如 {sample}）；当前支持 Q4_0 / Q5_0 / Q8_0 / Q2_K~Q6_K / IQ1_S~IQ4_XS / MXFP4 / NVFP4 等标准块格式",
                    unsupported_tensors.len()
                ));
            } else {
                recommended_recipe = Some(
                    if hidden_size == 5120 && text_layers == 64 {
                        "qwen3_8_27b_gguf".into()
                    } else {
                        "qwen3_5_dense_gguf".into()
                    },
                );
            }
        }
    }

    if has_ternary {
        warnings.push("检测到三值量化（PQ2_0 / PTQ1_0）张量，转换时需按三值模型匹配配置".into());
    }
    if !has_chat_template {
        warnings.push("GGUF 内未检测到 tokenizer.chat_template，自动重构时将使用内置 Qwen3.8 默认对话模板".into());
    }
    if !has_tokenizer_kv {
        warnings.push("GGUF 内未检测到词表元数据，请通过「在线拉取配置」或「本地 HF 目录」提供分词器文件".into());
    }

    // --- Basalt (.basalt) 兼容性预检 ---
    let mut basalt_warnings = Vec::new();
    let mut basalt_block_reason: Option<String> = split_block_reason;
    let is_basalt_arch = matches!(
        arch_lower.as_str(),
        "qwen4exp" | "deepseek41" | "hy_v4_flash" | "glm5-next" | "inkling2_loop" | "inkling2"
    );
    let basalt_needs_hf_dir = arch_lower == "hy_v4_flash";

    // Basalt Qwen4 NativeDense / verify CUDA Graph 仅支持量化投影矩阵，不支持 BF16 / F16 / F32（例如 ISTA-DASLab GSQ-RCO 的 BF16 attn_k / attn_v）
    const QWEN4_BASALT_NATIVE_PROJ_SUFFIXES: &[&str] = &[
        ".attn_qkv.weight",
        ".attn_gate.weight",
        ".ssm_out.weight",
        ".attn_q.weight",
        ".attn_k.weight",
        ".attn_v.weight",
        ".attn_output.weight",
        ".ffn_gate_shexp.weight",
        ".ffn_up_shexp.weight",
        ".ffn_down_shexp.weight",
        ".ffn_gate.weight",
        ".ffn_up.weight",
        ".ffn_down.weight",
    ];
    let mut basalt_bf16_proj_tensors = Vec::new();
    if is_qwen4 {
        for (name, dims, type_id) in &all_tensors {
            if !matches!(*type_id, 0 | 1 | 30) || dims.len() != 2 {
                continue;
            }
            if !QWEN4_BASALT_NATIVE_PROJ_SUFFIXES.iter().any(|s| name.ends_with(s)) {
                continue;
            }
            let Some(rest) = name.strip_prefix("blk.") else {
                continue;
            };
            let Some((layer_s, _)) = rest.split_once('.') else {
                continue;
            };
            let Ok(layer_idx) = layer_s.parse::<u32>() else {
                continue;
            };
            if text_layers > 0 && layer_idx >= text_layers {
                continue;
            }
            basalt_bf16_proj_tensors.push(format!("{name} ({})", ggml_type_name(*type_id)));
        }
        basalt_bf16_proj_tensors.sort();
    }

    if basalt_block_reason.is_none() {
        if !is_basalt_arch {
            if arch_lower == "qwen35" || arch_lower == "qwen3_5" {
                basalt_block_reason = Some(
                    "Basalt 暂不支持从 Qwen3.5 / 3.8 稠密 GGUF 直接转换（需 NVFP4 Safetensors 权重），请切换到 NInfer (.ninfer) 格式".into(),
                );
            } else {
                basalt_block_reason = Some(format!(
                    "当前架构「{}」暂不支持从 GGUF 直转为 Basalt (.basalt)（支持 qwen4exp / deepseek41 / hy_v4_flash / glm5-next / inkling2_loop）",
                    if raw_arch.is_empty() { "未知" } else { &raw_arch }
                ));
            }
        } else if !has_tokenizer_kv {
            basalt_block_reason = Some(
                "GGUF 内缺少 tokenizer.ggml.tokens 词表元数据，Basalt GGUF 转换需要 GGUF 自带完整分词器元数据".into(),
            );
        }
    }

    if is_basalt_arch {
        if requires_ngram && detected_ngram_path.is_none() {
            basalt_warnings.push(
                "未自动发现 N-gram / Engram 嵌入表分卷，请在下方附件清单中手动指定 *-ngram-*.gguf / 00002 分卷，或在高级选项通过参考 BASE.basalt 复用".into(),
            );
        }
        if basalt_needs_hf_dir {
            basalt_warnings.push(
                "Hy4-flash 转换需要提供官方 HF 目录（包含 config.json 与 LICENSE 文件）".into(),
            );
        }
    }

    let file_name = primary_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");

    let recommended_dflash2_repo = if is_qwen4 && hidden_size == 2048 && text_layers == 40 {
        Some("RadixArk/Qwen4-35B-A3B-Dflash2".into())
    } else {
        None
    };

    Ok(NinferConvertInspection {
        compatible: block_reason.is_none(),
        block_reason,
        warnings,
        basalt_compatible: basalt_block_reason.is_none(),
        basalt_block_reason,
        basalt_warnings,
        basalt_needs_hf_dir,
        basalt_bf16_proj_tensors,
        architecture: raw_arch,
        parameters: params_str,
        hidden_size,
        intermediate_size,
        block_count: text_layers,
        attention_heads,
        kv_heads,
        head_dim,
        key_heads,
        value_heads,
        vocab_size,
        has_mtp,
        has_chat_template,
        has_tokenizer_kv,
        is_moe: expert_count > 0 || arch_lower == "qwen35moe",
        expert_count,
        requires_ngram,
        detected_ngram_path,
        recommended_recipe,
        recommended_hf_repo: recommend_qwen_aux_repo(&header, file_name, hidden_size, text_layers),
        recommended_dflash2_repo,
        detected_dflash2_path: None,
        split_info,
        unsupported_tensors,
        tensor_count: all_tensors.len(),
    })
}

fn cache_parent_dir(app: &AppHandle, config: &AppConfig) -> Result<PathBuf, String> {
    Ok(config
        .ninfer_converter_dir
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|p| Path::new(p).parent().map(Path::to_path_buf))
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(cookllm_install_dir(app)?))
}

fn is_valid_dflash2_dir(dir: &Path) -> bool {
    let cfg = dir.join("config.json");
    let weights = dir.join("model.safetensors");
    let part = dir.join("model.safetensors.part");
    cfg.is_file()
        && weights.is_file()
        && !part.exists()
        && fs::metadata(&weights).map(|m| m.len() > 1024).unwrap_or(false)
}

#[tauri::command]
pub(crate) async fn inspect_gguf_for_ninfer(
    app: AppHandle,
    path: String,
) -> Result<NinferConvertInspection, String> {
    let dflash2_base = read_config(&app)
        .ok()
        .and_then(|cfg| cache_parent_dir(&app, &cfg).ok())
        .map(|p| p.join("dflash2_cache"));
    tauri::async_runtime::spawn_blocking(move || {
        let mut insp = inspect_gguf_for_ninfer_impl(&path)?;
        if let (Some(base), Some(repo)) = (dflash2_base, insp.recommended_dflash2_repo.as_deref()) {
            let candidate = base.join(sanitize_repo_dir(repo));
            if is_valid_dflash2_dir(&candidate) {
                insp.detected_dflash2_path = Some(candidate.to_string_lossy().to_string());
            }
        }
        Ok(insp)
    })
    .await
    .map_err(|e| format!("预检任务中断：{e}"))?
}

fn sanitize_repo_dir(repo: &str) -> String {
    repo.trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn fetch_small_text_file(
    client: &reqwest::blocking::Client,
    url: &str,
    hf_token: &str,
    is_ms: bool,
) -> Result<Option<Vec<u8>>, String> {
    let attempt = |c: &reqwest::blocking::Client, u: &str| -> Result<Option<Vec<u8>>, String> {
        let mut req = c
            .get(u)
            .header("user-agent", HF_UA)
            .timeout(std::time::Duration::from_secs(30));
        if !is_ms
            && !hf_token.trim().is_empty()
            && (u.starts_with("https://huggingface.co") || u.contains("hf-mirror.com"))
        {
            req = req.bearer_auth(hf_token.trim());
        }
        let resp = req.send().map_err(|e| e.to_string())?;
        let code = resp.status().as_u16();
        if code == 404 {
            return Ok(None);
        }
        if !resp.status().is_success() {
            return Err(format!("HTTP {code}"));
        }
        let bytes = resp.bytes().map_err(|e| e.to_string())?;
        Ok(Some(bytes.to_vec()))
    };

    if is_ms {
        with_ms_net_fallback(client, url, attempt).map_err(|errs| errs.join("；"))
    } else {
        with_net_fallback(client, url, true, attempt).map_err(|errs| errs.join("；"))
    }
}

#[tauri::command]
pub(crate) async fn fetch_hf_aux_configs(
    app: AppHandle,
    repo: String,
    source: Option<String>,
) -> Result<NinferAuxConfigFetchResult, String> {
    let repo_id = extract_model_repo_from_url(&repo).ok_or_else(|| {
        "请输入有效的模型仓库 ID 或 URL（例如 Qwen/Qwen3.8-27B 或 ukisai/Swift-1.5-Qwen3.8-27b）"
            .to_string()
    })?;
    let src = source
        .as_deref()
        .unwrap_or("hf")
        .trim()
        .to_ascii_lowercase();
    let is_ms = src == "ms" || src == "modelscope";

    let config = read_config(&app)?;
    let network = config.network.clone().unwrap_or_default();
    let hf_token = config.hf_token.clone().unwrap_or_default();
    let aux_base = config
        .ninfer_converter_dir
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|p| Path::new(p).parent().map(Path::to_path_buf))
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(cookllm_install_dir(&app)?);
    let cache_root = aux_base
        .join("ninfer_aux_cache")
        .join(sanitize_repo_dir(&repo_id));

    tauri::async_runtime::spawn_blocking(move || {
        ensure_dir_writable(&cache_root, "创建配置缓存目录")?;
        // 清理同仓库旧缓存中的辅助文件，避免残留不同变体的 chat_template / json
        for old_name in AUX_REQUIRED_FILES.iter().chain(AUX_OPTIONAL_FILES.iter()) {
            let p = cache_root.join(old_name);
            if p.is_file() {
                let _ = fs::remove_file(p);
            }
        }
        let client = build_net_client(&network)?;

        let mut downloaded_files = Vec::new();
        let mut missing_required = Vec::new();

        for name in AUX_REQUIRED_FILES.iter().chain(AUX_OPTIONAL_FILES.iter()) {
            let url = if is_ms {
                format!(
                    "https://modelscope.cn/api/v1/models/{repo_id}/repo?Revision=master&FilePath={name}"
                )
            } else {
                format!("https://huggingface.co/{repo_id}/resolve/main/{name}")
            };
            let fetched = fetch_small_text_file(&client, &url, &hf_token, is_ms)?;
            if let Some(bytes) = fetched {
                let dest = cache_root.join(name);
                fs::write(&dest, &bytes).map_err(|e| format!("写入 {name} 失败：{e}"))?;
                downloaded_files.push((*name).to_string());
            } else if AUX_REQUIRED_FILES.contains(name) {
                missing_required.push((*name).to_string());
            }
        }

        // Qwen4 MoE 等仓库将标准 BPE tokenizer.json / tokenizer_config.json / chat_template.jinja 放在 tokenizer-compat/ 子目录
        if !cache_root.join("tokenizer.json").is_file() {
            for compat_name in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"] {
                let rel = format!("tokenizer-compat/{compat_name}");
                let url = if is_ms {
                    format!(
                        "https://modelscope.cn/api/v1/models/{repo_id}/repo?Revision=master&FilePath={rel}"
                    )
                } else {
                    format!("https://huggingface.co/{repo_id}/resolve/main/{rel}")
                };
                if let Ok(Some(bytes)) = fetch_small_text_file(&client, &url, &hf_token, is_ms) {
                    let dest = cache_root.join(compat_name);
                    fs::write(&dest, &bytes)
                        .map_err(|e| format!("写入 {compat_name} 失败：{e}"))?;
                    if !downloaded_files.iter().any(|f| f == compat_name) {
                        downloaded_files.push(compat_name.to_string());
                    }
                    missing_required.retain(|m| m != compat_name);
                }
            }
        }

        // 若未单独提供 chat_template.jinja，尝试从 tokenizer_config.json 中提取 chat_template 字段
        if !cache_root.join("chat_template.jinja").is_file() {
            if let Ok(tok_cfg_raw) = fs::read_to_string(cache_root.join("tokenizer_config.json")) {
                if let Ok(tok_cfg) = serde_json::from_str::<serde_json::Value>(&tok_cfg_raw) {
                    if let Some(tpl) = tok_cfg.get("chat_template").and_then(|v| v.as_str()) {
                        if !tpl.trim().is_empty()
                            && fs::write(cache_root.join("chat_template.jinja"), tpl).is_ok()
                        {
                            downloaded_files.push("chat_template.jinja".into());
                        }
                    }
                }
            }
        }

        let _ = hf_mirror_url; // keep explicit reference aligned with system.rs usage
        Ok(NinferAuxConfigFetchResult {
            dir: cache_root.to_string_lossy().to_string(),
            repo: repo_id,
            source: if is_ms { "ms".into() } else { "hf".into() },
            files: downloaded_files,
            missing_required,
        })
    })
    .await
    .map_err(|e| format!("拉取配置文件任务中断：{e}"))?
}

fn emit_dflash2_dl_progress(
    app: &AppHandle,
    phase: &str,
    percent: u32,
    downloaded: u64,
    total: u64,
    speed_bps: u64,
    message: impl Into<String>,
) {
    let _ = app.emit(
        "dflash2-download-progress",
        NinferConverterDownloadProgress {
            phase: phase.into(),
            percent: percent.min(100),
            downloaded,
            total,
            speed_bps,
            message: message.into(),
        },
    );
}

fn fetch_small_text_file_with_channel(
    client: &reqwest::blocking::Client,
    url: &str,
    hf_token: &str,
    is_ms: bool,
    cancel: Option<&AtomicBool>,
) -> Result<(Option<Vec<u8>>, reqwest::blocking::Client, String), String> {
    let attempt = |c: &reqwest::blocking::Client, u: &str| -> Result<(Option<Vec<u8>>, reqwest::blocking::Client, String), String> {
        if cancel.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return Err("下载已取消".into());
        }
        let mut req = c
            .get(u)
            .header("user-agent", HF_UA)
            .timeout(Duration::from_secs(20));
        if !is_ms
            && !hf_token.trim().is_empty()
            && (u.starts_with("https://huggingface.co") || u.contains("hf-mirror.com"))
        {
            req = req.bearer_auth(hf_token.trim());
        }
        let resp = req.send().map_err(|e| e.to_string())?;
        if cancel.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return Err("下载已取消".into());
        }
        let code = resp.status().as_u16();
        if code == 404 {
            return Ok((None, c.clone(), u.to_string()));
        }
        if !resp.status().is_success() {
            return Err(format!("HTTP {code}"));
        }
        let bytes = resp.bytes().map_err(|e| e.to_string())?;
        Ok((Some(bytes.to_vec()), c.clone(), u.to_string()))
    };

    if is_ms {
        with_ms_net_fallback(client, url, attempt).map_err(|errs| errs.join("；"))
    } else {
        with_net_fallback(client, url, true, attempt).map_err(|errs| errs.join("；"))
    }
}

fn stream_download_dflash2_file(
    cancel: &AtomicBool,
    client: &reqwest::blocking::Client,
    url: &str,
    hf_token: &str,
    is_ms: bool,
    dest: &Path,
    app: &AppHandle,
) -> Result<u64, String> {
    if cancel.load(Ordering::Relaxed) {
        return Err("下载已取消".into());
    }
    emit_dflash2_dl_progress(app, "download", 0, 0, 0, 0, "正在连接下载 DFlash 2 草稿权重...");
    let mut req = client
        .get(url)
        .header("user-agent", HF_UA)
        .timeout(Duration::from_secs(3600));
    if !is_ms
        && !hf_token.trim().is_empty()
        && (url.starts_with("https://huggingface.co") || url.contains("hf-mirror.com"))
    {
        req = req.bearer_auth(hf_token.trim());
    }
    let mut response = req.send().map_err(|e| format!("下载请求失败：{e}"))?;
    if cancel.load(Ordering::Relaxed) {
        return Err("下载已取消".into());
    }
    if !response.status().is_success() {
        return Err(format!("HTTP {}", response.status().as_u16()));
    }
    let total = response.content_length().unwrap_or(0);
    let mut file = fs::File::create(dest).map_err(|e| format!("创建临时文件失败：{e}"))?;
    let mut downloaded: u64 = 0;
    let mut buffer = [0u8; 128 * 1024];
    let start_ms = now_ms();
    let mut last_emit_ms = start_ms;
    let mut last_speed_ms = start_ms;
    let mut last_speed_bytes = 0u64;
    let mut speed_bps = 0u64;

    loop {
        if cancel.load(Ordering::Relaxed) {
            drop(file);
            let _ = fs::remove_file(dest);
            return Err("下载已取消".into());
        }
        let n = response
            .read(&mut buffer)
            .map_err(|e| format!("下载读取中断：{e}"))?;
        if n == 0 {
            break;
        }
        file.write_all(&buffer[..n])
            .map_err(|e| format!("写入临时文件失败：{e}"))?;
        downloaded += n as u64;
        let now = now_ms();
        let dt = now.saturating_sub(last_speed_ms);
        if dt >= 500 {
            let instant = downloaded.saturating_sub(last_speed_bytes) * 1000 / dt;
            speed_bps = if speed_bps == 0 {
                instant
            } else {
                (speed_bps * 3 + instant * 7) / 10
            };
            last_speed_ms = now;
            last_speed_bytes = downloaded;
        }
        if now.saturating_sub(last_emit_ms) >= 200 {
            let percent = if total > 0 {
                ((downloaded as f64 / total as f64) * 100.0) as u32
            } else {
                0
            };
            let msg = if total > 0 {
                format!(
                    "{:.1} MB / {:.1} MB",
                    downloaded as f64 / (1024.0 * 1024.0),
                    total as f64 / (1024.0 * 1024.0)
                )
            } else {
                format!("{:.1} MB", downloaded as f64 / (1024.0 * 1024.0))
            };
            if !cancel.load(Ordering::Relaxed) {
                emit_dflash2_dl_progress(app, "download", percent, downloaded, total, speed_bps, msg);
            }
            last_emit_ms = now;
        }
    }
    file.flush().map_err(|e| e.to_string())?;
    if cancel.load(Ordering::Relaxed) {
        drop(file);
        let _ = fs::remove_file(dest);
        return Err("下载已取消".into());
    }
    emit_dflash2_dl_progress(app, "done", 100, downloaded, total, 0, "DFlash 2 草稿权重已就绪");
    Ok(downloaded)
}

#[tauri::command]
pub(crate) async fn download_dflash2_drafter(
    app: AppHandle,
    repo: String,
    source: Option<String>,
) -> Result<NinferAuxConfigFetchResult, String> {
    let repo_id = extract_model_repo_from_url(&repo).ok_or_else(|| {
        "请输入有效的 DFlash 2 仓库 ID（如 RadixArk/Qwen4-35B-A3B-Dflash2）".to_string()
    })?;
    let src = source
        .as_deref()
        .unwrap_or("hf")
        .trim()
        .to_ascii_lowercase();
    let is_ms = src == "ms" || src == "modelscope";

    let config = read_config(&app)?;
    let network = config.network.clone().unwrap_or_default();
    let hf_token = config.hf_token.clone().unwrap_or_default();
    let cache_root = cache_parent_dir(&app, &config)?
        .join("dflash2_cache")
        .join(sanitize_repo_dir(&repo_id));

    let cancel = Arc::new(AtomicBool::new(false));
    if let Ok(mut guard) = DFLASH2_ACTIVE_CANCEL.lock() {
        if let Some(prev) = guard.replace(cancel.clone()) {
            prev.store(true, Ordering::Relaxed);
        }
    }

    let cancel_wait = cancel.clone();
    let res = tauri::async_runtime::spawn_blocking(move || {
        if is_valid_dflash2_dir(&cache_root) {
            emit_dflash2_dl_progress(&app, "done", 100, 0, 0, 0, "已复用本地 DFlash 2 缓存");
            return Ok(NinferAuxConfigFetchResult {
                dir: cache_root.to_string_lossy().to_string(),
                repo: repo_id,
                source: if is_ms { "ms".into() } else { "hf".into() },
                files: vec!["config.json".into(), "model.safetensors".into()],
                missing_required: Vec::new(),
            });
        }

        ensure_dir_writable(&cache_root, "创建 DFlash 2 缓存目录")?;
        let client = build_net_client(&network)?;

        let (tx, rx) = mpsc::channel::<Result<NinferAuxConfigFetchResult, String>>();
        let cancel_worker = cancel_wait.clone();
        let app_worker = app.clone();

        std::thread::spawn(move || {
            let work = (|| -> Result<NinferAuxConfigFetchResult, String> {
                emit_dflash2_dl_progress(&app_worker, "download", 0, 0, 0, 0, "正在拉取 DFlash 2 config.json...");
                let cfg_url = if is_ms {
                    format!("https://modelscope.cn/api/v1/models/{repo_id}/repo?Revision=master&FilePath=config.json")
                } else {
                    format!("https://huggingface.co/{repo_id}/resolve/main/config.json")
                };
                let (cfg_opt, winning_client, winning_cfg_url) = fetch_small_text_file_with_channel(
                    &client,
                    &cfg_url,
                    &hf_token,
                    is_ms,
                    Some(cancel_worker.as_ref()),
                )?;
                if cancel_worker.load(Ordering::Relaxed) {
                    return Err("下载已取消".into());
                }
                let cfg_bytes = cfg_opt
                    .ok_or_else(|| format!("仓库 {repo_id} 中未找到 config.json"))?;
                fs::write(cache_root.join("config.json"), &cfg_bytes)
                    .map_err(|e| format!("写入 config.json 失败：{e}"))?;

                let weights_url = if is_ms {
                    format!("https://modelscope.cn/api/v1/models/{repo_id}/repo?Revision=master&FilePath=model.safetensors")
                } else {
                    format!("https://huggingface.co/{repo_id}/resolve/main/model.safetensors")
                };
                // 优先复用刚拉通 config.json 的同一通道（如 hf-mirror / 本地代理），避免再次撞上被阻断的直连通道
                let preferred_weights_url = if !is_ms && winning_cfg_url.contains("hf-mirror.com") {
                    hf_mirror_url(&weights_url).unwrap_or_else(|| weights_url.clone())
                } else {
                    weights_url.clone()
                };

                let part_path = cache_root.join(format!("model.safetensors.{}.part", now_ms()));
                let final_path = cache_root.join("model.safetensors");

                let first_try = stream_download_dflash2_file(
                    cancel_worker.as_ref(),
                    &winning_client,
                    &preferred_weights_url,
                    &hf_token,
                    is_ms,
                    &part_path,
                    &app_worker,
                );
                let dl_ok = match first_try {
                    Ok(_) => Ok(()),
                    Err(first_err) => {
                        let _ = fs::remove_file(&part_path);
                        if cancel_worker.load(Ordering::Relaxed) {
                            Err("下载已取消".into())
                        } else {
                            let fallback = if is_ms {
                                with_ms_net_fallback(&client, &weights_url, |c, u| {
                                    stream_download_dflash2_file(
                                        cancel_worker.as_ref(),
                                        c,
                                        u,
                                        &hf_token,
                                        true,
                                        &part_path,
                                        &app_worker,
                                    )
                                })
                            } else {
                                with_net_fallback(&client, &weights_url, true, |c, u| {
                                    stream_download_dflash2_file(
                                        cancel_worker.as_ref(),
                                        c,
                                        u,
                                        &hf_token,
                                        false,
                                        &part_path,
                                        &app_worker,
                                    )
                                })
                            };
                            match fallback {
                                Ok(_) => Ok(()),
                                Err(errors) => {
                                    let _ = fs::remove_file(&part_path);
                                    if cancel_worker.load(Ordering::Relaxed) {
                                        Err("下载已取消".into())
                                    } else {
                                        Err(format!("下载 DFlash 2 失败（{first_err}；{}）", errors.join("；")))
                                    }
                                }
                            }
                        }
                    }
                };
                dl_ok?;

                if cancel_worker.load(Ordering::Relaxed) {
                    let _ = fs::remove_file(&part_path);
                    return Err("下载已取消".into());
                }
                if final_path.exists() {
                    let _ = fs::remove_file(&final_path);
                }
                fs::rename(&part_path, &final_path)
                    .map_err(|e| format!("保存 model.safetensors 失败：{e}"))?;

                Ok(NinferAuxConfigFetchResult {
                    dir: cache_root.to_string_lossy().to_string(),
                    repo: repo_id,
                    source: if is_ms { "ms".into() } else { "hf".into() },
                    files: vec!["config.json".into(), "model.safetensors".into()],
                    missing_required: Vec::new(),
                })
            })();
            let _ = tx.send(work);
        });

        // 每 80ms 轮询一次取消信号：即使底层 socket 阻塞在连接/TLS 握手，也能瞬间响应「取消下载」
        loop {
            if cancel_wait.load(Ordering::Relaxed) {
                return Err("[COOKLLM_CANCELLED] 下载已取消".into());
            }
            match rx.recv_timeout(Duration::from_millis(80)) {
                Ok(result) => return result,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err("下载 DFlash 2 任务异常结束".into());
                }
            }
        }
    })
    .await
    .map_err(|e| format!("下载 DFlash 2 任务中断：{e}"))?;

    if let Ok(mut guard) = DFLASH2_ACTIVE_CANCEL.lock() {
        if guard.as_ref().is_some_and(|cur| Arc::ptr_eq(cur, &cancel)) {
            *guard = None;
        }
    }
    res
}

#[tauri::command]
pub(crate) fn cancel_dflash2_download() -> Result<(), String> {
    if let Ok(guard) = DFLASH2_ACTIVE_CANCEL.lock() {
        if let Some(flag) = guard.as_ref() {
            flag.store(true, Ordering::Relaxed);
        }
    }
    Ok(())
}
