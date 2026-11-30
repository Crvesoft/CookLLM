//! GGUF 深度预检（转换前门禁）与 HF / ModelScope 轻量辅助配置拉取。

use std::{
    collections::BTreeMap,
    fs,
    io::{BufReader, Read},
    path::{Path, PathBuf},
};
use tauri::AppHandle;

use crate::config::read_config;
use crate::find_split_group_impl;
use crate::system::{build_net_client, hf_mirror_url, with_ms_net_fallback, with_net_fallback, HF_UA};

use super::{
    cookllm_install_dir, ensure_dir_writable, NinferAuxConfigFetchResult, NinferConvertInspection,
    AUX_OPTIONAL_FILES, AUX_REQUIRED_FILES,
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
        142 => "PQ2_0",
        143 => "PTQ1_0",
        _ => "UNKNOWN",
    }
}

fn is_supported_gguf_blocks_type(id: u32) -> bool {
    matches!(
        id,
        0 | 1 | 8 | 10 | 11 | 12 | 13 | 14 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 29 | 30 | 142 | 143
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

    // 1. 优先读取 GGUF 元数据写入的上游基座仓库 URL（如 Qwen/Qwen3.8-27B、ukisai/Swift-1.5-Qwen3.8-27b）
    for key in ["general.base_model.0.repo_url", "general.base_model.1.repo_url"] {
        if let Some(repo) = extract_model_repo_from_url(get_str(key)) {
            if !is_quant_only_repo(&repo) {
                return Some(repo);
            }
        }
    }

    // 2. 结合文件名与 GGUF 名称字段识别社区常见变体（Swift-1.5 / Qwen3.8）
    let hint = format!(
        "{file_name} {} {} {} {}",
        get_str("general.name"),
        get_str("general.basename"),
        get_str("general.base_model.0.name"),
        get_str("general.repo_url"),
    )
    .to_ascii_lowercase();
    let tpl = get_str("tokenizer.chat_template");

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

    if let Some(ref group) = split_info {
        for part in &group.parts {
            let p = Path::new(part);
            if p != primary_path {
                if let Ok(part_hdr) = parse_gguf_header(p) {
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

    let hidden_size = get_u32(&["qwen35.embedding_length", "qwen3_5.embedding_length"]);
    let intermediate_size = get_u32(&["qwen35.feed_forward_length", "qwen3_5.feed_forward_length"]);
    let block_count = get_u32(&["qwen35.block_count", "qwen3_5.block_count"]);
    let attention_heads = get_u32(&["qwen35.attention.head_count", "qwen3_5.attention.head_count"]);
    let kv_heads = get_u32(&["qwen35.attention.head_count_kv", "qwen3_5.attention.head_count_kv"]);
    let head_dim = get_u32(&["qwen35.attention.key_length", "qwen3_5.attention.key_length"]);
    let key_heads = get_u32(&["qwen35.ssm.group_count", "qwen3_5.ssm.group_count"]);
    let value_heads = get_u32(&["qwen35.ssm.time_step_rank", "qwen3_5.ssm.time_step_rank"]);
    let state_size = get_u32(&["qwen35.ssm.state_size", "qwen3_5.ssm.state_size"]);
    let conv_kernel = get_u32(&["qwen35.ssm.conv_kernel", "qwen3_5.ssm.conv_kernel"]);
    let interval = get_u32(&["qwen35.full_attention_interval", "qwen3_5.full_attention_interval"]);
    let expert_count = get_u32(&["qwen35.expert_count", "qwen3_5.expert_count", "qwen35moe.expert_count"]);

    let vocab_size = all_tensors
        .iter()
        .find(|(name, _, _)| name == "token_embd.weight")
        .and_then(|(_, dims, _)| dims.first().copied())
        .unwrap_or(0) as u32;

    // -mtp 导出格式会把额外 MTP 块计入 qwen35.block_count（如 64 层文本 + blk.64.nextn = 65），需还原真实文本层数
    let mtp_at = |idx: u32| format!("blk.{idx}.nextn.eh_proj.weight");
    let mtp_at_last =
        block_count > 0 && all_tensors.iter().any(|(n, _, _)| n == &mtp_at(block_count - 1));
    let mtp_at_next =
        block_count > 0 && all_tensors.iter().any(|(n, _, _)| n == &mtp_at(block_count));
    let text_layers = if mtp_at_last {
        block_count - 1
    } else {
        block_count
    };
    let has_mtp = mtp_at_last
        || mtp_at_next
        || all_tensors
            .iter()
            .any(|(n, _, _)| n.ends_with(".nextn.eh_proj.weight"));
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

    if let Some(ref group) = split_info {
        if !group.missing_parts.is_empty() {
            let missing = group
                .missing_parts
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            block_reason = Some(format!(
                "分卷 GGUF 不完整：共 {} 卷，缺失第 {} 卷，请补齐后再转换",
                group.total, missing
            ));
        }
    }

    if block_reason.is_none() {
        if arch_lower == "qwen35moe" || expert_count > 0 {
            block_reason = Some(
                "检测到 Qwen3.5 MoE 混合专家架构：NInfer GGUF 直装配方仅支持稠密模型；MoE 模型可直接使用 KVMem v0.19.1 的 PolyStrata 或 llama.cpp 引擎运行该 GGUF"
                    .into(),
            );
        } else if arch_lower != "qwen35" && arch_lower != "qwen3_5" {
            block_reason = Some(format!(
                "当前架构「{}」暂不支持直转为 NInfer v3（仅支持 Qwen3.5 / Qwen3.6 / Qwen3.8 稠密架构 qwen35）",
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
                    "包含 NInfer gguf_blocks_v1 暂不支持的张量格式（共 {} 个，如 {sample}）；当前仅支持 Q8_0 / Q2_K~Q6_K / IQ1_S~IQ4_XS 等标准块格式",
                    unsupported_tensors.len()
                ));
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

    let file_name = primary_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");

    Ok(NinferConvertInspection {
        compatible: block_reason.is_none(),
        block_reason,
        warnings,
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
        recommended_hf_repo: recommend_qwen_aux_repo(&header, file_name, hidden_size, text_layers),
        split_info,
        unsupported_tensors,
        tensor_count: all_tensors.len(),
    })
}

#[tauri::command]
pub(crate) async fn inspect_gguf_for_ninfer(path: String) -> Result<NinferConvertInspection, String> {
    tauri::async_runtime::spawn_blocking(move || inspect_gguf_for_ninfer_impl(&path))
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
