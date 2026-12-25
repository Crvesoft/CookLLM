use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex, OnceLock,
    },
};

use tauri::{AppHandle, Emitter, Manager, State};
use tauri_plugin_dialog::DialogExt;

use crate::config::{read_config, AppConfig};
use crate::now_ms;
use crate::system::{
    build_net_client, direct_client, hf_mirror_url, probe_local_proxy, proxied_client,
    with_ms_net_fallback, with_net_fallback, HF_UA,
};

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct DiskUsage {
    path: String,
    total_bytes: u64,
    free_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct HuggingFaceModel {
    id: String,
    author: String,
    name: String,
    downloads: u64,
    likes: u64,
    updated_at: String,
    tags: Vec<String>,
    /// 已有 .gguf 文件总数（-1 表示未查询）
    gguf_count: i64,
    /// 供列表页展示的推荐量化文件名（可能为空）
    sample_quant: Option<String>,
    /// 从模型名/标签解析出的参数量（十亿单位；解析失败为 None）
    parameters_b: Option<f64>,
    /// 从量化标签解析出的比特位（如 Q4_K_M → 4、IQ3_M → 3；无法识别为 None）
    quant_bits: Option<i32>,
    /// 模型所属社区（"hf" 或 "ms"）
    #[serde(skip_serializing_if = "Option::is_none")]
    source: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct HuggingFaceFile {
    name: String,
    size_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    updated_at: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct HfDownloadResult {
    path: String,
    size_bytes: u64,
}

/* ==================== 阶段四：社区探索（HuggingFace & 魔塔社区 热门 / 搜索 / 下载） ==================== */

const HF_API_BASE: &str = "https://huggingface.co/api";
const HF_DL_BASE: &str = "https://huggingface.co";
const MS_OPENAPI_BASE: &str = "https://modelscope.cn/openapi/v1";
const MS_API_BASE: &str = "https://www.modelscope.cn/api/v1";
const MS_DL_BASE: &str = "https://www.modelscope.cn";

fn hf_repo_id(repo: &str) -> String {
    repo.trim().trim_end_matches('/').to_string()
}

/// 仓库名转安全目录名（社区探索下载的本地根目录名）。
fn hf_repo_dir_name(repo: &str) -> String {
    let id = hf_repo_id(repo);
    let last = id.rsplit('/').next().unwrap_or(&id);
    let sanitized: String = last
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' { c } else { '_' })
        .collect();
    if sanitized.is_empty() { "model".into() } else { sanitized }
}


/// 带标准浏览器 UA 的 HF 请求
fn hf_send(client: &reqwest::blocking::Client, url: &str) -> Result<reqwest::blocking::Response, reqwest::Error> {
    client
        .get(url)
        .header("user-agent", HF_UA)
        .timeout(std::time::Duration::from_secs(30))
        .send()
}

/// 处理 HF 响应：状态码检查 + JSON 解析
fn hf_response_json(response: reqwest::blocking::Response) -> Result<serde_json::Value, String> {
    if !response.status().is_success() {
        let code = response.status().as_u16();
        let message = match code {
            429 => "HuggingFace API 触发限流（HTTP 429），请稍后重试".to_string(),
            403 => "HuggingFace API 拒绝访问（HTTP 403）".to_string(),
            _ => format!("HuggingFace API 返回 HTTP {}", code),
        };
        return Err(message);
    }
    response.json().map_err(|error| format!("解析 HuggingFace API 响应失败：{}", error))
}

/// 从 HTTP `Link` 响应头中解析 `rel="next"` 的下一页 URL（若是 hf-mirror 镜像域名则还原为官方域名，便于下一页复用多通道兜底）。
fn parse_link_next(header_value: &str) -> Option<String> {
    for part in header_value.split(',') {
        let mut segments = part.split(';');
        let raw_url = segments.next()?.trim();
        let is_next = segments.any(|seg| {
            let trimmed = seg.trim();
            trimmed.eq_ignore_ascii_case("rel=\"next\"") || trimmed.eq_ignore_ascii_case("rel=next")
        });
        if is_next {
            let url = raw_url.strip_prefix('<')?.strip_suffix('>')?.trim();
            if !url.is_empty() {
                return Some(url.replace("hf-mirror.com", "huggingface.co"));
            }
        }
    }
    None
}

/// 将 Unix 秒级（或毫秒级）时间戳转为 ISO-8601 UTC 字符串（如 "2024-09-20T14:28:21Z"）。
fn unix_ts_to_iso8601(ts: i64) -> Option<String> {
    if ts <= 0 {
        return None;
    }
    let secs = if ts > 10_000_000_000 { ts / 1000 } else { ts };
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;

    // Howard Hinnant's civil_from_days algorithm (Gregorian calendar)
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };

    Some(format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        year, m, d, hour, minute, second
    ))
}

/// 查询 HF API 并附带 `Link: rel="next"` 下一页地址：多通道自动兜底。
fn fetch_hf_json_with_next(
    client: &reqwest::blocking::Client,
    url: &str,
) -> Result<(serde_json::Value, Option<String>), String> {
    with_net_fallback(client, url, true, |client, url| {
        let response = hf_send(client, url).map_err(|error| error.to_string())?;
        let next_url = response
            .headers()
            .get(reqwest::header::LINK)
            .and_then(|value| value.to_str().ok())
            .and_then(parse_link_next);
        let json = hf_response_json(response)?;
        Ok((json, next_url))
    })
    .map_err(|errors| format!("HuggingFace 连接失败（{}）。请在「设置 → 网络与代理」选择手动代理（Clash 端口 7897 / V2rayN 10809）后重试", errors.join("；")))
}

/// 查询 HF API：多通道自动兜底（配置代理 → 直连 → 本机代理端口 → hf-mirror 镜像）
fn fetch_hf_json(client: &reqwest::blocking::Client, url: &str) -> Result<serde_json::Value, String> {
    with_net_fallback(client, url, true, |client, url| {
        hf_response_json(hf_send(client, url).map_err(|error| error.to_string())?)
    })
    .map_err(|errors| format!("HuggingFace 连接失败（{}）。请在「设置 → 网络与代理」选择手动代理（Clash 端口 7897 / V2rayN 10809）后重试", errors.join("；")))
}

/// 处理 ModelScope 响应：状态码检查 + JSON 解析与错误提示提取
fn ms_response_json(response: reqwest::blocking::Response) -> Result<serde_json::Value, String> {
    let status = response.status();
    if !status.is_success() {
        let code = status.as_u16();
        let body_text = response.text().unwrap_or_default();
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&body_text) {
            if let Some(msg) = val.get("message").or_else(|| val.get("Message")).and_then(|v| v.as_str()) {
                return Err(format!("ModelScope 提示（HTTP {}）：{}", code, msg));
            }
        }
        let message = match code {
            429 => "ModelScope API 触发限流（HTTP 429），请稍后重试".to_string(),
            403 => "ModelScope API 拒绝访问（HTTP 403）".to_string(),
            _ => format!("ModelScope API 返回 HTTP {}", code),
        };
        return Err(message);
    }
    response.json().map_err(|error| format!("解析 ModelScope API 响应失败：{}", error))
}

/// 查询 ModelScope API：多通道自动兜底（直连 → 配置网络 → 本机代理端口）
fn fetch_ms_json(client: &reqwest::blocking::Client, url: &str) -> Result<serde_json::Value, String> {
    with_ms_net_fallback(client, url, |client, url| {
        ms_response_json(hf_send(client, url).map_err(|error| error.to_string())?)
    })
    .map_err(|errors| format!("ModelScope 连接失败（{}）", errors.join("；")))
}

/// 从文本集合中提取所有量化比特位集合（支持 GGUF 与 NInfer 多样化量化格式）
pub(crate) fn extract_quant_bits_set(sources: &[String]) -> std::collections::HashSet<i32> {
    let mut bits = std::collections::HashSet::new();
    for text in sources {
        let upper = text.to_uppercase();
        // 1-bit: ternary / 1.58bit / ptq1 / bonsai / 1-bit
        if upper.contains("TERNARY")
            || upper.contains("1.58BIT")
            || upper.contains("1.58-BIT")
            || upper.contains("1.58B")
            || upper.contains("PTQ1")
            || upper.contains("BONSAI")
            || upper.contains("1-BIT")
            || upper.contains("1BIT")
        {
            bits.insert(1);
        }

        // 2-bit: pq2 / 2-bit / iq2
        if upper.contains("PQ2")
            || upper.contains("2-BIT")
            || upper.contains("2BIT")
            || upper.contains("IQ2")
        {
            bits.insert(2);
        }

        // 3-bit: iq3 / gsq / 3-bit
        if upper.contains("IQ3")
            || upper.contains("GSQ")
            || upper.contains("3-BIT")
            || upper.contains("3BIT")
        {
            bits.insert(3);
        }

        // 4-bit: nvfp4 / nf4 / w4a4 / fp4 / int4 / 4-bit
        if upper.contains("NVFP4")
            || upper.contains("NF4")
            || upper.contains("W4A4")
            || upper.contains("FP4")
            || upper.contains("INT4")
            || upper.contains("4-BIT")
            || upper.contains("4BIT")
        {
            bits.insert(4);
        }

        // 5-bit: 5-bit
        if upper.contains("5-BIT") || upper.contains("5BIT") {
            bits.insert(5);
        }

        // 6-bit: 6-bit
        if upper.contains("6-BIT") || upper.contains("6BIT") {
            bits.insert(6);
        }

        // 8-bit: fp8 / int8 / w8a8 / 8-bit (排除 1.58bit 误命中)
        if upper.contains("FP8")
            || upper.contains("INT8")
            || upper.contains("W8A8")
            || (!upper.contains("1.58") && (upper.contains("8-BIT") || upper.contains("8BIT")))
        {
            bits.insert(8);
        }

        // 16-bit: bf16 / fp16 / f16 / fp32 / f32 / 16-bit
        if upper.contains("BF16")
            || upper.contains("FP16")
            || upper.contains("16-BIT")
            || upper.contains("16BIT")
        {
            bits.insert(16);
        }

        // 细粒度 Q / IQ token 解析（如 Q4_K_M, IQ3_S, Q8_0 等）
        for token in upper.split(|c: char| !c.is_ascii_alphanumeric()) {
            if token.starts_with('Q') && token.len() > 1 {
                if let Ok(digits) = token[1..].chars().take(2).collect::<String>().parse::<i32>() {
                    if (1..=8).contains(&digits) {
                        bits.insert(digits);
                    }
                }
            }
            if let Some(rest) = token.strip_prefix("IQ") {
                if let Ok(digits) = rest.chars().take(1).collect::<String>().parse::<i32>() {
                    if (1..=8).contains(&digits) {
                        bits.insert(digits);
                    }
                }
            }
            if matches!(token, "F16" | "BF16" | "FP16" | "FP32" | "F32") {
                bits.insert(16);
            }
        }
    }
    bits
}

/// 提取代表性量化比特位（优先常见主力量化位）
pub(crate) fn extract_primary_quant_bits(sources: &[String]) -> Option<i32> {
    let all = extract_quant_bits_set(sources);
    if all.is_empty() {
        return None;
    }
    for &preferred in &[4, 3, 2, 1, 5, 6, 8, 16] {
        if all.contains(&preferred) {
            return Some(preferred);
        }
    }
    all.into_iter().next()
}

/// 拉取候选模型并按量化位过滤（服务端二次过滤：HF filter 不支持按 bit 查询）。
/// 有量化过滤时放大 limit，循环翻页直到凑满目标数量或 API 返回空，保证分页语义正确。
fn fetch_models_filtered(client: &reqwest::blocking::Client, base: &str, format_filter: Option<&str>, limit: usize, skip: Option<usize>, quants: Option<Vec<i32>>) -> Result<Vec<HuggingFaceModel>, String> {
    let wanted = limit;
    if let Some(bits) = quants {
        if !bits.is_empty() {
            let mut seen = std::collections::HashSet::new();
            let mut collected: Vec<HuggingFaceModel> = Vec::new();
            let mut cursor = skip.unwrap_or(0);
            let page = (wanted * 4).clamp(50, 100);
            // 最多 20 页，避免极端情况死循环
            for _ in 0..20 {
                let mut url = format!("{}&limit={}&skip={}", base, page, cursor);
                match format_filter {
                    Some("gguf") => url.push_str("&filter=gguf"),
                    Some("ninfer") => url.push_str("&filter=ninfer"),
                    Some("basalt") => url.push_str("&filter=basalt"),
                    _ => {}
                }
                let value = fetch_hf_json(client, &url)?;
                let items = value.as_array().ok_or("HuggingFace API 返回格式异常")?;
                let mut any = false;
                for value in items {
                    if let Some(mut model) = hf_model_from_value(value) {
                        any = true;
                        let sources = std::iter::once(model.id.clone())
                            .chain(model.tags.iter().cloned())
                            .chain(std::iter::once(model.sample_quant.clone().unwrap_or_default()))
                            .collect::<Vec<_>>();
                        let all_bits = extract_quant_bits_set(&sources);
                        let matches_quant = bits.iter().any(|b| all_bits.contains(b));
                        if matches_quant && seen.insert(model.id.clone()) {
                            if let Some(&first_matched) = bits.iter().find(|b| all_bits.contains(b)) {
                                model.quant_bits = Some(first_matched);
                            }
                            collected.push(model);
                            if collected.len() >= wanted {
                                return Ok(collected);
                            }
                        }
                    }
                }
                if !any || items.len() < page {
                    break;
                }
                cursor += page;
            }
            return Ok(collected);
        }
    }
    // 无量化过滤：原有单页逻辑
    let mut url = format!("{}&limit={}", base, wanted);
    if let Some(page_skip) = skip {
        url.push_str(&format!("&skip={}", page_skip));
    }
    match format_filter {
        Some("gguf") => url.push_str("&filter=gguf"),
        Some("ninfer") => url.push_str("&filter=ninfer"),
        Some("basalt") => url.push_str("&filter=basalt"),
        _ => {}
    }
    let value = fetch_hf_json(client, &url)?;
    let items = value.as_array().ok_or("HuggingFace API 返回格式异常")?;
    Ok(items.iter().filter_map(hf_model_from_value).collect::<Vec<_>>())
}

fn hf_model_from_value(value: &serde_json::Value) -> Option<HuggingFaceModel> {
    let id = value.get("id").and_then(|value| value.as_str())?.to_string();
    if id.is_empty() {
        return None;
    }
    let author = id.split('/').next().unwrap_or("").to_string();
    let name = value
        .get("modelId")
        .and_then(|value| value.as_str())
        .or_else(|| value.get("id").and_then(|value| value.as_str()))
        .unwrap_or(&id)
        .to_string();
    let tags: Vec<String> = value
        .get("tags")
        .and_then(|value| value.as_array())
        .map(|items| items.iter().filter_map(|tag| tag.as_str().map(String::from)).collect())
        .unwrap_or_default();
    let gated = value
        .get("gated")
        .map(|value| match value {
            serde_json::Value::Bool(flag) => *flag,
            serde_json::Value::String(text) => text != "false",
            _ => false,
        })
        .unwrap_or(false);
    let sample_quant = tags
        .iter()
        .find(|tag| {
            let low = tag.to_lowercase();
            low.contains(".gguf") || low.contains(".ninfer") || low.contains(".basalt")
        })
        .cloned()
        .or_else(|| {
            [
                "NVFP4", "NF4", "W4A4", "IQ3_S", "IQ3_XXS", "GSQ", "PQ2", "IQ2_S",
                "TERNARY", "1.58BIT", "PTQ1", "BONSAI", "FP8", "INT8", "BF16", "FP16",
                "Q4_K_M", "Q5_K_M", "Q8_0", "Q6_K", "Q4_0", "Q4_1", "Q5_0", "Q5_1",
                "Q2_K", "Q3_K_M", "Q3_K_S", "Q3_K_L", "RK8V4", "RK4V4", "RK4V4-E8", "RK2V4-E8", "K8V4",
            ]
            .iter()
            .find(|candidate| tags.iter().any(|tag| tag.to_uppercase().contains(**candidate)) || id.to_uppercase().contains(**candidate))
            .map(|value| value.to_string())
        });
    // 参数量：优先取形如 0.5B / 7B / 14B / 32B / 70B 的数字（名称或标签中最靠前的匹配）。
    let parameter_sources = std::iter::once(id.clone())
        .chain(tags.iter().cloned())
        .collect::<Vec<_>>();
    let parameters_b = parameter_sources
        .iter()
        .filter_map(|text| {
            regex_like_parameter(text).or_else(|| {
                // 兜底：把 "14b-instruct" 等小写串也纳入匹配
                regex_like_parameter(&text.to_lowercase())
            })
        })
        .next();
    // 量化比特位：从 id / 标签 / 推荐量化名中提取代表性比特位
    let quant_sources = std::iter::once(id.clone())
        .chain(tags.iter().cloned())
        .chain(std::iter::once(sample_quant.clone().unwrap_or_default()))
        .collect::<Vec<_>>();
    let quant_bits = extract_primary_quant_bits(&quant_sources);
    Some(HuggingFaceModel {
        id,
        author,
        name,
        downloads: value.get("downloads").and_then(|value| value.as_u64()).unwrap_or(0),
        likes: value.get("likes").and_then(|value| value.as_u64()).unwrap_or(0),
        updated_at: value.get("lastModified").and_then(|value| value.as_str()).unwrap_or("").to_string(),
        tags,
        gguf_count: -1,
        sample_quant: if gated { None } else { sample_quant },
        parameters_b,
        quant_bits,
        source: Some("hf".into()),
    })
}

/// 从文本中提取参数量（十亿）：匹配 "7b"、"14b"、"0.5b"、"32b" 等；返回最先出现且 <= 1000B 的值。
fn regex_like_parameter(text: &str) -> Option<f64> {
    let lower = text.to_lowercase();
    let bytes = lower.as_bytes();
    let mut start: Option<usize> = None;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_digit() || b == b'.' {
            if start.is_none() {
                start = Some(i);
            }
        } else {
            // 'b' 紧跟数字串尾部时视为参数量（"7b" / "0.5b"）；
            // 其余字符一律重置数字起点（"2.5-14b" 应命中 14 而非报错）。
            if b == b'b' {
                if let Some(from) = start {
                    let candidate = &lower[from..i];
                    if let Ok(value) = candidate.parse::<f64>() {
                        if value > 0.0 && value <= 1000.0 {
                            return Some(value);
                        }
                    }
                }
            }
            start = None;
        }
        i += 1;
    }
    None
}

/// 解析魔塔社区（ModelScope）OpenAPI 模型条目为 HuggingFaceModel 统一结构
fn ms_model_from_value(value: &serde_json::Value) -> Option<HuggingFaceModel> {
    let id = value.get("id").and_then(|v| v.as_str())?.to_string();
    if id.is_empty() {
        return None;
    }
    let author = id.split('/').next().unwrap_or("").to_string();
    let name = value
        .get("display_name")
        .and_then(|v| v.as_str())
        .unwrap_or(&id)
        .to_string();
    let tags: Vec<String> = value
        .get("tags")
        .and_then(|v| v.as_array())
        .map(|items| items.iter().filter_map(|t| t.as_str().map(String::from)).collect())
        .unwrap_or_default();
    let sample_quant = tags
        .iter()
        .find(|tag| {
            let low = tag.to_lowercase();
            low.contains(".gguf") || low.contains(".ninfer") || low.contains(".basalt")
        })
        .cloned()
        .or_else(|| {
            [
                "NVFP4", "NF4", "W4A4", "IQ3_S", "IQ3_XXS", "GSQ", "PQ2", "IQ2_S",
                "TERNARY", "1.58BIT", "PTQ1", "BONSAI", "FP8", "INT8", "BF16", "FP16",
                "Q4_K_M", "Q5_K_M", "Q8_0", "Q6_K", "Q4_0", "Q4_1", "Q5_0", "Q5_1",
                "Q2_K", "Q3_K_M", "Q3_K_S", "Q3_K_L", "RK8V4", "RK4V4", "RK4V4-E8", "RK2V4-E8", "K8V4",
            ]
            .iter()
            .find(|candidate| tags.iter().any(|tag| tag.to_uppercase().contains(**candidate)) || id.to_uppercase().contains(**candidate))
            .map(|v| v.to_string())
        });
    let raw_params = value.get("params").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let parameters_b = if raw_params > 10_000_000.0 {
        Some((raw_params / 1_000_000_000.0 * 100.0).round() / 100.0)
    } else {
        let parameter_sources = std::iter::once(id.clone()).chain(tags.iter().cloned()).collect::<Vec<_>>();
        parameter_sources.iter().filter_map(|text| regex_like_parameter(text).or_else(|| regex_like_parameter(&text.to_lowercase()))).next()
    };
    let quant_sources = std::iter::once(id.clone())
        .chain(tags.iter().cloned())
        .chain(std::iter::once(sample_quant.clone().unwrap_or_default()))
        .collect::<Vec<_>>();
    let quant_bits = extract_primary_quant_bits(&quant_sources);
    Some(HuggingFaceModel {
        id,
        author,
        name,
        downloads: value.get("downloads").and_then(|v| v.as_u64()).unwrap_or(0),
        likes: value.get("likes").and_then(|v| v.as_u64()).unwrap_or(0),
        updated_at: value.get("last_modified").and_then(|v| v.as_str()).unwrap_or("").to_string(),
        tags,
        gguf_count: -1,
        sample_quant,
        parameters_b,
        quant_bits,
        source: Some("ms".into()),
    })
}

/// 拉取魔塔社区候选模型并按量化位过滤（服务端按 search 查询，若指定 quants 则按比特位二次过滤）。
fn ms_fetch_models_filtered(
    client: &reqwest::blocking::Client,
    search: Option<&str>,
    sort: Option<&str>,
    format_filter: Option<&str>,
    limit: usize,
    skip: Option<usize>,
    quants: Option<Vec<i32>>,
) -> Result<Vec<HuggingFaceModel>, String> {
    let wanted = limit;
    let ms_sort = match sort {
        Some("downloads") => "downloads",
        Some("likes") => "likes",
        Some("last_modified") | Some("lastModified") | Some("updated") => "last_modified",
        _ => "default",
    };
    let raw_search = search.unwrap_or("").trim();
    let mut effective_search = raw_search.to_string();
    if format_filter == Some("gguf") {
        if !effective_search.to_lowercase().contains("gguf") {
            if effective_search.is_empty() {
                effective_search = "gguf".to_string();
            } else {
                effective_search = format!("{} gguf", effective_search);
            }
        }
    } else if format_filter == Some("ninfer") {
        if !effective_search.to_lowercase().contains("ninfer") {
            if effective_search.is_empty() {
                effective_search = "ninfer".to_string();
            } else {
                effective_search = format!("{} ninfer", effective_search);
            }
        }
    } else if format_filter == Some("basalt") {
        if !effective_search.to_lowercase().contains("basalt") {
            if effective_search.is_empty() {
                effective_search = "basalt".to_string();
            } else {
                effective_search = format!("{} basalt", effective_search);
            }
        }
    }

    let is_ninfer = format_filter == Some("ninfer")
        || format_filter == Some("basalt")
        || effective_search.to_lowercase().contains("ninfer")
        || effective_search.to_lowercase().contains("basalt");

    if let Some(bits) = quants {
        if !bits.is_empty() {
            // 注意：对于 NINFER 格式模型，魔搭社区仓库与标签非 q{bit} 命名（为 NVFP4 / Ternary / PQ2 / GSQ 等），
            // 若向 search 追加 q{bit} 会导致 ModelScope OpenAPI 布尔 AND 搜索命中 0 条记录！
            // 故仅在非 NINFER（如 GGUF）场景下向 search 追加 q{bit}，NINFER 场景在客户端内存中精准过滤。
            if !is_ninfer {
                let quant_tokens: Vec<String> = bits.iter().map(|b| format!("q{}", b)).collect();
                let search_lower = effective_search.to_lowercase();
                let has_quant_in_search = quant_tokens.iter().any(|qt| search_lower.contains(qt));
                if !has_quant_in_search {
                    if effective_search.is_empty() {
                        effective_search = quant_tokens.join(" ");
                    } else {
                        effective_search = format!("{} {}", effective_search, quant_tokens.join(" "));
                    }
                }
            }

            let mut seen = std::collections::HashSet::new();
            let mut collected: Vec<HuggingFaceModel> = Vec::new();
            // ModelScope openapi 的 page_size 最大不得超过 50！
            let page_size = 50usize;
            let mut page_number = (skip.unwrap_or(0) / page_size) + 1;
            for _ in 0..15 {
                let mut url = reqwest::Url::parse(&format!("{}/models", MS_OPENAPI_BASE))
                    .map_err(|e| format!("构建请求 URL 失败：{}", e))?;
                url.query_pairs_mut()
                    .append_pair("page_size", &page_size.to_string())
                    .append_pair("page_number", &page_number.to_string())
                    .append_pair("sort", ms_sort);
                if !effective_search.is_empty() {
                    url.query_pairs_mut().append_pair("search", &effective_search);
                }
                let value = fetch_ms_json(client, url.as_str())?;
                let items = value.get("data").and_then(|d| d.get("models")).and_then(|m| m.as_array())
                    .ok_or_else(|| "ModelScope API 返回格式异常".to_string())?;
                let mut any = false;
                for item in items {
                    if let Some(mut model) = ms_model_from_value(item) {
                        any = true;
                        let sources = std::iter::once(model.id.clone())
                            .chain(model.tags.iter().cloned())
                            .chain(std::iter::once(model.sample_quant.clone().unwrap_or_default()))
                            .collect::<Vec<_>>();
                        let all_bits = extract_quant_bits_set(&sources);
                        let matches_quant = bits.iter().any(|b| all_bits.contains(b));
                        if matches_quant && seen.insert(model.id.clone()) {
                            if let Some(&first_matched) = bits.iter().find(|b| all_bits.contains(b)) {
                                model.quant_bits = Some(first_matched);
                            }
                            collected.push(model);
                            if collected.len() >= wanted {
                                return Ok(collected);
                            }
                        }
                    }
                }
                if !any || items.len() < page_size {
                    break;
                }
                page_number += 1;
            }
            return Ok(collected);
        }
    }

    // ModelScope openapi 的 page_size 最大不得超过 50
    let page_size = wanted.clamp(1, 50);
    let page_number = (skip.unwrap_or(0) / page_size) + 1;
    let mut url = reqwest::Url::parse(&format!("{}/models", MS_OPENAPI_BASE))
        .map_err(|e| format!("构建请求 URL 失败：{}", e))?;
    url.query_pairs_mut()
        .append_pair("page_size", &page_size.to_string())
        .append_pair("page_number", &page_number.to_string())
        .append_pair("sort", ms_sort);
    if !effective_search.is_empty() {
        url.query_pairs_mut().append_pair("search", &effective_search);
    }
    let value = fetch_ms_json(client, url.as_str())?;
    let items = value.get("data").and_then(|d| d.get("models")).and_then(|m| m.as_array())
        .ok_or_else(|| "ModelScope API 返回格式异常".to_string())?;
    Ok(items.iter().filter_map(ms_model_from_value).collect())
}

/// 本周 HuggingFace 热门模型（sort=trending）；支持格式筛选（全部 / 仅 GGUF / 仅 NINFER）。
#[tauri::command]
pub(crate) async fn hf_trending(app: AppHandle, limit: Option<usize>, gguf_only: Option<bool>, format_filter: Option<String>, skip: Option<usize>, sort: Option<String>, quants: Option<Vec<i32>>) -> Result<Vec<HuggingFaceModel>, String> {
    let config = read_config(&app)?;
    let network = config.network.clone().unwrap_or_default();
    tauri::async_runtime::spawn_blocking(move || {
        let client = build_net_client(&network)?;
        let base = format!("{}/models?sort=trendingScore&direction=-1&expand[]=lastModified&expand[]=downloads&expand[]=likes", HF_API_BASE);
        let base = if let Some(sort_by) = sort {
            base.replace("sort=trendingScore", &format!("sort={}", sort_by))
        } else {
            base
        };
        let effective_filter = format_filter.as_deref().or_else(|| {
            if gguf_only.unwrap_or(false) { Some("gguf") } else { None }
        });
        fetch_models_filtered(&client, &base, effective_filter, limit.unwrap_or(12), skip, quants)
    })
    .await
    .map_err(|error| format!("获取热门榜单任务中断：{}", error))?
}

/// 搜索 HuggingFace 模型（关键词 / 组织名）；支持格式筛选。
#[tauri::command]
pub(crate) async fn hf_search(app: AppHandle, query: String, limit: Option<usize>, gguf_only: Option<bool>, format_filter: Option<String>, skip: Option<usize>, sort: Option<String>, quants: Option<Vec<i32>>) -> Result<Vec<HuggingFaceModel>, String> {
    let config = read_config(&app)?;
    let network = config.network.clone().unwrap_or_default();
    tauri::async_runtime::spawn_blocking(move || {
        let client = build_net_client(&network)?;
        let effective_filter = format_filter.as_deref().or_else(|| {
            if gguf_only.unwrap_or(false) { Some("gguf") } else { None }
        });
        let mut url = reqwest::Url::parse(&format!("{}/models", HF_API_BASE)).map_err(|error| format!("构建请求 URL 失败：{}", error))?;
        let search_text = query.trim();
        let effective_search = if search_text.is_empty() && effective_filter == Some("ninfer") {
            "ninfer"
        } else {
            search_text
        };
        if !effective_search.is_empty() {
            url.query_pairs_mut().append_pair("search", effective_search);
        }
        url.query_pairs_mut()
            .append_pair("sort", sort.as_deref().unwrap_or("trendingScore"))
            .append_pair("expand[]", "lastModified")
            .append_pair("expand[]", "downloads")
            .append_pair("expand[]", "likes")
            .append_pair("direction", "-1");
        let base = url.as_str().to_string();
        fetch_models_filtered(&client, &base, effective_filter, limit.unwrap_or(30), skip, quants)
    })
    .await
    .map_err(|error| format!("搜索任务中断：{}", error))?
}

/// 列出仓库 main 分支的文件列表（递归，按文件名排序）；
/// format_filter 为 "gguf" 时仅保留 .gguf，为 "ninfer" 时仅保留 .ninfer，
/// 为 "all" 或 None 时不按格式过滤（仅保留普通文件，排除目录）。
#[tauri::command]
pub(crate) async fn hf_list_files(
    app: AppHandle,
    repo: String,
    format_filter: Option<String>,
) -> Result<Vec<HuggingFaceFile>, String> {
    let config = read_config(&app)?;
    let network = config.network.clone().unwrap_or_default();
    tauri::async_runtime::spawn_blocking(move || {
        let client = build_net_client(&network)?;
        let base = hf_repo_id(&repo);
        let filter_mode = format_filter.as_deref().unwrap_or("all").trim().to_lowercase();
        let mut next_url = Some(format!(
            "{}/models/{}/tree/main?recursive=true&expand=true&limit=100",
            HF_API_BASE, base
        ));
        let mut seen = std::collections::HashSet::new();
        let mut files: Vec<HuggingFaceFile> = Vec::new();
        // expand=true 时 HF API 单页上限为 100，按 Link rel="next" 翻页（最多 20 页，覆盖 2000 项）避免大仓库截断。
        for _ in 0..20 {
            let Some(url) = next_url.take() else {
                break;
            };
            let (value, page_next) = fetch_hf_json_with_next(&client, &url)?;
            let items = value.as_array().ok_or("HuggingFace API 返回格式异常")?;
            for item in items {
                let kind = item.get("type").and_then(|value| value.as_str()).unwrap_or("");
                if kind != "file" {
                    continue;
                }
                let Some(name) = item.get("path").and_then(|value| value.as_str()) else {
                    continue;
                };
                let lower = name.to_lowercase();
                match filter_mode.as_str() {
                    "gguf" => {
                        if !lower.ends_with(".gguf") {
                            continue;
                        }
                    }
                    "ninfer" => {
                        if !lower.ends_with(".ninfer") {
                            continue;
                        }
                    }
                    "basalt" => {
                        if !lower.ends_with(".basalt") {
                            continue;
                        }
                    }
                    _ => {
                        // "all" 或其他：不过滤文件扩展名
                    }
                }
                if !seen.insert(name.to_string()) {
                    continue;
                }
                let size = item.get("size").and_then(|value| value.as_u64()).unwrap_or(0);
                let updated_at = item
                    .get("lastCommit")
                    .and_then(|commit| commit.get("date"))
                    .and_then(|value| value.as_str())
                    .map(str::trim)
                    .filter(|text| !text.is_empty())
                    .map(String::from);
                files.push(HuggingFaceFile {
                    name: name.to_string(),
                    size_bytes: size,
                    updated_at,
                });
            }
            next_url = page_next;
        }
        files.sort_by(|left, right| left.name.cmp(&right.name));
        Ok(files)
    })
    .await
    .map_err(|error| format!("获取文件列表任务中断：{}", error))?
}

/// 本周魔塔社区热门模型（sort=default）；支持格式筛选（全部 / 仅 GGUF / 仅 NINFER）。
#[tauri::command]
pub(crate) async fn ms_trending(
    app: AppHandle,
    limit: Option<usize>,
    gguf_only: Option<bool>,
    format_filter: Option<String>,
    skip: Option<usize>,
    sort: Option<String>,
    quants: Option<Vec<i32>>,
) -> Result<Vec<HuggingFaceModel>, String> {
    let config = read_config(&app)?;
    let network = config.network.clone().unwrap_or_default();
    tauri::async_runtime::spawn_blocking(move || {
        let client = build_net_client(&network)?;
        let effective_filter = format_filter.as_deref().or_else(|| {
            if gguf_only.unwrap_or(false) { Some("gguf") } else { None }
        });
        ms_fetch_models_filtered(&client, None, sort.as_deref(), effective_filter, limit.unwrap_or(12), skip, quants)
    })
    .await
    .map_err(|error| format!("获取魔塔社区热门榜单任务中断：{}", error))?
}

/// 搜索魔塔社区模型（关键词 / 组织名）；支持格式筛选。
#[tauri::command]
pub(crate) async fn ms_search(
    app: AppHandle,
    query: String,
    limit: Option<usize>,
    gguf_only: Option<bool>,
    format_filter: Option<String>,
    skip: Option<usize>,
    sort: Option<String>,
    quants: Option<Vec<i32>>,
) -> Result<Vec<HuggingFaceModel>, String> {
    let config = read_config(&app)?;
    let network = config.network.clone().unwrap_or_default();
    tauri::async_runtime::spawn_blocking(move || {
        let client = build_net_client(&network)?;
        let effective_filter = format_filter.as_deref().or_else(|| {
            if gguf_only.unwrap_or(false) { Some("gguf") } else { None }
        });
        ms_fetch_models_filtered(&client, Some(&query), sort.as_deref(), effective_filter, limit.unwrap_or(30), skip, quants)
    })
    .await
    .map_err(|error| format!("魔塔社区搜索任务中断：{}", error))?
}

/// 列出魔塔社区仓库中的文件列表（递归，按文件名排序）；
/// format_filter 为 "gguf" 时仅保留 .gguf，为 "ninfer" 时仅保留 .ninfer，
/// 为 "all" 或 None 时不按格式过滤（排除目录）。
#[tauri::command]
pub(crate) async fn ms_list_files(
    app: AppHandle,
    repo: String,
    format_filter: Option<String>,
) -> Result<Vec<HuggingFaceFile>, String> {
    let config = read_config(&app)?;
    let network = config.network.clone().unwrap_or_default();
    tauri::async_runtime::spawn_blocking(move || {
        let client = build_net_client(&network)?;
        let base = hf_repo_id(&repo);
        let url = format!("{}/models/{}/repo/files?Revision=master&Recursive=True", MS_API_BASE, base);
        let value = fetch_ms_json(&client, &url)?;
        let files_array = value.get("Data").and_then(|d| d.get("Files")).and_then(|f| f.as_array())
            .ok_or_else(|| "魔塔社区返回文件列表格式异常".to_string())?;
        let filter_mode = format_filter.as_deref().unwrap_or("all").trim().to_lowercase();
        let mut files: Vec<HuggingFaceFile> = files_array
            .iter()
            .filter_map(|item| {
                // 排除目录（ModelScope 中 Type 为 "tree" 的是目录，"blob" 是文件）
                let item_type = item.get("Type").and_then(|v| v.as_str()).unwrap_or("");
                if item_type == "tree" {
                    return None;
                }
                let path = item.get("Path").and_then(|v| v.as_str()).or_else(|| item.get("Name").and_then(|v| v.as_str()))?;
                let lower = path.to_lowercase();
                match filter_mode.as_str() {
                    "gguf" => {
                        if !lower.ends_with(".gguf") {
                            return None;
                        }
                    }
                    "ninfer" => {
                        if !lower.ends_with(".ninfer") {
                            return None;
                        }
                    }
                    "basalt" => {
                        if !lower.ends_with(".basalt") {
                            return None;
                        }
                    }
                    _ => {
                        // "all" 或其他：不过滤文件扩展名
                    }
                }
                let size_bytes = item.get("Size").and_then(|v| v.as_u64()).unwrap_or(0);
                let updated_at = item
                    .get("CommittedDate")
                    .or_else(|| item.get("CommitDate"))
                    .and_then(|v| {
                        if let Some(ts) = v.as_i64() {
                            unix_ts_to_iso8601(ts)
                        } else {
                            v.as_str()
                                .map(str::trim)
                                .filter(|text| !text.is_empty())
                                .map(String::from)
                        }
                    });
                Some(HuggingFaceFile {
                    name: path.to_string(),
                    size_bytes,
                    updated_at,
                })
            })
            .collect();
        files.sort_by(|left, right| left.name.cmp(&right.name));
        Ok(files)
    })
    .await
    .map_err(|error| format!("获取魔塔社区文件列表任务中断：{}", error))?
}

/// 计算目标下载路径并防目录逃逸（仅允许文件名中的普通路径段）。
fn model_download_dest(root: &Path, repo: &str, file: &str) -> Result<PathBuf, String> {
    use std::path::Component;
    let repo_dir = root.join(hf_repo_dir_name(repo));
    let mut out = repo_dir.clone();
    for component in Path::new(file).components() {
        match component {
            Component::Normal(segment) => out.push(segment),
            _ => return Err(format!("文件名包含非法路径：{}", file)),
        }
    }
    if !out.starts_with(&repo_dir) {
        return Err("非法下载路径".into());
    }
    Ok(out)
}

/// 单个下载任务的独立控制器：取消 / 暂停标志按任务隔离（每个 taskId 一份），
/// 不再使用进程级全局标志，避免「取消一个任务 = 全部取消 / 全部暂停」的串扰。
#[derive(Default)]
struct DownloadTaskControl {
    cancel: AtomicBool,
    pause: AtomicBool,
    dest_path: Mutex<Option<PathBuf>>,
}

impl DownloadTaskControl {
    fn set_dest(&self, dest: &Path) {
        if let Ok(mut guard) = self.dest_path.lock() {
            *guard = Some(dest.to_path_buf());
        }
    }
}

pub(crate) fn staging_part_path(dest: &Path) -> PathBuf {
    let mut os = dest.as_os_str().to_os_string();
    os.push(".part");
    PathBuf::from(os)
}

fn normalize_path_key(path: &Path) -> String {
    let resolved = if path.exists() {
        path.canonicalize().unwrap_or_else(|_| path.to_path_buf())
    } else if let (Some(parent), Some(name)) = (path.parent(), path.file_name()) {
        parent
            .canonicalize()
            .map(|p| p.join(name))
            .unwrap_or_else(|_| path.to_path_buf())
    } else {
        path.to_path_buf()
    };
    let raw = resolved.to_string_lossy();
    #[cfg(target_os = "windows")]
    {
        raw.trim_start_matches("\\\\?\\").replace('/', "\\").to_lowercase()
    }
    #[cfg(not(target_os = "windows"))]
    {
        raw.into_owned()
    }
}

fn same_split_group(a: &Path, b: &Path) -> bool {
    let (Some(pa), Some(pb), Some(fa), Some(fb)) = (
        a.parent(),
        b.parent(),
        a.file_name().and_then(|s| s.to_str()),
        b.file_name().and_then(|s| s.to_str()),
    ) else {
        return false;
    };
    if normalize_path_key(pa) != normalize_path_key(pb) {
        return false;
    }
    let Some((pref_a, _, total_a)) = crate::parse_split_filename(fa) else {
        return false;
    };
    let Some((pref_b, _, total_b)) = crate::parse_split_filename(fb) else {
        return false;
    };
    total_a == total_b && pref_a.eq_ignore_ascii_case(&pref_b)
}

/// 检查目标文件（及其同组 GGUF 分卷）是否存在未完成的 `.part` 缓存文件。
pub(crate) fn has_incomplete_part_for_path(path: &Path) -> bool {
    if staging_part_path(path).is_file() || path.with_extension("part").is_file() {
        return true;
    }
    let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    let Some((target_prefix, _, target_total)) = crate::parse_split_filename(fname) else {
        return false;
    };
    let Some(parent) = path.parent() else {
        return false;
    };
    let Ok(entries) = fs::read_dir(parent) else {
        return false;
    };
    for entry in entries.flatten() {
        let candidate = entry.path();
        if !candidate.is_file() {
            continue;
        }
        let Some(cname) = candidate.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if cname.len() <= 5 || !cname[cname.len() - 5..].eq_ignore_ascii_case(".part") {
            continue;
        }
        let stripped = &cname[..cname.len() - 5];
        let parsed = crate::parse_split_filename(stripped).or_else(|| {
            // 兼容旧版 <stem>.part（替换了 .gguf 后缀）
            let fallback = format!("{stripped}.gguf");
            crate::parse_split_filename(&fallback)
        });
        if let Some((pref, _, total)) = parsed {
            if total == target_total && pref.eq_ignore_ascii_case(&target_prefix) {
                return true;
            }
        }
    }
    false
}

/// 下载任务注册表：taskId -> 任务控制器。
/// 前端每次发起下载携带唯一 taskId；取消 / 暂停 / 删除只操作自己那把控制器，
/// 同时多个下载任务可并行推进互不干扰。
#[derive(Clone, Default)]
pub(crate) struct DownloadRegistry(Arc<Mutex<HashMap<String, Arc<DownloadTaskControl>>>>);

impl DownloadRegistry {
    /// 注册（或重置）一个任务控制器，返回该任务的 Arc 引用。
    fn register(&self, task_id: &str) -> Arc<DownloadTaskControl> {
        let slot = Arc::new(DownloadTaskControl::default());
        if let Ok(mut guard) = self.0.lock() {
            guard.insert(task_id.to_string(), slot.clone());
        }
        slot
    }

    /// 按 taskId 取控制器；不存在（任务已结束 / 未注册）返回 None。
    fn slot(&self, task_id: &str) -> Option<Arc<DownloadTaskControl>> {
        self.0.lock().ok()?.get(task_id).cloned()
    }

    /// 校验 controller 仍是该 taskId 当前注册的控制器。
    /// 用于下载循环自检：若自己已被新一轮下载接管（register 覆盖）或被摘除（unregister），
    /// 说明自己已成孤儿循环，应立即退出，否则暂停 / 取消永远送不到它手上。
    fn is_current(&self, task_id: &str, controller: &Arc<DownloadTaskControl>) -> bool {
        self.0.lock().ok()
            .and_then(|guard| guard.get(task_id).map(|slot| Arc::ptr_eq(slot, controller)))
            .unwrap_or(false)
    }

    /// 摘除控制器，但仅当注册表里的仍是 controller 本人时才摘。
    /// 无条件的 unregister 在「新循环接管旧循环」时会误删新循环的控制器，让它变成新的孤儿。
    fn unregister_if_current(&self, task_id: &str, controller: &Arc<DownloadTaskControl>) {
        if let Ok(mut guard) = self.0.lock() {
            if guard.get(task_id).map(|slot| Arc::ptr_eq(slot, controller)).unwrap_or(false) {
                guard.remove(task_id);
            }
        }
    }

    /// 移除任务控制器（下载循环结束 / 前端删除任务后调用）。
    fn unregister(&self, task_id: &str) {
        if let Ok(mut guard) = self.0.lock() {
            guard.remove(task_id);
        }
    }

    /// 判断目标路径（或其所属 GGUF 分卷组）当前是否仍有活跃下载任务。
    pub(crate) fn is_downloading_path(&self, path: &Path) -> bool {
        let target_key = normalize_path_key(path);
        let Ok(guard) = self.0.lock() else {
            return false;
        };
        guard.values().any(|ctrl| {
            let Ok(dest_guard) = ctrl.dest_path.lock() else {
                return false;
            };
            let Some(ref active_dest) = *dest_guard else {
                return false;
            };
            normalize_path_key(active_dest) == target_key || same_split_group(active_dest, path)
        })
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ModelDownloadProgress {
    task_id: String,
    repo: String,
    file: String,
    phase: String,
    percent: u32,
    downloaded: u64,
    total: u64,
    speed_bps: u64,
    message: String,
}

/// 模型下载命令的结构化错误：前端按 code 分支，不再匹配中文消息。
#[derive(Debug, Clone, Serialize)]
pub(crate) struct DownloadCommandError {
    code: &'static str,
    message: String,
}

impl DownloadCommandError {
    fn from_message(message: String) -> Self {
        if message == "下载任务已被接管" {
            return Self { code: "download_taken_over", message };
        }
        if message == "下载已取消" {
            return Self { code: "download_cancelled", message };
        }
        if message == "下载已暂停" {
            return Self { code: "download_paused", message };
        }
        if let Some(detail) = message.strip_prefix("HF_GATED_NEED_TOKEN::") {
            return Self { code: "hf_gated_need_token", message: detail.to_string() };
        }
        if let Some(detail) = message.strip_prefix("HF_GATED_NO_PERMISSION::") {
            return Self { code: "hf_gated_no_permission", message: detail.to_string() };
        }
        Self { code: "download_failed", message }
    }
}

impl From<String> for DownloadCommandError {
    fn from(message: String) -> Self {
        Self::from_message(message)
    }
}

#[cfg(test)]
mod download_error_tests {
    use super::DownloadCommandError;

    #[test]
    fn maps_download_lifecycle_errors() {
        assert_eq!(DownloadCommandError::from_message("下载任务已被接管".into()).code, "download_taken_over");
        assert_eq!(DownloadCommandError::from_message("下载已取消".into()).code, "download_cancelled");
        assert_eq!(DownloadCommandError::from_message("下载已暂停".into()).code, "download_paused");
    }

    #[test]
    fn strips_gated_prefix_and_keeps_other_messages() {
        let gated = DownloadCommandError::from_message("HF_GATED_NEED_TOKEN::需要授权".into());
        assert_eq!(gated.code, "hf_gated_need_token");
        assert_eq!(gated.message, "需要授权");

        let unknown = DownloadCommandError::from_message("网络中断".into());
        assert_eq!(unknown.code, "download_failed");
        assert_eq!(unknown.message, "网络中断");
    }

    #[test]
    fn registry_detects_active_split_group_and_content_range() {
        use super::{parse_content_range_total, staging_part_path, DownloadRegistry};
        let dir = std::env::temp_dir().join(format!("cookllm-dl-reg-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let p1 = dir.join("Qwen4-00001-of-00002.gguf");
        let p2 = dir.join("Qwen4-00002-of-00002.gguf");
        let other = dir.join("Other-00001-of-00002.gguf");
        assert_eq!(staging_part_path(&p1), dir.join("Qwen4-00001-of-00002.gguf.part"));

        let reg = DownloadRegistry::default();
        let ctrl = reg.register("t1");
        ctrl.set_dest(&p1);
        assert!(reg.is_downloading_path(&p1));
        assert!(reg.is_downloading_path(&p2));
        assert!(!reg.is_downloading_path(&other));

        reg.unregister_if_current("t1", &ctrl);
        assert!(!reg.is_downloading_path(&p2));

        assert_eq!(parse_content_range_total("bytes 100-199/1024"), Some(1024));
        assert_eq!(parse_content_range_total("bytes 0-99/*"), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn converts_unix_timestamp_to_iso8601_and_parses_link_next() {
        use super::{parse_link_next, unix_ts_to_iso8601};
        assert_eq!(unix_ts_to_iso8601(0), None);
        assert_eq!(unix_ts_to_iso8601(-1), None);
        // 2024-02-29T00:00:00Z (leap day)
        assert_eq!(unix_ts_to_iso8601(1_709_164_800).as_deref(), Some("2024-02-29T00:00:00Z"));
        // 2024-09-20T14:28:21Z (ModelScope sample CommittedDate)
        assert_eq!(unix_ts_to_iso8601(1_726_842_501).as_deref(), Some("2024-09-20T14:28:21Z"));
        // Millisecond timestamp support
        assert_eq!(unix_ts_to_iso8601(1_726_842_501_000).as_deref(), Some("2024-09-20T14:28:21Z"));

        let link = r#"<https://hf-mirror.com/api/models/foo/bar/tree/main?expand=true&cursor=abc>; rel="next", <https://hf-mirror.com/api/models/foo/bar/tree/main?expand=true>; rel="prev""#;
        assert_eq!(
            parse_link_next(link).as_deref(),
            Some("https://huggingface.co/api/models/foo/bar/tree/main?expand=true&cursor=abc")
        );
        assert_eq!(parse_link_next(r#"<https://huggingface.co/x>; rel="prev""#), None);
    }
}

fn emit_model_progress(app: &AppHandle, task_id: &str, repo: &str, file: &str, phase: &str, percent: u32, downloaded: u64, total: u64, speed: u64, message: impl Into<String>) {
    let _ = app.emit("model-download-progress", ModelDownloadProgress {
        task_id: task_id.into(),
        repo: repo.into(),
        file: file.into(),
        phase: phase.into(),
        percent: percent.min(100),
        downloaded,
        total,
        speed_bps: speed,
        message: message.into(),
    });
}

/// 取消指定下载任务：仅中止该 taskId 对应的下载循环，不影响其他任务。
#[tauri::command]
pub(crate) fn hf_cancel_download(state: State<DownloadRegistry>, task_id: String) -> Result<(), String> {
    if let Some(slot) = state.slot(&task_id) {
        slot.cancel.store(true, Ordering::Relaxed);
        slot.pause.store(false, Ordering::Relaxed);
    }
    Ok(())
}

/// 暂停指定下载任务（保留 .part 断点文件，前端「继续」时重新发起并断点续传），仅影响该 taskId。
#[tauri::command]
pub(crate) fn hf_pause_download(state: State<DownloadRegistry>, task_id: String) -> Result<(), String> {
    if let Some(slot) = state.slot(&task_id) {
        slot.pause.store(true, Ordering::Relaxed);
    }
    Ok(())
}

/// 清除 / 摘除指定任务的控制器（前端重新发起下载或删除任务时调用，防止残留标志影响下一轮）。
#[tauri::command]
pub(crate) fn hf_clear_download(state: State<DownloadRegistry>, task_id: String) -> Result<(), String> {
    state.unregister(&task_id);
    Ok(())
}

/// 删除本地文件（下载管理中「取消任务并删除缓存」用）。
/// 出于防御只允许删除模型库目录内的目标，拒绝任意路径的删除请求。
#[tauri::command]
pub(crate) fn remove_local_file(app: AppHandle, path: String) -> Result<(), String> {
    let target = PathBuf::from(path.trim());
    if !target.exists() {
        return Ok(());
    }
    let config = read_config(&app)?;
    let root = models_root(&app, &config)?;
    // 双方都 canonicalize（解析相对段与大小写差异）后再比较前缀，避免绕过
    let canonical_target = target.canonicalize().map_err(|error| error.to_string())?;
    let canonical_root = root.canonicalize().unwrap_or(root);
    if !canonical_target.starts_with(&canonical_root) {
        return Err(format!("拒绝删除模型库目录之外的路径：{}", path));
    }
    if target.is_dir() {
        fs::remove_dir_all(&target).map_err(|error| format!("删除目录失败：{}", error))
    } else {
        fs::remove_file(&target).map_err(|error| format!("删除文件失败：{}", error))
    }
}

/// 在系统资源管理器中定位并选中文件（文件不存在时打开其所在目录）。
#[tauri::command]
pub(crate) fn reveal_in_folder(path: String) -> Result<(), String> {
    let target = PathBuf::from(path.trim());
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        let args = if target.is_dir() {
            vec![target.to_string_lossy().to_string()]
        } else if target.exists() {
            vec!["/select,".to_string(), target.to_string_lossy().to_string()]
        } else if let Some(parent) = target.parent().filter(|dir| dir.exists()) {
            vec![parent.to_string_lossy().to_string()]
        } else {
            return Err(format!("路径不存在：{}", path));
        };
        std::process::Command::new("explorer")
            .args(&args)
            .creation_flags(0x08000000)
            .spawn()
            .map_err(|error| format!("打开资源管理器失败：{}", error))?;
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = target;
        return Err("该功能仅支持 Windows".into());
    }
    Ok(())
}

/// 下载 HF 文件：多通道自动兜底（配置代理 → 直连 → 本地探测代理 → hf-mirror 镜像）。
/// 返回 (客户端, 实际 URL, 是否已降级)。
fn download_hf_with_fallback(config_client: &reqwest::blocking::Client, url: &str) -> Result<(reqwest::blocking::Client, String), String> {
    // 只要某通道连接成功（含 4xx 授权类）就返回该通道；由调用者处理状态码
    let attempt = |client: &reqwest::blocking::Client, url: &str| -> Result<(reqwest::blocking::Client, String), String> {
        let response = client
            .get(url)
            .header("user-agent", HF_UA)
            .timeout(std::time::Duration::from_secs(30))
            .send()
            .map_err(|error| error.to_string())?;
        drop(response);
        Ok((client.clone(), url.to_string()))
    };
    with_net_fallback(config_client, url, true, attempt)
        .map_err(|_| "无法访问 HuggingFace（配置代理 / 直连 / 本地代理 / hf-mirror 镜像均失败）".to_string())
}

/// 下载魔塔社区文件：多通道自动兜底（直连 → 配置网络 → 本地探测代理）。
/// 返回 (客户端, 实际 URL)。
fn download_ms_with_fallback(config_client: &reqwest::blocking::Client, url: &str) -> Result<(reqwest::blocking::Client, String), String> {
    let attempt = |client: &reqwest::blocking::Client, url: &str| -> Result<(reqwest::blocking::Client, String), String> {
        let response = client
            .get(url)
            .header("user-agent", HF_UA)
            .timeout(std::time::Duration::from_secs(30))
            .send()
            .map_err(|error| error.to_string())?;
        drop(response);
        Ok((client.clone(), url.to_string()))
    };
    with_ms_net_fallback(config_client, url, attempt)
        .map_err(|_| "无法访问魔塔社区（直连 / 配置网络 / 本地代理均失败）".to_string())
}

/// 判断下载 URL 是否属于 HuggingFace（官方站或 hf-mirror 镜像），决定是否附加 Token。
fn is_hf_url(url: &str) -> bool {
    url.starts_with(HF_DL_BASE) || url.contains("hf-mirror.com")
}

/// 验证 Hugging Face Token（/whoami-v2），成功返回绑定的用户名。
#[tauri::command]
pub(crate) async fn hf_whoami(app: AppHandle, token: String) -> Result<String, String> {
    let config = read_config(&app)?;
    let network = config.network.clone().unwrap_or_default();
    tauri::async_runtime::spawn_blocking(move || verify_hf_token(build_net_client(&network)?, token))
        .await
        .map_err(|error| format!("验证任务中断：{}", error))?
}

/// 多通道自动兜底验证 HF Token（配置代理 → 直连 → 本地探测代理 → hf-mirror 镜像），与 fetch_hf_json 的通道顺序一致。
fn verify_hf_token(config_client: reqwest::blocking::Client, token: String) -> Result<String, String> {
    let url = format!("{}/whoami-v2", HF_API_BASE);
    // 任一通道到达服务端（含 4xx 授权类）即视为通道成功并返回确定性结果；仅连接失败才降级到下一通道
    let outcome = with_net_fallback::<Result<String, String>>(&config_client, &url, true, |client, url| {
        hf_token_once(client, url, &token).ok_or_else(|| "连接失败".to_string())
    });
    match outcome {
        Ok(result) => result,
        Err(errors) => Err(format!(
            "无法连接 HuggingFace（{}）。请在「设置 → 网络与代理」选择手动代理后重试",
            errors.join("；")
        )),
    }
}

/// 在指定通道发送一次 whoami-v2 验证请求：到达响应（含 4xx 授权类）返回 Some(最终结果)，连接失败返回 None。
fn hf_token_once(client: &reqwest::blocking::Client, url: &str, token: &str) -> Option<Result<String, String>> {
    let response = client
        .get(url)
        .header("user-agent", HF_UA)
        .bearer_auth(token.trim())
        .timeout(std::time::Duration::from_secs(15))
        .send()
        .ok()?;
    if !response.status().is_success() {
        return Some(Err(format!("Token 无效或已过期（HTTP {}）", response.status().as_u16())));
    }
    let json: serde_json::Value = match response.json() {
        Ok(value) => value,
        Err(error) => return Some(Err(format!("解析响应失败：{}", error))),
    };
    let name = json.get("name").and_then(|value| value.as_str()).unwrap_or("").to_string();
    if name.is_empty() {
        return Some(Err("未能在响应中解析出用户名".into()));
    }
    Some(Ok(name))
}

/* ==================== HF 作者头像（社区探索模型 logo） ==================== */

/// 作者头像会话级内存缓存：author -> data URI；None 表示已尝试但不可用（本会话不再重试）。
fn avatar_cache() -> &'static Mutex<HashMap<String, Option<String>>> {
    static CACHE: OnceLock<Mutex<HashMap<String, Option<String>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// 标准 base64（RFC 4648，含填充）：仅用于头像 data URI，避免为此引入新依赖。
fn base64_encode(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let triple = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let bits = ((triple[0] as u32) << 16) | ((triple[1] as u32) << 8) | triple[2] as u32;
        out.push(TABLE[(bits >> 18) as usize & 63] as char);
        out.push(TABLE[(bits >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 { TABLE[(bits >> 6) as usize & 63] as char } else { '=' });
        out.push(if chunk.len() > 2 { TABLE[bits as usize & 63] as char } else { '=' });
    }
    out
}

/// 单通道解析作者头像的 CDN 地址：先按组织查询，404 再按用户查询。
/// mirror=true 时把 huggingface.co 替换为 hf-mirror.com（cdn-avatars 子域同样有镜像）。
fn hf_resolve_avatar_url(client: &reqwest::blocking::Client, author: &str, mirror: bool) -> Result<String, String> {
    for kind in ["organizations", "users"] {
        let url = format!("{}/{}/{}/avatar", HF_API_BASE, kind, author);
        let target = if mirror { hf_mirror_url(&url).unwrap_or(url) } else { url };
        if let Ok(response) = hf_send(client, &target) {
            if !response.status().is_success() {
                continue; // 404：该作者不属于此类身份，换下一种再试
            }
            if let Ok(value) = response.json::<serde_json::Value>() {
                if let Some(avatar) = value.get("avatarUrl").and_then(|v| v.as_str()) {
                    if !avatar.is_empty() {
                        return Ok(avatar.to_string());
                    }
                }
            }
        }
    }
    Err("该作者没有公开头像".into())
}

/// 经通道下载头像图片，返回 (MIME, 字节)；非图片响应或超过 2MB 视为失败。
fn hf_fetch_avatar_image(client: &reqwest::blocking::Client, url: &str, mirror: bool) -> Result<(String, Vec<u8>), String> {
    let target = if mirror { hf_mirror_url(url).unwrap_or_else(|| url.to_string()) } else { url.to_string() };
    let response = hf_send(client, &target).map_err(|error| error.to_string())?;
    let status = response.status();
    let mime = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("")
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_string();
    if !status.is_success() {
        return Err(format!("HTTP {}", status.as_u16()));
    }
    if !mime.starts_with("image/") {
        return Err(format!("响应不是图片（{}）", if mime.is_empty() { "未知类型" } else { &mime }));
    }
    let bytes = response.bytes().map_err(|error| error.to_string())?;
    if bytes.len() > 2 * 1024 * 1024 {
        return Err("头像文件超过 2MB".into());
    }
    Ok((mime, bytes.to_vec()))
}

/// 获取 HuggingFace 作者（组织 / 用户）头像并转为 data URI 返回，前端 <img> 直接渲染。
/// 复用模型列表的四通道兜底（配置代理 → 直连 → 本地代理 → hf-mirror 镜像）；
/// 按作者缓存，拉不到时返回 Ok(None)，前端回退到 "HF" 文字徽章。
#[tauri::command]
pub(crate) async fn hf_avatar(app: AppHandle, author: String) -> Result<Option<String>, String> {
    let author = author.trim().trim_start_matches('@').to_string();
    if author.is_empty() || author.len() > 120 || !author.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')) {
        return Ok(None);
    }
    if let Some(cached) = avatar_cache().lock().map_err(|_| "头像缓存不可用")?.get(&author) {
        return Ok(cached.clone());
    }
    let config = read_config(&app)?;
    let network = config.network.clone().unwrap_or_default();
    let cache_key = author.clone();
    let fetched = tauri::async_runtime::spawn_blocking(move || {
        let author = cache_key.as_str();
        let mut channels: Vec<(reqwest::blocking::Client, bool)> = Vec::new();
        if let Ok(client) = build_net_client(&network) {
            channels.push((client, false));
        }
        channels.push((direct_client().clone(), false));
        if let Some(proxy_url) = probe_local_proxy() {
            if let Ok(proxied) = proxied_client(&proxy_url) {
                channels.push((proxied, false));
            }
        }
        channels.push((direct_client().clone(), true)); // 镜像通道
        let mut errors: Vec<String> = Vec::new();
        for (client, mirror) in &channels {
            match hf_resolve_avatar_url(client, author, *mirror) {
                Ok(cdn_url) => match hf_fetch_avatar_image(client, &cdn_url, *mirror) {
                    Ok((mime, bytes)) => return Ok(Some(format!("data:{};base64,{}", mime, base64_encode(&bytes)))),
                    Err(error) => errors.push(error),
                },
                Err(error) => errors.push(error),
            }
        }
        Err(format!("头像获取失败：{}", errors.join("；")))
    })
    .await
    .map_err(|error| format!("获取头像任务中断：{}", error))?;
    let data_uri = fetched.ok().flatten();
    avatar_cache().lock().map_err(|_| "头像缓存不可用")?.insert(author, data_uri.clone());
    Ok(data_uri)
}

/// 魔搭（ModelScope）作者头像会话级内存缓存：author -> data URI；None 表示已尝试但不可用。
fn ms_avatar_cache() -> &'static Mutex<HashMap<String, Option<String>>> {
    static CACHE: OnceLock<Mutex<HashMap<String, Option<String>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// 从魔搭组织主页 HTML 提取头像 CDN URL
fn extract_ms_avatar_url_from_html(html: &str) -> Option<String> {
    for prefix in ["https://resources.modelscope.cn/avatar/", "https://resouces.modelscope.cn/avatar/"] {
        let mut search_from = 0;
        while let Some(rel_start) = html[search_from..].find(prefix) {
            let start = search_from + rel_start;
            let rest = &html[start..];
            let end = rest.find(|c: char| c.is_whitespace() || c == '"' || c == '\'' || c == '<' || c == '>' || c == '\\').unwrap_or(rest.len());
            let candidate = &rest[..end];
            let lower = candidate.to_lowercase();
            if (lower.ends_with(".jpg") || lower.ends_with(".jpeg") || lower.ends_with(".png") || lower.ends_with(".webp"))
                && !lower.contains("default-avatar")
            {
                return Some(candidate.to_string());
            }
            search_from = start + prefix.len();
        }
    }
    None
}

/// 解析魔搭作者（组织 / 用户）头像的公开 CDN 地址：
/// 1. 优先尝试组织主页（GET https://modelscope.cn/organization/{author}）；
/// 2. 备选尝试用户个人 API（GET https://modelscope.cn/api/v1/users/{author}）。
fn ms_resolve_avatar_url(client: &reqwest::blocking::Client, author: &str) -> Result<String, String> {
    // 1. 组织主页
    let org_url = format!("https://modelscope.cn/organization/{}", author);
    if let Ok(resp) = client.get(&org_url).header(reqwest::header::USER_AGENT, HF_UA).send() {
        if resp.status().is_success() {
            if let Ok(html) = resp.text() {
                if let Some(avatar_url) = extract_ms_avatar_url_from_html(&html) {
                    return Ok(avatar_url);
                }
            }
        }
    }

    // 2. 用户 API
    let user_url = format!("https://modelscope.cn/api/v1/users/{}", author);
    if let Ok(resp) = client.get(&user_url).header(reqwest::header::USER_AGENT, HF_UA).send() {
        if resp.status().is_success() {
            if let Ok(val) = resp.json::<serde_json::Value>() {
                if let Some(av) = val.get("Data").and_then(|d| d.get("Avatar")).and_then(|v| v.as_str()) {
                    if !av.is_empty() && !av.contains("default-avatar") {
                        return Ok(av.to_string());
                    }
                }
            }
        }
    }

    Err("该作者没有公开魔搭头像".into())
}

/// 经网络下载魔搭头像图片，返回 (MIME, 字节)；非图片响应或超过 2MB 视为失败。
fn ms_fetch_avatar_image(client: &reqwest::blocking::Client, url: &str) -> Result<(String, Vec<u8>), String> {
    let response = client.get(url).header(reqwest::header::USER_AGENT, HF_UA).send().map_err(|e| e.to_string())?;
    let status = response.status();
    let mime = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("")
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_string();
    if !status.is_success() {
        return Err(format!("HTTP {}", status.as_u16()));
    }
    if !mime.starts_with("image/") {
        return Err(format!("响应不是图片（{}）", if mime.is_empty() { "未知类型" } else { &mime }));
    }
    let bytes = response.bytes().map_err(|e| e.to_string())?;
    if bytes.len() > 2 * 1024 * 1024 {
        return Err("头像文件超过 2MB".into());
    }
    Ok((mime, bytes.to_vec()))
}

/// 获取魔搭（ModelScope）作者（组织 / 用户）头像并转为 data URI 返回，前端 <img> 直接渲染。
/// 国内直连优先 + 本地代理兜底；按作者缓存，拉不到时返回 Ok(None)，前端回退到 ModelScope 官方 Logo。
#[tauri::command]
pub(crate) async fn ms_avatar(app: AppHandle, author: String) -> Result<Option<String>, String> {
    let author = author.trim().trim_start_matches('@').to_string();
    if author.is_empty() || author.len() > 120 || !author.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')) {
        return Ok(None);
    }
    if let Some(cached) = ms_avatar_cache().lock().map_err(|_| "头像缓存不可用")?.get(&author) {
        return Ok(cached.clone());
    }
    let config = read_config(&app)?;
    let network = config.network.clone().unwrap_or_default();
    let cache_key = author.clone();
    let fetched = tauri::async_runtime::spawn_blocking(move || {
        let author = cache_key.as_str();
        let mut channels: Vec<reqwest::blocking::Client> = Vec::new();
        // 直连（国内最快）
        channels.push(direct_client().clone());
        // 配置网络通道
        if let Ok(client) = build_net_client(&network) {
            channels.push(client);
        }
        // 本地探测代理
        if let Some(proxy_url) = probe_local_proxy() {
            if let Ok(proxied) = proxied_client(&proxy_url) {
                channels.push(proxied);
            }
        }
        let mut errors: Vec<String> = Vec::new();
        for client in &channels {
            match ms_resolve_avatar_url(client, author) {
                Ok(cdn_url) => match ms_fetch_avatar_image(client, &cdn_url) {
                    Ok((mime, bytes)) => return Ok(Some(format!("data:{};base64,{}", mime, base64_encode(&bytes)))),
                    Err(error) => errors.push(error),
                },
                Err(error) => errors.push(error),
            }
        }
        Err(format!("魔搭头像获取失败：{}", errors.join("；")))
    })
    .await
    .map_err(|error| format!("获取魔搭头像任务中断：{}", error))?;
    let data_uri = fetched.ok().flatten();
    ms_avatar_cache().lock().map_err(|_| "头像缓存不可用")?.insert(author, data_uri.clone());
    Ok(data_uri)
}

fn is_gguf_file_path(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .map(|ext| ext.eq_ignore_ascii_case("gguf"))
        .unwrap_or(false)
}

fn parse_content_range_total(header_value: &str) -> Option<u64> {
    let total_str = header_value.trim().rsplit('/').next()?.trim();
    if total_str == "*" {
        return None;
    }
    total_str.parse::<u64>().ok().filter(|&v| v > 0)
}

fn promote_part_to_dest(part_path: &Path, dest: &Path) -> Result<(), String> {
    if dest.exists() {
        fs::remove_file(dest).map_err(|error| format!("替换旧模型文件失败：{}", error))?;
    }
    fs::rename(part_path, dest).map_err(|error| format!("保存完整模型文件失败：{}", error))
}

/* ==================== 分段并行下载（大文件提速：多连接写同一 .part 的不同区段） ==================== */

/// 启用分段并行下载的最小文件体积（字节）；更小的文件保持单流路径不变
const PARALLEL_MIN_BYTES: u64 = 64 * 1024 * 1024;
/// 每段目标体积（字节）；段数 = clamp(total / 该值, 2, PARALLEL_MAX_SEGMENTS)
const PARALLEL_SEGMENT_BYTES: u64 = 256 * 1024 * 1024;
/// 单任务最大段数（多任务并行时避免连接数爆炸）
const PARALLEL_MAX_SEGMENTS: usize = 8;
/// 单段连接失败 / 中途断流的最大连续重试次数
const PARALLEL_SEGMENT_RETRIES: u32 = 3;
/// 单段累计请求次数上限：连续失败计数会随有效字节清零（偶发断流不累计），
/// 该总闸兜底「服务端每次都给少量数据再断流」的病态场景，避免无限重试
const PARALLEL_SEGMENT_MAX_ATTEMPTS: u32 = 100;
/// 哨兵错误：服务端无视 Range 返回 200。协调器清理断点后由 hf_transfer_loop 回退单流路径
const PARALLEL_RANGE_UNSUPPORTED: &str = "服务端不支持分段下载（Range 未被接受）";
/// 哨兵错误：远端文件大小与断点记录不一致（Range 416 / Content-Range 总量变化）。
/// 断点已不可信，协调器清理后由 hf_transfer_loop 回退单流路径从头下载新文件
const PARALLEL_REMOTE_CHANGED: &str = "远端文件大小已变化，请重新下载";

/// 段级断点元数据：记录总大小与每段已完成字节数，供暂停 / 重启后按段 Range 续传。
/// 位于 `{dest}.part.json`，原子写（tmp + rename）；损坏或版本不符时按缺失处理，回退旧断点映射。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct ParallelDownloadMeta {
    version: u8,
    total: u64,
    /// 每段已完成字节数（段内相对偏移，即从段起点算起已下载的字节）
    segments: Vec<u64>,
}

const PARALLEL_META_VERSION: u8 = 1;

fn parallel_meta_path(part_path: &Path) -> PathBuf {
    let mut os = part_path.as_os_str().to_os_string();
    os.push(".json");
    PathBuf::from(os)
}

/// 段数：指定线程数设置时取固定值（夹到 [2, 8]）；否则按文件大小 total / 256MB 夹到 [2, 8]
/// （64MB→2 段、1GB→4 段、≥2GB→8 段）
fn parallel_segment_count(total: u64, threads: Option<usize>) -> usize {
    if let Some(n) = threads {
        return n.clamp(2, PARALLEL_MAX_SEGMENTS);
    }
    ((total / PARALLEL_SEGMENT_BYTES).max(2)).min(PARALLEL_MAX_SEGMENTS as u64) as usize
}

/// 归一化「下载线程数」设置：None=自动；Some(1)=单流不分段；Some(n≥2)=固定段数（夹到 [2, 8]）；
/// 0 等非法值回落自动。
fn normalize_download_threads(value: Option<u32>) -> Option<usize> {
    match value {
        None | Some(0) => None,
        Some(n) => Some((n as usize).clamp(1, PARALLEL_MAX_SEGMENTS)),
    }
}

/// 把 [0, total) 均分为 `count` 段，返回每段 (start, end)（end 为开区间上界）。
fn split_byte_ranges(total: u64, count: usize) -> Vec<(u64, u64)> {
    if total == 0 || count == 0 {
        return Vec::new();
    }
    let base = total / count as u64;
    let rem = total % count as u64;
    let mut ranges = Vec::with_capacity(count);
    let mut start = 0u64;
    for index in 0..count as u64 {
        let len = base + u64::from(index < rem);
        if len == 0 {
            continue;
        }
        ranges.push((start, start + len));
        start += len;
    }
    ranges
}

/// 判定下载分段布局与续传基线，返回 (分段布局, 每段已完成字节, meta 是否可信)；
/// 返回 None 表示 part 长度 ≥ total 且无可信 meta（调用方按完成标记校验转正或清理重下）：
/// - meta 结构有效、total 匹配且与 part 长度一致 → 按 meta 记录的段数重建布局
///   （进行中任务的续传不受「下载线程数」设置变更影响），meta 可信；
/// - meta 不可信（part 缺失 / 版本或 total 不符 / 被外部截断）→ 忽略 meta，按当前设置的布局，
///   part 有前缀数据时按前缀映射续传；
/// - 无 meta 且 part 长度 < total → 旧版单流断点（连续前缀），按前缀差集映射。
fn resolve_download_layout(total: u64, part_len: u64, meta: Option<&ParallelDownloadMeta>, threads: Option<usize>) -> Option<(Vec<(u64, u64)>, Vec<u64>, bool)> {
    if total == 0 {
        return None;
    }
    // part 缺失时 meta 一律不可信（声称的进度无数据支撑）
    if let Some(meta) = meta.filter(|_| part_len > 0) {
        if meta.version == PARALLEL_META_VERSION && meta.total == total && !meta.segments.is_empty() {
            let meta_ranges = split_byte_ranges(total, meta.segments.len());
            if meta_ranges.len() == meta.segments.len() {
                let offsets: Vec<u64> = meta_ranges
                    .iter()
                    .zip(meta.segments.iter())
                    .map(|(&(start, end), &done)| done.min(end - start))
                    .collect();
                // meta 必须与 .part 实际长度一致：声称的最大绝对偏移不能超出 part 当前长度（P0-2）
                let max_claim = meta_ranges
                    .iter()
                    .zip(offsets.iter())
                    .map(|(&(start, _), &done)| start + done)
                    .max()
                    .unwrap_or(0);
                if part_len >= max_claim {
                    return Some((meta_ranges, offsets, true));
                }
            }
        }
        // meta 不可信：落入下方当前设置布局，调用方依 trusted=false 删除残留 meta
    }
    let setting_ranges = split_byte_ranges(total, parallel_segment_count(total, threads));
    if setting_ranges.is_empty() || part_len >= total {
        return None;
    }
    if part_len == 0 {
        let zeros = vec![0u64; setting_ranges.len()];
        return Some((setting_ranges, zeros, false));
    }
    // 旧版单流断点（连续前缀）：前缀差集映射，对任意段数成立
    let done: Vec<u64> = setting_ranges
        .iter()
        .map(|&(start, end)| part_len.saturating_sub(start).min(end - start))
        .collect();
    Some((setting_ranges, done, false))
}

/// 单流路径 `.part` 断点续传的处置决定。
/// 并行预分配的 `.part` 恒为全尺寸：切成「单线程」后续传若仍按长度转正，会把零洞残留
/// 当成完整模型（验收回归 P0）。规则：
/// - 全尺寸且存在并行段 meta、无完成标记 → 并行残留，删除重下（零洞不可信，也不做结构校验省 IO）；
/// - 全尺寸且（有完成标记，或无 meta 的旧版 / 单流断点）→ GGUF 结构校验通过才转正，否则删除重下；
/// - 超过 total 或校验失败 → 删除重下；部分断点 → 从该偏移续传。
/// `gguf_valid` 惰性求值：仅在可能转正时才会触发整文件结构校验。
enum SingleStreamResumeAction {
    Promote,
    Redownload,
    ResumeAt(u64),
}

fn decide_single_stream_resume(
    part_len: u64,
    full_total: u64,
    meta_exists: bool,
    marker_exists: bool,
    gguf_valid: impl FnOnce() -> bool,
) -> SingleStreamResumeAction {
    if full_total == 0 {
        return SingleStreamResumeAction::ResumeAt(part_len);
    }
    if part_len > full_total {
        return SingleStreamResumeAction::Redownload;
    }
    if part_len == full_total {
        if meta_exists && !marker_exists {
            return SingleStreamResumeAction::Redownload;
        }
        return if gguf_valid() {
            SingleStreamResumeAction::Promote
        } else {
            SingleStreamResumeAction::Redownload
        };
    }
    SingleStreamResumeAction::ResumeAt(part_len)
}

fn read_parallel_meta(meta_path: &Path) -> Option<ParallelDownloadMeta> {
    let text = fs::read_to_string(meta_path).ok()?;
    let meta: ParallelDownloadMeta = serde_json::from_str(&text).ok()?;
    if meta.version != PARALLEL_META_VERSION || meta.total == 0 || meta.segments.is_empty() {
        return None;
    }
    Some(meta)
}

/// 原子写段元数据（tmp + rename），避免进程崩溃留下半截 JSON 被误读。
fn write_parallel_meta(meta_path: &Path, meta: &ParallelDownloadMeta) {
    let tmp_path = {
        let mut os = meta_path.as_os_str().to_os_string();
        os.push(".tmp");
        PathBuf::from(os)
    };
    if let Ok(text) = serde_json::to_string(meta) {
        if fs::write(&tmp_path, text).is_ok() {
            let _ = fs::rename(&tmp_path, meta_path);
        }
    }
}

/// 完成标记路径：`{dest}.part.done`。全部段成功收尾后由协调器写入，转正成功后删除。
fn completion_marker_path(part_path: &Path) -> PathBuf {
    let mut os = part_path.as_os_str().to_os_string();
    os.push(".done");
    PathBuf::from(os)
}

/// 写完成标记。标记以「存在性」为信号且只在全部段确认完成后写入，
/// 极小文件直写即可（崩溃窗口内要么已存在、要么不存在，两种结果都安全）。
fn write_completion_marker(marker_path: &Path) {
    let _ = fs::write(marker_path, b"done");
}

/// 解析 `Content-Range: bytes <start>-<end>/<total>`，返回 (start, end, total)；total 为 `*` 时第三项为 None。
fn parse_content_range(header_value: &str) -> Option<(u64, u64, Option<u64>)> {
    let spec = header_value.trim().strip_prefix("bytes ")?;
    let (range_part, total_part) = spec.split_once('/')?;
    let (start_part, end_part) = range_part.split_once('-')?;
    let start = start_part.trim().parse().ok()?;
    let end = end_part.trim().parse().ok()?;
    let total = if total_part.trim() == "*" { None } else { total_part.trim().parse().ok() };
    Some((start, end, total))
}

/// 并行核心的进度事件发射：app 为 None 时跳过（集成测试直接驱动 parallel_transfer_loop 用）。
fn emit_parallel_progress(app: Option<&AppHandle>, task_id: &str, repo: &str, file: &str, phase: &str, percent: u32, downloaded: u64, total: u64, speed: u64, message: impl Into<String>) {
    if let Some(app) = app {
        emit_model_progress(app, task_id, repo, file, phase, percent, downloaded, total, speed, message);
    }
}

/// 分段并行下载的共享状态：各段线程进度 / 退出标志 + 协调器的致命错误槽。
#[derive(Default)]
struct ParallelRunState {
    /// 任一段线程遇到取消 / 暂停 / 接管 / 致命错误时置位，用于让兄弟段提前退出
    abort: AtomicBool,
    cancelled: AtomicBool,
    paused: AtomicBool,
    taken_over: AtomicBool,
    /// 首个致命错误（PARALLEL_RANGE_UNSUPPORTED 为回退哨兵；其余错误保留断点供续传）
    fatal: Mutex<Option<String>>,
    /// 每段绝对已完成字节数（段起点 + 段内已下载字节）
    progress: Vec<AtomicU64>,
    /// 各段线程是否已结束（协调器据此收尾）
    finished: Vec<AtomicBool>,
}

impl ParallelRunState {
    fn new(segment_count: usize) -> Self {
        Self {
            progress: (0..segment_count).map(|_| AtomicU64::new(0)).collect(),
            finished: (0..segment_count).map(|_| AtomicBool::new(false)).collect(),
            ..Default::default()
        }
    }

    /// 全部段的累计已完成字节数。progress 存的是绝对偏移（段起点 + 段内已下载），
    /// 聚合时必须减去各段起点，否则前缀长度会被重复计入。
    fn total_done(&self, ranges: &[(u64, u64)]) -> u64 {
        ranges
            .iter()
            .zip(self.progress.iter())
            .map(|(&(start, _), slot)| slot.load(Ordering::Relaxed).saturating_sub(start))
            .sum()
    }

    /// 把当前进度快照为段元数据落盘
    fn snapshot_meta(&self, meta_path: &Path, total: u64, ranges: &[(u64, u64)]) {
        let segments: Vec<u64> = ranges
            .iter()
            .zip(self.progress.iter())
            .map(|(&(start, end), slot)| slot.load(Ordering::Relaxed).saturating_sub(start).min(end - start))
            .collect();
        write_parallel_meta(
            meta_path,
            &ParallelDownloadMeta { version: PARALLEL_META_VERSION, total, segments },
        );
    }
}

fn set_parallel_fatal(state: &ParallelRunState, message: &str) {
    if let Ok(mut guard) = state.fatal.lock() {
        if guard.is_none() {
            *guard = Some(message.to_string());
        }
    }
    state.abort.store(true, Ordering::Relaxed);
}

/// 段重试前的退避等待（500ms 起按尝试次数翻倍，分 100ms 小步以便取消 / 暂停及时打断）。
/// 若等待期间被取消 / 暂停 / abort 打断则提前返回，由外层循环按标志收尾。
fn parallel_retry_backoff(attempt: u32, task: &Arc<DownloadTaskControl>, state: &ParallelRunState) {
    let wait_ms = 500u64.saturating_mul(1u64 << attempt.min(3));
    let mut waited = 0u64;
    while waited < wait_ms {
        if task.cancel.load(Ordering::Relaxed) || task.pause.load(Ordering::Relaxed) || state.abort.load(Ordering::Relaxed) {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
        waited += 100;
    }
}

/// 段线程单次读循环的退出结果
enum ParallelSegmentOutcome {
    /// 本段数据已全部读完
    Completed,
    /// 命中取消 / 暂停 / 接管 / abort 标志，交由外层循环置位并收尾
    Interrupted,
    /// 连接失败或中途断流，可重试
    Retry(String),
    /// 不可重试错误（写盘失败、非可重试 HTTP 状态、远端大小变化等）
    Fatal(String),
}

/// 单段下载线程：Range 请求 → seek 到断点偏移写盘 → 每 500ms 刷盘 → 断流退避重试。
/// 所有退出路径都必须置位对应 state 标志（cancelled / paused / taken_over / fatal），由协调器按标志收尾。
#[allow(clippy::too_many_arguments)]
fn run_parallel_segment(
    registry: &DownloadRegistry,
    task: &Arc<DownloadTaskControl>,
    task_id: &str,
    net_client: &reqwest::blocking::Client,
    url: &str,
    hf_token: &str,
    part_path: &Path,
    full_total: u64,
    index: usize,
    seg_end: u64,
    state: &ParallelRunState,
) {
    use std::io::{Read as _, Seek as _, SeekFrom, Write as _};
    let mut consecutive_failures: u32 = 0;
    let mut total_attempts: u32 = 0;

    'outer: while state.progress[index].load(Ordering::Relaxed) < seg_end {
        // 退出自检（与单流循环同语义）：兄弟线程已置 abort → 直接退出，由协调器按具体标志收尾
        if state.abort.load(Ordering::Relaxed) {
            return;
        }
        if task.cancel.load(Ordering::Relaxed) {
            state.cancelled.store(true, Ordering::Relaxed);
            state.abort.store(true, Ordering::Relaxed);
            return;
        }
        if task.pause.load(Ordering::Relaxed) {
            state.paused.store(true, Ordering::Relaxed);
            state.abort.store(true, Ordering::Relaxed);
            return;
        }
        // 孤儿自检：已被新一轮下载接管或摘除 → 退出且不碰文件（数据归新循环所有）
        if !registry.is_current(task_id, task) {
            state.taken_over.store(true, Ordering::Relaxed);
            state.abort.store(true, Ordering::Relaxed);
            return;
        }

        total_attempts += 1;
        if total_attempts > PARALLEL_SEGMENT_MAX_ATTEMPTS {
            set_parallel_fatal(state, "分段下载中断次数过多，请点击重试继续断点续传");
            return;
        }

        let offset = state.progress[index].load(Ordering::Relaxed);
        let range = format!("bytes={}-{}", offset, seg_end - 1);
        let mut segment_request = net_client.get(url).header("range", &range).timeout(std::time::Duration::from_secs(3600));
        if !hf_token.is_empty() && is_hf_url(url) {
            segment_request = segment_request.bearer_auth(hf_token);
        }
        let mut response = match segment_request.send() {
            Ok(response) => response,
            Err(error) => {
                if consecutive_failures >= PARALLEL_SEGMENT_RETRIES {
                    set_parallel_fatal(state, &format!("下载失败：{}", error));
                    return;
                }
                consecutive_failures += 1;
                parallel_retry_backoff(consecutive_failures - 1, task, state);
                continue 'outer;
            }
        };
        let status_code = response.status().as_u16();
        if status_code == 200 {
            // 服务端无视 Range：无法分段，交给协调器回退单流
            set_parallel_fatal(state, PARALLEL_RANGE_UNSUPPORTED);
            return;
        }
        if status_code == 416 {
            // Range 无法满足：远端文件通常已小于断点记录的大小时，断点不可信 → 清理后重下
            set_parallel_fatal(state, PARALLEL_REMOTE_CHANGED);
            return;
        }
        if !response.status().is_success() {
            if matches!(status_code, 408 | 429 | 500..=599) && consecutive_failures < PARALLEL_SEGMENT_RETRIES {
                drop(response);
                consecutive_failures += 1;
                parallel_retry_backoff(consecutive_failures - 1, task, state);
                continue 'outer;
            }
            set_parallel_fatal(state, &format!("下载失败：HTTP {}", status_code));
            return;
        }
        // 206：校验响应区间与总量和本次请求完全一致，防止代理 / CDN 返回错误区间把数据写到错误偏移
        match response
            .headers()
            .get(reqwest::header::CONTENT_RANGE)
            .and_then(|value| value.to_str().ok())
            .map(parse_content_range)
        {
            Some(Some((cr_start, cr_end, cr_total))) => {
                if cr_start != offset || cr_end != seg_end - 1 {
                    // 区间不符：分段不可信，回退单流从头下载
                    set_parallel_fatal(state, PARALLEL_RANGE_UNSUPPORTED);
                    return;
                }
                if let Some(remote_total) = cr_total {
                    if remote_total != full_total {
                        set_parallel_fatal(state, PARALLEL_REMOTE_CHANGED);
                        return;
                    }
                }
            }
            // 206 却缺失 / 无法解析 Content-Range：无法验证区间，同样回退单流
            _ => {
                set_parallel_fatal(state, PARALLEL_RANGE_UNSUPPORTED);
                return;
            }
        }

        // 写 .part 对应区段：独立句柄 seek 到本段断点偏移
        let mut file_handle = match fs::OpenOptions::new().write(true).open(part_path) {
            Ok(handle) => handle,
            Err(error) => {
                set_parallel_fatal(state, &format!("打开下载缓存文件失败：{}", error));
                return;
            }
        };
        if let Err(error) = file_handle.seek(SeekFrom::Start(offset)) {
            set_parallel_fatal(state, &format!("定位下载缓存文件失败：{}", error));
            return;
        }

        let mut buffer = [0u8; 128 * 1024];
        let mut cursor = offset;
        let mut last_flush_ms = now_ms();
        let outcome;
        loop {
            if task.cancel.load(Ordering::Relaxed)
                || task.pause.load(Ordering::Relaxed)
                || state.abort.load(Ordering::Relaxed)
                || !registry.is_current(task_id, task)
            {
                outcome = ParallelSegmentOutcome::Interrupted;
                break;
            }
            match response.read(&mut buffer) {
                Ok(0) => {
                    // EOF：必须已读满段尾才算完成；响应流提前结束按断流重试，防止短读留下零洞
                    outcome = if cursor == seg_end {
                        ParallelSegmentOutcome::Completed
                    } else {
                        ParallelSegmentOutcome::Retry(format!("下载中断：响应提前结束（已接收 {} / {}）", cursor, seg_end))
                    };
                    break;
                }
                Ok(count) => {
                    if let Err(error) = file_handle.write_all(&buffer[..count]) {
                        outcome = ParallelSegmentOutcome::Fatal(format!("写入下载文件失败：{}", error));
                        break;
                    }
                    cursor += count as u64;
                    state.progress[index].store(cursor, Ordering::Relaxed);
                    // 有有效字节即视为连接恢复健康，清零连续失败计数（偶发断流不应累计成整任务失败）
                    consecutive_failures = 0;
                    let now = now_ms();
                    if now.saturating_sub(last_flush_ms) >= 500 {
                        file_handle.flush().ok();
                        last_flush_ms = now;
                    }
                }
                Err(error) => {
                    outcome = ParallelSegmentOutcome::Retry(format!("下载中断：{}", error));
                    break;
                }
            }
        }
        file_handle.flush().ok();
        drop(file_handle);

        match outcome {
            ParallelSegmentOutcome::Completed => {
                state.progress[index].store(cursor, Ordering::Relaxed);
                consecutive_failures = 0;
            }
            ParallelSegmentOutcome::Interrupted => continue 'outer,
            ParallelSegmentOutcome::Retry(message) => {
                if consecutive_failures >= PARALLEL_SEGMENT_RETRIES {
                    set_parallel_fatal(state, &message);
                    return;
                }
                consecutive_failures += 1;
                parallel_retry_backoff(consecutive_failures - 1, task, state);
                continue 'outer;
            }
            ParallelSegmentOutcome::Fatal(message) => {
                set_parallel_fatal(state, &message);
                return;
            }
        }
    }
}

/// 分段并行下载主循环：预分配 .part → 各段线程并发写不同区段 → 协调线程聚合进度 / 定期落盘段元数据 →
/// 全部完成后写完成标记、校验并转正。暂停 / 取消 / 接管 / Range 不支持的收尾语义与单流路径一致。
/// app 传 None 时跳过进度事件发射（集成测试直接驱动本函数用）。
#[allow(clippy::too_many_arguments)]
fn parallel_transfer_loop(
    app: Option<&AppHandle>,
    registry: &DownloadRegistry,
    task: &Arc<DownloadTaskControl>,
    task_id: &str,
    repo_label: &str,
    file_label: &str,
    net_client: &reqwest::blocking::Client,
    url: &str,
    hf_token: &str,
    dest: &Path,
    allow_resume: bool,
    total: u64,
    threads: Option<usize>,
) -> Result<u64, String> {
    let part_path = staging_part_path(dest);
    let meta_path = parallel_meta_path(&part_path);
    let marker_path = completion_marker_path(&part_path);
    let legacy_part = dest.with_extension("part");
    let is_gguf = is_gguf_file_path(dest);

    // dest 处置（与单流路径同语义）：完整 → 清理断点残留直接返回；
    // 同大小但 GGUF 损坏 → 删除重下（避免残留被分卷探测误判为可用模型）；半截 → 迁移回 .part 按前缀映射续传
    if allow_resume && dest.exists() {
        let existing_len = fs::metadata(dest).map(|meta| meta.len()).unwrap_or(0);
        if existing_len == total {
            if !is_gguf || crate::verify_gguf_file_complete(dest).is_ok() {
                let _ = fs::remove_file(&part_path);
                let _ = fs::remove_file(&meta_path);
                let _ = fs::remove_file(&marker_path);
                let _ = fs::remove_file(&legacy_part);
                emit_parallel_progress(app, task_id, repo_label, file_label, "done", 100, existing_len, total, 0, "文件已存在");
                return Ok(existing_len);
            }
            let _ = fs::remove_file(dest);
        } else if existing_len > 0 && existing_len < total && !part_path.exists() {
            let _ = fs::rename(dest, &part_path);
        }
    }

    // 旧版单流断点（<stem>.part）迁移为 .part 缓存，保持旧断点可续
    if allow_resume && !part_path.exists() && legacy_part.exists() {
        let _ = fs::rename(&legacy_part, &part_path);
    }

    // 判定分段布局与续传基线：续传优先按 meta 记录的段数重建（进行中任务不受线程数设置变更影响），
    // 无 meta 时按当前设置；断点不可信时删除重下
    let part_len = if part_path.exists() { fs::metadata(&part_path).map(|meta| meta.len()).unwrap_or(0) } else { 0 };
    let meta = if allow_resume { read_parallel_meta(&meta_path) } else { None };
    let (ranges, done) = if !allow_resume {
        let _ = fs::remove_file(&part_path);
        let _ = fs::remove_file(&meta_path);
        let _ = fs::remove_file(&marker_path);
        let fresh = split_byte_ranges(total, parallel_segment_count(total, threads));
        let zeros = vec![0u64; fresh.len()];
        (fresh, zeros)
    } else {
        match resolve_download_layout(total, part_len, meta.as_ref(), threads) {
            Some((layout_ranges, offsets, meta_trusted)) => {
                // 不可信 meta（被截断 / 版本不符 / part 缺失）的残留：删除，避免下次续传误读
                if meta.is_some() && !meta_trusted {
                    let _ = fs::remove_file(&meta_path);
                }
                (layout_ranges, offsets)
            }
            None => {
                // 无可信 meta 且 part 长度 ≥ total：仅当完成标记存在才允许「已完成未转正」直接转正；
                // 预分配使 part 恒为全尺寸，无标记时可能是崩溃残留的全零文件，一律删除重下（P0-1）
                if part_len == total && part_path.exists() && marker_path.exists() && (!is_gguf || crate::verify_gguf_file_complete(&part_path).is_ok()) {
                    promote_part_to_dest(&part_path, dest)?;
                    let _ = fs::remove_file(&meta_path);
                    let _ = fs::remove_file(&marker_path);
                    let _ = fs::remove_file(&legacy_part);
                    emit_parallel_progress(app, task_id, repo_label, file_label, "done", 100, total, total, 0, "下载完成");
                    return Ok(total);
                }
                let _ = fs::remove_file(&part_path);
                let _ = fs::remove_file(&meta_path);
                let _ = fs::remove_file(&marker_path);
                let fresh = split_byte_ranges(total, parallel_segment_count(total, threads));
                let zeros = vec![0u64; fresh.len()];
                (fresh, zeros)
            }
        }
    };

    // 预分配 .part 至全尺寸（各段线程以独立句柄写各自区段，无需合并步骤）
    {
        let handle = fs::OpenOptions::new()
            .write(true)
            .create(true)
            .open(&part_path)
            .map_err(|error| format!("创建下载缓存文件失败：{}", error))?;
        handle
            .set_len(total)
            .map_err(|error| format!("预分配下载缓存文件失败：{}", error))?;
    }

    let state = ParallelRunState::new(ranges.len());
    for index in 0..ranges.len() {
        state.progress[index].store(ranges[index].0 + done[index], Ordering::Relaxed);
        if done[index] >= ranges[index].1 - ranges[index].0 {
            state.finished[index].store(true, Ordering::Relaxed);
        }
    }
    let initial_done = state.total_done(&ranges);
    // 预分配后立即写初始段 meta（仅可续传时）：即使进程在首个 500ms 周期前被杀，
    // 全尺寸 .part 也必有 meta 痕迹，单流续传路径可凭「meta 存在」识别并行残留而拒按长度转正
    if allow_resume {
        state.snapshot_meta(&meta_path, total, &ranges);
    }

    // move 闭包按值捕获，引用先绑定再传入（引用是 Copy，各段线程共享同一份状态）
    let part_ref: &Path = &part_path;
    let state_ref: &ParallelRunState = &state;
    std::thread::scope(|scope| {
        for index in 0..ranges.len() {
            if state_ref.finished[index].load(Ordering::Relaxed) {
                continue;
            }
            let seg_end = ranges[index].1;
            scope.spawn(move || {
                run_parallel_segment(
                    registry, task, task_id, net_client, url, hf_token,
                    part_ref, total, index, seg_end, state_ref,
                );
                state_ref.finished[index].store(true, Ordering::Relaxed);
            });
        }

        // 协调循环：聚合各段进度发事件（200ms 节流）、定期落盘段元数据（500ms），直到全部段线程结束
        let start_ms = now_ms();
        let mut last_emit_ms = start_ms;
        let mut last_heartbeat_ms = start_ms;
        let mut last_speed_ms = start_ms;
        let mut last_speed_bytes = initial_done;
        let mut last_meta_ms = start_ms;
        let mut last_emitted_done = u64::MAX;
        let mut current_speed: u64 = 0;
        loop {
            if state.finished.iter().all(|slot| slot.load(Ordering::Relaxed)) {
                break;
            }
            let now = now_ms();
            let speed_dt = now.saturating_sub(last_speed_ms);
            if speed_dt >= 500 {
                let total_done = state.total_done(&ranges);
                let instant = total_done.saturating_sub(last_speed_bytes) * 1000 / speed_dt;
                current_speed = if current_speed == 0 { instant } else { (current_speed * 3 + instant * 7) / 10 };
                last_speed_ms = now;
                last_speed_bytes = total_done;
            }
            if now.saturating_sub(last_emit_ms) >= 200 {
                let total_done = state.total_done(&ranges);
                // 有变化即发（200ms 节流）；连接停滞时至少每 2 秒发一次心跳，避免前端误判为冻结
                if total_done != last_emitted_done || now.saturating_sub(last_heartbeat_ms) >= 2000 {
                    let percent = if total > 0 { ((total_done as f64 / total as f64) * 100.0) as u32 } else { 0 };
                    emit_parallel_progress(app, task_id, repo_label, file_label, "download", percent, total_done, total, current_speed, format!("{}/{}", total_done, total));
                    last_emitted_done = total_done;
                    last_heartbeat_ms = now;
                }
                last_emit_ms = now;
            }
            // 仅可续传的下载才落盘段元数据：直链下载（allow_resume=false）异常退出后不留残留文件
            if allow_resume && now.saturating_sub(last_meta_ms) >= 500 {
                state.snapshot_meta(&meta_path, total, &ranges);
                last_meta_ms = now;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    });

    let total_done = state.total_done(&ranges);
    // 收尾：先实时复核任务控制器状态（段线程可能与 state 标志回写发生竞态，P1-1），再按 state 标志兜底。
    // 优先级：接管（不碰文件，数据归新循环）> 取消（删断点）> 暂停（落盘 meta 保留断点）> 致命错误
    if !registry.is_current(task_id, task) || state.taken_over.load(Ordering::Relaxed) {
        return Err("下载任务已被接管".into());
    }
    if task.cancel.load(Ordering::Relaxed) || state.cancelled.load(Ordering::Relaxed) {
        let _ = fs::remove_file(&part_path);
        let _ = fs::remove_file(&meta_path);
        let _ = fs::remove_file(&marker_path);
        let _ = fs::remove_file(&legacy_part);
        emit_parallel_progress(app, task_id, repo_label, file_label, "cancelled", 0, 0, 0, 0, "下载已取消");
        return Err("下载已取消".into());
    }
    if task.pause.load(Ordering::Relaxed) || state.paused.load(Ordering::Relaxed) {
        if allow_resume {
            state.snapshot_meta(&meta_path, total, &ranges);
        }
        emit_parallel_progress(app, task_id, repo_label, file_label, "paused", 0, total_done, total, 0, "已暂停，剩余部分保留在 .part 断点文件");
        return Err("下载已暂停".into());
    }
    if let Some(fatal) = state.fatal.lock().ok().and_then(|guard| guard.clone()) {
        if fatal == PARALLEL_RANGE_UNSUPPORTED || fatal == PARALLEL_REMOTE_CHANGED {
            // 断点已不可信（不支持 Range / 远端文件变化）：清理预分配断点，回退单流从头干净下载
            let _ = fs::remove_file(&part_path);
            let _ = fs::remove_file(&meta_path);
            let _ = fs::remove_file(&marker_path);
        }
        return Err(fatal);
    }
    if total_done != total {
        // 防御：无标志却字节不齐（理论不可达），保留断点供续传
        return Err(format!("下载未完成（已接收 {} / {} 字节），请点击重试继续断点续传", total_done, total));
    }

    // 全部段确认完成：先写完成标记（覆盖「已完成未转正」的崩溃窗口），再校验并转正
    write_completion_marker(&marker_path);
    let _ = fs::remove_file(&meta_path);
    let _ = fs::remove_file(&legacy_part);
    if is_gguf {
        if let Err(error) = crate::verify_gguf_file_complete(&part_path) {
            return Err(format!("{}（暂未写入模型目录，请点击重试继续或重新下载）", error));
        }
    }
    promote_part_to_dest(&part_path, dest)?;
    let _ = fs::remove_file(&marker_path);
    emit_parallel_progress(app, task_id, repo_label, file_label, "done", 100, total_done, total, 0, "下载完成");
    Ok(total_done)
}

/// 发起带鉴权的下载请求并做状态检查（gated 错误协议 / 404 / 其他 HTTP 错误）。
fn send_transfer_request(
    net_client: &reqwest::blocking::Client,
    url: &str,
    hf_token: &str,
) -> Result<reqwest::blocking::Response, String> {
    let mut request = net_client.get(url).timeout(std::time::Duration::from_secs(3600));
    if !hf_token.is_empty() && is_hf_url(url) {
        request = request.bearer_auth(hf_token);
    }
    let response = request.send().map_err(|error| format!("下载失败：{}", error))?;
    if !response.status().is_success() {
        let code = response.status().as_u16();
        if code == 401 || code == 403 {
            if hf_token.trim().is_empty() {
                return Err("HF_GATED_NEED_TOKEN::该模型需要授权（gated），请在设置中配置 Hugging Face Token".into());
            }
            return Err("HF_GATED_NO_PERMISSION::该模型无访问权限，请前往网页端同意模型许可协议后重试".into());
        }
        if code == 404 {
            return Err("文件不存在或仓库未公开（HTTP 404）".into());
        }
        return Err(format!("下载失败：HTTP {}", code));
    }
    Ok(response)
}

/// HF / 直链下载共用的传输核心：带鉴权发起请求 → 状态检查（gated 错误协议）→
/// 写入 `.part` 临时文件 +（可选）Range 断点续传 → 校验总字节与 GGUF 完整性后才转正为最终文件。
/// 下载期间绝不生成半截最终 `.gguf` 文件，避免被分卷探测或启动逻辑误判为已就绪。
#[allow(clippy::too_many_arguments)]
fn hf_transfer_loop(
    app: &AppHandle,
    registry: &DownloadRegistry,
    task: &Arc<DownloadTaskControl>,
    task_id: &str,
    repo_label: &str,
    file_label: &str,
    net_client: &reqwest::blocking::Client,
    url: &str,
    hf_token: &str,
    dest: &Path,
    allow_resume: bool,
    threads: Option<usize>,
) -> Result<u64, String> {
    use std::io::{Read as _, Write as _};
    let part_path = staging_part_path(dest);
    let legacy_part = dest.with_extension("part");
    let meta_path = parallel_meta_path(&part_path);
    let marker_path = completion_marker_path(&part_path);

    let mut response = send_transfer_request(net_client, url, hf_token)?;
    let mut full_total: u64 = response.content_length().unwrap_or(0);
    let is_gguf = is_gguf_file_path(dest);

    // 分段并行下载：文件足够大且总大小已知时，拆段多连接并行拉取写入同一 .part 的不同区段；
    // 线程数设置为 1（单流）时不启用；服务端不支持 Range（返回 200）或远端文件已变化时，
    // 并行路径已清理断点，此处回退下方单流路径从头下载
    if full_total >= PARALLEL_MIN_BYTES && threads != Some(1) {
        drop(response);
        match parallel_transfer_loop(Some(app), registry, task, task_id, repo_label, file_label, net_client, url, hf_token, dest, allow_resume, full_total, threads) {
            Ok(bytes) => return Ok(bytes),
            Err(error) if error == PARALLEL_RANGE_UNSUPPORTED || error == PARALLEL_REMOTE_CHANGED => {
                response = send_transfer_request(net_client, url, hf_token)?;
                full_total = response.content_length().unwrap_or(0);
            }
            Err(error) => return Err(error),
        }
    }

    if allow_resume && dest.exists() {
        let existing_len = fs::metadata(dest).map(|meta| meta.len()).unwrap_or(0);
        if full_total > 0 && existing_len == full_total {
            if !is_gguf || crate::verify_gguf_file_complete(dest).is_ok() {
                let _ = fs::remove_file(&part_path);
                let _ = fs::remove_file(&legacy_part);
                let _ = fs::remove_file(&meta_path);
                let _ = fs::remove_file(&marker_path);
                emit_model_progress(app, task_id, repo_label, file_label, "done", 100, existing_len, full_total, 0, "文件已存在");
                return Ok(existing_len);
            }
            // 与远端大小一致但 GGUF 结构已损坏：清理后重新下载
            let _ = fs::remove_file(dest);
        } else if full_total > 0 && existing_len > 0 && existing_len < full_total && !part_path.exists() {
            // 兼容旧版中断遗留的半截最终文件：迁移回 .part 继续断点续传，不再保留伪装的完整 .gguf；
            // 迁移来的是连续前缀数据，并行段 meta 若残留会描述错误的分散布局，一并清除
            let _ = fs::remove_file(&meta_path);
            let _ = fs::remove_file(&marker_path);
            let _ = fs::rename(dest, &part_path);
        }
    }

    if allow_resume && !part_path.exists() && legacy_part.exists() {
        let _ = fs::rename(&legacy_part, &part_path);
    }

    // 断点续传：仅从 .part 临时文件恢复；全尺寸 .part 可能是并行分段残留（预分配 + 零洞），
    // 处置由 decide_single_stream_resume 统一判定，绝不单凭长度转正
    let mut downloaded: u64 = 0;
    if allow_resume && part_path.exists() {
        let part_len = fs::metadata(&part_path).map(|meta| meta.len()).unwrap_or(0);
        match decide_single_stream_resume(
            part_len,
            full_total,
            meta_path.exists(),
            marker_path.exists(),
            || !is_gguf || crate::verify_gguf_file_complete(&part_path).is_ok(),
        ) {
            SingleStreamResumeAction::Promote => {
                promote_part_to_dest(&part_path, dest)?;
                let _ = fs::remove_file(&meta_path);
                let _ = fs::remove_file(&marker_path);
                let _ = fs::remove_file(&legacy_part);
                emit_model_progress(app, task_id, repo_label, file_label, "done", 100, part_len, full_total, 0, "下载完成");
                return Ok(part_len);
            }
            SingleStreamResumeAction::Redownload => {
                let _ = fs::remove_file(&part_path);
                let _ = fs::remove_file(&meta_path);
                let _ = fs::remove_file(&marker_path);
                let _ = fs::remove_file(&legacy_part);
            }
            SingleStreamResumeAction::ResumeAt(offset) => downloaded = offset,
        }
    }

    let mut file_handle: fs::File;
    if downloaded > 0 {
        let range = format!("bytes={}-", downloaded);
        let mut ranged_request = net_client.get(url).header("range", &range).timeout(std::time::Duration::from_secs(3600));
        if !hf_token.is_empty() && is_hf_url(url) {
            ranged_request = ranged_request.bearer_auth(hf_token);
        }
        let ranged = ranged_request.send().map_err(|error| format!("下载失败：{}", error))?;
        let status_code = ranged.status().as_u16();
        if status_code == 206 {
            if let Some(cr) = ranged.headers().get(reqwest::header::CONTENT_RANGE).and_then(|v| v.to_str().ok()) {
                if let Some(total_from_range) = parse_content_range_total(cr) {
                    if full_total == 0 {
                        full_total = total_from_range;
                    } else if total_from_range != full_total {
                        // 远端文件大小发生变化：重置为从头下载，避免拼接出损坏文件
                        downloaded = 0;
                        full_total = total_from_range;
                    }
                }
            }
            if downloaded > 0 {
                response = ranged;
                file_handle = fs::OpenOptions::new().append(true).create(true).open(&part_path).map_err(|error| format!("打开下载缓存文件失败：{}", error))?;
            } else {
                file_handle = fs::File::create(&part_path).map_err(|error| format!("创建下载缓存文件失败：{}", error))?;
            }
        } else if ranged.status().is_success() {
            response = ranged;
            downloaded = 0;
            if let Some(total) = response.content_length() {
                full_total = total;
            }
            file_handle = fs::File::create(&part_path).map_err(|error| format!("创建下载缓存文件失败：{}", error))?;
        } else if status_code == 416 {
            // Range 越界：沿用初始 200 响应从头覆盖重下
            downloaded = 0;
            file_handle = fs::File::create(&part_path).map_err(|error| format!("创建下载缓存文件失败：{}", error))?;
        } else {
            return Err(format!("下载失败：HTTP {}", ranged.status()));
        }
    } else {
        file_handle = fs::File::create(&part_path).map_err(|error| format!("创建下载缓存文件失败：{}", error))?;
    }

    let mut buffer = [0u8; 128 * 1024];
    let start_ms = now_ms();
    let mut last_emit_ms = start_ms;
    let mut last_speed_ms = start_ms;
    let mut last_speed_bytes = downloaded;
    let mut current_speed: u64 = 0;
    loop {
        // 孤儿循环自检：自己已不是该 taskId 注册的控制器（被新一轮下载接管或已摘除）→ 立即退出，
        // 否则暂停 / 取消标志永远送不到这个循环，它会带着过期进度一直下载
        if !registry.is_current(task_id, task) {
            drop(file_handle);
            return Err("下载任务已被接管".into());
        }
        if task.cancel.load(Ordering::Relaxed) {
            drop(file_handle);
            let _ = fs::remove_file(&part_path);
            let _ = fs::remove_file(&legacy_part);
            emit_model_progress(app, task_id, repo_label, file_label, "cancelled", 0, 0, 0, 0, "下载已取消");
            return Err("下载已取消".into());
        }
        if task.pause.load(Ordering::Relaxed) {
            // 暂停：数据本来就在 .part 临时文件，刷盘后直接关闭句柄即可
            task.pause.store(false, Ordering::Relaxed);
            file_handle.flush().ok();
            drop(file_handle);
            emit_model_progress(app, task_id, repo_label, file_label, "paused", 0, downloaded, full_total, 0, "已暂停，剩余部分保留在 .part 断点文件");
            return Err("下载已暂停".into());
        }
        let count = match response.read(&mut buffer) {
            Ok(n) => n,
            Err(error) => {
                file_handle.flush().ok();
                drop(file_handle);
                return Err(format!("下载中断：{}", error));
            }
        };
        if count == 0 {
            break;
        }
        file_handle.write_all(&buffer[..count]).map_err(|error| format!("写入下载文件失败：{}", error))?;
        downloaded += count as u64;
        let now = now_ms();
        let speed_dt = now.saturating_sub(last_speed_ms);
        if speed_dt >= 500 {
            let bytes_delta = downloaded.saturating_sub(last_speed_bytes);
            let instant = bytes_delta * 1000 / speed_dt;
            current_speed = if current_speed == 0 { instant } else { (current_speed * 3 + instant * 7) / 10 };
            last_speed_ms = now;
            last_speed_bytes = downloaded;
        }
        if now.saturating_sub(last_emit_ms) >= 200 {
            let percent = if full_total > 0 { ((downloaded as f64 / full_total as f64) * 100.0) as u32 } else { 0 };
            emit_model_progress(app, task_id, repo_label, file_label, "download", percent, downloaded, full_total, current_speed, format!("{downloaded}/{full_total}"));
            last_emit_ms = now;
        }
    }
    file_handle.flush().map_err(|error| error.to_string())?;
    drop(file_handle);

    if full_total > 0 && downloaded != full_total {
        if downloaded > full_total {
            let _ = fs::remove_file(&part_path);
        }
        return Err(format!(
            "下载未完成（已接收 {} / {} 字节），请点击重试继续断点续传",
            downloaded, full_total
        ));
    }
    if is_gguf {
        if let Err(err) = crate::verify_gguf_file_complete(&part_path) {
            return Err(format!("{}（暂未写入模型目录，请点击重试继续或重新下载）", err));
        }
    }

    promote_part_to_dest(&part_path, dest)?;
    let _ = fs::remove_file(&legacy_part);
    emit_model_progress(app, task_id, repo_label, file_label, "done", 100, downloaded, full_total, 0, "下载完成");
    Ok(downloaded)
}

/// 下载 HuggingFace 仓库中的指定文件到模型存储目录（流式 + 进度事件 + 断点续传）。
/// task_id：前端为每次下载生成的唯一标识；取消 / 暂停只作用于该任务自己的控制器。
#[tauri::command]
pub(crate) async fn hf_download(app: AppHandle, state: State<'_, DownloadRegistry>, repo: String, file: String, task_id: String) -> Result<HfDownloadResult, DownloadCommandError> {
    let config = read_config(&app)?;
    let network = config.network.clone().unwrap_or_default();
    let hf_token = config.hf_token.clone().unwrap_or_default();
    let threads = normalize_download_threads(config.download_threads);
    let root = models_root(&app, &config)?;
    let registry = state.inner().clone();
    let task = registry.register(&task_id);
    let loop_registry = registry.clone();
    let cleanup_task = task.clone();
    let closure_task_id = task_id.clone();
    let result = tauri::async_runtime::spawn_blocking(move || {
        let client = build_net_client(&network)?;
        let dest = model_download_dest(&root, &repo, &file)?;
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).map_err(|error| format!("创建下载目录失败：{}", error))?;
        }
        task.set_dest(&dest);
        let url = format!("{}/{}/resolve/main/{}", HF_DL_BASE, hf_repo_id(&repo), file);
        emit_model_progress(&app, &closure_task_id, &repo, &file, "download", 0, 0, 0, 0, "开始下载");
        // 多通道兜底：配置代理 → 直连 → 本机代理端口 → hf-mirror 镜像（浏览器常走 TUN / 软路由透明代理）
        let (net_client, effective_url) = download_hf_with_fallback(&client, &url)?;
        let size_bytes = hf_transfer_loop(&app, &loop_registry, &task, &closure_task_id, &repo, &file, &net_client, &effective_url, &hf_token, &dest, true, threads)?;
        Ok(HfDownloadResult {
            path: dest.to_string_lossy().to_string(),
            size_bytes,
        })
    })
    .await;
    // 无论成功失败都摘除控制器（若已被新一轮下载接管则保留新循环的控制器）
    registry.unregister_if_current(&task_id, &cleanup_task);
    match result {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(message)) => Err(DownloadCommandError::from_message(message)),
        Err(error) => Err(DownloadCommandError::from_message(format!("下载任务中断：{}", error))),
    }
}

/// 下载魔塔社区仓库中的指定文件到模型存储目录（流式 + 进度事件 + 断点续传）。
/// task_id：前端为每次下载生成的唯一标识；取消 / 暂停只作用于该任务自己的控制器。
#[tauri::command]
pub(crate) async fn ms_download(app: AppHandle, state: State<'_, DownloadRegistry>, repo: String, file: String, task_id: String) -> Result<HfDownloadResult, DownloadCommandError> {
    let config = read_config(&app)?;
    let network = config.network.clone().unwrap_or_default();
    let threads = normalize_download_threads(config.download_threads);
    let root = models_root(&app, &config)?;
    let registry = state.inner().clone();
    let task = registry.register(&task_id);
    let loop_registry = registry.clone();
    let cleanup_task = task.clone();
    let closure_task_id = task_id.clone();
    let result = tauri::async_runtime::spawn_blocking(move || {
        let client = build_net_client(&network)?;
        let dest = model_download_dest(&root, &repo, &file)?;
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).map_err(|error| format!("创建下载目录失败：{}", error))?;
        }
        task.set_dest(&dest);
        let url = format!("{}/api/v1/models/{}/repo?Revision=master&FilePath={}", MS_DL_BASE, hf_repo_id(&repo), file);
        emit_model_progress(&app, &closure_task_id, &repo, &file, "download", 0, 0, 0, 0, "开始下载");
        // 多通道兜底：直连 → 配置网络 → 本地代理
        let (net_client, effective_url) = download_ms_with_fallback(&client, &url)?;
        let size_bytes = hf_transfer_loop(&app, &loop_registry, &task, &closure_task_id, &repo, &file, &net_client, &effective_url, "", &dest, true, threads)?;
        Ok(HfDownloadResult {
            path: dest.to_string_lossy().to_string(),
            size_bytes,
        })
    })
    .await;
    registry.unregister_if_current(&task_id, &cleanup_task);
    match result {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(message)) => Err(DownloadCommandError::from_message(message)),
        Err(error) => Err(DownloadCommandError::from_message(format!("下载任务中断：{}", error))),
    }
}


/// 从任意直链 URL 下载文件到模型存储目录（流式 + 进度事件）。
/// task_id：前端生成的唯一任务标识，取消 / 暂停只作用于该任务。
#[tauri::command]
pub(crate) async fn hf_download_url(app: AppHandle, state: State<'_, DownloadRegistry>, url: String, task_id: String) -> Result<HfDownloadResult, DownloadCommandError> {
    let config = read_config(&app)?;
    let network = config.network.clone().unwrap_or_default();
    let hf_token = config.hf_token.clone().unwrap_or_default();
    let threads = normalize_download_threads(config.download_threads);
    let root = models_root(&app, &config)?;
    let registry = state.inner().clone();
    let task = registry.register(&task_id);
    let loop_registry = registry.clone();
    let cleanup_task = task.clone();
    let closure_task_id = task_id.clone();
    let result = tauri::async_runtime::spawn_blocking(move || {
        let client = build_net_client(&network)?;
        let raw_name = url.rsplit('/').next().filter(|name| !name.trim().is_empty()).unwrap_or("model.gguf").trim().to_string();
        let file_name: String = raw_name
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' { c } else { '_' })
            .collect();
        let file_name = if file_name.to_lowercase().ends_with(".gguf") { file_name } else { format!("{}.gguf", file_name) };
        let dest = root.join(&file_name);
        task.set_dest(&dest);
        let repo_id = "direct-url";
        emit_model_progress(&app, &closure_task_id, repo_id, &file_name, "download", 0, 0, 0, 0, "开始下载");
        // 多通道兜底：配置代理 → 直连 → 本机代理端口 → hf-mirror 镜像
        let (net_client, effective_url) = download_hf_with_fallback(&client, &url)?;
        let size_bytes = hf_transfer_loop(&app, &loop_registry, &task, &closure_task_id, repo_id, &file_name, &net_client, &effective_url, &hf_token, &dest, false, threads)?;
        Ok(HfDownloadResult {
            path: dest.to_string_lossy().to_string(),
            size_bytes,
        })
    })
    .await;
    registry.unregister_if_current(&task_id, &cleanup_task);
    match result {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(message)) => Err(DownloadCommandError::from_message(message)),
        Err(error) => Err(DownloadCommandError::from_message(format!("下载任务中断：{}", error))),
    }
}

/// 查询模型存储目录的可用空间（Windows 走 GetDiskFreeSpaceExW；其他平台返回 0）。
fn free_disk_space(path: &Path) -> (u64, u64) {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        unsafe {
            let mut free_avail: u64 = 0;
            let mut total: u64 = 0;
            let rc = GetDiskFreeSpaceExW(wide.as_ptr(), &mut free_avail, &mut total, std::ptr::null_mut());
            if rc == 0 { (0, 0) } else { (total, free_avail) }
        }
    }
    #[cfg(not(windows))]
    {
        let _ = path;
        (0, 0)
    }
}

/// 读取当前模型存储目录与剩余空间（缺省目录首次访问自动创建）。
#[tauri::command]
pub(crate) fn get_models_dir(app: AppHandle) -> Result<DiskUsage, String> {
    let config = read_config(&app)?;
    let root = models_root(&app, &config)?;
    fs::create_dir_all(&root).map_err(|error| error.to_string())?;
    let (total, free) = free_disk_space(&root);
    Ok(DiskUsage {
        path: root.to_string_lossy().to_string(),
        total_bytes: total,
        free_bytes: free,
    })
}

/// 选择模型存储目录：校验可写（写入探针文件），不直接持久化（由前端保存配置）。
#[tauri::command]
pub(crate) async fn pick_models_dir(app: AppHandle) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let Some(file_path) = app.dialog().file().blocking_pick_folder() else {
            return Ok(String::new());
        };
        let Some(folder) = file_path.as_path() else {
            return Ok(String::new());
        };
        let probe = folder.join(".cookllm_write_test");
        let writable = fs::write(&probe, b"ok").is_ok();
        if !writable {
            return Err("所选目录不可写，请更换目录".into());
        }
        let _ = fs::remove_file(&probe);
        Ok(folder.to_string_lossy().to_string())
    })
    .await
    .map_err(|e| format!("选择模型目录中断：{e}"))?
}

/// 模型存储根目录：优先用户配置的自定义目录，其次应用数据目录下的 models（首次访问自动创建）。
fn models_root(app: &AppHandle, config: &AppConfig) -> Result<PathBuf, String> {
    if let Some(dir) = config.models_dir.as_deref().filter(|path| !path.trim().is_empty()) {
        return Ok(PathBuf::from(dir.trim()));
    }
    let directory = app.path().app_data_dir().map_err(|error| error.to_string())?;
    let path = directory.join("models");
    fs::create_dir_all(&path).map_err(|error| format!("创建模型目录失败：{}", error))?;
    Ok(path)
}

#[cfg(test)]
mod parallel_download_tests {
    use super::{
        completion_marker_path, decide_single_stream_resume, normalize_download_threads,
        parallel_meta_path, parallel_segment_count, parallel_transfer_loop, read_parallel_meta,
        resolve_download_layout, run_parallel_segment, split_byte_ranges, staging_part_path,
        write_completion_marker, write_parallel_meta, DownloadRegistry, ParallelDownloadMeta,
        ParallelRunState, PARALLEL_META_VERSION, PARALLEL_RANGE_UNSUPPORTED, PARALLEL_SEGMENT_BYTES,
    };
    use std::fs;
    use std::sync::atomic::Ordering;

    #[derive(Clone, Copy)]
    enum TestServerMode {
        /// 正常 Range 支持：206 + 正确 Content-Range + 对应字节切片
        Range,
        /// 无视 Range：一律 200 全量返回
        NoRange,
        /// 206 + 正确 Content-Range 但空 body（模拟响应流提前结束）
        EmptyRange,
        /// 206 但 Content-Range 区间恒为 0..total-1（模拟代理 / CDN 返回错误区间）
        WrongInterval,
    }

    /// 最小本地 HTTP 服务器，按模式模拟各种 Range 行为。逐连接起线程以支持并发。
    fn spawn_test_server(data: Vec<u8>, mode: TestServerMode) -> std::net::SocketAddr {
        use std::io::{Read as _, Write as _};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { break };
                let data = data.clone();
                std::thread::spawn(move || {
                    let mut header_buf = Vec::new();
                    let mut byte = [0u8; 1];
                    while !header_buf.windows(4).any(|window| window == b"\r\n\r\n") {
                        if stream.read(&mut byte).unwrap_or(0) != 1 {
                            return;
                        }
                        header_buf.push(byte[0]);
                    }
                    let headers = String::from_utf8_lossy(&header_buf).to_lowercase();
                    let range_value = headers
                        .lines()
                        .find(|line| line.starts_with("range:"))
                        .and_then(|line| line.split_once(':').map(|(_, value)| value.trim().to_string()));
                    let total = data.len();
                    let ranged = !matches!(mode, TestServerMode::NoRange) && range_value.is_some();
                    let (start, end) = match range_value.as_deref().filter(|_| ranged).and_then(|value| value.strip_prefix("bytes=")) {
                        Some(spec) => {
                            let mut parts = spec.split('-');
                            let start: usize = parts.next().and_then(|value| value.parse().ok()).unwrap_or(0);
                            let end: usize = parts.next().and_then(|value| value.parse().ok()).unwrap_or(total.saturating_sub(1));
                            (start.min(total.saturating_sub(1)), end.min(total.saturating_sub(1)))
                        }
                        None => (0, total.saturating_sub(1)),
                    };
                    let body = if matches!(mode, TestServerMode::EmptyRange) { Vec::new() } else { data[start..=end].to_vec() };
                    let mut head = format!("HTTP/1.1 {}\r\n", if ranged { "206 Partial Content" } else { "200 OK" });
                    if ranged {
                        let (cr_start, cr_end) = if matches!(mode, TestServerMode::WrongInterval) {
                            (0, total.saturating_sub(1))
                        } else {
                            (start, end)
                        };
                        head.push_str(&format!("Content-Range: bytes {}-{}/{}\r\n", cr_start, cr_end, total));
                    }
                    head.push_str(&format!("Content-Length: {}\r\nConnection: close\r\n\r\n", body.len()));
                    let _ = stream.write_all(head.as_bytes());
                    let _ = stream.write_all(&body);
                    let _ = stream.flush();
                });
            }
        });
        addr
    }

    /// 独立临时目录（按测试名隔离），避免相互干扰
    fn test_dirs(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("cookllm-dl-{}-{}", name, std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn segment_workers_write_disjoint_ranges_and_resume_correctly() {
        let total = 3 * 1024 * 1024usize;
        let data: Vec<u8> = (0..total).map(|index| (index % 251) as u8).collect();
        let addr = spawn_test_server(data.clone(), TestServerMode::Range);

        let dir = test_dirs("parallel-io");
        let part = dir.join("model.gguf.part");
        {
            let handle = fs::File::create(&part).unwrap();
            handle.set_len(total as u64).unwrap();
        }

        let registry = DownloadRegistry::default();
        let task = registry.register("io-test");
        let count = 4;
        let ranges = split_byte_ranges(total as u64, count);
        let state = ParallelRunState::new(count);
        let client = reqwest::blocking::Client::new();
        let url = format!("http://{}/repo/model.bin", addr);
        // move 闭包按值捕获，引用先绑定再传入（引用是 Copy，各段线程共享同一份状态）
        let registry_ref = &registry;
        let task_ref = &task;
        let client_ref = &client;
        let url_ref: &str = &url;
        let part_ref = part.as_path();
        let state_ref = &state;

        // 第一轮：4 段全量并发下载，落盘字节必须与源数据完全一致
        std::thread::scope(|scope| {
            for index in 0..count {
                let seg_end = ranges[index].1;
                scope.spawn(move || {
                    run_parallel_segment(registry_ref, task_ref, "io-test", client_ref, url_ref, "", part_ref, total as u64, index, seg_end, state_ref);
                });
            }
        });
        assert!(state.fatal.lock().unwrap().is_none(), "不应有致命错误：{:?}", state.fatal.lock().unwrap());
        assert!(!state.cancelled.load(Ordering::Relaxed) && !state.paused.load(Ordering::Relaxed));
        assert_eq!(state.total_done(&ranges), total as u64);
        assert_eq!(fs::read(&part).unwrap(), data);

        // 第二轮：模拟「首段完成、第二段完成一半时暂停」，并污染半程之后的数据，
        // 仅重跑未完成段 → 续传必须用正确数据覆盖污染区，最终文件仍与源一致
        for index in 0..count {
            let (start, end) = ranges[index];
            let done = if index == 0 { end - start } else if index == 1 { (end - start) / 2 } else { 0 };
            state.progress[index].store(start + done, Ordering::Relaxed);
        }
        {
            use std::io::{Seek as _, Write as _};
            let mut handle = fs::OpenOptions::new().write(true).open(&part).unwrap();
            handle.seek(std::io::SeekFrom::Start(ranges[1].0 + (ranges[1].1 - ranges[1].0) / 2)).unwrap();
            handle.write_all(&vec![0xAAu8; 1024]).unwrap();
        }
        std::thread::scope(|scope| {
            for index in 0..count {
                if state.progress[index].load(Ordering::Relaxed) >= ranges[index].1 {
                    continue;
                }
                let seg_end = ranges[index].1;
                scope.spawn(move || {
                    run_parallel_segment(registry_ref, task_ref, "io-test", client_ref, url_ref, "", part_ref, total as u64, index, seg_end, state_ref);
                });
            }
        });
        assert!(state.fatal.lock().unwrap().is_none());
        assert_eq!(state.total_done(&ranges), total as u64);
        assert_eq!(fs::read(&part).unwrap(), data);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn range_ignored_server_sets_unsupported_sentinel() {
        let total = 4096usize;
        let data: Vec<u8> = (0..total).map(|index| (index % 7) as u8).collect();
        // NoRange：服务端无视 Range 返回 200 → 段线程必须置回退哨兵
        let addr = spawn_test_server(data, TestServerMode::NoRange);

        let dir = test_dirs("parallel-norange");
        let part = dir.join("model.bin.part");
        {
            let handle = fs::File::create(&part).unwrap();
            handle.set_len(total as u64).unwrap();
        }

        let registry = DownloadRegistry::default();
        let task = registry.register("norange-test");
        let state = ParallelRunState::new(1);
        let client = reqwest::blocking::Client::new();
        let url = format!("http://{}/repo/model.bin", addr);
        run_parallel_segment(&registry, &task, "norange-test", &client, &url, "", &part, total as u64, 0, total as u64, &state);

        assert_eq!(state.fatal.lock().unwrap().as_deref(), Some(PARALLEL_RANGE_UNSUPPORTED));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn splits_total_into_contiguous_covering_ranges() {
        // 均分
        assert_eq!(split_byte_ranges(1000, 4), vec![(0, 250), (250, 500), (500, 750), (750, 1000)]);
        // 不整除：余数分配给前几段
        assert_eq!(split_byte_ranges(10, 3), vec![(0, 4), (4, 7), (7, 10)]);
        // 零总量 / 零段数返回空
        assert!(split_byte_ranges(0, 4).is_empty());
        assert!(split_byte_ranges(100, 0).is_empty());
        // 大文件：段数正确、区间连续且完整覆盖
        let total = 5 * 1024 * 1024 * 1024;
        let ranges = split_byte_ranges(total, parallel_segment_count(total, None));
        assert_eq!(ranges.len(), 8);
        assert_eq!(ranges.first().unwrap().0, 0);
        assert_eq!(ranges.last().unwrap().1, total);
        for pair in ranges.windows(2) {
            assert_eq!(pair[0].1, pair[1].0);
        }
    }

    #[test]
    fn segment_count_follows_size_clamp_and_setting() {
        // 自动模式：按文件大小
        assert_eq!(parallel_segment_count(64 * 1024 * 1024, None), 2);
        assert_eq!(parallel_segment_count(512 * 1024 * 1024, None), 2);
        assert_eq!(parallel_segment_count(1024 * 1024 * 1024, None), 4);
        assert_eq!(parallel_segment_count(2 * 1024 * 1024 * 1024, None), 8);
        assert_eq!(parallel_segment_count(10 * 1024 * 1024 * 1024, None), 8);
        // 设置模式：固定段数（夹到 [2, 8]）
        assert_eq!(parallel_segment_count(64 * 1024 * 1024, Some(4)), 4);
        assert_eq!(parallel_segment_count(10 * 1024 * 1024 * 1024, Some(2)), 2);
        assert_eq!(parallel_segment_count(1024 * 1024 * 1024, Some(16)), 8);
        assert_eq!(parallel_segment_count(1024 * 1024 * 1024, Some(3)), 3);
        // 设置归一化：None/0 → 自动；1 保留（单流语义在分派处处理）；n 夹到 [1, 8]
        assert_eq!(normalize_download_threads(None), None);
        assert_eq!(normalize_download_threads(Some(0)), None);
        assert_eq!(normalize_download_threads(Some(1)), Some(1));
        assert_eq!(normalize_download_threads(Some(4)), Some(4));
        assert_eq!(normalize_download_threads(Some(32)), Some(8));
        let total = 1024 * 1024 * 1024;
        assert_eq!(split_byte_ranges(total, parallel_segment_count(total, None)).len(), 4);
        assert!(PARALLEL_SEGMENT_BYTES >= 64 * 1024 * 1024);
    }

    #[test]
    fn layout_resolution_meta_trust_prefix_and_anomalies() {
        let total = 1024u64; // 自动 / 无设置：2 段 (0,512)、(512,1024)
        // meta 有效且与 part 长度一致 → 按 meta 记录的段数重建布局（即使当前设置为 4 段，进行中任务不受影响）
        let meta = ParallelDownloadMeta { version: PARALLEL_META_VERSION, total, segments: vec![500, 9999] };
        let (ranges, done, trusted) = resolve_download_layout(total, total, Some(&meta), Some(4)).unwrap();
        assert!(trusted);
        assert_eq!(ranges, vec![(0, 512), (512, 1024)]);
        assert_eq!(done, vec![500, 512]); // 越界值夹到段长
        // P0-2：meta 声称的进度超出 part 实际长度（被外部截断）→ 不可信，降级设置布局 + 前缀映射
        let (_, done, trusted) = resolve_download_layout(total, 600, Some(&meta), None).unwrap();
        assert!(!trusted);
        assert_eq!(done, vec![512, 88]);
        // meta 与当前任务不匹配（远端文件变化 / 版本不符）→ 不可信
        let stale = ParallelDownloadMeta { version: PARALLEL_META_VERSION, total: total + 1, segments: vec![0, 0] };
        let (_, done, trusted) = resolve_download_layout(total, 600, Some(&stale), None).unwrap();
        assert!(!trusted);
        assert_eq!(done, vec![512, 88]);
        let wrong_version = ParallelDownloadMeta { version: PARALLEL_META_VERSION + 1, total, segments: vec![0, 0] };
        assert!(!resolve_download_layout(total, 600, Some(&wrong_version), None).unwrap().2);
        // part 缺失（长度 0）但 meta 声称进度 → 数据已丢失，不可信全零
        let (_, done, trusted) = resolve_download_layout(total, 0, Some(&meta), None).unwrap();
        assert!(!trusted);
        assert_eq!(done, vec![0, 0]);
        // 无 meta 且无断点 → 全零（按当前设置布局）
        assert_eq!(resolve_download_layout(total, 0, None, None).unwrap().1, vec![0, 0]);
        // 旧版单流断点（连续前缀 600 字节）：首段满、次段 88 字节；前缀恰落段边界
        assert_eq!(resolve_download_layout(total, 600, None, None).unwrap().1, vec![512, 88]);
        assert_eq!(resolve_download_layout(total, 512, None, None).unwrap().1, vec![512, 0]);
        // 无 meta 且 part 长度 ≥ total → None（调用方按完成标记校验 / 清理，P0-1）
        assert!(resolve_download_layout(total, total, None, None).is_none());
        assert!(resolve_download_layout(total, total + 1, None, None).is_none());
        // 线程数设置影响无 meta 时的段数
        let (ranges, _, _) = resolve_download_layout(4096, 0, None, Some(4)).unwrap();
        assert_eq!(ranges.len(), 4);
    }

    #[test]
    fn meta_roundtrip_through_atomic_write() {
        let dir = std::env::temp_dir().join(format!("cookllm-dl-parallel-meta-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let part = dir.join("model.gguf.part");
        let meta_path = parallel_meta_path(&part);
        assert_eq!(meta_path, dir.join("model.gguf.part.json"));

        let meta = ParallelDownloadMeta { version: PARALLEL_META_VERSION, total: 4096, segments: vec![100, 200, 300, 400] };
        write_parallel_meta(&meta_path, &meta);
        assert_eq!(read_parallel_meta(&meta_path), Some(meta.clone()));
        // 原子写：tmp 文件应已被 rename，不残留
        assert!(!dir.join("model.gguf.part.json.tmp").exists());

        // 覆盖写仍为原子替换
        let next = ParallelDownloadMeta { version: PARALLEL_META_VERSION, total: 4096, segments: vec![0, 0, 0, 0] };
        write_parallel_meta(&meta_path, &next);
        assert_eq!(read_parallel_meta(&meta_path), Some(next));

        // 损坏 JSON / 字段缺失按无效处理
        fs::write(&meta_path, "{ not json").unwrap();
        assert_eq!(read_parallel_meta(&meta_path), None);
        fs::write(&meta_path, r#"{"version":1,"total":0,"segments":[]}"#).unwrap();
        assert_eq!(read_parallel_meta(&meta_path), None);
        let _ = fs::remove_dir_all(&dir);
    }

    // ==================== parallel_transfer_loop 级集成测试（app=None 跳过事件发射） ====================

    #[test]
    fn parallel_loop_fresh_download_promotes_and_cleans_staging() {
        let total = 3 * 1024 * 1024usize;
        let data: Vec<u8> = (0..total).map(|index| (index % 251) as u8).collect();
        let addr = spawn_test_server(data.clone(), TestServerMode::Range);
        let dir = test_dirs("loop-fresh");
        let dest = dir.join("model.bin");
        let registry = DownloadRegistry::default();
        let task = registry.register("loop-fresh");
        let client = reqwest::blocking::Client::new();
        let url = format!("http://{}/repo/model.bin", addr);

        let result = parallel_transfer_loop(None, &registry, &task, "loop-fresh", "repo", "model.bin", &client, &url, "", &dest, true, total as u64, None);
        assert!(result.is_ok(), "{:?}", result.err());
        assert_eq!(fs::read(&dest).unwrap(), data);
        // 转正后不留任何暂存残留
        let part = staging_part_path(&dest);
        assert!(!part.exists(), "断点文件应已转正");
        assert!(!parallel_meta_path(&part).exists(), "meta 不应残留");
        assert!(!completion_marker_path(&part).exists(), "完成标记不应残留");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parallel_loop_zero_filled_part_without_marker_is_redownloaded() {
        // P0-1 回归：预分配全零 .part（崩溃残留）且无完成标记 → 绝不允许转正，必须重下
        let total = 1024 * 1024usize;
        let data: Vec<u8> = (0..total).map(|index| (index % 199) as u8).collect();
        let addr = spawn_test_server(data.clone(), TestServerMode::Range);
        let dir = test_dirs("loop-zero");
        let dest = dir.join("model.bin");
        {
            let handle = fs::File::create(staging_part_path(&dest)).unwrap();
            handle.set_len(total as u64).unwrap(); // 全零预分配
        }
        let registry = DownloadRegistry::default();
        let task = registry.register("loop-zero");
        let client = reqwest::blocking::Client::new();
        let url = format!("http://{}/repo/model.bin", addr);

        let result = parallel_transfer_loop(None, &registry, &task, "loop-zero", "repo", "model.bin", &client, &url, "", &dest, true, total as u64, None);
        assert!(result.is_ok(), "{:?}", result.err());
        assert_eq!(fs::read(&dest).unwrap(), data);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parallel_loop_marker_without_meta_promotes_complete_part() {
        // P0-1 反向：完成标记存在 + part 数据完整（meta 缺失）→ 直接转正，不发起任何网络请求
        let total = 1024 * 1024usize;
        let data: Vec<u8> = (0..total).map(|index| (index % 199) as u8).collect();
        let dir = test_dirs("loop-marker");
        let dest = dir.join("model.bin");
        let part = staging_part_path(&dest);
        fs::write(&part, &data).unwrap();
        write_completion_marker(&completion_marker_path(&part));
        let registry = DownloadRegistry::default();
        let task = registry.register("loop-marker");
        let client = reqwest::blocking::Client::new();
        // 不可达地址：若走到下载分支必然失败，以此证明命中了标记转正分支
        let url = "http://127.0.0.1:1/unreachable.bin".to_string();

        let result = parallel_transfer_loop(None, &registry, &task, "loop-marker", "repo", "model.bin", &client, &url, "", &dest, true, total as u64, None);
        assert!(result.is_ok(), "{:?}", result.err());
        assert_eq!(fs::read(&dest).unwrap(), data);
        assert!(!part.exists() && !completion_marker_path(&part).exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parallel_loop_truncated_part_with_meta_falls_back_to_prefix_resume() {
        // P0-2 回归：part 被外部截断 + meta 声称进度超出截断点 → 丢弃 meta 按前缀映射续传，最终字节一致
        let total = 1024 * 1024usize;
        let data: Vec<u8> = (0..total).map(|index| (index % 199) as u8).collect();
        let addr = spawn_test_server(data.clone(), TestServerMode::Range);
        let dir = test_dirs("loop-trunc");
        let dest = dir.join("model.bin");
        let part = staging_part_path(&dest);
        fs::write(&part, &data[..600]).unwrap(); // 仅前 600 字节是真实数据
        write_parallel_meta(
            &parallel_meta_path(&part),
            &ParallelDownloadMeta {
                version: PARALLEL_META_VERSION,
                total: total as u64,
                // 2 段各 524288 字节：次段声称 300000 → 最大绝对偏移 824288 > 600，meta 不可信
                segments: vec![400_000, 300_000],
            },
        );
        let registry = DownloadRegistry::default();
        let task = registry.register("loop-trunc");
        let client = reqwest::blocking::Client::new();
        let url = format!("http://{}/repo/model.bin", addr);

        let result = parallel_transfer_loop(None, &registry, &task, "loop-trunc", "repo", "model.bin", &client, &url, "", &dest, true, total as u64, None);
        assert!(result.is_ok(), "{:?}", result.err());
        assert_eq!(fs::read(&dest).unwrap(), data);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parallel_loop_pause_keeps_staging_and_writes_meta() {
        let total = 1024 * 1024usize;
        let addr = spawn_test_server((0..total).map(|index| (index % 199) as u8).collect(), TestServerMode::Range);
        let dir = test_dirs("loop-pause");
        let dest = dir.join("model.bin");
        let registry = DownloadRegistry::default();
        let task = registry.register("loop-pause");
        task.pause.store(true, Ordering::Relaxed); // 暂停请求先于下载到达
        let client = reqwest::blocking::Client::new();
        let url = format!("http://{}/repo/model.bin", addr);

        let result = parallel_transfer_loop(None, &registry, &task, "loop-pause", "repo", "model.bin", &client, &url, "", &dest, true, total as u64, None);
        assert_eq!(result.unwrap_err(), "下载已暂停");
        assert!(!dest.exists());
        assert!(staging_part_path(&dest).exists(), "暂停应保留断点文件");
        assert!(parallel_meta_path(&staging_part_path(&dest)).exists(), "暂停应落盘段 meta");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parallel_loop_cancel_removes_staging_files() {
        let total = 1024 * 1024usize;
        let addr = spawn_test_server((0..total).map(|index| (index % 199) as u8).collect(), TestServerMode::Range);
        let dir = test_dirs("loop-cancel");
        let dest = dir.join("model.bin");
        let registry = DownloadRegistry::default();
        let task = registry.register("loop-cancel");
        task.cancel.store(true, Ordering::Relaxed);
        let client = reqwest::blocking::Client::new();
        let url = format!("http://{}/repo/model.bin", addr);

        let result = parallel_transfer_loop(None, &registry, &task, "loop-cancel", "repo", "model.bin", &client, &url, "", &dest, true, total as u64, None);
        assert_eq!(result.unwrap_err(), "下载已取消");
        assert!(!dest.exists());
        assert!(!staging_part_path(&dest).exists(), "取消应删除断点");
        assert!(!parallel_meta_path(&staging_part_path(&dest)).exists(), "取消应删除 meta");
        assert!(!completion_marker_path(&staging_part_path(&dest)).exists(), "取消应删除完成标记");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parallel_loop_takeover_leaves_files_untouched() {
        let total = 1024 * 1024usize;
        let addr = spawn_test_server((0..total).map(|index| (index % 199) as u8).collect(), TestServerMode::Range);
        let dir = test_dirs("loop-takeover");
        let dest = dir.join("model.bin");
        let registry = DownloadRegistry::default();
        let task = registry.register("loop-takeover");
        // 模拟被新一轮下载接管：旧控制器已从注册表摘除
        registry.unregister("loop-takeover");
        let client = reqwest::blocking::Client::new();
        let url = format!("http://{}/repo/model.bin", addr);

        let result = parallel_transfer_loop(None, &registry, &task, "loop-takeover", "repo", "model.bin", &client, &url, "", &dest, true, total as u64, None);
        assert_eq!(result.unwrap_err(), "下载任务已被接管");
        assert!(!dest.exists());
        assert!(staging_part_path(&dest).exists(), "接管后断点归新循环所有，旧循环不得删除");
        // 初始 meta 必须在预分配后立即落盘：接管路径不写 meta，此处存在即证明初始写生效，
        // 保证「进程在首个 500ms 周期前被杀」时单流续传也能凭 meta 识别并行残留
        assert!(parallel_meta_path(&staging_part_path(&dest)).exists(), "预分配后应立即写入初始段 meta");
        assert!(!completion_marker_path(&staging_part_path(&dest)).exists(), "接管断点无完成标记");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn single_stream_resume_decision_matrix() {
        use super::{decide_single_stream_resume as decide, SingleStreamResumeAction::*};
        let total = 1024u64;
        // 并行残留（全尺寸 + 有 meta 无标记）：绝不转正、直接重下，且不触发 GGUF 整文件校验省 IO
        let mut gguf_checked = false;
        assert!(matches!(decide(total, total, true, false, || { gguf_checked = true; true }), Redownload));
        assert!(!gguf_checked, "并行残留应直接重下，不应触发 GGUF 结构校验");
        // 有完成标记（并行已完成未转正）：校验通过转正，校验失败重下
        assert!(matches!(decide(total, total, false, true, || true), Promote));
        assert!(matches!(decide(total, total, true, true, || true), Promote));
        assert!(matches!(decide(total, total, false, true, || false), Redownload));
        // 无 meta 无标记的旧版 / 单流全尺寸断点：维持旧语义，校验通过转正、失败重下
        assert!(matches!(decide(total, total, false, false, || true), Promote));
        assert!(matches!(decide(total, total, false, false, || false), Redownload));
        // 部分断点从偏移续传；超过 total 重下；total 未知按断点长度续传
        assert!(matches!(decide(400, total, false, false, || true), ResumeAt(400)));
        assert!(matches!(decide(total + 1, total, false, false, || true), Redownload));
        assert!(matches!(decide(400, 0, false, false, || true), ResumeAt(400)));
    }

    #[test]
    fn parallel_pause_residue_rejected_by_single_stream_resume() {
        // 验收回归场景：并行下载暂停（预分配全尺寸 .part + 段 meta、无完成标记）→
        // 设置切「单线程」后续传 → 单流续传处置必须为「删除重下」，不得把零洞残留转正为完整模型
        let total = 1024 * 1024usize;
        let addr = spawn_test_server((0..total).map(|index| (index % 199) as u8).collect(), TestServerMode::Range);
        let dir = test_dirs("pause-then-single-stream");
        let dest = dir.join("model.bin");
        let registry = DownloadRegistry::default();
        let task = registry.register("pause-then-single");
        task.pause.store(true, Ordering::Relaxed); // 暂停请求先于下载到达
        let client = reqwest::blocking::Client::new();
        let url = format!("http://{}/repo/model.bin", addr);

        let result = parallel_transfer_loop(None, &registry, &task, "pause-then-single", "repo", "model.bin", &client, &url, "", &dest, true, total as u64, None);
        assert_eq!(result.unwrap_err(), "下载已暂停");

        let part = staging_part_path(&dest);
        let meta_path = parallel_meta_path(&part);
        let marker_path = completion_marker_path(&part);
        assert_eq!(fs::metadata(&part).unwrap().len(), total as u64, "预分配使 .part 恒为全尺寸");
        assert!(meta_path.exists(), "暂停断点应有段 meta");
        assert!(!marker_path.exists(), "暂停断点不应有完成标记");

        // 单线程续传：有 meta 无标记 → 残留重下，不得转正
        let action = decide_single_stream_resume(
            fs::metadata(&part).unwrap().len(),
            total as u64,
            meta_path.exists(),
            marker_path.exists(),
            || true,
        );
        assert!(matches!(action, super::SingleStreamResumeAction::Redownload), "并行零洞断点不得按长度转正");

        // 模拟「并行已完成但未转正」的真实残留（补上完成标记）：单线程续传允许转正
        write_completion_marker(&marker_path);
        let action = decide_single_stream_resume(
            fs::metadata(&part).unwrap().len(),
            total as u64,
            meta_path.exists(),
            marker_path.exists(),
            || true,
        );
        assert!(matches!(action, super::SingleStreamResumeAction::Promote));

        // 模拟旧版单流全尺寸断点（无 meta 无标记）：兼容转正
        let _ = fs::remove_file(&meta_path);
        let _ = fs::remove_file(&marker_path);
        let action = decide_single_stream_resume(
            fs::metadata(&part).unwrap().len(),
            total as u64,
            meta_path.exists(),
            marker_path.exists(),
            || true,
        );
        assert!(matches!(action, super::SingleStreamResumeAction::Promote));
        let _ = fs::remove_dir_all(&dir);
    }

    // ==================== 段线程级异常响应测试 ====================

    #[test]
    fn empty_range_response_retries_then_fails() {
        // P0-3：响应流提前结束（206 空 body）→ 不得静默判为「段完成」；连续重试耗尽后报致命错误
        let total = 4096usize;
        let data: Vec<u8> = (0..total).map(|index| (index % 7) as u8).collect();
        let addr = spawn_test_server(data, TestServerMode::EmptyRange);
        let dir = test_dirs("worker-eof");
        let part = dir.join("model.bin.part");
        fs::write(&part, vec![0u8; total]).unwrap();
        let registry = DownloadRegistry::default();
        let task = registry.register("worker-eof");
        let state = ParallelRunState::new(1);
        let client = reqwest::blocking::Client::new();
        let url = format!("http://{}/repo/model.bin", addr);

        run_parallel_segment(&registry, &task, "worker-eof", &client, &url, "", &part, total as u64, 0, total as u64, &state);
        let fatal = state.fatal.lock().unwrap().clone();
        assert!(fatal.is_some(), "短读不得被静默判为完成");
        assert!(fatal.unwrap().contains("响应提前结束"));
        assert!(state.progress[0].load(Ordering::Relaxed) < total as u64);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn wrong_content_range_interval_sets_unsupported_sentinel() {
        // P0-3：206 区间与请求不符 → 立即置回退哨兵，不写盘
        let total = 4096usize;
        let data: Vec<u8> = (0..total).map(|index| (index % 7) as u8).collect();
        let addr = spawn_test_server(data, TestServerMode::WrongInterval);
        let dir = test_dirs("worker-wrongcr");
        let part = dir.join("model.bin.part");
        fs::write(&part, vec![0u8; total]).unwrap();
        let registry = DownloadRegistry::default();
        let task = registry.register("worker-wrongcr");
        // 2 段：段 0 请求 bytes=0-2047，服务端却声称 0-4095 → 区间不符
        let state = ParallelRunState::new(2);
        let client = reqwest::blocking::Client::new();
        let url = format!("http://{}/repo/model.bin", addr);
        let ranges = split_byte_ranges(total as u64, 2);

        run_parallel_segment(&registry, &task, "worker-wrongcr", &client, &url, "", &part, total as u64, 0, ranges[0].1, &state);
        assert_eq!(state.fatal.lock().unwrap().as_deref(), Some(PARALLEL_RANGE_UNSUPPORTED));
        assert_eq!(fs::read(&part).unwrap(), vec![0u8; total], "区间不符时不得写入任何数据");
        let _ = fs::remove_dir_all(&dir);
    }
}
