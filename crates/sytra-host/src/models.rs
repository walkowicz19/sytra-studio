//! Shared local model scanning across the desktop GUI and MCP server.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::settings::AppSettings;
use crate::workspace::{default_model_dir, user_home_dir};

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct LocalModelItem {
    pub id: String,
    pub name: String,
    pub category: String,
    pub path: String,
    pub size_gb: f64,
    pub format: String,
}

fn hf_friendly_name(dir: &Path) -> Option<String> {
    for ancestor in dir.ancestors() {
        if let Some(name) = ancestor.file_name().and_then(|n| n.to_str()) {
            if let Some(rest) = name.strip_prefix("models--") {
                return Some(rest.replace("--", "/"));
            }
        }
    }
    None
}

fn auxiliary_model_file(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("mmproj") || lower.contains("projector") || lower.starts_with("mtp-") || lower.starts_with("mtp_")
        || lower.split(['.', '-', '_']).any(|part| {
            matches!(part, "lora" | "dflash" | "dflash2" | "draft")
        })
}

fn gguf_model_bytes(path: &Path) -> Option<u64> {
    let stem = path.file_stem()?.to_str()?;
    if let Some((prefix_and_part, total)) = stem.rsplit_once("-of-") {
        if let Some((prefix, part)) = prefix_and_part.rsplit_once('-') {
            if part.len() == 5 && total.len() == 5 {
                let count = total.parse::<u32>().ok()?;
                if part != "00001" || count == 0 {
                    return None;
                }
                return (1..=count).try_fold(0u64, |sum, index| {
                    let ext = path.extension()?.to_str()?;
                    let shard = path.with_file_name(format!("{prefix}-{index:05}-of-{count:05}.{ext}"));
                    sum.checked_add(shard.metadata().ok()?.len())
                });
            }
        }
    }
    path.metadata().ok().map(|metadata| metadata.len())
}

pub fn scan_local_models(workspace: &Path, custom_dir: Option<&str>) -> Vec<LocalModelItem> {
    let mut items = Vec::new();
    let settings = AppSettings::load(workspace);
    let hf_cache = settings.effective_hf_cache(workspace);
    let mut search_dirs: Vec<(&str, PathBuf)> = vec![
        ("hf-cache", hf_cache.clone()),
        ("hf-cache", hf_cache.join("hub")),
        ("hf-cache", workspace.join("runner").join(".hf-cache")),
        (
            "hf-cache",
            workspace.join("runner").join(".hf-cache").join("hub"),
        ),
        ("lm-studio", default_model_dir()),
        ("finetuned", workspace.join("runs")),
        ("merged", workspace.join("runs").join("merged")),
    ];

    if let Some(hf_home) = std::env::var_os("HF_HOME").filter(|s| !s.is_empty()) {
        let p = PathBuf::from(hf_home);
        search_dirs.push(("hf-cache", p.join("hub")));
        search_dirs.push(("hf-cache", p));
    }
    if let Some(home) = user_home_dir() {
        search_dirs.push(("hf-cache", home.join(".cache").join("huggingface").join("hub")));
        search_dirs.push(("lm-studio", home.join(".lmstudio").join("models")));
        search_dirs.push(("lm-studio", home.join(".cache").join("lm-studio").join("models")));
        search_dirs.push(("lm-studio", home.join("Documents").join("LM Studio").join("models")));
    }

    if let Some(c_dir) = custom_dir {
        if !c_dir.trim().is_empty() {
            search_dirs.insert(0, ("custom", PathBuf::from(c_dir)));
        }
    }

    let mut seen = std::collections::HashSet::new();
    for (cat, base_dir) in search_dirs {
        if !base_dir.exists() {
            continue;
        }
        let mut stack = vec![base_dir.clone()];
        while let Some(dir) = stack.pop() {
            if let Ok(entries) = std::fs::read_dir(&dir) {
                let mut child_dirs = Vec::new();
                let mut gguf_or_bin = Vec::new();
                let mut safetensors_files = Vec::new();
                let mut has_config_json = false;

                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.is_dir() {
                        let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                        if !fname.starts_with('.')
                            && path.components().count() <= base_dir.components().count() + 6
                        {
                            child_dirs.push(path);
                        }
                    } else if path.is_file() {
                        let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                        if fname == "config.json" {
                            has_config_json = true;
                        }
                        if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                            let ext_lower = ext.to_lowercase();
                            let ext_owned = ext.to_string();
                            let is_projector = fname.to_ascii_lowercase().contains("projector")
                                || fname.to_ascii_lowercase().contains("mmproj");
                            if (ext_lower == "gguf" && auxiliary_model_file(fname))
                                || (ext_lower == "safetensors" && is_projector) {
                                continue;
                            }
                            if ext_lower == "safetensors" {
                                safetensors_files.push(path);
                            } else if matches!(ext_lower.as_str(), "gguf" | "bin" | "pth")
                                && !fname.ends_with(".part")
                            {
                                gguf_or_bin.push((path, ext_owned));
                            }
                        }
                    }
                }

                if has_config_json && !safetensors_files.is_empty() {
                    if let Ok(canon) = dir.canonicalize() {
                        let p_str = canon.to_string_lossy().to_string();
                        if seen.insert(p_str.clone()) {
                            let total_bytes: u64 = safetensors_files
                                .iter()
                                .map(|p| p.metadata().map(|m| m.len()).unwrap_or(0))
                                .sum();
                            let size_gb = (total_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
                            let label = hf_friendly_name(&dir).unwrap_or_else(|| {
                                dir.file_name()
                                    .unwrap_or_default()
                                    .to_string_lossy()
                                    .to_string()
                            });
                            items.push(LocalModelItem {
                                id: label.clone(),
                                name: label,
                                category: cat.to_string(),
                                path: p_str,
                                size_gb: (size_gb * 100.0).round() / 100.0,
                                format: "safetensors".to_string(),
                            });
                        }
                    }
                } else {
                    for (path, ext) in gguf_or_bin {
                        let bytes = if ext.eq_ignore_ascii_case("gguf") {
                            let Some(bytes) = gguf_model_bytes(&path) else { continue; };
                            bytes
                        } else {
                            path.metadata().map(|m| m.len()).unwrap_or(0)
                        };
                        let canon = if ext.eq_ignore_ascii_case("gguf") {
                            path.parent().and_then(|parent| parent.canonicalize().ok())
                                .and_then(|parent| path.file_name().map(|name| parent.join(name)))
                                .unwrap_or(path)
                        } else {
                            path.canonicalize().unwrap_or(path)
                        };
                        let p_str = canon.to_string_lossy().to_string();
                        if seen.insert(p_str.clone()) {
                            let size_gb =
                                (bytes as f64)
                                    / (1024.0 * 1024.0 * 1024.0);
                            items.push(LocalModelItem {
                                id: canon
                                    .file_stem()
                                    .unwrap_or_default()
                                    .to_string_lossy()
                                    .to_string(),
                                name: canon
                                    .file_name()
                                    .unwrap_or_default()
                                    .to_string_lossy()
                                    .to_string(),
                                category: cat.to_string(),
                                path: p_str,
                                size_gb: (size_gb * 100.0).round() / 100.0,
                                format: ext,
                            });
                        }
                    }
                    for path in safetensors_files {
                        let canon = path.canonicalize().unwrap_or(path);
                        let p_str = canon.to_string_lossy().to_string();
                        if seen.insert(p_str.clone()) {
                            let size_gb =
                                (canon.metadata().map(|m| m.len()).unwrap_or(0) as f64)
                                    / (1024.0 * 1024.0 * 1024.0);
                            items.push(LocalModelItem {
                                id: canon
                                    .file_stem()
                                    .unwrap_or_default()
                                    .to_string_lossy()
                                    .to_string(),
                                name: canon
                                    .file_name()
                                    .unwrap_or_default()
                                    .to_string_lossy()
                                    .to_string(),
                                category: cat.to_string(),
                                path: p_str,
                                size_gb: (size_gb * 100.0).round() / 100.0,
                                format: "safetensors".to_string(),
                            });
                        }
                    }
                }

                stack.extend(child_dirs);
            }
        }
    }
    items.sort_by(|a, b| a.category.cmp(&b.category).then_with(|| a.name.cmp(&b.name)));
    items
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_gguf_is_listed_once_with_all_weight_bytes() {
        let dir = std::env::temp_dir().join(format!("sytra-gguf-split-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&dir).unwrap();
        let first = dir.join("model-00001-of-00002.gguf");
        let second = dir.join("model-00002-of-00002.gguf");
        std::fs::write(&first, b"GGUF").unwrap();
        assert_eq!(gguf_model_bytes(&first), None);
        std::fs::write(&second, b"GGUF1234").unwrap();
        assert_eq!(gguf_model_bytes(&first), Some(12));
        assert_eq!(gguf_model_bytes(&second), None);
        assert!(auxiliary_model_file("dflash-model.gguf"));
        assert!(auxiliary_model_file("model.lora.gguf"));
        assert!(auxiliary_model_file("model-mm_projectors.safetensors"));
        assert!(!auxiliary_model_file("Kairos-Archeion-MoE.gguf"));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
