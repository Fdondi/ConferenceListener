//! Global locations for config, data and models, so a globally installed `tl` finds the
//! same state from any working directory.
//!
//! All mutable state lives under one data root — `$TL_DATA_DIR`, else
//! `$XDG_DATA_HOME/talk-listener`, else `~/.local/share/talk-listener`. The config is
//! looked up in the working directory first (`./config.toml`), then under the config root
//! (`$XDG_CONFIG_HOME/talk-listener`, else `~/.config/talk-listener`).

use std::path::PathBuf;

fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn home() -> Option<PathBuf> {
    env_path("HOME")
}

/// Root of all mutable state: sessions, courses, profile, primes, logs, the cloud log
/// and the saved model choices.
pub fn data_root() -> PathBuf {
    if let Some(d) = env_path("TL_DATA_DIR") {
        return d;
    }
    if let Some(x) = env_path("XDG_DATA_HOME") {
        return x.join("talk-listener");
    }
    home()
        .map(|h| h.join(".local/share/talk-listener"))
        .unwrap_or_else(|| PathBuf::from(".local/share/talk-listener"))
}

/// Where the ONNX/GGUF models live: `$TL_MODELS_DIR`, else `<data_root>/models`
/// (where `scripts/fetch-models.sh` puts them).
pub fn models_root() -> PathBuf {
    env_path("TL_MODELS_DIR").unwrap_or_else(|| data_root().join("models"))
}

/// Where the llama.cpp tools live: `$TL_LLAMA_DIR`, else `<data_root>/llama`
/// (where `scripts/setup-llama.sh` installs them).
pub fn llama_root() -> PathBuf {
    env_path("TL_LLAMA_DIR").unwrap_or_else(|| data_root().join("llama"))
}

/// Config root: `$XDG_CONFIG_HOME/talk-listener`, else `~/.config/talk-listener`.
/// Holds `config.toml` and `.env` when the working directory has none.
pub fn config_root() -> PathBuf {
    if let Some(x) = env_path("XDG_CONFIG_HOME") {
        return x.join("talk-listener");
    }
    home()
        .map(|h| h.join(".config/talk-listener"))
        .unwrap_or_else(|| PathBuf::from(".config/talk-listener"))
}

/// The config file to use when `--config` is not given: `./config.toml` when present,
/// else `<config_root>/config.toml` when present, else none (built-in defaults).
pub fn config_file() -> Option<PathBuf> {
    let local = PathBuf::from("config.toml");
    if local.is_file() {
        return Some(local);
    }
    let global = config_root().join("config.toml");
    if global.is_file() {
        return Some(global);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn models_root_is_under_data_root_unless_overridden() {
        if std::env::var_os("TL_MODELS_DIR").is_some() {
            return; // explicit override: any location is valid
        }
        assert_eq!(models_root(), data_root().join("models"));
    }
}
