//! voice2text — телеграм-бот: принимает голосовые, аудио и музыку и отвечает
//! транскрипцией через Whisper.
//!
//! Свободная программа: распространяется на условиях GNU AGPL версии 3 или
//! (по вашему выбору) любой более поздней. Полный текст — в файле LICENSE.
//! Программа поставляется БЕЗ КАКИХ-ЛИБО ГАРАНТИЙ.
//!
//! Пайплайн: Telegram → скачивание файла в `STORAGE_DIR` → декодирование через
//! `ffmpeg` в 16 kHz mono f32 PCM → whisper.cpp (биндинги whisper-rs) → ответ текстом.
//!
//! Распознавание сериализуется семафором (`WHISPER_CONCURRENCY`, по умолчанию 1),
//! чтобы параллельные запросы не исчерпали память GPU.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use teloxide::net::Download;
use teloxide::prelude::*;
use teloxide::types::{ChatAction, InlineKeyboardButton, InlineKeyboardMarkup, Me, MessageId};
use teloxide::utils::command::BotCommands;
use tokio::io::AsyncWriteExt;
use tokio::process::Command;
use tokio::sync::Semaphore;
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

/// Лимит длины сообщения Telegram — 4096 UTF-16 юнитов, берём с запасом.
const TG_MSG_LIMIT: usize = 4000;
/// Лимит скачивания файлов через Bot API.
const MAX_FILE_SIZE: u32 = 20 * 1024 * 1024;
/// Частота дискретизации, которую ждёт Whisper.
const SAMPLE_RATE: usize = 16_000;

/// Имя GPU-бэкенда, с которым собран бинарник (см. `[features]` в Cargo.toml).
/// `None` — сборка по умолчанию, распознавание идёт на CPU.
const GPU_BACKEND: Option<&str> = if cfg!(feature = "cuda") {
    Some("CUDA")
} else if cfg!(feature = "vulkan") {
    Some("Vulkan")
} else if cfg!(feature = "metal") {
    Some("Metal")
} else if cfg!(feature = "hipblas") {
    Some("ROCm/hipBLAS")
} else {
    None
};

/// Доступные языки для меню выбора: (код, подпись). "auto" = автоопределение.
const LANGS: &[(&str, &str)] = &[
    ("auto", "🌐 Авто"),
    ("ru", "🇷🇺 Русский"),
    ("en", "🇬🇧 English"),
    ("uk", "🇺🇦 Українська"),
    ("de", "🇩🇪 Deutsch"),
    ("es", "🇪🇸 Español"),
    ("fr", "🇫🇷 Français"),
    ("it", "🇮🇹 Italiano"),
];

/// Команды бота. Регистрируются в меню Telegram при старте.
#[derive(BotCommands, Clone)]
#[command(rename_rule = "lowercase")]
enum Cmd {
    #[command(description = "приветствие и краткая справка")]
    Start,
    #[command(description = "выбрать язык распознавания")]
    Lang,
    #[command(hide)]
    Language,
}

struct Config {
    /// Язык по умолчанию в личке (None = автоопределение).
    default_language: Option<String>,
    /// Язык по умолчанию в группах (None = автоопределение).
    group_language: Option<String>,
    /// Папка, куда сохраняются присланные аудио.
    storage_dir: PathBuf,
    /// Файл, где хранятся выбранные языки по чатам.
    prefs_path: PathBuf,
    /// Белый список user id. Пусто = доступ всем.
    allowed_users: HashSet<u64>,
    /// Сколько распознаваний может идти одновременно (обычно 1 — GPU один).
    whisper_gate: Semaphore,
    /// Максимальная длительность аудио в секундах (0 = без лимита).
    max_audio_secs: f32,
}

/// Выбор языка по чатам (chat_id -> код или None для авто). Сохраняется на диск.
type Prefs = Arc<Mutex<HashMap<i64, Option<String>>>>;

#[tokio::main]
async fn main() -> Result<()> {
    let _ = dotenvy::dotenv();
    pretty_env_logger::formatted_builder()
        .filter_level(log::LevelFilter::Info)
        .parse_default_env()
        .init();
    // Иначе whisper.cpp и ggml пишут прямо в stderr мимо RUST_LOG.
    whisper_rs::install_logging_hooks();

    // Валидируем настройки до загрузки модели, чтобы падать быстро и понятно.
    let token = std::env::var("TELOXIDE_TOKEN")
        .ok()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            anyhow!(
            "TELOXIDE_TOKEN не задан. Получи токен у @BotFather и впиши в .env (см. .env.example)."
        )
        })?;

    let model_path =
        std::env::var("WHISPER_MODEL_PATH").unwrap_or_else(|_| "models/ggml-small.bin".to_string());
    let default_language = std::env::var("WHISPER_LANGUAGE")
        .ok()
        .filter(|s| !s.is_empty());
    let group_language = std::env::var("GROUP_LANGUAGE")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| default_language.clone());
    let storage_dir =
        PathBuf::from(std::env::var("STORAGE_DIR").unwrap_or_else(|_| "recordings".to_string()));
    let prefs_path =
        PathBuf::from(std::env::var("PREFS_PATH").unwrap_or_else(|_| "lang_prefs.txt".to_string()));

    // Опечатка в id не должна молча открывать бота всем — падаем с ошибкой.
    let mut allowed_users = HashSet::new();
    for part in std::env::var("ALLOWED_USER_IDS")
        .unwrap_or_default()
        .split(',')
    {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let id: u64 = part.parse().map_err(|_| {
            anyhow!(
                "ALLOWED_USER_IDS: «{part}» не похоже на Telegram user id.\n\
             Исправь или убери запись — иначе бот оказался бы открыт всем."
            )
        })?;
        allowed_users.insert(id);
    }

    let concurrency: usize = std::env::var("WHISPER_CONCURRENCY")
        .ok()
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse()
                .context("WHISPER_CONCURRENCY должно быть целым числом")
        })
        .transpose()?
        .unwrap_or(1)
        .max(1);
    let max_audio_secs: f32 = std::env::var("WHISPER_MAX_AUDIO_SECS")
        .ok()
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse()
                .context("WHISPER_MAX_AUDIO_SECS должно быть числом секунд")
        })
        .transpose()?
        .unwrap_or(0.0);

    if allowed_users.is_empty() {
        log::warn!("ALLOWED_USER_IDS пуст — бот доступен всем.");
    } else {
        log::info!("Доступ разрешён только: {allowed_users:?}");
    }

    std::fs::create_dir_all(&storage_dir)
        .with_context(|| format!("не удалось создать папку хранения {storage_dir:?}"))?;
    log::info!("Аудио сохраняются в: {}", storage_dir.display());

    if !std::path::Path::new(&model_path).exists() {
        return Err(anyhow!(
            "Модель не найдена: {model_path}\n\
             Скачай её скриптом ({}) или задай путь в WHISPER_MODEL_PATH.",
            if cfg!(windows) {
                ".\\download-model.ps1 small"
            } else {
                "./download-model.sh small"
            }
        ));
    }

    let use_gpu = match std::env::var("WHISPER_USE_GPU")
        .ok()
        .filter(|s| !s.is_empty())
    {
        Some(v) => parse_bool(&v).with_context(|| {
            format!("WHISPER_USE_GPU: ожидается true/false (1/0, yes/no), получено «{v}»")
        })?,
        None => GPU_BACKEND.is_some(),
    };
    match (GPU_BACKEND, use_gpu) {
        (Some(b), true) => log::info!("Бэкенд: {b}"),
        (Some(b), false) => log::info!("Бэкенд: CPU (сборка с {b}, отключён через WHISPER_USE_GPU)"),
        (None, _) => log::info!(
            "Бэкенд: CPU. Для GPU пересобери с фичей, например: cargo build --release --features cuda"
        ),
    }

    log::info!("Загружаю модель Whisper: {model_path}");
    let mut ctx_params = WhisperContextParameters::default();
    ctx_params.use_gpu(use_gpu);
    let ctx = WhisperContext::new_with_params(&model_path, ctx_params)
        .context("не удалось загрузить модель Whisper")?;
    let ctx = Arc::new(ctx);

    let prefs: Prefs = Arc::new(Mutex::new(load_prefs(&prefs_path)));
    let cfg = Arc::new(Config {
        default_language,
        group_language,
        storage_dir,
        prefs_path,
        allowed_users,
        whisper_gate: Semaphore::new(concurrency),
        max_audio_secs,
    });
    log::info!("Модель загружена. Запускаю бота.");

    let bot = Bot::new(token);
    if let Err(e) = bot.set_my_commands(Cmd::bot_commands()).await {
        log::warn!("Не удалось зарегистрировать список команд: {e}");
    }

    let handler = dptree::entry()
        .branch(
            Update::filter_message()
                .filter_command::<Cmd>()
                .endpoint(handle_command),
        )
        .branch(Update::filter_message().endpoint(handle_message))
        .branch(Update::filter_callback_query().endpoint(handle_callback));

    Dispatcher::builder(bot, handler)
        .dependencies(dptree::deps![ctx, cfg, prefs])
        .enable_ctrlc_handler()
        .build()
        .dispatch()
        .await;

    Ok(())
}

fn user_allowed(cfg: &Config, user_id: Option<u64>) -> bool {
    cfg.allowed_users.is_empty()
        || user_id
            .map(|id| cfg.allowed_users.contains(&id))
            .unwrap_or(false)
}

/// Клавиатура выбора языка.
fn lang_keyboard() -> InlineKeyboardMarkup {
    let rows: Vec<Vec<InlineKeyboardButton>> = LANGS
        .chunks(2)
        .map(|pair| {
            pair.iter()
                .map(|(code, label)| InlineKeyboardButton::callback(*label, format!("lang:{code}")))
                .collect()
        })
        .collect();
    InlineKeyboardMarkup::new(rows)
}

fn label_for(code: &str) -> &str {
    LANGS
        .iter()
        .find(|(c, _)| *c == code)
        .map(|(_, l)| *l)
        .unwrap_or(code)
}

/// Какой язык использовать для данного чата.
fn resolve_language(chat: &teloxide::types::Chat, cfg: &Config, prefs: &Prefs) -> Option<String> {
    if let Some(choice) = prefs.lock().unwrap().get(&chat.id.0) {
        return choice.clone();
    }
    if chat.is_private() {
        cfg.default_language.clone()
    } else {
        cfg.group_language.clone()
    }
}

/// Команды из текста сообщений (ветка `filter_command`).
async fn handle_command(
    bot: Bot,
    msg: Message,
    cmd: Cmd,
    cfg: Arc<Config>,
    prefs: Prefs,
) -> Result<()> {
    if !user_allowed(&cfg, msg.from.as_ref().map(|u| u.id.0)) {
        if msg.chat.is_private() {
            bot.send_message(msg.chat.id, "⛔ Нет доступа к этому боту.")
                .await?;
        }
        return Ok(());
    }
    run_command(&bot, &msg, cmd, &cfg, &prefs).await
}

async fn run_command(
    bot: &Bot,
    msg: &Message,
    cmd: Cmd,
    cfg: &Config,
    prefs: &Prefs,
) -> Result<()> {
    match cmd {
        Cmd::Start => {
            bot.send_message(
                msg.chat.id,
                "👋 Привет! Пришли голосовое, аудио или музыкальный файл — отвечу расшифровкой.\n\n\
                 /lang — выбрать язык распознавания.\nДвижок: Whisper (Rust).",
            )
            .await?;
        }
        Cmd::Lang | Cmd::Language => {
            let current = resolve_language(&msg.chat, cfg, prefs);
            let cur_label = current.as_deref().map(label_for).unwrap_or("🌐 Авто");
            bot.send_message(
                msg.chat.id,
                format!("Текущий язык: {cur_label}\nВыбери язык распознавания:"),
            )
            .reply_markup(lang_keyboard())
            .await?;
        }
    }
    Ok(())
}

/// Похож ли присланный документ на аудио/видео (по mime-типу).
/// Без mime-типа пробуем — ffmpeg сам разберётся.
fn document_looks_like_audio(d: &teloxide::types::Document) -> bool {
    match &d.mime_type {
        Some(m) => {
            let essence = m.essence_str();
            essence.starts_with("audio/")
                || essence.starts_with("video/")
                || essence == "application/ogg"
        }
        None => true,
    }
}

async fn handle_message(
    bot: Bot,
    msg: Message,
    me: Me,
    ctx: Arc<WhisperContext>,
    cfg: Arc<Config>,
    prefs: Prefs,
) -> Result<()> {
    // Проверка доступа по белому списку (в группах от имени отправителя).
    if !user_allowed(&cfg, msg.from.as_ref().map(|u| u.id.0)) {
        // В группах молчим, чтобы не спамить; в личке отвечаем.
        if msg.chat.is_private() {
            bot.send_message(msg.chat.id, "⛔ Нет доступа к этому боту.")
                .await?;
        }
        return Ok(());
    }

    // Команда в подписи к медиа (например, /lang под аудио) тоже работает.
    if let Some(caption) = msg.caption() {
        if let Ok(cmd) = Cmd::parse(caption, me.username()) {
            run_command(&bot, &msg, cmd, &cfg, &prefs).await?;
        }
    }

    // Текстовые команды перехватывает ветка filter_command; сюда доходит
    // прочий текст — в личке подсказываем, в группе молчим.
    if msg.text().is_some() {
        if msg.chat.is_private() {
            bot.send_message(
                msg.chat.id,
                "Пришли голосовое сообщение, аудио или музыкальный файл 🎵\n/lang — язык.",
            )
            .await?;
        }
        return Ok(());
    }

    // Ищем файл с аудио в сообщении.
    let media: Option<(String, Option<u32>)> = if let Some(v) = msg.voice() {
        Some((v.file.id.clone(), Some(v.file.size)))
    } else if let Some(a) = msg.audio() {
        Some((a.file.id.clone(), Some(a.file.size)))
    } else if let Some(vn) = msg.video_note() {
        Some((vn.file.id.clone(), Some(vn.file.size)))
    } else if let Some(d) = msg.document() {
        if document_looks_like_audio(d) {
            Some((d.file.id.clone(), Some(d.file.size)))
        } else {
            // Не тратим трафик и диск на заведомо не-аудио (архивы, картинки...).
            if msg.chat.is_private() {
                bot.send_message(
                    msg.chat.id,
                    "📄 Это не похоже на аудиофайл. Пришли голосовое, аудио или музыку.",
                )
                .await?;
            }
            return Ok(());
        }
    } else {
        None
    };

    let Some((file_id, size)) = media else {
        return Ok(());
    };

    if let Some(sz) = size {
        if sz > MAX_FILE_SIZE {
            bot.send_message(
                msg.chat.id,
                "⚠️ Файл больше 20 МБ — Telegram Bot API не даёт его скачать.",
            )
            .await?;
            return Ok(());
        }
    }

    let language = resolve_language(&msg.chat, &cfg, &prefs);
    let status = bot.send_message(msg.chat.id, "🎧 Распознаю...").await?;

    match transcribe_message(&bot, file_id, msg.chat.id, status.id, &ctx, &cfg, language).await {
        Ok(text) => {
            let text = if text.trim().is_empty() {
                "🤷 Не удалось распознать речь.".to_string()
            } else {
                text
            };
            let chunks = split_text(&text, TG_MSG_LIMIT);
            bot.edit_message_text(msg.chat.id, status.id, &chunks[0])
                .await?;
            for chunk in &chunks[1..] {
                bot.send_message(msg.chat.id, chunk).await?;
            }
        }
        Err(e) => {
            log::error!("Ошибка транскрипции: {e:#}");
            bot.edit_message_text(
                msg.chat.id,
                status.id,
                "❌ Не получилось распознать файл. Попробуй ещё раз.",
            )
            .await?;
        }
    }

    Ok(())
}

/// Обработка нажатий на кнопки выбора языка.
async fn handle_callback(bot: Bot, q: CallbackQuery, cfg: Arc<Config>, prefs: Prefs) -> Result<()> {
    bot.answer_callback_query(q.id.clone()).await?;

    if !user_allowed(&cfg, Some(q.from.id.0)) {
        return Ok(());
    }

    let Some(data) = q.data.as_deref() else {
        return Ok(());
    };
    let Some(code) = data.strip_prefix("lang:") else {
        return Ok(());
    };
    let choice = if code == "auto" {
        None
    } else {
        Some(code.to_string())
    };

    if let Some(message) = &q.message {
        let chat = message.chat();
        {
            let mut map = prefs.lock().unwrap();
            map.insert(chat.id.0, choice.clone());
            save_prefs(&cfg.prefs_path, &map);
        }
        let label = label_for(code);
        if let Some(m) = message.regular_message() {
            bot.edit_message_text(chat.id, m.id, format!("✅ Язык распознавания: {label}"))
                .await?;
        }
    }
    Ok(())
}

/// Скачивает файл в папку хранения, декодирует и прогоняет через Whisper.
///
/// Пока идёт распознавание, статусное сообщение обновляется («в очереди»),
/// а в чат шлётся индикатор «печатает...».
async fn transcribe_message(
    bot: &Bot,
    file_id: String,
    chat_id: ChatId,
    status_id: MessageId,
    ctx: &Arc<WhisperContext>,
    cfg: &Arc<Config>,
    language: Option<String>,
) -> Result<String> {
    let file = bot.get_file(file_id).await?;

    let suffix = std::path::Path::new(&file.path)
        .extension()
        .and_then(|e| e.to_str())
        .map(sanitize_extension)
        .filter(|e| !e.is_empty())
        .unwrap_or_else(|| "bin".to_string());
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    // Файл остаётся в папке хранения (не удаляется).
    let in_path: PathBuf = cfg.storage_dir.join(format!(
        "{ts}_{}_{}.{}",
        chat_id.0, file.meta.unique_id, suffix
    ));

    let mut dst = tokio::fs::File::create(&in_path).await?;
    bot.download_file(&file.path, &mut dst).await?;
    // tokio::fs::File не гарантирует сброс буфера на диск при drop — без flush/sync
    // ffmpeg прочитает пустой файл и Whisper выдаст галлюцинацию вроде «Thank you.».
    dst.flush().await?;
    dst.sync_all().await?;
    drop(dst);
    log::info!("Сохранено: {}", in_path.display());

    let audio = decode_to_pcm(&in_path).await?;

    // Защита от галлюцинаций Whisper на тишине/пустом аудио.
    let peak = audio.iter().fold(0f32, |m, &s| m.max(s.abs()));
    let secs = audio.len() as f32 / SAMPLE_RATE as f32;
    log::info!("Аудио: {secs:.1} c, пик {peak:.4}");
    if audio.is_empty() || peak < 0.005 {
        return Ok("🔇 Не слышу речи (тишина или пустой файл).".to_string());
    }
    if cfg.max_audio_secs > 0.0 && secs > cfg.max_audio_secs {
        return Ok(format!(
            "⚠️ Запись слишком длинная: {:.0} мин при лимите {:.0} мин.",
            secs / 60.0,
            cfg.max_audio_secs / 60.0
        ));
    }

    // Одновременно идёт не больше WHISPER_CONCURRENCY распознаваний —
    // иначе несколько больших файлов подряд могут исчерпать память GPU.
    let _permit = match cfg.whisper_gate.try_acquire() {
        Ok(p) => p,
        Err(_) => {
            let _ = bot
                .edit_message_text(
                    chat_id,
                    status_id,
                    "⏳ В очереди — жду, пока освободится распознавание...",
                )
                .await;
            let p = cfg
                .whisper_gate
                .acquire()
                .await
                .context("очередь распознавания закрыта")?;
            let _ = bot
                .edit_message_text(chat_id, status_id, "🎧 Распознаю...")
                .await;
            p
        }
    };

    // Пока Whisper работает, показываем в чате «печатает...» (живёт ~5 c, шлём в цикле).
    let typing = tokio::spawn({
        let bot = bot.clone();
        async move {
            loop {
                if bot
                    .send_chat_action(chat_id, ChatAction::Typing)
                    .await
                    .is_err()
                {
                    break;
                }
                tokio::time::sleep(Duration::from_secs(4)).await;
            }
        }
    });

    let ctx = ctx.clone();
    // Whisper блокирующий — уводим в отдельный поток.
    let result = tokio::task::spawn_blocking(move || run_whisper(&ctx, &language, &audio)).await;
    typing.abort();
    let text = result??;
    Ok(text)
}

/// ffmpeg → сырой f32 little-endian PCM, 16kHz, моно.
async fn decode_to_pcm(path: &std::path::Path) -> Result<Vec<f32>> {
    let output = Command::new("ffmpeg")
        .args(["-nostdin", "-i"])
        .arg(path)
        .args(["-ar", "16000", "-ac", "1", "-f", "f32le", "-"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .await
        .context("не удалось запустить ffmpeg — проверь, что он установлен и доступен в PATH")?;

    if !output.status.success() {
        // Хвост stderr — там ffmpeg пишет причину («Invalid data...» и т.п.).
        let stderr = String::from_utf8_lossy(&output.stderr);
        let mut tail: Vec<&str> = stderr.lines().rev().take(4).collect();
        tail.reverse();
        return Err(anyhow!(
            "ffmpeg не смог декодировать файл (это точно аудио?):\n{}",
            tail.join("\n")
        ));
    }

    let samples = output
        .stdout
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    Ok(samples)
}

fn run_whisper(ctx: &WhisperContext, language: &Option<String>, audio: &[f32]) -> Result<String> {
    let mut state = ctx.create_state()?;
    let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
    if let Some(lang) = language {
        params.set_language(Some(lang));
    }
    params.set_print_special(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_print_timestamps(false);
    // Меньше галлюцинаций на тихих/коротких фрагментах.
    params.set_suppress_blank(true);
    params.set_suppress_nst(true);
    params.set_no_speech_thold(0.6);

    state.full(params, audio)?;

    let n = state.full_n_segments();
    let mut out = String::new();
    for i in 0..n {
        if let Some(seg) = state.get_segment(i) {
            out.push_str(&seg.to_str_lossy()?);
        }
    }
    Ok(out.trim().to_string())
}

/// Загружает выбор языков из файла. Формат строки: "chat_id<TAB>код" (пустой код = авто).
fn load_prefs(path: &std::path::Path) -> HashMap<i64, Option<String>> {
    let mut map = HashMap::new();
    if let Ok(content) = std::fs::read_to_string(path) {
        for line in content.lines() {
            let mut parts = line.splitn(2, '\t');
            if let Some(id) = parts.next().and_then(|s| s.trim().parse::<i64>().ok()) {
                let lang = parts
                    .next()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from);
                map.insert(id, lang);
            }
        }
    }
    map
}

/// Сохраняет выбор языков атомарно: пишем во временный файл и переименовываем,
/// чтобы падение посреди записи не потеряло все настройки.
fn save_prefs(path: &std::path::Path, map: &HashMap<i64, Option<String>>) {
    let mut s = String::new();
    for (id, lang) in map {
        s.push_str(&format!("{id}\t{}\n", lang.as_deref().unwrap_or("")));
    }
    let tmp = path.with_extension("tmp");
    let result = std::fs::write(&tmp, &s).and_then(|_| std::fs::rename(&tmp, path));
    if let Err(e) = result {
        log::error!("Не удалось сохранить выбор языка: {e}");
    }
}

/// Разбор булевой настройки из .env: `true/false`, `1/0`, `yes/no`, `on/off`.
fn parse_bool(value: &str) -> Result<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "y" | "on" => Ok(true),
        "0" | "false" | "no" | "n" | "off" => Ok(false),
        other => Err(anyhow!("«{other}» не похоже на true/false")),
    }
}

/// Оставляет от расширения только ASCII-буквы и цифры (не длиннее 8 символов).
///
/// Расширение приходит из пути на стороне Telegram и уходит в имя файла на диске:
/// на Windows символы вроде `:` или `?` сделали бы имя недопустимым.
fn sanitize_extension(ext: &str) -> String {
    ext.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .take(8)
        .collect::<String>()
        .to_ascii_lowercase()
}

/// Длина строки в UTF-16 code units — именно так Telegram считает лимит 4096.
fn tg_len(s: &str) -> usize {
    s.chars().map(char::len_utf16).sum()
}

/// Режет длинный текст на куски не длиннее `limit` UTF-16 юнитов:
/// по возможности по границам слов, а слова длиннее лимита (например, сплошной
/// текст без пробелов на китайском/японском) — посимвольно.
fn split_text(text: &str, limit: usize) -> Vec<String> {
    if tg_len(text) <= limit {
        return vec![text.to_string()];
    }
    let mut chunks = Vec::new();
    let mut cur = String::new();
    let mut cur_len = 0usize;
    for word in text.split_inclusive([' ', '\n']) {
        let word_len = tg_len(word);
        if cur_len + word_len > limit && !cur.is_empty() {
            chunks.push(std::mem::take(&mut cur));
            cur_len = 0;
        }
        if word_len > limit {
            for ch in word.chars() {
                let ch_len = ch.len_utf16();
                if cur_len + ch_len > limit && !cur.is_empty() {
                    chunks.push(std::mem::take(&mut cur));
                    cur_len = 0;
                }
                cur.push(ch);
                cur_len += ch_len;
            }
        } else {
            cur.push_str(word);
            cur_len += word_len;
        }
    }
    if !cur.is_empty() {
        chunks.push(cur);
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_short_text_is_single_chunk() {
        assert_eq!(
            split_text("привет мир", 100),
            vec!["привет мир".to_string()]
        );
    }

    #[test]
    fn split_keeps_chunks_within_limit_by_words() {
        let text = "слово ".repeat(500);
        let chunks = split_text(&text, 100);
        assert!(chunks.len() > 1);
        for chunk in &chunks {
            assert!(
                tg_len(chunk) <= 100,
                "чанк длиннее лимита: {}",
                tg_len(chunk)
            );
            assert!(!chunk.is_empty());
        }
        assert_eq!(
            chunks.concat(),
            text,
            "текст не должен теряться при разбиении"
        );
    }

    #[test]
    fn split_breaks_solid_text_without_spaces() {
        // Whisper для китайского/японского выдаёт текст без пробелов.
        let text = "字".repeat(300);
        let chunks = split_text(&text, 100);
        assert!(chunks.len() >= 3);
        for chunk in &chunks {
            assert!(tg_len(chunk) <= 100);
        }
        assert_eq!(chunks.concat(), text);
    }

    #[test]
    fn split_counts_utf16_units_like_telegram() {
        // Каждый эмодзи — 2 UTF-16 юнита: 60 эмодзи не влезают в лимит 100.
        let text = "😀".repeat(60);
        let chunks = split_text(&text, 100);
        assert!(chunks.len() >= 2);
        for chunk in &chunks {
            assert!(tg_len(chunk) <= 100);
        }
        assert_eq!(chunks.concat(), text);
    }

    #[test]
    fn parse_bool_accepts_common_spellings() {
        for yes in ["1", "true", "TRUE", " yes ", "on", "y"] {
            assert!(parse_bool(yes).unwrap(), "{yes}");
        }
        for no in ["0", "false", "No", "off", "n"] {
            assert!(!parse_bool(no).unwrap(), "{no}");
        }
        assert!(parse_bool("возможно").is_err());
    }

    #[test]
    fn sanitize_extension_strips_unsafe_chars() {
        assert_eq!(sanitize_extension("oga"), "oga");
        assert_eq!(sanitize_extension("MP3"), "mp3");
        // На Windows такое имя файла не создалось бы.
        assert_eq!(sanitize_extension("og:a?"), "oga");
        assert_eq!(sanitize_extension("../../etc"), "etc");
        assert_eq!(sanitize_extension(""), "");
        assert_eq!(sanitize_extension(&"a".repeat(50)).len(), 8);
    }

    #[test]
    fn load_prefs_from_missing_file_is_empty() {
        let path = std::env::temp_dir().join("prefs_test_definitely_missing.txt");
        assert!(load_prefs(&path).is_empty());
    }

    #[test]
    fn prefs_save_load_roundtrip() {
        let path = std::env::temp_dir().join(format!("prefs_test_{}.txt", std::process::id()));
        let mut map = HashMap::new();
        map.insert(1i64, Some("ru".to_string()));
        map.insert(-1001234i64, None); // группа с «авто»
        save_prefs(&path, &map);
        let loaded = load_prefs(&path);
        let _ = std::fs::remove_file(&path);
        assert_eq!(map, loaded);
    }

    #[test]
    fn load_prefs_skips_garbage_lines() {
        let path = std::env::temp_dir().join(format!("prefs_garbage_{}.txt", std::process::id()));
        std::fs::write(&path, "123\ten\nне число\tru\n456\t\n").unwrap();
        let loaded = load_prefs(&path);
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded.get(&123), Some(&Some("en".to_string())));
        assert_eq!(loaded.get(&456), Some(&None));
    }
}
