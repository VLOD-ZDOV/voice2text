# voice2text

**Телеграм-бот на Rust: присылаешь голосовое — получаешь текст.**

Распознавание локальное — [whisper.cpp](https://github.com/ggerganov/whisper.cpp)
через биндинги [whisper-rs](https://github.com/tazz4843/whisper-rs). Интернет нужен
только для Telegram API: аудио не уходит ни в какие сторонние сервисы.

Работает на Linux, macOS и Windows. На CPU — из коробки, на GPU — одной фичей при сборке.

*[English README](README.en.md)*

---

## Что умеет

- **Форматы:** голосовые, аудио (mp3, m4a, ogg…), музыка, видеокружки, аудио-документы.
  Документы фильтруются по mime-типу — архивы и картинки не скачиваются зря.
- **Языки:** выбор кнопками через `/lang`, запоминается по чату и переживает перезапуск.
  Свои значения по умолчанию для лички (`WHISPER_LANGUAGE`) и групп (`GROUP_LANGUAGE`).
- **Белый список** пользователей по Telegram user id (`ALLOWED_USER_IDS`).
- **Очередь:** тяжёлые распознавания идут по одному (`WHISPER_CONCURRENCY`),
  остальные ждут со статусом «⏳ В очереди» — бот остаётся отзывчивым.
- **Длинные тексты** режутся на несколько сообщений по лимиту Telegram
  (4096 UTF-16 юнитов), включая сплошной текст без пробелов — китайский, японский.
- **Защита от галлюцинаций** Whisper на тишине и пустых файлах.
- **Лимит длительности** записи (`WHISPER_MAX_AUDIO_SECS`), опционально.

## Как это работает

```
Telegram ──▶ скачивание файла в STORAGE_DIR (до 20 МБ — лимит Bot API)
         ──▶ ffmpeg: любой формат → 16 kHz mono f32 PCM
         ──▶ проверки: тишина? слишком длинное?
         ──▶ очередь (semaphore) ──▶ whisper.cpp (GPU или CPU, отдельный поток)
         ──▶ ответ текстом (длинный — несколькими сообщениями)
```

Выбранные языки хранятся в текстовом файле (`PREFS_PATH`), строка —
`chat_id<TAB>код_языка` (пустой код = автоопределение). Файл пишется атомарно:
временный файл + переименование, поэтому падение посреди записи не потеряет настройки.

---

## Требования

| | Linux | macOS | Windows |
|---|---|---|---|
| Rust (stable) | [rustup](https://rustup.rs) | [rustup](https://rustup.rs) | [rustup](https://rustup.rs) |
| C/C++ тулчейн | `gcc`/`clang` | Xcode CLT: `xcode-select --install` | [Build Tools for VS](https://visualstudio.microsoft.com/downloads/) → «Desktop development with C++» |
| CMake | пакет `cmake` | `brew install cmake` | входит в Build Tools, либо [cmake.org](https://cmake.org/download/) |
| ffmpeg | пакет `ffmpeg` | `brew install ffmpeg` | `winget install Gyan.FFmpeg` |

`ffmpeg` должен быть доступен в `PATH` — бот вызывает его как внешнюю программу.
Проверить: `ffmpeg -version`.

## Установка

Склонируй репозиторий, перейди в его папку — и дальше по своей ОС.

### Linux / macOS

```bash
# 1. Модель Whisper → ./models
./download-model.sh small

# 2. Настройки
cp .env.example .env
$EDITOR .env          # впиши TELOXIDE_TOKEN от @BotFather

# 3. Сборка
cargo build --release
```

### Windows (PowerShell)

```powershell
# 1. Модель Whisper → .\models
.\download-model.ps1 small

# 2. Настройки
Copy-Item .env.example .env
notepad .env          # впиши TELOXIDE_TOKEN от @BotFather

# 3. Сборка
cargo build --release
```

> Если PowerShell ругается на политику выполнения, запусти скрипт так:
> `powershell -ExecutionPolicy Bypass -File .\download-model.ps1 small`

Скрипты качают во временный файл и переименовывают только после успеха —
прерванная загрузка не оставит битую модель. Уже скачанную модель они не трогают.

### Модели

`./download-model.sh <модель>` (или `.\download-model.ps1 <модель>`):

| Модель | Размер | Комментарий |
|---|---|---|
| `tiny`, `base` | 75–140 МБ | быстро, качество так себе |
| `small` | ~460 МБ | разумный минимум, значение по умолчанию |
| `medium` | ~1.5 ГБ | заметно лучше, заметно медленнее |
| `large-v3` | ~3 ГБ | максимум качества |
| `large-v3-turbo` | ~1.6 ГБ | почти как large-v3, но сильно быстрее |
| `large-v3-turbo-q8_0` | ~870 МБ | квантованный turbo — хороший баланс для GPU |

Полный список файлов: [huggingface.co/ggerganov/whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp/tree/main).
После скачивания пропиши путь в `WHISPER_MODEL_PATH`.

## Запуск

```bash
cargo run --release
# или напрямую:
#   Linux/macOS: ./target/release/voice2text
#   Windows:     .\target\release\voice2text.exe
```

При старте в логе должно быть видно выбранный бэкенд, папку хранения и
«Модель загружена. Запускаю бота.».

---

## GPU-ускорение

По умолчанию проект собирается **на CPU** — так он собирается везде, без CUDA/Vulkan/Metal SDK.
GPU включается фичей на этапе сборки:

| Фича | Для чего | Что нужно |
|---|---|---|
| `cuda` | NVIDIA | CUDA Toolkit (`nvcc` в `PATH`) |
| `vulkan` | почти любая видеокарта | Vulkan SDK |
| `metal` | Apple Silicon | Xcode CLT |
| `hipblas` | AMD | ROCm |
| `openblas` | ускорение на CPU | OpenBLAS |

```bash
cargo build --release --features cuda
```

```powershell
cargo build --release --features cuda
```

Если сборка не находит CUDA, укажи путь к своей установке CUDA Toolkit явно —
на Linux это обычно `/usr/local/cuda`:

```bash
CUDA_PATH=/usr/local/cuda PATH="/usr/local/cuda/bin:$PATH" cargo build --release --features cuda
```

Проверить, что GPU реально работает: в логе при старте будет `Бэкенд: CUDA`
и строка от whisper.cpp вида `found 1 CUDA devices: ...`. Временно вернуться
на CPU без пересборки — `WHISPER_USE_GPU=false`.

---

## Настройки (`.env`)

| Переменная | Назначение | По умолчанию |
|---|---|---|
| `TELOXIDE_TOKEN` | токен бота от [@BotFather](https://t.me/BotFather) — **обязательно** | — |
| `WHISPER_MODEL_PATH` | путь к GGML-модели | `models/ggml-small.bin` |
| `WHISPER_USE_GPU` | считать на GPU (`true`/`false`) | `true`, если собрано с GPU-фичей |
| `WHISPER_LANGUAGE` | язык по умолчанию в личке (`ru`, `en`…), пусто = авто | пусто |
| `GROUP_LANGUAGE` | язык по умолчанию в группах | = `WHISPER_LANGUAGE` |
| `STORAGE_DIR` | папка для присланных аудио | `recordings` |
| `PREFS_PATH` | файл с выбором языка по чатам | `lang_prefs.txt` |
| `ALLOWED_USER_IDS` | белый список user id через запятую, пусто = всем | пусто |
| `WHISPER_CONCURRENCY` | сколько распознаваний идёт одновременно | `1` |
| `WHISPER_MAX_AUDIO_SECS` | лимит длительности записи в секундах, `0` = без лимита | без лимита |
| `RUST_LOG` | уровень логов | `info` |

Невалидные значения (опечатка в `ALLOWED_USER_IDS`, нечисловой `WHISPER_CONCURRENCY`,
`WHISPER_USE_GPU=ага`) — ошибка при старте, а не тихое игнорирование.

Логи самого whisper.cpp довольно шумные; приглушить их, не трогая остальные:
`RUST_LOG=info,whisper_rs=warn`.

## Команды бота

- `/start` — приветствие и краткая справка
- `/lang` (или `/language`) — выбрать язык распознавания (inline-кнопки)

Команды регистрируются в меню Telegram при старте и работают также в подписи
к аудиофайлу.

## Работа в группах

Чтобы бот видел обычные голосовые в группе, а не только команды, у
[@BotFather](https://t.me/BotFather) отключи приватность:
`/setprivacy` → выбрать бота → **Disable**.

Язык в группах берётся из `GROUP_LANGUAGE` (или `WHISPER_LANGUAGE`, если пусто),
пока в конкретной группе не выбран другой через `/lang`.

При включённом белом списке бот в группах молча игнорирует чужие сообщения,
а в личке отвечает «нет доступа».

---

## Тесты

```bash
cargo test
```

Покрыты чистые функции: разбиение длинного текста (`split_text` — UTF-16-подсчёт,
текст без пробелов, эмодзи), сохранение и загрузка настроек языка, разбор
булевых значений из `.env`, чистка расширений файлов.

## Диагностика

| Симптом | Что смотреть |
|---|---|
| `не удалось запустить ffmpeg` | ffmpeg не установлен или не в `PATH` — проверь `ffmpeg -version` |
| `ffmpeg не смог декодировать файл` | в ошибку и лог попадает хвост stderr от ffmpeg с причиной; обычно файл не аудио или битый |
| `Модель не найдена` | скачай модель скриптом или поправь `WHISPER_MODEL_PATH` |
| `Бэкенд: CPU`, а хотелось GPU | пересобери с `--features cuda` (или `vulkan`/`metal`/`hipblas`) |
| Бот молчит в группе | `/setprivacy` → Disable у @BotFather; проверь белый список |
| Whisper выдаёт «Thank you.» на тишине | не должно происходить — есть проверка пика амплитуды и `suppress_nst`; если повторяется, открой issue |
| Ошибка сборки про `cmake`/компилятор | не хватает C++-тулчейна — см. таблицу требований |

## Ограничения

- Telegram Bot API отдаёт файлы **до 20 МБ** — большие записи бот скачать не может.
- Присланные аудио копятся в `STORAGE_DIR` и **автоматически не удаляются**.
  Чисти папку сам, если место дорого.
- Настройки языка хранятся в текстовом файле — для одного инстанса бота этого
  достаточно, для нескольких понадобилась бы общая база.
