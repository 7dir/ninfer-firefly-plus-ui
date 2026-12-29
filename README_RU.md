# fly (Firefly)

Очень быстрый LLM inference engine для нескольких GPU Tesla V100 (C++/CUDA, sm_70).

## История

Проект — форк `Neroued/ninfer`. Две линии наследия:

- **firefly**: `Neroued/ninfer -> giocom/ninfer-3060X2 -> tuxKOH/firefly`
- **ninfer-all**: `Neroued/ninfer -> Don-Chad/ninfer-3090 -> iamwavecut/ninfer-all`

## Архитектура

Модули проекта:

- `src/core` — примитивы устройства, тензоры/представления, арены, физические контейнеры KV-кэша, CUDA Graphs;
- `src/artifact` — универсальный контейнер `.ninfer`: фрейминг, дескрипторы, привязка, материализация;
- `src/ops` — семантически замкнутые реализации Op (включая слитные, фиксированных форм и специализированные под устройство);
- `src/targets` — зарегистрированные пакеты моделей: семейство Qwen3.6 (27B и 35B-A3B) и Qwen4-35B-A3B, реестр идентичностей;
- `src/runtime` — публичный интерфейс Engine (PIMPL), транзакции и публикация сгенерированных токенов;
- `src/serve` — трансляция протоколов и транспорт (HTTP API, OpenAI/Anthropic);
- `apps` — приложения: `cli` и `serve`;
- `tools` — утилиты: лаунчеры V100, конвертеры, бенчмарки.

Поддерживаемые модели: Qwen3.6-27B, Qwen3.8-27B, Qwen3.6-35B-A3B, Qwen4-35B-A3B (текст, Vision, MTP).

Оптимизация под железо:

- tensor parallelism TP2 / TP4 (2 или 4 карты V100);
- INT8 group-64 KV-кэш;
- CUDA Graphs;
- спекулятивное декодирование MTP / DFlash.

## Быстрый старт

Требования: Linux, CUDA 12.8, драйвер NVIDIA, CMake 3.28+, компилятор с поддержкой C++20, Ninja, pkg-config, FFmpeg (dev-библиотеки), libcurl и LP64 BLAS (рекомендуется OpenBLAS).

Сборка:

```bash
bash tools/v100/build_dependencies.sh
PKG_CONFIG_PATH="$PWD/build/_deps/install/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}" \
cmake -S . -B build-v100 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/build/_deps/install" \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DBUILD_TESTING=OFF
cmake --build build-v100 --target ninfer ninfer-serve -j2
```

Запуск API напрямую:

```bash
env LD_LIBRARY_PATH="$PWD/build/_deps/install/lib:/usr/local/cuda-12.8/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  build-v100/apps/ninfer-serve /Models/ninfer-V100X2/quasar-v3/qwen3_8_27b_nvfp4.ninfer \
  --tp 2 --devices 0,1 --max-context 180000 --kv-dtype int8 --prefill-chunk 2560 \
  --spec mtp --draft-tokens 4 --lm-head-draft --default-max-tokens 65536
```

CLI-инференс: `build-v100/apps/ninfer` с теми же флагами плюс `--prompt TEXT --max-new N`.

Справка по флагам: `build-v100/apps/ninfer-serve --help` или `build-v100/apps/ninfer --help`.

## Поддерживаемые модели

Формат идентичности: `<model_id>/<weights_id>`.

| model_id | weights_id | примечание |
|---|---|---|
| qwen3.6-27b | groupwise-int | пакет qwen3_6_27b |
| qwen3.6-27b | nvfp4 | пакет qwen3_6_27b |
| qwen3.8-27b | groupwise-int | пакет qwen3_6_27b |
| qwen3.8-27b | nvfp4 | пакет qwen3_6_27b |
| qwen3.8-27b | quasar-nvfp4 | рекомендованный Text/Vision профиль; TP1/TP2/TP4 |
| qwen3.8-27b | fp8 | native block-128 FP8, требует TP4 на SM70 |
| qwen3.8-27b | gguf-q4-k-m | локальный V100 профиль; Text/MTP only |
| qwen3.6-35b-a3b | groupwise-int | пакет qwen3_6_35b_a3b; text-only DFlash |
| qwen4-35b-a3b | nvfp4 | пакет qwen4_35b_a3b; packed-профили (W8/FC32/W16/HCX), MTP/DF2 |

## Скрипты запуска

### qwen3.8-27b

TP2 (2 карты):

```bash
bash tools/v100/ninfer-v100x2.sh
```

TP4 (4 карты):

```bash
bash tools/v100/serve-tp4.sh
```

### qwen4-35b

Загрузка артефакта:

```bash
python3 tools/v100/qwen4_download.py
```

Эталонный боевой скрипт запуска (TP2, контекст 256K):

```bash
# file START_ninfer_Qwen4_256K.sh
echo # CPU AMD 1920x Board AsRock Taichi X399 RAM 32Gb
echo # Tesla V100 (Volta sm_70 CUDA 12.8) 16gb x2-P2P NVLink(v2) SlimSaS x8x8 PCIe v3
echo # Tensor mode

# sudo nvidia-smi -pl 200
cd /home/user/src/00_LLM/ninfer-0.4.2-linux-x86_64-sm70-cuda12.8/
MODEL="/home/user/models/model-w8-fc32-mtp1208.ninfer"

./bin/ninfer-serve "$MODEL" \
  --host 192.168.1.18 \
  --port 9090 \
  --tp 2 \
  --devices 0,1 \
  --max-concurrency 1 \
  --max-context 262144 \
  --kv-capacity auto \
  --kv-dtype int8 \
  --prefill-chunk 8192 \
  --spec mtp \
  --draft-tokens 4 \
  --lm-head-draft \
  --greedy --volta-fast-decode \
  --qwen4-hcx-w16 --qwen4-short-dense-attention \
  --qwen4-mtp4-draft-dense-attention --qwen4-mtp4-early-verify \
  --qwen4-mtp4-long-context \
  --preserve-thinking \
  --thinking-budget 30000 \
  --prefix-cache-tokens 131072 \
  --default-max-tokens 65536 \
  --pending-timeout-ms 6000000 \
  --cors
```

Ключевые флаги:

- `--tp 2 --devices 0,1` — tensor parallelism по двум картам V100;
- `--max-concurrency 1` — одна активная запросная линия;
- `--max-context 262144` — контекст 256K токенов;
- `--kv-dtype int8 --kv-capacity auto` — INT8 KV-кэш с автоматической ёмкостью;
- `--prefill-chunk 8192` — размер чанка prefill-а;
- `--spec mtp --draft-tokens 4 --lm-head-draft` — спекулятивное декодирование MTP, 4 draft-токена;
- `--greedy --volta-fast-decode` — жадная выборка и профиль быстрого декода (может менять вывод);
- `--qwen4-hcx-w16` — профиль проекций W16 HCX для Qwen4;
- `--qwen4-short-dense-attention`, `--qwen4-mtp4-draft-dense-attention`, `--qwen4-mtp4-early-verify`, `--qwen4-mtp4-long-context` — оптимизации внимания и MTP для Qwen4;
- `--preserve-thinking --thinking-budget 30000` — сохранение рассуждений с бюджетом 30000 токенов;
- `--prefix-cache-tokens 131072` — префикс-кэш до 128K токенов;
- `--default-max-tokens 65536` — предел вывода по умолчанию;
- `--pending-timeout-ms 6000000` — таймаут ожидания запроса;
- `--cors` — включить CORS для WebUI.

## Документация

- [docs/README.md](docs/README.md) — индекс документации;
- [docs/general/](docs/general/) — общее: CLI, HTTP serving, предсобраннный пакет, альтернативные модели;
- [docs/architecture/](docs/architecture/) — архитектура: реализация V100, исследование decode, TP4, справочники maintainer;
- [docs/models/supported.md](docs/models/supported.md) — авторитетный список поддерживаемых моделей;
- [docs/hardware/optimization.md](docs/hardware/optimization.md) — сводка оптимизаций под железо;
- [docs/gui/](docs/gui/) — GUI и TUI;
- [docs/deployment/](docs/deployment/) — развёртывание: Docker, WSL2;
- [tests/measurements/](tests/measurements/) — замеры и бенчмарки;
- [README.md](README.md) — полный README (английский);
- [README_RU.md](README_RU.md) — этот файл.
