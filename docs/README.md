# Документация fly

**fly** — сокращение от **Firefly**. Команды сохраняют префикс `ninfer`, модели используют
формат `.ninfer`.

Начните с [корневого README](../README.md) или [中文文档](../README.zh-CN.md). Индекс сгруппирован
по блокам; замеры и бенчмарки вынесены в [`tests/measurements/`](../tests/measurements/).

## Общее

| Документ | Назначение |
|---|---|
| [CLI](general/cli.md) | текст, история чата, image/video ввод, потоки вывода, семплирование, MTP, dual-GPU (`--tp 2`) и общие runtime-опции |
| [HTTP serving](general/serving.md) | OpenAI Responses/Chat Completions, Anthropic Messages, состояние, стриминг, подсчёт токенов, аутентификация, tool calls, dual-GPU serving и YaRN расширенный контекст |
| [Предсобраннный пакет](general/prebuilt.md) | бандл runtime-зависимостей Linux SM70, требования и воспроизведение |
| [Альтернативные модели / Vision](general/alternatives.md) | конвертация Q4_K_M и opt-in official-NVFP4 Vision |

## Архитектура

| Документ | Назначение |
|---|---|
| [Реализация V100](architecture/v100-implementation.md) | ядра, транспорт и детали верификации |
| [Исследование V100 decode](architecture/v100-decode-survey.md) | публичные V100-проекты, источники ядер и приоритетные кандидаты дальнейшей оптимизации decode |
| [TP4 / NVLink](architecture/tp4.md) | отдельный хост на четыре V100, official NVFP4/native FP8, API и 1Cat controls |

## Справочники maintainer

Активные справочники в [`architecture/maintainer/`](architecture/maintainer/) фиксируют текущие
архитектурные, модельные, артефактные и maintenance-контракты. Это не дополнительные пользовательские
сценарии и не устанавливаемая API-документация.

Runtime и Op:

- [Архитектура масштабной concurrent-inference](architecture/maintainer/concurrent-inference-architecture.md)
- [Paged KV context storage, владение и модель ёмкости](architecture/maintainer/paged-kv-cache.md)
- [Op admission, контракты, владение, квалификация и правила производительности](architecture/maintainer/op-development.md)
- [ReplaySSM GDN технический справочник](architecture/maintainer/replayssm-gdn.md)
- [Dual-GPU (TP2) execution и YaRN 1M context](architecture/maintainer/tp2-yarn-1m.md)
- [Linear benchmark contract и зарегистрированные наборы](architecture/maintainer/linear-benchmark.md)

Артефакты и модели:

- [Контейнер артефакта fly](architecture/maintainer/artifact-container.md)
- [Числовые форматы персистентных тензоров](architecture/maintainer/tensor-formats.md)
- [Раскладки персистентного хранилища](architecture/maintainer/storage-layouts.md)
- [Семантика модели Qwen3.6-27B](architecture/maintainer/qwen3.6-27b-model.md)
- [Контракты артефакта Qwen3.6-27B, включая NVFP4](architecture/maintainer/qwen3.6-27b-artifact.md)
- [Контракты артефакта Qwen3.8-27B, включая NVFP4 target](architecture/maintainer/qwen3.8-27b-artifact.md)
- [Семантика модели Qwen3.6-35B-A3B](architecture/maintainer/qwen3.6-35b-a3b-model.md)
- [Контракты артефакта Qwen3.6-35B-A3B](architecture/maintainer/qwen3.6-35b-a3b-artifact.md)

## Модели

| Документ | Назначение |
|---|---|
| [Поддерживаемые модели](models/supported.md) | авторитетный список зарегистрированных идентичностей `<model_id>/<weights_id>` |
| [Качество исходных чекпоинтов](models/model-quality.md) | публичные сравнения качества QUASAR и ограничения |
| [Релиз Qwen4](models/qwen4-release.md) | пресеты, результаты TP2/TP4 MTP и ограничения качества |

## Железо

| Документ | Назначение |
|---|---|
| [Оптимизации под железо](hardware/optimization.md) | TP2/TP4 tensor parallelism, INT8 group-64 KV-кэш, CUDA Graphs, MTP/DFlash speculative decoding |

## GUI

| Документ | Назначение |
|---|---|
| [PyQt / Web консоль](gui/gui.md) | графический запуск/остановка API, TP/устройства, контекст/KV, MTP/DFlash, кэш, конкурентность и параметры семплирования |
| [TUI / терминальный лаунчер](gui/tui.md) | запуск API по SSH/локально, явный выбор модели/устройства, MTP/DFlash пресеты, живые логи и остановка owned-процесса |

## Развёртывание

| Документ | Назначение |
|---|---|
| [Docker](deployment/docker.md) | образ CUDA 12.8 / V100, загрузка QUASAR и Qwen4 артефактов, произвольные model URL, постоянные настройки и TUI по умолчанию |
| [WSL2](deployment/wsl/README.md) | экспериментальное V100 TP2 развёртывание, измеренные узкие места и работа адаптации 0.2.0 |

## Замеры (в tests/)

| Документ | Назначение |
|---|---|
| [QUASAR performance](../tests/measurements/performance.md) | локальный 85K код, concurrent throughput, DFlash JSONL, task matrix, численные ограничения и частичный GPQA |
| [Другие замеры V100](../tests/measurements/performance-v100.md) | official NVFP4, Q4_K_M, transport и prefix-cache controls |
| [Наследованный upstream performance](../tests/measurements/performance-upstream.md) | другое железо/модели, concurrent decode и расширенный контекст |
| [llama.cpp / LM Studio](../tests/measurements/llama-comparison.md) | исторические same-Q4_K_M controls и условия сравнения |
| [RAM-KV / PP2 эксперименты](../tests/measurements/experiments.md) | approximate retrieval и layer-pipeline измерения |

## Справочники репозитория

- [Benchmarks](../bench/README.md)
- [Tests](../tests/README.md)
- [Maintainer tools](../tools/README.md)
- [Capability evaluation](../eval/README.md)
- [CLI examples](../examples/cli/) — зафиксированные text, multimodal, thinking, long-decode и long-context входы

Исполняемый `--help` вывод — точный источник для написания опций командной строки и значений по умолчанию.