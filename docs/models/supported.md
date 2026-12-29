# Поддерживаемые модели

Авторитетный список зарегистрированных идентичностей моделей. Формат идентичности:
`<model_id>/<weights_id>`.

Источник истины: `src/targets/registry.h`, `src/targets/*/impl/package.cpp`,
`src/targets/qwen4_35b_a3b/package.cpp`, константы `model_id` в
`*/export/ninfer/targets/*/package.h`.

## Зарегистрированные идентичности

| model_id | weights_id | Статус | Примечание |
|---|---|---|---|
| `qwen3.6-27b` | `groupwise-int` | зарегистрирована | пакет `qwen3_6_27b` |
| `qwen3.6-27b` | `nvfp4` | зарегистрирована | пакет `qwen3_6_27b` |
| `qwen3.8-27b` | `groupwise-int` | зарегистрирована | пакет `qwen3_6_27b` |
| `qwen3.8-27b` | `nvfp4` | зарегистрирована | пакет `qwen3_6_27b` |
| `qwen3.8-27b` | `quasar-nvfp4` | зарегистрирована (QUASAR trial) | рекомендованный Text/Vision профиль; TP1/TP2/TP4 |
| `qwen3.8-27b` | `fp8` | зарегистрирована | native block-128 FP8, требует TP4 на SM70 |
| `qwen3.8-27b` | `gguf-q4-k-m` | зарегистрирована | локальный V100 профиль; Text/MTP only, Vision validation-only |
| `qwen3.6-35b-a3b` | `groupwise-int` | зарегистрирована | пакет `qwen3_6_35b_a3b`; text-only DFlash |
| `qwen4-35b-a3b` | `nvfp4` | зарегистрирована | пакет `qwen4_35b_a3b`; packed-профили (W8/FC32/W16/HCX), MTP/DF2 |

## Примечание по `qwen4-35b-a3b`

В `package.cpp` идентичность принимает `weights_id == "nvfp4"` либо любой packed-профиль
проекций (`ProjectionStorage != Bf16`): W8G128, FC32, W16, HCX-W16. Внешне это остаётся
идентичностью `qwen4-35b-a3b/nvfp4`.

## Связанные документы

- [Качество исходных чекпоинтов](model-quality.md) — публичные сравнения качества QUASAR.
- [Отчёт релиза Qwen4](qwen4-release.md) — пресеты и результаты TP2/TP4 MTP.
- [Оптимизации под железо](../hardware/optimization.md) — TP, KV-кэш, Graphs, спекулятивное декодирование.