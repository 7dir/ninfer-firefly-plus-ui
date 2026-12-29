# Оптимизации под железо

Краткая сводка ключевых оптимизаций движка под целевое железо: Tesla V100-SXM2 16 GB
(`sm_70`, CUDA 12.8). Без таблиц tok/s — конкретные измерения вынесены в
[замеры](../../tests/measurements/performance.md).

## Tensor parallelism (TP2 / TP4)

- **TP2** — основной локальный таргет: две карты V100-SXM2 16 GB. Локальные карты
  используют PCIe P2P через адаптеры SXM2-to-PCIe, без NVLink. Удалённый таргет —
  две карты с NVLink.
- **TP4** — отдельно квалифицированное расширение: четыре карты V100-SXM2 16 GB с
  NVLink. Поддерживает Text/MTP на official NVFP4, QUASAR NVFP4 и native block-128 FP8.
- Распределение слоёв и attention/GDN проекций между рангами; коллективы (allreduce,
  packet push) адаптированы под SM70 P2P и NVLink.

## INT8 group-64 KV-кэш

- KV-кэш в INT8 с групповым квантованием по 64 элемента (group-64).
- Полный INT8 group-64 KV доступен для Text/None/MTP и Vision/None/MTP на TP1/TP2/TP4.
- Ёмкость контекста настраивается отдельно (`--max-context`, `--kv-capacity`);
  ёмкость не следует путать с занятостью промпта.

## CUDA Graphs

- Захват и воспроизведение decode-графов для стабильных адресов и снижения
  накладных расходов на запуск ядер.
- Graph/eager проверки состояния (ID/logit/counter gates) для ключевых профилей.
- Изменённые входы (changed-input) Graphs используются как часть квалификации.

## Спекулятивное декодирование (MTP / DFlash)

- **MTP** (Multi-Token Prediction) — черновики с окном до семи токенов для 27B;
  приёмка нулевого числа черновиков допустима.
- **DFlash / DFlash2** — спекулятивное декодирование с отдельным drafter/selector;
  DFlash2 размещает selector и draft attention на rank 0 и использует все ранги для
  target-верификации и проекции словаря. На TP4 draft MLP row-shard'ится по четырём рангам.
- Профили `volta_fast_decode` и `volta_long_attention` — default-off, могут менять
  вывод и приёмку черновиков.

## Связанные документы

- [Поддерживаемые модели](../models/supported.md)
- [Архитектура TP4](../architecture/tp4.md)
- [Реализация V100](../architecture/v100-implementation.md)