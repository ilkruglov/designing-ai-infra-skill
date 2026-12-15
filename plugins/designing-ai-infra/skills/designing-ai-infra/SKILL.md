---
name: designing-ai-infra
description: Use when sizing, designing, reviewing, or debugging AI infrastructure for LLM inference or training — GPU and accelerator memory, KV cache, FLOPs, roofline bounds, batching, TTFT and TPOT, distributed and disaggregated inference, parallelism, supernodes and datacenter networks, checkpointing, resource pools for agents and RL, token and task cost, edge-cloud placement. Not for designing an agent's own logic, prompts, tools or memory (use developing-ai-agents); agent workload on infrastructure belongs here.
---

Read this whole file before you act - about 7500 tokens. Unless the whole file is already in your context, use `cat`, and if the output is cut, read the rest in parts; never stop at `head`, `rg` or a few lines: the second half holds the task route, the result format and the list of all materials; the key mechanisms are in references/mechanisms.md.

# Проектирование AI-инфраструктуры

Считай инфраструктуру количественно: сначала память, затем нижняя граница времени, затем узкое место, затем сверка с измерением. Опирайся на русский перевод книги Bojie Li «AI Infra in Depth: Quantitative Analysis and System Design» («AI-инфраструктура изнутри») и на факты текущего проекта. Числа считает `scripts/calc.py`, а не модель в уме.

## Рабочий контракт

1. Сначала собери факты: `config.json` модели, точность весов и KV, ускоритель и его число, классы запросов (вход, выход, общий префикс, интенсивность по окнам), SLO, критерий приёмки ответа, измерения и версии движка. Не называй гипотезу причиной без трассы, лога или замера.
2. Разделяй в ответе:
   - **evidence** — подтверждено конфигом, выводом калькулятора, измерением или текстом книги с якорем;
   - **inference** — вывод из этих данных, в том числе прогноз без измерения на тех же условиях;
   - **unknown** — что не измерено и каким замером это закрыть.
3. Начинай с решения: помещается или нет, какой член доминирует, какой рычаг, при каком пороге решение меняется. Вместо «A всегда лучше B» давай порог.
4. Review и диагностика — read-only: не меняй конфиги, не перезапускай сервисы и не запускай нагрузочные тесты, пока пользователь явно не попросит. Предлагай замер, а не выполняй его на чужой системе.
5. Числа книги верны на дату книги (сборка оригинала `build-20261204-213112` от 2026-12-04) и в условиях её примеров. `data/hardware.json` — снимок оригинала `bojieli/ai-infra-book@3567eb37` от 2026-12-04; содержимое файла последний раз менялось 2026-09-11. Текущие спецификации ускорителей, цены, тарифы, версии моделей и движков проверяй по первичным источникам и называй дату источника; не можешь проверить — это unknown. Порядок сверки — раздел «Drift gate» в [source-map.md](references/source-map.md).
6. Встроенных конфигов моделей нет. Возьми официальный `config.json` модели с Hugging Face. Незнакомую архитектуру не считай как плотную: калькулятор откажется и перечислит неподдержанные поля, а ты назови это unknown.
7. Единицы — явно: GB (10⁹) или GiB (2³⁰), бит или байт, пик какой точности. Стоимость сравнивай на принятый результат или выполненную задачу, а не во FLOPS на доллар и не в токенах в секунду.
8. По умолчанию укладывай ответ в 1000 слов без учёта вывода калькулятора и заполненного шаблона; из вывода цитируй поля, на которых стоит решение. Длиннее — по явной просьбе.

## Порядок анализа книги

> «При анализе системы сначала проверьте, помещаются ли данные в память, затем оцените время выполнения по объёму вычислений и операций чтения и записи» — `references/source-book/chapter1.md:512`
>
> «а в конце проанализируйте перекрытие операций и ожидание с учётом порядка выполнения» — `references/source-book/chapter1.md:512`

0. **Задача.** Что считается успехом: TTFT, ITL или TPOT (среднее, p95), полное время, доля правильных ответов, срок обучения, бюджет. Без классов запросов и SLO можно ответить только «помещается ли» и «какова нижняя граница».
1. **Память.** Для каждой карты `M_w + M_KV + M_a + M_u ≤ C`: веса, KV всех одновременных запросов к концу генерации, активации и рабочие области, буферы среды выполнения (`references/source-book/chapter8.md:52`).
2. **Нижняя граница времени.** `T ≥ max(F/Π, R/β)` по плотному пику нужной точности; результат называется нижней границей (`references/source-book/chapter1.md:271`).
3. **Узкое место.** Какой член доминирует: интенсивность `F/R` против точки пересечения `Π/β`; затем обмен между картами, очередь, хост и последовательные зависимости. Для нескольких карт — самая загруженная карта, а не средняя: объединение результатов ждёт самую медленную (`references/source-book/chapter9.md:354`, `references/source-book/chapter10.md:624`).
4. **Измерение и разрыв.** `MFU = F/(Π·T)`, `MBU = R/(β·T)` по измеренному T. Разрыв — либо неучтённая в модели работа, либо устранимые накладные расходы; различить их можно только замерами с одним изменённым условием (`references/source-book/chapter1.md:365`).

Пять вопросов любой оценки: что перемещается, в каком объёме, сколько раз, по какому пути и кто ожидает (`references/source-book/chapter1.md:333`).

## Правило калькуляторов

Любое число, от которого зависит решение, считает `scripts/calc.py`; в ответе приводится команда и вывод. Модель собирает входные данные, скрипт считает, модель объясняет. Команды запускаются из каталога скилла; `--format json` удобен для передачи полей между командами.

- `model` читает `config.json` и выдаёт `weight_bytes`, `decode_weight_read_bytes`, `kv_bytes_per_token`, `prefill_flops`, `decode_step_flops`; в `serving` они идут как `--weights`, `--weight-read`, `--kv-per-token`, `--prefill-flops`, `--decode-flops`. Значения всей модели: при TP `serving --tp N --config` сам делит их на карту (KV — по головам KV, сверх их числа KV дублируется), `model --tp N` печатает значения на карту; фиксированное состояние гибридной модели `serving` берёт из `--config` или `--fixed-state-bytes`, окно внимания (`sliding_window`) — из `--config`: KV запроса — последние min(длина, окно) токенов; латентный KV MLA по TP не делится (вывод из 2.3.2 и 6.2.2).
- TTFT, TPOT и память требуют разных длин, и у `serving` их две. **`--context` — длина входа:** с ней же берутся `--prefill-flops` и `--decode-flops`; KV растёт с каждым шагом, поэтому шаг при длине входа — нижняя граница для каждого шага decode (`references/source-book/chapter2.md:266`). **`--memory-context` — длина к концу генерации** для `max_concurrent_requests`: вход + выход − 1 токен, округлённо вверх до блока KV движка (`references/source-book/chapter8.md:52`). Без `--memory-context` обе длины равны `--context`: при длине входа память занижена, а при длине к концу генерации `tpot_lower_bound_seconds` — граница только последнего шага, а не нижняя граница TPOT. В примере ниже вход 4096, выход 512: 4607 → 4608 при блоке 16. Общий префикс запросов задаёт `--shared-prefix-tokens`: его KV хранится в пуле один раз, `--memory-context` остаётся полной длиной запроса (`references/source-book/chapter8.md:276`). Шаг тогда печатается двумя полями: `tpot_lower_bound_seconds` читает префикс один раз на batch (нижняя граница при любом ядре), `tpot_without_prefix_dedup_seconds` — каждым запросом; второе — граница, только если ядро внимания так и читает (допущение, книга этого не описывает).
- Железо берётся из снимка по `--device`; вывод печатает источник и дату. Любое значение переопределяется `--memory`, `--bandwidth`, `--peak-tflops`. Стойку или суперчип из снимка калькулятор без `--allow-aggregate` не примет; у такого агрегата `--peak-tflops` и `--bandwidth` переопределяются только вместе.
- Цены — только аргументом и только текущие (`--price-per-hour`, `--input-price`, `--output-price`, `--cache-read-price`, `--cache-write-price`). В `cost` три категории входа не пересекаются: `--input-tokens` — только некэшированный вход.
- Поля с пометкой «нижняя граница» или «верхняя граница» так и называй в ответе.
- Калькулятор не симулятор: эффективность ядер, фрагментацию, перегрузку сети и хвосты задержек он не моделирует. `ring` считает только кольцо, `allreduce` сравнивает кольцо и дерево; для int8 и int4 `weight_bytes` — нижняя граница без scale (добавь `--quant-overhead-bytes` или подставь размер чекпойнта); для MoE `decode_weight_read_bytes` — эксперты одного токена, а batch читает объединение экспертов: шаг `serving` с ним — нижняя граница при любом batch; `decode_weight_read_bytes_at_batch` из `model --batch` — оценка при равномерной маршрутизации, и шаг с ним — оценка, а не граница; реальное объединение — измерение.

Примеры. Конфиги `scripts/tests/fixtures/configs/` — эталоны тестов на дату книги, а не пресеты: даже при совпадении имени модели скачай текущий `config.json` (`https://huggingface.co/<org>/<model>/resolve/main/config.json` в `.tmp/`). Без сети расчёт по эталонному конфигу — допущение с датой книги, так и назови его. Цены в примерах условные.

| Вопрос | Команда |
|---|---|
| Единицы, байты на тип, скорость канала | `python3 scripts/calc.py units --size '48 GB' --to GiB --mbps 100000 --dtype fp8` |
| Память, полоса, пики устройства и дата снимка | `python3 scripts/calc.py device --device h100-sxm` |
| Веса, KV на токен, FLOPs prefill и decode при длине входа | `python3 scripts/calc.py model --config scripts/tests/fixtures/configs/qwen3-8b.json --context 4096` |
| Нижняя граница шага и доминирующий член | `python3 scripts/calc.py roofline --device h100-sxm --flops 17552113664 --bytes 15740790784` |
| TTFT и TPOT снизу при длине входа, сколько запросов поместится к концу генерации | `python3 scripts/calc.py serving --device h100-sxm --weights 16381470720 --weight-read 15136811008 --decode-flops 17552113664 --prefill-flops 61849981681664 --kv-per-token 147456 --context 4096 --memory-context 4608 --batch 8 --reserve 4294967296` |
| С какого batch чтение KV догоняет чтение весов, а decode упирается в вычисления | `python3 scripts/calc.py batch-threshold --config scripts/tests/fixtures/configs/qwen3-8b.json --context 4096 --device h100-sxm` |
| Загрузка prefill и decode по классам запросов | `python3 scripts/calc.py queueing --class short=4096:512 --class long=12288:256 --rate short=6 --rate long=1.5 --prefill-capacity 90000 --decode-capacity 3600` |
| Сколько запросов в системе (закон Литтла) | `python3 scripts/calc.py queueing --arrival-rate 12 --time-in-system 3` |
| Окупится ли черновик спекулятивного декодирования | `python3 scripts/calc.py speculative --acceptance 0.6 --draft 3 --plain-step 0.006` |
| Время AllReduce: кольцо против дерева (`--bandwidth` — B/s в одном направлении) | `python3 scripts/calc.py allreduce --devices 16 --message 2097152 --bandwidth 50e9 --alpha 1.5e-6` |
| FLOPs обучения, состояние ZeRO на GPU, срок | `python3 scripts/calc.py training --device h100-sxm --config scripts/tests/fixtures/configs/qwen3-8b.json --tokens 2048 --dp 16 --total-tokens 20e9 --devices 16 --mfu 0.38` |
| Период checkpoint; откат всего задания (всплеск потерь) — `--common-job-mtbf` | `python3 scripts/calc.py checkpoint --checkpoint-bytes 2e11 --save-bandwidth 1e10 --devices 768 --device-mtbf 2.5e7 --recovery 300` |
| Пузырь и утилизация конвейера | `python3 scripts/calc.py pipeline --stages 8 --microbatches 32` |
| Веса, градиенты и состояние оптимизатора на GPU по stage ZeRO | `python3 scripts/calc.py training-state --config scripts/tests/fixtures/configs/qwen3-8b.json --dp 16 --stage 3` |
| Стоимость вызова и принятой задачи | `python3 scripts/calc.py cost --input-tokens 5000 --cached-tokens 18000 --output-tokens 700 --input-price 0.8 --cache-read-price 0.08 --output-price 3.2 --calls 12 --success 0.7` |
| Полное время: устройство против облака | `python3 scripts/calc.py edge --upload '4 MB' --download '200 KB' --up-mbps 10 --down-mbps 50 --rtt 0.06 --compute 1.2` |

Полная таблица «вопрос → команда → поле вывода» — в [cheatsheet.md](references/cheatsheet.md); цепочки команд под задачу — в playbooks.

## Ключевые механизмы

Механизмы книги по разделам — память и KV; нижняя граница времени и разрыв с измерением; batch, очередь, SLO; распределённый инференс; обучение и checkpoint; сети и коллективные операции; пул ресурсов, нагрузка агентов и стоимость; устройство, периферия и облако — в [mechanisms.md](references/mechanisms.md). Читай раздел, нужный задаче, до расчёта.

## Маршрут по задаче

| Запрос выглядит как | Playbook | Шаблон | Конспект |
|---|---|---|---|
| сколько карт, поместится ли, TTFT и TPOT, SLO, цена миллиона токенов | [size-inference](references/playbooks/size-inference.md) | [sizing-sheet](references/templates/sizing-sheet.md) | [ch08](references/chapters/ch08-inference-optimization.md), [ch01](references/chapters/ch01-ai-infra-basics.md) |
| оптимизация одного экземпляра: спекулятивное декодирование, квантование, сжатие и выгрузка KV, кэш префикса в обычном чате | [size-inference](references/playbooks/size-inference.md) | [sizing-sheet](references/templates/sizing-sheet.md) | [ch08](references/chapters/ch08-inference-optimization.md) (8.3–8.5) |
| какая модель или архитектура влезет: GQA, MLA, MoE, окно, точность, контекст | [compare-model-architectures](references/playbooks/compare-model-architectures.md) | [sizing-sheet](references/templates/sizing-sheet.md) | [ch02](references/chapters/ch02-model-architecture.md) |
| замер хуже расчёта, throughput не растёт, TTFT растёт под нагрузкой | [diagnose-serving](references/playbooks/diagnose-serving.md) | [bottleneck-diagnosis](references/templates/bottleneck-diagnosis.md) | [ch08](references/chapters/ch08-inference-optimization.md), [ch05](references/chapters/ch05-operators-runtime.md) |
| медленный kernel, слияние, тайл, CUDA Graph, хост, динамические формы | [optimize-operators-runtime](references/playbooks/optimize-operators-runtime.md) | [bottleneck-diagnosis](references/templates/bottleneck-diagnosis.md) | [ch05](references/chapters/ch05-operators-runtime.md) |
| PD или AF, пулы P и D, размещение экспертов, общий KV, маршрутизация, отказы | [design-distributed-inference](references/playbooks/design-distributed-inference.md) | [deployment-decision](references/templates/deployment-decision.md) | [ch09](references/chapters/ch09-distributed-inference.md) |
| выбор ускорителя, суперузла, TP, топологии и сети | [choose-hardware-and-cluster](references/playbooks/choose-hardware-and-cluster.md) | [deployment-decision](references/templates/deployment-decision.md) | [ch04](references/chapters/ch04-accelerators.md), [ch06](references/chapters/ch06-supernodes.md), [ch07](references/chapters/ch07-datacenter-network.md) |
| обучение: карты и срок, ZeRO, конвейер, checkpoint, сбои; в RL — алгоритм, синхронизация весов, память этапов | [plan-training](references/playbooks/plan-training.md) | [training-plan](references/templates/training-plan.md) | [ch10](references/chapters/ch10-training-systems.md), [ch03](references/chapters/ch03-workloads.md) |
| пул для агентов и RL: соотношение rollout и обучения, песочницы; свой сервис или API, стоимость задачи | [plan-resource-pool](references/playbooks/plan-resource-pool.md) | [resource-pool-plan](references/templates/resource-pool-plan.md) | [ch11](references/chapters/ch11-resource-scheduling.md) |
| нагрузка агентов на инфраструктуру: рост префикса, ожидание инструментов, среды RL | [plan-resource-pool](references/playbooks/plan-resource-pool.md), кэш префикса — [size-inference](references/playbooks/size-inference.md) | [resource-pool-plan](references/templates/resource-pool-plan.md) | [ch03](references/chapters/ch03-workloads.md) (3.2), [ch11](references/chapters/ch11-resource-scheduling.md), [ch08](references/chapters/ch08-inference-optimization.md) (8.3.3), [ch09](references/chapters/ch09-distributed-inference.md) (разделы книги 9.1.3 и 9.5: время пребывания состояния, распределённый KV) |
| устройство, периферия или облако; сеть, миграция сеанса | [design-edge-cloud](references/playbooks/design-edge-cloud.md) | [deployment-decision](references/templates/deployment-decision.md) | [ch12](references/chapters/ch12-edge-cloud.md) |
| симптом известен, причина нет | [fallacies.md](references/fallacies.md) | — | playbook по области |
| нужно число книги или что говорит книга по теме | [numbers.md](references/numbers.md), [source-map.md](references/source-map.md) | — | нужный конспект |

Логика, промпты, инструменты, контекст и память самого агента — это скилл `developing-ai-agents`, не этот. Сюда относится только нагрузка агента на инфраструктуру: сколько KV, сред, CPU, памяти и денег она требует.

Загружай только нужные файлы. Не помещай всю книгу в контекст.

## Формат результата

1. **Решение** — вердикт и порог, при котором он меняется; что не делать сейчас.
2. **Расчёт** — команды `scripts/calc.py` и их вывод; нижние и верхние границы названы так.
3. **Evidence / inference / unknown** — отдельно числа книги с датой, данные снимка железа с датой и то, что требует проверки по текущей спецификации или прайсу.
4. **Узкое место и рычаг** — доминирующий член и что его сдвигает; что не поможет.
5. **Что измерить** — замер с одним изменённым условием и метрика, которая подтвердит или опровергнет вывод.
6. **Риски** — хвосты задержек, всплески нагрузки, сбои, дрейф цен и железа.
7. **Источники книги** — `references/source-book/*.md:line`, только для реально применённых механизмов.

Для развёрнутого артефакта заполни шаблон из маршрута: у каждого есть поля «Допущения», «Что посчитал калькулятор» и «Что требует измерения».

## Сноски книги

Сноски книги указывают на `../calculations/`, `../experiments/`, `../references/` и `../research/` (а также `../case-studies/`, `../archive/`). Это пути в репозитории оригинала `https://github.com/bojieli/ai-infra-book` на коммите `3567eb3750b4f0d37f95e7b24540d4a775d89c54`, а не локальные файлы скилла; `../references/` оригинала — не `references/` скилла. Как разрешать такие пути — раздел «Ссылки сносок книги» в [source-map.md](references/source-map.md).

## Все материалы

**Быстрый путь и справочники:** [mechanisms.md](references/mechanisms.md) — ключевые механизмы книги по разделам · [cheatsheet.md](references/cheatsheet.md) — порядок анализа на одной странице и команда под каждый вопрос · [numbers.md](references/numbers.md) — числа книги с условиями и якорями · [fallacies.md](references/fallacies.md) — заблуждения по симптомам: почему неверно и как проверить · [glossary.md](references/glossary.md) — термины · [source-map.md](references/source-map.md) — карта книги по темам, drift gate и сноски · `references/source-map.lock.json` — sha256 строк-якорей, по нему валидатор ловит сдвиг текста книги.

**Конспекты глав:** [ch00 предисловие и метод](references/chapters/ch00-preface.md) · [ch01 основы, единицы, нижняя граница](references/chapters/ch01-ai-infra-basics.md) · [ch02 архитектура модели, KV, MoE](references/chapters/ch02-model-architecture.md) · [ch03 нагрузки инференса, агентов и обучения](references/chapters/ch03-workloads.md) · [ch04 ускорители](references/chapters/ch04-accelerators.md) · [ch05 операторы и среда выполнения](references/chapters/ch05-operators-runtime.md) · [ch06 суперузлы и параллелизм](references/chapters/ch06-supernodes.md) · [ch07 сеть дата-центра](references/chapters/ch07-datacenter-network.md) · [ch08 оптимизация инференса](references/chapters/ch08-inference-optimization.md) · [ch09 распределённый инференс](references/chapters/ch09-distributed-inference.md) · [ch10 системы обучения](references/chapters/ch10-training-systems.md) · [ch11 пул ресурсов и среды](references/chapters/ch11-resource-scheduling.md) · [ch12 устройство, периферия и облако](references/chapters/ch12-edge-cloud.md)

**Процедуры:** [size-inference](references/playbooks/size-inference.md) · [diagnose-serving](references/playbooks/diagnose-serving.md) · [design-distributed-inference](references/playbooks/design-distributed-inference.md) · [plan-training](references/playbooks/plan-training.md) · [choose-hardware-and-cluster](references/playbooks/choose-hardware-and-cluster.md) · [optimize-operators-runtime](references/playbooks/optimize-operators-runtime.md) · [plan-resource-pool](references/playbooks/plan-resource-pool.md) · [design-edge-cloud](references/playbooks/design-edge-cloud.md) · [compare-model-architectures](references/playbooks/compare-model-architectures.md)

**Артефакты:** [sizing-sheet](references/templates/sizing-sheet.md) · [bottleneck-diagnosis](references/templates/bottleneck-diagnosis.md) · [deployment-decision](references/templates/deployment-decision.md) · [training-plan](references/templates/training-plan.md) · [resource-pool-plan](references/templates/resource-pool-plan.md)

**Полный текст книги:** `references/source-book/` — `preface.md` и `chapter1.md`…`chapter12.md`, побайтно из `book-ru/book` перевода на пине `1eb81920c3a1efe311fddc96cfd657374fe48f89`; рисунков нет, подписи и таблицы остались. К главе обращайся за дословной формулировкой и условиями примера.

**Калькулятор и данные:** `scripts/calc.py` — CLI над пакетом `scripts/infra_calc/` (команды `model`, `roofline`, `batch-threshold`, `serving`, `training`, `training-state`, `pipeline`, `checkpoint`, `speculative`, `ring`, `allreduce`, `cost`, `edge`, `device`, `units`, `queueing`; справка — `python3 scripts/calc.py --help`) · `data/hardware.json` — снимок ускорителей оригинала: 151 запись, у каждого числа источник и локатор.
