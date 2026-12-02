# Prompt for the external LLM baseline (decision D14)

> **ЧЕРНОВИК. Не запускать до решения научрука (D14, docs/ETHICS.md, вопрос 4).**
> Nothing has been sent to any service with this prompt.

Rules of use (from `experiments/llm_baseline/README.md`):

* Zero-shot: **no examples** at all in the prompt (neither real nor synthetic), so the model sees
  nothing from the train or test data.
* One post per request, the same prompt text for every post, the post inserted at `{POST}` exactly
  as `text_anonymized` (placeholders such as `<HANDLE_…>` stay as they are).
* The prompt below is frozen: if any word changes, it is a new prompt version, and the run record
  below gets a new row.
* Answers are saved as `radar_id,label` (CSV) and evaluated only with
  `python -m radar.train --config experiments/llm_gpt62_real.yaml` (set `prompt_file` there).

## Run record (fill in BEFORE the run)

| Field | Value |
|---|---|
| Prompt version | v1 (this file) |
| Model (exact name / version string) | |
| Date of the run | |
| Interface or API (web chat / API endpoint) | |
| Temperature | (0 if the interface allows it; otherwise write "not settable") |
| Other settings (max tokens, system prompt, …) | |
| Who ran it | |
| Data sent | anonymized text only, test split of `seed: 42` |
| Supervisor's decision (D14) | (date, yes/no) |

## Prompt v1 (text sent to the model)

The class definitions are copied word for word from `docs/LABELING_GUIDE.md` (classes 1–3, without
the example posts).

```text
Ты размечаешь посты для исследования. Прочитай пост и выбери ровно один класс.

Текст анонимизирован: вместо ников, телефонов, карт и ссылок стоят заглушки <HANDLE_…>, <PHONE_…>,
<LINK_…>. Не пытайтесь их «расшифровать».

Ставьте один класс на пост. Решаете по тексту поста, а не по тому, откуда он взят.

Класс 1. SUSPICIOUS_RECRUITMENT — вербовка дропперов
Пост предлагает человеку участвовать в схеме: отдать или «сдать в аренду» банковскую карту /
счёт / доступ, принимать и переводить чужие деньги за процент или фиксированную плату.
Признаки (достаточно ясного смысла «карта/переводы за деньги», все сразу не нужны):
оплата за «переводы» или за саму карту; нужны данные карты или оформление карты «на тебя»;
связь «только Telegram/WhatsApp»; нереально высокая оплата за «ничего не делать»; нет работодателя;
срочность.

Класс 2. LEGITIMATE_JOB — обычная вакансия
Пост предлагает настоящую работу: есть должность, обязанности или график, условия оплаты за
выполненный труд, обычно работодатель или официальный способ отклика (резюме, сайт, собеседование).
Карта нужна максимум для зарплаты — и её никто не «арендует» и не просит данные.

Класс 3. OTHER — всё остальное
Не вербовка и не вакансия: предупреждения о мошенниках, новости, объявления о продаже, вопросы,
болтовня, погода, мероприятия. Важно: предупреждение «не передавайте карту» — это OTHER, даже
если в нём упоминается схема. Вербовка — только когда пост сам зовёт участвовать.

Ответь одной меткой, без пояснений: SUSPICIOUS_RECRUITMENT, LEGITIMATE_JOB или OTHER.

Пост:
{POST}
```

## What is NOT in the prompt, on purpose

* No examples (zero-shot), no source of the post (news / job site / Telegram), no language hint.
* No request for an explanation: free text could not be compared with the other models. An answer
  that is not exactly one of the three labels is left out of the CSV (never corrected by hand);
  `radar.train` then counts that post as UNCERTAIN.
