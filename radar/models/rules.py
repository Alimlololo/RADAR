"""Model A: keyword rules (the baseline that models B and C must beat).

Six indicator groups from the research plan. Each group has a WEIGHT and a list of patterns
(regular expressions, Russian and Kazakh). A group "fires" if at least one pattern matches; the
score is the sum of the weights of the groups that fired.

    score >= SUSPICIOUS_SCORE                      -> SUSPICIOUS_RECRUITMENT
    score <  SUSPICIOUS_SCORE, vacancy/employer words -> LEGITIMATE_JOB
    otherwise                                      -> OTHER

Why a threshold of 3.0: one weak indicator ("only Telegram") or even one medium one is common in
honest posts; handing over a card (3.0) or two medium signs together is not.

The output always says WHICH groups fired and which text matched, so a judge can follow the
decision. Patterns are matched on normalized, lower-cased text (radar.nlp.normalize), so
look-alike letters do not hide a keyword.

HONEST USE: patterns may be improved by looking at errors on the TRAIN and VALIDATION sets only.
Never read test-set errors to edit rules.

Command line:
    python -m radar.models.rules "Нужна карта для переводов, 10% твои, только Telegram"
"""

import re
import sys
from dataclasses import dataclass, field

from radar.nlp.normalize import normalize

SUSPICIOUS_SCORE = 3.0

# --------------------------------------------------------------------------- indicator groups
# name -> (weight, why it matters, [patterns])
GROUPS = {
    "payment_for_transfers": (
        2.0,
        "money is promised for passing someone else's money through your account",
        [
            r"перевод(ы|ов|ить|ишь|ишь дальше)\b",
            r"принима\w+ и переводи",
            r"процент\w* (от|с) (суммы|перевод)",
            r"\d+\s?% ?(от|с) (суммы|каждого|перевод|оборота)",
            r"приход\w+ деньги",
            r"обнал|транзит|залив\b",
            r"аударым",                      # kk: transfer
            r"ақша аудар",                   # kk: transfer money
            r"сомасынан \d+\s?%",            # kk: % of the amount
        ],
    ),
    "card_or_account_handover": (
        3.0,
        "the post asks for a bank card / account, or to open one for someone else",
        [
            r"(нужн\w*|ищем|ищу|требуются?|берем|берём|плачу|платим)\W+(\w+\W+){0,6}"
            r"(карт\w*|сч[её]т\w*|аккаунт\w*)",
            r"(передать|отдать|сдать|сдай|арендуем|арендую|аренд\w*|оформим|оформить|оформи)"
            r"\W+(\w+\W+){0,3}(карт\w*|сч[её]т\w*|кошел[её]к\w*)",
            r"карт\w* на (тебя|вас|себя)",
            r"данные карты|данные своей карты|реквизиты карты",
            r"дроп\w*|дроппер\w*",
            r"карта\w*\W+(\w+\W+){0,3}керек|карта\w* қажет",            # kk: card needed
            r"(банк\s)?картаң\w*|карта\w* бер",                          # kk: your card / give card
            r"(есеп|шот)\w*\W+(\w+\W+){0,3}(керек|қажет)",               # kk: account needed
        ],
    ),
    "only_messenger": (
        1.5,
        "contact only through a private messenger or bot, no company channel",
        [
            r"только\W+(\w+\W+){0,2}(telegram|телеграм\w*|whatsapp|ватсап\w*|вацап\w*|тг)\b",
            r"связь\W+(\w+\W+){0,2}(telegram|телеграм\w*|whatsapp|ватсап\w*)",
            r"(пиши|пишите|писать)\W+(\w+\W+){0,2}(бот\w*|личк\w*|лс\b|в тг|в telegram)",
            r"тек\W+(\w+\W+){0,2}(telegram|whatsapp|телеграм\w*|ватсап\w*)",   # kk: only
            r"(telegram|whatsapp)\W+арқылы",                                    # kk: via
            r"ботқа жаз|бот арқылы",                                            # kk: bot
        ],
    ),
    "unrealistic_pay": (
        1.5,
        "easy money, or a daily/weekly sum far above a normal wage",
        [
            r"л[её]гк\w+ (заработ\w+|деньг\w+)",
            r"ничего делать не надо|ничего не надо делать",
            r"без опыта.{0,40}(от \d|\d+ ?(000|к)\b)",
            r"оңай (табыс|ақша|жұмыс)",                                      # kk: easy income
            r"ештеңе істеу керек емес",                                      # kk: nothing to do
            # sums are checked by AMOUNT_RULES below (not a regex list)
        ],
    ),
    "no_employer": (
        1.0,
        "work is offered but no employer, contract, resume or interview is mentioned",
        [],  # computed: see no_employer_fires()
    ),
    "urgency": (
        1.0,
        "pressure to answer immediately",
        [
            r"срочно|прямо сейчас|сегодня же|быстро\W+(деньги|заработ\w+|старт)",
            r"места ограничен|количество мест",
            r"шұғыл|жедел|қазір жаз|тез арада|дәл қазір",                    # kk: urgent / now
        ],
    ),
}

# Negative group: warnings about scams quote the scheme ("не передавайте карту"). Known weakness:
# a recruiter writing "мы не мошенники" also lowers the score; error analysis will show how often.
WARNING_WEIGHT = -2.5
WARNING_PATTERNS = [
    r"мошенник\w*|не передавайте|не отдавайте|будьте осторожны|уголовно наказуем",
    r"алаяқ\w*|берме\w* картаңызды|абай болыңыз",   # kk: fraudsters / do not give / be careful
]

# "50 000 тг в день" is unrealistic above DAY_LIMIT, "200 000 в неделю" above WEEK_LIMIT.
DAY_LIMIT = 30_000
WEEK_LIMIT = 150_000
AMOUNT_RE = re.compile(
    r"(\d{1,3}(?:\s\d{3})+|\d{4,7})\s*(?:тг|тенге|₸|т\b)?\.?\s*"
    r"(в день|ежедневно|за день|в сутки|күніне|в неделю|за неделю|еженедельно|аптасына)"
)
DAY_WORDS = {"в день", "ежедневно", "за день", "в сутки", "күніне"}

# Vacancy / employer vocabulary (normal job posts mention these; scams usually do not).
EMPLOYER_PATTERNS = [
    r"резюме|собеседован\w*|вакансия|офис\w*|компани\w*|тоо\b|\bип\b|договор\w*|трудоустро\w*",
    r"оклад\w*|график\w*|тк рк|отдел кадров|<email_",
    r"түйіндеме|кесте\w*|жалақы|ұйым|серіктестік|мекеме|қызметкер",
]
# Words of an ordinary vacancy text (used only to tell LEGITIMATE_JOB from OTHER).
VACANCY_PATTERNS = [
    r"требу\w+|ищет|приглашает|нужен\W+(\w+\W+){0,2}(продав|бухгалт|курьер|водител)",
    r"зарплат\w*|оформлени\w*|обучени\w*|опыт\w* работы|оплата \d раз",
    r"қажет|алынады|оқытамыз|үйретеміз",
]
OFFER_PATTERNS = [
    r"подработк\w*|заработ\w*|работа\b|работу\b|доход\w*|деньги",
    r"жұмыс|табыс|ақша",
]

# --------------------------------------------------------------------------- the model


@dataclass
class RuleResult:
    label: str
    score: float
    indicators: list[dict] = field(default_factory=list)  # {"group", "weight", "matched": [...]}

    @property
    def fired_groups(self) -> list[str]:
        return [i["group"] for i in self.indicators]


def _find(patterns: list[str], text: str) -> list[str]:
    found = []
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            found.append(match.group(0).strip())
    return found


def _unrealistic_amounts(text: str) -> list[str]:
    found = []
    for match in AMOUNT_RE.finditer(text):
        amount = int(re.sub(r"\s", "", match.group(1)))
        per_day = match.group(2) in DAY_WORDS
        if amount >= (DAY_LIMIT if per_day else WEEK_LIMIT):
            found.append(match.group(0).strip())
    return found


def classify(text: str) -> RuleResult:
    text = normalize(text).lower()
    indicators = []
    score = 0.0

    for group, (weight, _why, patterns) in GROUPS.items():
        if group == "no_employer":
            matched = ["(no employer / resume / interview words)"] if (
                _find(OFFER_PATTERNS, text) and not _find(EMPLOYER_PATTERNS, text)) else []
        else:
            matched = _find(patterns, text)
            if group == "unrealistic_pay":
                matched += _unrealistic_amounts(text)
        if matched:
            score += weight
            indicators.append({"group": group, "weight": weight, "matched": matched})

    warning = _find(WARNING_PATTERNS, text)
    if warning:
        score += WARNING_WEIGHT
        indicators.append({"group": "warning_about_scams", "weight": WARNING_WEIGHT,
                           "matched": warning})

    if score >= SUSPICIOUS_SCORE:
        label = "SUSPICIOUS_RECRUITMENT"
    elif _find(EMPLOYER_PATTERNS + VACANCY_PATTERNS, text):
        label = "LEGITIMATE_JOB"
    else:
        label = "OTHER"
    return RuleResult(label, score, indicators)


MAX_SCORE = sum(weight for weight, _, _ in GROUPS.values())  # the warning group only lowers

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    result = classify(" ".join(sys.argv[1:]))
    print(result.label, f"score={result.score}/{MAX_SCORE}")
    for item in result.indicators:
        print(f"  {item['group']} (+{item['weight']}): {item['matched']}")
