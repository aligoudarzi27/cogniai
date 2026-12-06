"""Pure HTML builders for the Streamlit UI (no Streamlit import -> unit-testable).

SAFETY RULE: every dynamic value goes through `esc()`. The only way to inject markup is to pass a `Raw`
instance, and `Raw` is created exclusively inside this module from already-escaped parts.
Output is deliberately single-line (no blank lines, no indentation) because Markdown would otherwise
treat indented/blank-separated HTML as code blocks. `pre()` is the one exception (HTML block type 1).
"""
from __future__ import annotations

import html as _html
from typing import Iterable, Sequence
from urllib.parse import quote

from ..core.persona import PersonaProfile
from ..modules.game_lab.catalog import EVIDENCE_FA, Game, GameCatalog
from ..modules.game_lab.prescriber import Recommendation
from ..modules.knowledge.citations import is_allowed_url
from ..modules.knowledge.models import Evidence
from ..modules.persian_errors.analyzer import CATEGORY_FA, ErrorProfile
from ..modules.persian_errors.confusables import GROUP_LABELS_FA, GROUP_META

SOURCE_FA = {"declared": "اعلام‌شده توسط کاربر", "declared_downgraded": "اعلام‌شده، اما تنزل‌یافته (تأیید نشده)",
             "heuristic": "تشخیص از روی متن", "default": "پیش‌فرض ایمن (والدین)"}
GAME_CATEGORY_FA = {"construction_board": "تخته/ساخت‌وساز", "construction": "ساخت‌وساز", "card": "کارتی", "puzzle": "پازل",
                    "task": "تکلیف", "board": "تخته‌ای", "physical_verbal": "حرکتی–کلامی", "verbal": "کلامی", "physical": "حرکتی"}
AVAILABILITY_FA = {"common": "رایج", "moderate": "نسبتاً رایج", "clinical_set": "ابزار بالینی/دست‌ساز"}
SOURCE_BADGE_FA = {"pubmed": "PubMed", "eric": "ERIC", "local": "پایگاه محلی", "understood": "Understood"}
_LEVEL_CLASS = {"strong": "lv-strong", "moderate": "lv-moderate", "limited": "lv-limited"}


class Raw(str):
    """Marks HTML that is already safe."""


def esc(x) -> str:
    return _html.escape(str(x), quote=True)


def _s(x) -> str:
    return x if isinstance(x, Raw) else esc(x)


def ltr(x) -> Raw:
    return Raw(f'<bdi dir="ltr">{_s(x)}</bdi>')


# ----------------------------------------------------------------------------- primitives
def badge(level: str | None, prefix: str = "") -> Raw:
    lv = level or "not_studied"
    return Raw(f'<span class="cc-badge {_LEVEL_CLASS.get(lv, "lv-na")}">{esc(prefix)}{esc(EVIDENCE_FA.get(lv, "—"))}</span>')


def chip(text, kind: str = "") -> Raw:
    return Raw(f'<span class="cc-chip {esc(kind)}">{_s(text)}</span>')


def chips(items: Iterable) -> Raw:
    return Raw("".join(i if isinstance(i, Raw) else chip(i) for i in items))


def callout(content, kind: str = "note") -> Raw:
    return Raw(f'<div class="cc-callout {esc(kind)}">{_s(content)}</div>')


def kv(label, value, kind: str = "note") -> Raw:
    return callout(Raw(f"{esc(label)}: <b>{esc(value)}</b>"), kind)


def card(title, body="", active: bool = False) -> Raw:
    return Raw(f'<div class="cc-card{" active" if active else ""}"><h4>{esc(title)}</h4>{_s(body)}</div>')


def pre(text: str) -> Raw:
    return Raw(f'<pre class="cc-pre">{esc(text)}</pre>')


def bar(value: float) -> Raw:
    pct = max(0.0, min(1.0, float(value))) * 100
    return Raw(f'<div class="cc-bar"><span style="width:{pct:.0f}%"></span></div>')


def table(headers: Sequence, rows: Sequence[Sequence], ltr_cols: Sequence[int] = ()) -> Raw:
    head = "".join(f'<th class="{"ltr" if i in ltr_cols else ""}">{_s(h)}</th>' for i, h in enumerate(headers))
    body = "".join("<tr>" + "".join(f'<td class="{"ltr" if i in ltr_cols else ""}">{_s(c)}</td>'
                                    for i, c in enumerate(r)) + "</tr>" for r in rows)
    return Raw(f'<div class="cc-scroll"><table class="cc-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')


def facts(items: Sequence[tuple[str, object]]) -> Raw:
    return Raw('<div class="cc-facts">' + "".join(f'<div class="cc-fact">{esc(k)}: <b>{_s(v)}</b></div>' for k, v in items) + "</div>")


def hero(title: str, subtitle: str) -> Raw:
    return Raw(f'<div class="cc-hero"><h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div>')


def banner(text: str) -> Raw:
    return Raw(f'<div class="cc-banner">{esc(text)}</div>')


# ----------------------------------------------------------------------------- persona
def persona_card(p: PersonaProfile, active: bool) -> Raw:
    cit = "ارجاع علمی: الزامی" if p.citations == "required" else "ارجاع علمی: اختیاری"
    body = Raw(f'<div class="cc-muted">حداکثر طول پاسخ: حدود {p.max_words} کلمه · {esc(cit)}</div>')
    return card(p.label_fa + (" ✓" if active else ""), body, active)


def response_meta(persona_label: str, source: str, flags: Sequence[str]) -> Raw:
    items = [chip(f"نقش: {persona_label}", "primary"), chip(f"روش تشخیص نقش: {SOURCE_FA.get(source, source)}")]
    items += [chip(f, "warn" if f.startswith(("red_flag", "diagnosis", "validation", "unverified", "invalid")) else "") for f in flags]
    return chips(items)


# ----------------------------------------------------------------------------- spelling-error analysis
def category_table(profile: ErrorProfile) -> Raw:
    total = len(profile.events) or 1
    rows = [[CATEGORY_FA.get(cat, cat.value), n, f"{n / total:.0%}", bar(n / total)] for cat, n in profile.counts.most_common()]
    return table(["الگوی خطا", "تعداد", "سهم", ""], rows)


def family_table(profile: ErrorProfile) -> Raw:
    rows = []
    for gid, n in profile.group_counts.most_common():
        meta = GROUP_META.get(gid)
        if meta:
            rows.append([meta["label"], n, f'{meta["weight"]:.2f}', f'پایهٔ {meta["review_after_grade"]}'])
    return table(["خانوادهٔ حروف/الگو", "تعداد", "وزن (پیش‌فرض کارشناسی)", "پایهٔ بازبینی"], rows)


def confusion_chips(profile: ErrorProfile, limit: int = 8) -> Raw:
    return chips(chip(f"نوشتن «{w}» به‌جای «{t}» (×{n})") for (t, w), n in profile.confusions.most_common(limit))


def events_table(profile: ErrorProfile, limit: int = 80) -> Raw:
    rows = [[e.target, e.written, CATEGORY_FA.get(e.category, e.category.value), e.detail,
             f"{e.weight:.2f}"] for e in profile.events[:limit]]
    return table(["واژهٔ درست", "نوشتهٔ کودک", "الگوی خطا", "جزئیات", "وزن"], rows)


def words_table(words, band_labels: dict[str, str]) -> Raw:
    rows = [[w.word, w.letter, band_labels.get(w.band, w.band), GROUP_LABELS_FA.get(w.group, w.group)] for w in words]
    return table(["واژهٔ هدف", "حرف/الگو", "پایه‌بندی", "خانواده"], rows)


def pairs_list(pairs: Sequence[dict]) -> Raw:
    return chips(chip(f'{p["a"]} ({p["gloss"][p["a"]]}) ↔ {p["b"]} ({p["gloss"][p["b"]]})') for p in pairs)


# ----------------------------------------------------------------------------- game lab
def game_facts(game: Game) -> Raw:
    age = f"از {game.age[0]} سال" if game.age[1] >= 99 else f"{game.age[0]} تا {game.age[1]} سال"
    return facts([("سن", age),
                  ("زمان", f"{game.minutes[0]} تا {game.minutes[1]} دقیقه"),
                  ("بازیکن", f"{game.players[0]} تا {game.players[1]}"),
                  ("نوع", GAME_CATEGORY_FA.get(game.category, game.category)),
                  ("دسترسی", AVAILABILITY_FA.get(game.availability, game.availability)),
                  ("وسایل", game.materials_fa)])


def game_evidence(game: Game) -> Raw:
    ev = game.evidence
    head = Raw(f'<div>شواهد درگیری شناختی: {badge(ev.get("construct_engagement"))} &nbsp; '
               f'شواهد اثر تمرینی/انتقال: {badge(ev.get("training_transfer"))}</div>')
    return Raw(head + callout(ev.get("basis_fa", ""), "info"))


def skills_bars(game: Game, catalog: GameCatalog) -> Raw:
    rows = [[catalog.skills[s]["fa"], bar(w), f"{w:.2f}", badge(game.skill_evidence.get(s))]
            for s, w in sorted(game.skills.items(), key=lambda kv: -kv[1])]
    return table(["کارکرد شناختی", "میزان درگیری", "عدد", "شواهد درگیری"], rows)


def regions_table(game: Game, catalog: GameCatalog) -> Raw:
    rows = [[r["region_fa"], ltr(r["region_en"]), "، ".join(catalog.skills[s]["fa"] for s in r["skills"]), badge(r["evidence"])]
            for r in game.brain_regions]
    return table(["ناحیه", "نام لاتین", "کارکردهای مرتبط", "سطح اعتبار"], rows)


def modification_card(catalog: GameCatalog, m: dict) -> Raw:
    domains = catalog.meta.get("domains", {})
    targets = "، ".join(catalog.skills[t]["fa"] for t in m["targets"])
    ladder = '<span class="cc-arrow">←</span>'.join(f'<span class="cc-step">{esc(s)}</span>' for s in m["ladder"])
    body = (f'<div class="cc-muted">مهارت اصلی: <b>{esc(catalog.skills[m["targets"][0]]["fa"])}</b> · اهداف: {esc(targets)} · '
            f'حدود {esc(m["session_minutes"])} دقیقه</div>'
            f'<div style="margin:6px 0">{chips(domains.get(d, d) for d in m["domains"])}</div>'
            f'<p>{esc(m["how"])}</p>'
            f'<div><b>پلهٔ دشواری:</b> {ladder}</div>'
            f'<div style="margin-top:6px"><b>نشانهٔ پیشرفت:</b> {esc(m["progress_signal"])}</div>'
            f'<div style="margin-top:6px"><b>جزء فعال:</b> {esc(m["active_ingredient"])} '
            f'{badge(m["ingredient_evidence"], "شواهد جزء فعال: ")} {badge(m["wrapper_evidence"], "شواهد قالب بازی: ")}</div>'
            + "".join(callout(c, "warn") for c in m["cautions_fa"]))
    return card(m["title"], Raw(body))


def recommendation_table(recs: Sequence[Recommendation], catalog: GameCatalog) -> Raw:
    rows = []
    for i, r in enumerate(recs, 1):
        if r.modification:
            ev = badge(r.modification["ingredient_evidence"]) if r.evidence_applies else Raw(
                f'{badge("expert_opinion")} <span class="cc-muted">(شواهد جزء فعال برای مهارت دیگری است)</span>')
            hack = r.modification["title"]
        else:
            ev, hack = "—", "—"
        rows.append([i, r.game.fa, f"{r.score:.2f}", r.rationale, hack, ev])
    return table(["رتبه", "بازی", "امتیاز", "چرا؟", "هک پیشنهادی", "شواهد هک برای هدف شما"], rows)


def references_list(catalog: GameCatalog, ref_ids: Sequence[str]) -> Raw:
    items = "".join(f'<li dir="ltr" style="text-align:left;margin-bottom:6px">{esc(catalog.references[r]["citation"])}</li>'
                    for r in ref_ids if r in catalog.references)
    return Raw(f'<ul>{items}</ul>')


# ----------------------------------------------------------------------------- knowledge / RAG
def _doi_href(doi: str) -> str:
    return "https://doi.org/" + quote(doi, safe="/")


def evidence_card(ev: Evidence, accepted: bool) -> Raw:
    """External titles are untrusted -> escaped. Rejected items never get clickable links."""
    authors = ", ".join(ev.authors[:3]) + (" et al." if len(ev.authors) > 3 else "")
    meta = " · ".join(x for x in [authors, ev.year or "", ev.journal or ""] if x)
    status = Raw('<span class="cc-badge lv-strong">تأییدشده</span>' if accepted else '<span class="cc-badge lv-limited">ردشده</span>')
    links = ""
    if accepted:
        parts = []
        if is_allowed_url(ev.url):
            parts.append(f'<a href="{esc(ev.url)}" target="_blank" rel="noopener noreferrer">{esc(SOURCE_BADGE_FA.get(ev.source, "منبع"))}</a>')
        if ev.doi:
            parts.append(f'<a href="{esc(_doi_href(ev.doi))}" target="_blank" rel="noopener noreferrer">DOI</a>')
        if ev.pmid and ev.source != "pubmed":
            parts.append(f'<a href="https://pubmed.ncbi.nlm.nih.gov/{esc(quote(ev.pmid))}/" target="_blank" rel="noopener noreferrer">PMID {esc(ev.pmid)}</a>')
        links = f'<div class="cc-link" style="margin-top:6px">{" · ".join(parts)}</div>' if parts else ""
    body = (f'<div dir="ltr" style="text-align:left;font-weight:600">{esc(ev.title)}</div>'
            f'<div class="cc-muted" dir="ltr" style="text-align:left">{esc(meta)}</div>'
            f'<div style="margin-top:6px">{status}{chip(SOURCE_BADGE_FA.get(ev.source, ev.source))}'
            f'{chip(f"[{ev.sid}]", "primary") if ev.sid else ""}</div>'
            f'<div class="cc-muted" style="margin-top:4px">{esc(ev.verification)}</div>{links}')
    return card("منبع" if accepted else "منبع ردشده", Raw(body))


def identifier_table(rows: Sequence[dict]) -> Raw:
    out = [[r["kind"], ltr(r["id"]), "✅ تأیید شد" if r["ok"] else "❌ تأیید نشد", r["note"]] for r in rows]
    return table(["نوع", "شناسه", "نتیجه", "توضیح"], out, ltr_cols=())
