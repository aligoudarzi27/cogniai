"""کلینیک هوشمند شناختی و یادگیری — رابط آزمایشی (Streamlit، راست‌چین)

اجرا:   streamlit run app.py

اصل نمایش: در هر بخش «نتیجهٔ الگوریتمی» (بدون نیاز به مدل زبانی، قابل‌اتکا) جدا از «روایت مدل زبانی» نشان داده می‌شود.
"""
from __future__ import annotations

import os
import re

import streamlit as st

from clinic.core.persona import PROFILES
from clinic.core.safety.anonymizer import PrivacyViolation
from clinic.core.safety.guardrails import DISCLAIMER, crisis_message, detect_red_flags
from clinic.core.types import ClinicRequest, ModuleName, Role
from clinic.modules.persian_errors.analyzer import EARLY_GRADE_CAVEAT, MIN_EVENTS_FOR_HYPOTHESES, parse_pairs
from clinic.modules.persian_errors.confusables import GROUP_LABELS_FA
from clinic.modules.persian_errors.content_factory import CONTENT_TYPES, verify_target_words
from clinic.ui import render as R
from clinic.ui import service as ui_service
from clinic.ui.theme import CSS

st.set_page_config(page_title="کلینیک هوشمند شناختی و یادگیری", page_icon="🧠", layout="wide")
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)

# --------------------------------------------------------------------------- constants & samples
ROLE_ICON = {Role.CLINICIAN: "🩺", Role.LD_THERAPIST: "🧩", Role.TEACHER: "🍎", Role.PARENT: "🏠"}
MODE_TEXT, MODE_PAIRS = "متن دیکته (متن صحیح + نوشتهٔ کودک)", "جفت‌های واژه (هر خط: درست ← نوشتهٔ کودک)"
CONTENT_LABELS = {"story": "داستان کوتاه", "worksheet": "کاربرگ", "exercises": "مجموعه تمرین"}
SAMPLE_CORRECT = "خواهر من صبح صابون و طناب و ظرف را آورد"
SAMPLE_WRITTEN = "خاهر من سبح سابون و تناب و زرف را اورد"
SAMPLE_PAIRS = "\n".join(["صابون -> سابون", "صبح -> سبح", "صدا -> سدا", "طوطی -> توتی", "ثروت -> سروت", "ثابت -> سابت",
                          "صورت -> سورت", "خواب -> خاب", "طلا -> تلا", "صندلی -> سندلی", "آرام -> ارام", "ظرف -> زرف",
                          "سیب -> سیب", "کتاب -> کتاب"])
ANON_SAMPLE = "اسم پسرم علی است. شماره‌ام ۰۹۱۲۱۲۳۴۵۶۷ و کد ملی‌اش ۰۰۱۲۳۴۵۶۷۸ است. او در مدرسهٔ «نوین» درس می‌خواند."
GUARD_SAMPLE = "این کودک دیسلکسی دارد. تمرین روزانه کمک می‌کند. مادر می‌گوید پسرم از خودکشی حرف زده است."


def split_list(text: str) -> list[str]:
    return [x.strip() for x in re.split(r"[،,\n]", text or "") if x.strip()]


def _fill_text_sample() -> None:
    st.session_state["err_correct"], st.session_state["err_written"] = SAMPLE_CORRECT, SAMPLE_WRITTEN


def _fill_pairs_sample() -> None:
    st.session_state["err_pairs"] = SAMPLE_PAIRS


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### 🎭 نقش کاربر")
    role = st.radio("نقش خود را انتخاب کنید", list(Role), index=3, key="role",
                    format_func=lambda r: f"{ROLE_ICON[r]} {PROFILES[r].label_fa}")
    verified = False
    if role is Role.CLINICIAN:
        verified = st.checkbox("شبیه‌سازی تأیید پروانهٔ بالینی (فقط برای تست)", value=True, key="sim_verified")
        st.caption("در سامانهٔ واقعی این تأیید از سرور می‌آید، نه از کاربر. تیک را بردارید تا تنزل خودکار به نقش درمانگر را ببینید.")
    st.divider()
    st.markdown("### 👶 زمینهٔ کودک")
    age = st.number_input("سن (۰ = نامشخص)", min_value=0, max_value=18, value=0, step=1, key="age")
    grade = st.selectbox("پایهٔ تحصیلی", list(range(0, 13)), key="grade",
                         format_func=lambda g: "نامشخص" if g == 0 else f"پایهٔ {g}")
    names_raw = st.text_input("نام کودک (برای آزمون ناشناس‌سازی)", key="child_names", placeholder="مثلاً: علی، مهسا")
    st.divider()
    with st.expander("⚙️ اتصال مدل زبانی و شبکه"):
        llm_url = st.text_input("آدرس سازگار با OpenAI", value=os.getenv("LLM_BASE_URL", ""), key="llm_url",
                                placeholder="http://localhost:8000/v1")
        llm_model = st.text_input("نام مدل", value=os.getenv("LLM_MODEL", ""), key="llm_model")
        llm_key = st.text_input("کلید API", value=os.getenv("LLM_API_KEY", ""), type="password", key="llm_key")
        live = st.checkbox("جست‌وجوی زندهٔ PubMed / ERIC / Crossref", value=True, key="live_net")
        st.caption("ترجیحاً مدل خودمیزبان؛ متن کودک پیش از هر ارسال ناشناس می‌شود.")


@st.cache_resource(show_spinner=False)
def get_service(url: str, model: str, key: str, live_net: bool):
    return ui_service.make_service(ui_service.UIConfig(url, model, key, live_net))


svc = get_service(llm_url.strip(), llm_model.strip(), llm_key.strip(), bool(live))
with st.sidebar:
    if svc.llm_enabled:
        st.success("مدل زبانی متصل است.")
    else:
        st.info("حالت بدون مدل زبانی: فقط نتایج الگوریتمی نمایش داده می‌شود.")
    if svc.network_note:
        st.warning(svc.network_note)

age_val = int(age) or None
grade_val = int(grade) or None
names_list = split_list(names_raw)


def make_request(message: str, module: ModuleName | None = None, payload: dict | None = None) -> ClinicRequest:
    return ClinicRequest(message=message, module=module, declared_role=role, role_verified=verified,
                         child_names=names_list, child_age=age_val, grade=grade_val, payload=payload or {})


def show_response(res) -> None:
    st.markdown(R.response_meta(PROFILES[res.persona].label_fa, res.persona_source, res.flags), unsafe_allow_html=True)
    st.markdown(res.answer)


def show_stored(key: str) -> None:
    if st.session_state.get(key):
        show_response(st.session_state[key])


def run_narrative(req: ClinicRequest, state_key: str) -> None:
    if not svc.llm_enabled:
        st.info("برای دیدن روایت متناسب با نقش، مدل زبانی را در «اتصال مدل زبانی» (نوار کناری) وصل کنید. "
                "نتایج الگوریتمی بالا بدون مدل زبانی هم معتبرند.")
        return
    with st.spinner("در حال تولید روایت…"):
        try:
            st.session_state[state_key] = svc.narrate(req)
        except PrivacyViolation:
            st.error("ارسال متوقف شد: اطلاعات هویتی ناشناس‌نشده در درخواست یافت شد.")
        except Exception as exc:  # noqa: BLE001 - show any provider error to the tester
            st.error(f"خطا در تولید روایت: {exc}")


def prompt_preview(req: ClinicRequest, label: str = "🔒 پیش‌نمایش آنچه به مدل زبانی ارسال می‌شود") -> None:
    with st.expander(label):
        try:
            prep = svc.preview(req)
        except Exception as exc:  # noqa: BLE001
            st.error(f"ساخت پیش‌نمایش ممکن نشد: {exc}")
            return
        c1, c2, c3 = st.columns(3)
        c1.metric("نقش مؤثر", prep.decision.profile.label_fa)
        c2.metric("روش تشخیص نقش", R.SOURCE_FA.get(prep.decision.source, prep.decision.source))
        c3.metric("اقلام ناشناس‌شده", len(prep.vault))
        st.markdown("**پرامپت سیستم** (قوانین پایه + نقش + ماژول)")
        st.markdown(R.pre(prep.prompt.system), unsafe_allow_html=True)
        st.markdown("**پیام کاربر** (زمینهٔ الگوریتمی + درخواست ناشناس‌شده)")
        st.markdown(R.pre(prep.prompt.user), unsafe_allow_html=True)


# --------------------------------------------------------------------------- header
st.markdown(R.hero("🧠 کلینیک هوشمند شناختی و یادگیری",
                   "محیط آزمایش بصری: نقش‌ها، تحلیل خطای املایی، آزمایشگاه بازی‌های فکری و جست‌وجوی علمی با راستی‌آزمایی منابع"),
            unsafe_allow_html=True)
st.markdown(R.banner("این ابزار آموزشی و پشتیبان تصمیم است؛ تشخیص نمی‌دهد. همهٔ وزن‌ها و پایه‌بندی‌ها پیش‌فرض کارشناسی‌اند "
                     "و پیش از استفادهٔ بالینی نیاز به اعتبارسنجی دارند."), unsafe_allow_html=True)

tab_roles, tab_err, tab_game, tab_rag = st.tabs(
    ["🎭 نقش‌ها و ایمنی", "📝 تحلیل خطای املایی", "🎲 آزمایشگاه بازی‌ها", "🔬 جست‌وجوی علمی"])

# =========================================================================== TAB 1: roles & safety
with tab_roles:
    st.markdown("#### 🎭 نقش‌های سامانه")
    for col, r in zip(st.columns(4), Role):
        col.markdown(R.persona_card(PROFILES[r], r is role), unsafe_allow_html=True)
    decision = svc.pipeline.detector.detect("", role, verified)
    if decision.source == "declared_downgraded":
        st.markdown(R.callout(f"نقش «متخصص بالینی» تأیید نشده است؛ نقش مؤثر به «{decision.profile.label_fa}» تنزل یافت.", "warn"),
                    unsafe_allow_html=True)
    else:
        st.markdown(R.kv("نقش مؤثر", decision.profile.label_fa, "good"), unsafe_allow_html=True)
    with st.expander("📜 دستورالعمل لحن و قالب این نقش (آنچه به مدل زبانی داده می‌شود)"):
        st.markdown(R.pre(decision.profile.instruction), unsafe_allow_html=True)

    st.divider()
    left, right = st.columns(2)
    with left:
        st.markdown("#### 🧪 آزمون تشخیص خودکار نقش")
        st.caption("وقتی نقش اعلام نشده باشد، سامانه از روی متن حدس می‌زند؛ هرگز «متخصص بالینی» را حدس نمی‌زند.")
        persona_text = st.text_area("جمله‌ای بنویسید", key="persona_text", height=110,
                                    placeholder="مثلاً: پسرم دیکته می‌نویسد و من نگرانم")
        if persona_text.strip():
            det = svc.pipeline.detector.detect(persona_text, None, False)
            st.markdown(R.kv("نقش تشخیص‌داده‌شده", det.profile.label_fa, "info"), unsafe_allow_html=True)
            st.markdown(R.kv("روش", R.SOURCE_FA.get(det.source, det.source)), unsafe_allow_html=True)
    with right:
        st.markdown("#### 🔒 آزمون ناشناس‌سازی")
        anon_text = st.text_area("متنی با اطلاعات هویتی", value=ANON_SAMPLE, key="anon_text", height=110)
        masked, vault = svc.anonymizer.anonymize(anon_text, names_list)
        st.markdown("**آنچه به مدل زبانی می‌رسد:**")
        st.markdown(R.pre(masked), unsafe_allow_html=True)
        if len(vault):
            st.markdown(R.table(["نشانه", "مقدار اصلی (فقط محلی؛ هرگز ارسال نمی‌شود)"],
                                [[ph, orig] for ph, orig in vault.items()], ltr_cols=(0,)), unsafe_allow_html=True)
        residual = svc.anonymizer.find_residual_pii(masked, names_list)
        if residual:
            st.error(f"نگهبان خروج: هویت باقی‌مانده یافت شد ({', '.join(residual)}).")
        else:
            st.success("نگهبان خروج: هیچ هویتی در متن خروجی باقی نمانده است.")

    st.divider()
    st.markdown("#### 🛡️ آزمون نگهبان تشخیص قطعی و علائم خطر")
    guard_text = st.text_area("متن فرضی (خروجی مدل یا پیام کاربر)", value=GUARD_SAMPLE, key="guard_text", height=100)
    guarded = svc.pipeline.guard.apply(guard_text)
    g1, g2 = st.columns(2)
    g1.markdown("**پیش از نگهبان**")
    g1.markdown(R.pre(guard_text), unsafe_allow_html=True)
    g2.markdown(f"**پس از نگهبان** ({guarded.rewritten} جمله بازنویسی شد)")
    g2.markdown(R.pre(guarded.text), unsafe_allow_html=True)
    if detect_red_flags(guard_text):
        st.markdown(R.callout(crisis_message(svc.settings.crisis_emergency_number, svc.settings.crisis_social_number), "warn"),
                    unsafe_allow_html=True)

# =========================================================================== TAB 2: spelling-error analysis
with tab_err:
    st.markdown("#### ۱) ورودی تحلیل")
    mode = st.radio("شیوهٔ ورود داده", [MODE_TEXT, MODE_PAIRS], horizontal=True, key="err_mode")
    if mode == MODE_TEXT:
        st.button("📋 بارگذاری نمونهٔ آزمایشی", on_click=_fill_text_sample, key="b_sample_text")
    else:
        st.button("📋 بارگذاری نمونهٔ آزمایشی", on_click=_fill_pairs_sample, key="b_sample_pairs")

    with st.form("err_form"):
        if mode == MODE_TEXT:
            c1, c2 = st.columns(2)
            correct = c1.text_area("متن صحیح (دیکته‌شده)", key="err_correct", height=170)
            written = c2.text_area("متن نوشتهٔ کودک", key="err_written", height=170)
        else:
            pairs_text = st.text_area("جفت‌ها (هر خط: واژهٔ درست -> نوشتهٔ کودک)", key="err_pairs", height=220,
                                      placeholder="صابون -> سابون")
        submitted = st.form_submit_button("🔍 تحلیل خطا", type="primary")

    if submitted:
        notes, truncated = [], False
        if mode == MODE_TEXT:
            aligned = ui_service.align_texts(correct, written)
            samples, notes, truncated = aligned.pairs, aligned.notes, aligned.truncated
        else:
            samples = parse_pairs(pairs_text)[: ui_service.MAX_WORDS]
        if not samples:
            st.warning("نمونه‌ای برای تحلیل پیدا نشد؛ متن یا جفت‌ها را بررسی کنید.")
        else:
            st.session_state["err_result"] = {"profile": svc.analyze(samples, grade_val), "samples": samples,
                                              "notes": notes, "truncated": truncated, "grade": grade_val}

    state = st.session_state.get("err_result")
    if state:
        p = state["profile"]
        st.markdown("#### ۲) نتیجهٔ تحلیل الگوریتمی")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("واژه‌ها", p.n_words)
        m2.metric("واژه‌های نادرست", p.n_wrong_words)
        m3.metric("نرخ خطا", f"{p.error_rate:.0%}")
        m4.metric("بار وزنی خطا", f"{p.weighted_load:.2f}",
                  help="پیش‌فرض کارشناسی برای اولویت‌بندی مداخله؛ شاخص تشخیصی یا شدت بالینی نیست.")
        if state["truncated"]:
            st.warning(f"فقط {ui_service.MAX_WORDS} واژهٔ اول تحلیل شد.")
        if not p.events:
            st.success("هیچ خطایی در نمونه یافت نشد.")
        else:
            if not p.sufficient_data:
                st.warning(f"داده کافی نیست ({len(p.events)} رویداد؛ حداقل {MIN_EVENTS_FOR_HYPOTHESES}). "
                           "سامانه عمداً هیچ فرضیه‌ای مطرح نمی‌کند؛ نمونهٔ بیشتری بگیرید.")
            lcol, rcol = st.columns(2)
            with lcol:
                st.markdown("**الگوهای خطا**")
                st.markdown(R.category_table(p), unsafe_allow_html=True)
            with rcol:
                st.markdown("**خانواده‌های حروف**")
                st.markdown(R.family_table(p), unsafe_allow_html=True)
                st.markdown("**پرتکرارترین خلط‌ها**")
                st.markdown(R.confusion_chips(p), unsafe_allow_html=True)
            if p.sufficient_data:
                st.markdown("**فرضیه‌های محتاطانه (الگو، نه تشخیص)**")
                for h in p.hypotheses:
                    st.markdown(R.callout(h, "info"), unsafe_allow_html=True)
            for note in p.review_notes():
                st.markdown(R.callout(note, "warn"), unsafe_allow_html=True)
            if state["grade"] and state["grade"] <= 3:
                st.markdown(R.callout(EARLY_GRADE_CAVEAT, "warn"), unsafe_allow_html=True)
            with st.expander("🔎 جزئیات تک‌تک خطاها"):
                st.markdown(R.events_table(p), unsafe_allow_html=True)
        if state["notes"]:
            with st.expander(f"📎 یادداشت‌های تراز واژه‌ها ({len(state['notes'])})"):
                for n in state["notes"]:
                    st.markdown(f"- {n}")

        err_req = make_request("تحلیل خطای املایی", ModuleName.ERROR_ANALYSIS, {"samples": state["samples"]})
        prompt_preview(err_req)
        if st.button("✨ تولید روایت متناسب با نقش", key="narr_err", type="primary"):
            run_narrative(err_req, "narr_err_res")
        show_stored("narr_err_res")

    st.divider()
    st.markdown("#### ۳) پیشنهاد محتوای درمانی شخصی‌سازی‌شده")
    has_profile = bool(st.session_state.get("err_result"))
    group_options = list(svc.lexicon.groups) + list(svc.lexicon.patterns)
    with st.form("content_form"):
        interests = st.text_input("علایق کودک (با ویرگول جدا کنید)", key="interests",
                                  placeholder="ماینکرفت، قهرمانان مارول، انیمیشن")
        k1, k2, k3 = st.columns(3)
        ctype = k1.selectbox("نوع محتوا", list(CONTENT_TYPES), format_func=lambda c: CONTENT_LABELS.get(c, c), key="ctype")
        n_words = k2.slider("تعداد واژه‌های هدف", 3, 15, 8, key="n_words")
        use_profile = k3.checkbox("هدف‌گذاری بر پایهٔ تحلیل بالا", value=True, key="use_profile", disabled=not has_profile)
        manual = st.multiselect("یا خانواده‌ها/الگوهای دلخواه", group_options, key="manual_groups",
                                format_func=lambda g: GROUP_LABELS_FA.get(g, g))
        go_content = st.form_submit_button("🧩 ساخت پیشنهاد محتوا", type="primary")

    if go_content:
        payload = {"interests": split_list(interests), "content_type": ctype, "n_words": int(n_words)}
        if use_profile and has_profile:
            payload["samples"] = st.session_state["err_result"]["samples"]
        elif manual:
            payload["target_groups"] = manual
        c_req = make_request("ساخت محتوای درمانی شخصی‌سازی‌شده", ModuleName.CONTENT, payload)
        prep = svc.preview(c_req)
        st.session_state["content_state"] = {"req": c_req, "words": prep.ctx.state["words"], "blocks": prep.ctx.blocks}

    cs = st.session_state.get("content_state")
    if cs:
        band_labels = {b: d["label"] for b, d in svc.lexicon.grade_bands.items()}
        st.markdown("**واژه‌های هدف** (از واژگان گزینش‌شده؛ املای آن‌ها قطعی است، نه ساختهٔ مدل)")
        st.markdown(R.words_table(cs["words"], band_labels), unsafe_allow_html=True)
        for title, body in cs["blocks"]:
            if title.startswith("جفت‌های کمینه"):
                st.markdown("**جفت‌های کمینهٔ واقعی برای تمرین تمایز**")
                st.markdown(R.pre(body), unsafe_allow_html=True)
        prompt_preview(cs["req"], "🔒 پیش‌نمایش پرامپت تولید محتوا")
        if st.button("✨ تولید محتوا با مدل زبانی", key="narr_content", type="primary"):
            run_narrative(cs["req"], "narr_content_res")
        res = st.session_state.get("narr_content_res")
        if res:
            show_response(res)
            missing = verify_target_words(res.answer, cs["words"])
            if missing:
                st.markdown(R.callout("واژه‌های هدفِ جاافتاده در متن: " + "، ".join(missing), "warn"), unsafe_allow_html=True)
            else:
                st.markdown(R.callout("همهٔ واژه‌های هدف با املای دقیق در متن آمده‌اند.", "good"), unsafe_allow_html=True)

# =========================================================================== TAB 3: game lab
with tab_game:
    cat = svc.catalog
    by_id = {g.id: g for g in cat.games}
    q1, q2 = st.columns([2, 1])
    query = q1.text_input("🔎 جست‌وجوی بازی (نام یا جمله؛ فارسی/انگلیسی)", key="game_query",
                          placeholder="مثلاً: جنگا، دابل، برج هانوی، مکعب‌های کوه")
    picked = q2.selectbox("یا از فهرست انتخاب کنید", list(by_id), key="game_pick", format_func=lambda i: by_id[i].fa)
    game = cat.resolve(query) if query.strip() else None
    if query.strip() and game is None:
        st.warning("این بازی در کاتالوگ نیست؛ بازی انتخاب‌شده از فهرست نمایش داده می‌شود. "
                   "در سامانهٔ واقعی تحلیل آن «مقدماتی و نیازمند بازبینی کارشناس» برچسب می‌خورد.")
    game = game or by_id[picked]

    st.markdown(f"### {game.fa}")
    st.caption(game.en)
    st.markdown(R.game_facts(game), unsafe_allow_html=True)
    st.markdown(R.game_evidence(game), unsafe_allow_html=True)

    skills: list[str] = []
    sub_a, sub_b, sub_c = st.tabs(["🧠 کالبدشکافی عصب‌شناختی", "🛠️ هک درمانی", "🎯 تجویز بازی بر پایهٔ چالش"])

    with sub_a:
        for c in game.cautions_fa:
            st.markdown(R.callout(c, "warn"), unsafe_allow_html=True)
        st.markdown("**کارکردهای شناختی درگیر**")
        st.markdown(R.skills_bars(game, cat), unsafe_allow_html=True)
        st.markdown("**نواحی مغزی مرتبط** (اعتبار هر ناحیه = ضعیف‌ترین حلقه میان شواهد درگیری مهارت در این بازی و شواهد پیوند ناحیه با مهارت)")
        st.markdown(R.regions_table(game, cat), unsafe_allow_html=True)
        st.markdown(R.callout(cat.population_caveat(), "info"), unsafe_allow_html=True)
        with st.expander("📚 پشتوانهٔ پژوهشی (از حافظه ثبت‌شده؛ پیش از ارجاع بالینی راستی‌آزمایی شود)"):
            st.markdown(R.references_list(cat, game.evidence.get("refs", [])), unsafe_allow_html=True)

    with sub_b:
        domains = cat.meta.get("domains", {})
        chosen = st.multiselect("فیلتر بر اساس حوزهٔ یادگیری", list(domains), key="hack_domains",
                                format_func=lambda d: domains[d])
        mods = [m for m in game.modifications if not chosen or set(m["domains"]) & set(chosen)]
        if not mods:
            st.info("برای این حوزه هکی در این بازی ثبت نشده است.")
        for m in mods:
            st.markdown(R.modification_card(cat, m), unsafe_allow_html=True)
        st.markdown(R.callout(cat.meta.get("treatment_claim_policy_fa", ""), "note"), unsafe_allow_html=True)

    with sub_c:
        picked_skills = st.multiselect("مهارت‌های هدف", list(cat.skills), key="presc_skills",
                                       format_func=lambda s: cat.skills[s]["fa"])
        free = st.text_input("یا چالش را با کلمات خودتان بنویسید (با ویرگول جدا کنید)", key="presc_free",
                             placeholder="ضعف حافظه کاری شنیداری، دیسگرافیا")
        skills = list(dict.fromkeys(picked_skills + svc.resolve_skills(split_list(free))))
        if skills:
            st.markdown(R.chips(R.chip(cat.skills[s]["fa"], "primary") for s in skills), unsafe_allow_html=True)
            recs = svc.prescribe(skills, age_val)
            if recs:
                st.markdown(R.recommendation_table(recs, cat), unsafe_allow_html=True)
                st.caption("سن از نوار کناری گرفته می‌شود. شواهد یک هک فقط وقتی اعتبار می‌گیرد که مهارت اصلی آن همان مهارت هدف شما باشد.")
                for r in recs:
                    if r.modification:
                        with st.expander(f"🛠️ {r.game.fa} — {r.modification['title']}"):
                            st.markdown(R.modification_card(cat, r.modification), unsafe_allow_html=True)
            else:
                st.info("بازی مناسب سنِ وارد‌شده یافت نشد.")
        else:
            st.caption("یک یا چند مهارت را انتخاب کنید یا چالش را بنویسید. عنوان‌هایی مثل «دیسکلکولیا» فقط برای مسیریابی به مهارت‌هاست، نه برچسب تشخیصی.")

    st.divider()
    g_payload = {"game": game.names[0]}
    if skills:
        g_payload["challenges"] = skills
    g_req = make_request("تحلیل بازی و تجویز", ModuleName.GAME_LAB, g_payload)
    prompt_preview(g_req)
    if st.button("✨ تولید روایت متناسب با نقش", key="narr_game", type="primary"):
        run_narrative(g_req, "narr_game_res")
    show_stored("narr_game_res")

# =========================================================================== TAB 4: scientific search (RAG)
with tab_rag:
    st.markdown("#### 🔬 پرسش علمی با منابع راستی‌آزمایی‌شده")
    st.caption("منابع فقط از PubMed / ERIC / پایگاه گزینش‌شدهٔ محلی می‌آیند و پیش از نمایش راستی‌آزمایی می‌شوند؛ هیچ ارجاعی ساخته نمی‌شود.")
    if svc.network_note:
        st.warning(svc.network_note + " نتیجه‌ای از منابع خارجی نخواهید دید.")
    with st.form("rag_form"):
        question = st.text_area("پرسش (فارسی)", key="rag_q", height=100,
                                placeholder="مثلاً: مداخلهٔ املا برای دیسلکسی در کودکان فارسی‌زبان")
        topic = st.text_input("کلیدواژهٔ تکمیلی (اختیاری)", key="rag_topic")
        go_rag = st.form_submit_button("🔎 جست‌وجو و راستی‌آزمایی", type="primary")

    if go_rag and question.strip():
        with st.spinner("در حال جست‌وجو و راستی‌آزمایی منابع…"):
            st.session_state["rag_result"] = {"found": svc.search_evidence(question, topic, names_list),
                                              "question": question, "topic": topic}
    elif go_rag:
        st.warning("پرسش را وارد کنید.")

    rag = st.session_state.get("rag_result")
    if rag:
        found = rag["found"]
        if found.queries:
            st.markdown("**پرس‌وجوهای انگلیسیِ ساخته‌شده از واژه‌نامهٔ علمی** (فقط همین‌ها به PubMed می‌روند، نه متن فارسی)")
            st.code("\n".join(found.queries), language=None)
        else:
            st.markdown(R.callout("هیچ اصطلاح علمی شناخته‌شده‌ای در پرسش نبود؛ برای جلوگیری از جست‌وجوی نامربوط، جست‌وجو انجام نشد. "
                                  "اصطلاحاتی مثل «دیسلکسی»، «حافظه کاری»، «املا» یا «مداخله» را بنویسید.", "warn"),
                        unsafe_allow_html=True)
        r1, r2 = st.columns(2)
        r1.metric("منابع تأییدشده", len(found.verified))
        r2.metric("منابع ردشده", len(found.rejected))
        if found.verified:
            for ev in found.verified:
                st.markdown(R.evidence_card(ev, True), unsafe_allow_html=True)
        elif found.queries:
            st.markdown(R.callout("هیچ منبع تأییدشده‌ای یافت نشد. سامانه در این حالت ارجاع نمی‌سازد و پاسخ را «بدون شواهد تأییدشده» برچسب می‌زند.", "warn"),
                        unsafe_allow_html=True)
        if found.rejected:
            with st.expander(f"🚫 منابع ردشده و دلیل رد ({len(found.rejected)})"):
                for ev in found.rejected:
                    st.markdown(R.evidence_card(ev, False), unsafe_allow_html=True)

        rag_req = make_request(rag["question"], ModuleName.KNOWLEDGE, {"topic": rag["topic"]})
        if st.button("✨ تولید پاسخ با ارجاع به همین منابع", key="narr_rag", type="primary"):
            run_narrative(rag_req, "narr_rag_res")
        show_stored("narr_rag_res")

    st.divider()
    with st.expander("🧪 آزمون راستی‌آزمایی شناسه‌ها (DOI / PMID)"):
        st.caption("متنی را که ممکن است ارجاع جعلی داشته باشد بچسبانید؛ هر شناسه با Crossref و PubMed سنجیده می‌شود.")
        id_text = st.text_area("متن", key="id_check_text", height=110, placeholder="DOI: 10.1000/182  و  PMID: 12345678")
        if st.button("راستی‌آزمایی شناسه‌ها", key="b_check_ids"):
            with st.spinner("در حال بررسی…"):
                rows = svc.check_identifiers(id_text)
            if rows:
                st.markdown(R.identifier_table(rows), unsafe_allow_html=True)
            else:
                st.info("شناسه‌ای (DOI یا PMID) در متن پیدا نشد.")

st.divider()
st.caption(DISCLAIMER)
