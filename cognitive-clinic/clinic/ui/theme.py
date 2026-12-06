"""RTL theme for Streamlit (injected once with st.markdown(..., unsafe_allow_html=True)).

Notes
 * Fonts are applied to specific selectors, NOT to `*`: Streamlit's icon ligatures (expander arrows etc.)
   are font-based and would turn into raw text if their font-family were overridden.
 * Colours use translucent backgrounds + `inherit` text so cards stay readable in light and dark themes.
 * `use_container_width` is deliberately not used anywhere (deprecated in recent Streamlit);
   buttons are made full-width here instead.
"""

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@400;500;700&display=swap');
:root{--cc-primary:#0f766e;--cc-accent:#4338ca;--cc-line:rgba(100,116,139,.30);--cc-card:rgba(148,163,184,.10);--cc-muted:#64748b}

html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stSidebar"], [data-testid="stHeader"]{
  direction:rtl; text-align:right}
.stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5,
.stApp li, .stApp button, .stApp input, .stApp textarea, .stApp table, .stApp td, .stApp th{
  font-family:"Vazirmatn","Vazir",Tahoma,"Segoe UI",system-ui,sans-serif}
.block-container{padding-top:1.4rem; max-width:1250px}

/* inputs: Persian by default, LTR where the value is technical */
.stTextInput input, .stTextArea textarea, .stNumberInput input{direction:rtl; text-align:right}
.st-key-llm_url input, .st-key-llm_model input, .st-key-llm_key input, .st-key-id_check_text textarea{
  direction:ltr; text-align:left}
[data-baseweb="select"] > div, [data-baseweb="tab-list"]{direction:rtl}
[data-testid="stRadio"] label, [data-testid="stCheckbox"] label{direction:rtl}
pre, code, kbd{direction:ltr; text-align:left}

/* full-width friendly buttons */
.stButton > button, .stFormSubmitButton > button{width:100%; border-radius:10px; font-weight:600}
[data-testid="stMetric"]{background:var(--cc-card); border:1px solid var(--cc-line); border-radius:12px; padding:10px 14px}
[data-baseweb="tab"]{font-weight:600}
[data-testid="stExpander"]{border-radius:12px}

/* hero */
.cc-hero{background:linear-gradient(135deg,#0f766e 0%,#4338ca 100%); color:#fff; border-radius:18px;
  padding:22px 26px; margin-bottom:14px}
.cc-hero h1{color:#fff; margin:0 0 4px 0; font-size:1.7rem; line-height:1.5}
.cc-hero p{color:#e0f2f1; margin:0; font-size:.95rem}
.cc-banner{border:1px dashed var(--cc-line); background:var(--cc-card); border-radius:12px; padding:8px 14px;
  font-size:.85rem; color:var(--cc-muted); margin-bottom:10px}

/* cards, callouts */
.cc-card{border:1px solid var(--cc-line); background:var(--cc-card); border-radius:14px; padding:12px 16px; margin:6px 0}
.cc-card.active{border:2px solid var(--cc-primary); background:rgba(15,118,110,.10)}
.cc-card h4{margin:0 0 4px 0; font-size:1.02rem}
.cc-muted{color:var(--cc-muted); font-size:.85rem}
.cc-callout{border-radius:12px; padding:10px 14px; margin:8px 0; border:1px solid var(--cc-line); line-height:1.9}
.cc-callout.info{background:rgba(67,56,202,.08); border-color:rgba(67,56,202,.35)}
.cc-callout.warn{background:rgba(192,86,33,.10); border-color:rgba(192,86,33,.45)}
.cc-callout.good{background:rgba(27,127,76,.10); border-color:rgba(27,127,76,.45)}
.cc-callout.note{background:var(--cc-card)}
.cc-pre{white-space:pre-wrap; direction:rtl; text-align:right; border:1px solid var(--cc-line); background:var(--cc-card);
  border-radius:12px; padding:12px 14px; font-size:.85rem; line-height:1.9; max-height:340px; overflow:auto}

/* badges and chips */
.cc-badge{display:inline-block; color:#fff; border-radius:999px; padding:1px 10px; font-size:.78rem; font-weight:600; margin:0 2px}
.lv-strong{background:#1b7f4c}.lv-moderate{background:#b7791f}.lv-limited{background:#c05621}.lv-na{background:#6b7280}
.cc-chip{display:inline-block; border:1px solid var(--cc-line); background:var(--cc-card); border-radius:999px;
  padding:2px 12px; font-size:.82rem; margin:3px 3px}
.cc-chip.primary{border-color:var(--cc-primary); color:var(--cc-primary); font-weight:600}
.cc-chip.warn{border-color:#c05621; color:#c05621}
.cc-step{display:inline-block; background:rgba(67,56,202,.10); border:1px solid rgba(67,56,202,.35);
  border-radius:10px; padding:2px 10px; font-size:.82rem; margin:2px 0}
.cc-arrow{color:var(--cc-muted); margin:0 4px}

/* tables and bars */
.cc-scroll{overflow-x:auto}
.cc-table{width:100%; border-collapse:collapse; font-size:.88rem; direction:rtl}
.cc-table th{background:var(--cc-card); text-align:right; padding:8px 10px; border-bottom:2px solid var(--cc-line)}
.cc-table td{padding:8px 10px; border-bottom:1px solid var(--cc-line); vertical-align:top}
.cc-table td.ltr, .cc-table th.ltr{direction:ltr; text-align:left}
.cc-bar{background:rgba(148,163,184,.25); border-radius:999px; height:9px; width:100%; min-width:70px; overflow:hidden}
.cc-bar > span{display:block; height:100%; background:linear-gradient(90deg,#4338ca,#0f766e); border-radius:999px; float:right}
.cc-facts{display:flex; flex-wrap:wrap; gap:8px; margin:6px 0}
.cc-fact{border:1px solid var(--cc-line); background:var(--cc-card); border-radius:10px; padding:4px 12px; font-size:.84rem}
.cc-fact b{color:var(--cc-primary)}
.cc-link a{color:var(--cc-accent); text-decoration:none; font-weight:600}
"""
