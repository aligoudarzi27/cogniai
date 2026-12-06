"""A minimal recording stand-in for `streamlit`, enough to execute app.py top-to-bottom in tests.

It can catch Python-level bugs (NameError, wrong keys, bad data shapes, unescaped HTML, exceptions in callbacks).
It can NOT validate real Streamlit API behaviour or rendering - that still needs a manual run.
Unknown attributes raise AttributeError on purpose, so any new st.* call in app.py forces the stub to be extended.
"""
from __future__ import annotations

import runpy
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class _State(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as exc:
            raise AttributeError(k) from exc

    def __setattr__(self, k, v):
        self[k] = v


class _Ctx:
    def __init__(self, st):
        self._st = st

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __getattr__(self, name):
        return getattr(self._st, name)


class FakeStreamlit(types.ModuleType):
    def __init__(self, inputs=None, clicks=()):
        super().__init__("streamlit")
        self.inputs, self.clicks = dict(inputs or {}), set(clicks)
        self.session_state = _State()
        self.calls: list[tuple[str, str]] = []
        self.sidebar = _Ctx(self)

    # ---- recording helpers
    def _rec(self, kind, text=""):
        self.calls.append((kind, str(text)))

    def texts(self, kind):
        return [t for k, t in self.calls if k == kind]

    def _val(self, key, default):
        if key is not None and key in self.session_state:
            return self.session_state[key]
        v = self.inputs.get(key, default)
        if key is not None:
            self.session_state[key] = v
        return v

    # ---- display
    def set_page_config(self, **kw): self._rec("page_config")
    def markdown(self, body, unsafe_allow_html=False, **kw): self._rec("markdown", body)
    def caption(self, body, **kw): self._rec("caption", body)
    def info(self, body, **kw): self._rec("info", body)
    def success(self, body, **kw): self._rec("success", body)
    def warning(self, body, **kw): self._rec("warning", body)
    def error(self, body, **kw): self._rec("error", body)
    def code(self, body, language=None, **kw): self._rec("code", body)
    def divider(self): self._rec("divider")
    def metric(self, label, value, delta=None, help=None, **kw): self._rec("metric", f"{label}={value}")

    # ---- layout
    def columns(self, spec, **kw): return [_Ctx(self) for _ in range(spec if isinstance(spec, int) else len(spec))]
    def tabs(self, labels): return [_Ctx(self) for _ in labels]
    def expander(self, label, expanded=False): self._rec("expander", label); return _Ctx(self)
    def spinner(self, text=""): return _Ctx(self)
    def form(self, key, **kw): return _Ctx(self)

    # ---- inputs (format_func is exercised for every option to catch KeyErrors)
    def text_input(self, label, value="", key=None, **kw): return self._val(key, value)
    def text_area(self, label, value="", key=None, **kw): return self._val(key, value)
    def number_input(self, label, min_value=None, max_value=None, value=0, step=None, key=None, **kw): return self._val(key, value)
    def slider(self, label, min_value, max_value, value, key=None, **kw): return self._val(key, value)
    def checkbox(self, label, value=False, key=None, **kw): return self._val(key, value)

    def selectbox(self, label, options, index=0, key=None, format_func=str, **kw):
        opts = list(options)
        [format_func(o) for o in opts]
        return self._val(key, opts[index])

    def radio(self, label, options, index=0, key=None, format_func=str, horizontal=False, **kw):
        opts = list(options)
        [format_func(o) for o in opts]
        return self._val(key, opts[index])

    def multiselect(self, label, options, default=None, key=None, format_func=str, **kw):
        [format_func(o) for o in list(options)]
        return self._val(key, list(default or []))

    def button(self, label, key=None, on_click=None, type=None, **kw):
        clicked = (key in self.clicks) or (label in self.clicks)
        if clicked and on_click:
            on_click()
        return clicked

    def form_submit_button(self, label, type=None, **kw): return label in self.clicks

    # ---- misc
    def cache_resource(self, *a, **kw):
        return a[0] if a and callable(a[0]) else (lambda f: f)


def run_app(inputs=None, clicks=(), service_factory=None) -> FakeStreamlit:
    from clinic.ui import service as ui_service
    fake = FakeStreamlit(inputs, clicks)
    saved_mod, saved_factory = sys.modules.get("streamlit"), ui_service.make_service
    sys.modules["streamlit"] = fake
    if service_factory:
        ui_service.make_service = service_factory
    try:
        runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
    finally:
        ui_service.make_service = saved_factory
        if saved_mod is None:
            sys.modules.pop("streamlit", None)
        else:
            sys.modules["streamlit"] = saved_mod
    return fake
