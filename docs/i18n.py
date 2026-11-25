"""Language choice for the app: English (default) or Korean.

The choice lives in st.session_state["lang"] ("en" or "ko"); a ?lang=ko query
parameter starts the page in Korean, so links and the Appendix window keep it.
"""

import streamlit as st

LANGS = {"en": "English", "ko": "한국어"}


def init_lang():
    """Set the session's language from ?lang= on its first run."""
    if "lang" not in st.session_state:
        st.session_state["lang"] = "ko" if st.query_params.get("lang") == "ko" else "en"


def lang() -> str:
    return st.session_state.get("lang", "en")


def L(en: str, ko: str) -> str:
    """The English or Korean version of a piece of text, for the current language."""
    return ko if lang() == "ko" else en
