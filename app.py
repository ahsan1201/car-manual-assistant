"""The web app. Run with: .venv\\Scripts\\streamlit run app.py"""

import streamlit as st

st.set_page_config(page_title="Car manual assistant", page_icon="🚗")
st.navigation(
    [
        st.Page("views/chat.py", title="Ask the manual", icon="💬", default=True),
        st.Page("views/tips.py", title="Daily tip", icon="💡"),
    ]
).run()
