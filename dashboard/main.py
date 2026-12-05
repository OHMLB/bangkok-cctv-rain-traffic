"""Bangkok CCTV: rain x traffic dashboard.

    streamlit run dashboard/main.py

Two pages: page_day.py (one day, map + selected camera) and page_week.py (rain effect over the week).
Camera images are read from data/images/cctv_images/<camera_id>/ (same place as src/cctv/config.py);
set CCTV_IMAGES to use another folder. The week page reads rain_effect.json (python dashboard/build_rain_effect.py).
"""
import streamlit as st

from common import style

st.set_page_config(page_title="ฝน × รถ กรุงเทพฯ", page_icon=":material/rainy:", layout="wide")
style()
st.navigation([st.Page("page_day.py", title="สถานการณ์รายวัน", default=True),
               st.Page("page_week.py", title="ฝนกับรถทั้งสัปดาห์", url_path="week")], position="hidden").run()
