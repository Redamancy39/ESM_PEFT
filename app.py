import streamlit as st
from home_page import show_home
from prediction_page import show_predictor

# 配置页面设置
st.set_page_config(
    page_title="AMP Predictor Pro",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="auto"
)

# 初始化会话状态
if 'show_predictor' not in st.session_state:
    st.session_state.show_predictor = False

# 页面路由控制
if st.session_state.show_predictor:
    show_predictor()
else:
    show_home()