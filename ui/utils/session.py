# deepguardian/deepguardian/ui/utils/session.py
import streamlit as st

def initialize_session_state():
    """Inicializa todas las variables del session state"""
    if "analysis_history" not in st.session_state:
        st.session_state.analysis_history = []
    if "model_loaded" not in st.session_state:
        st.session_state.model_loaded = False
    if "current_file" not in st.session_state:
        st.session_state.current_file = None
    if "detector" not in st.session_state:
        st.session_state.detector = None
    if "loaded_model_path" not in st.session_state:
        st.session_state.loaded_model_path = None
    if "loaded_input_size" not in st.session_state:
        st.session_state.loaded_input_size = None

def add_to_history(analysis_data):
    """Añade un análisis al historial"""
    st.session_state.analysis_history.append(analysis_data)
    
def get_recent_history(limit=5):
    """Obtiene el historial reciente"""
    if not st.session_state.analysis_history:
        return []
    return list(reversed(st.session_state.analysis_history[-limit:]))