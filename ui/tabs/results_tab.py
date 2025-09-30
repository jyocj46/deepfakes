# deepguardian/deepguardian/ui/tabs/results_tab.py
import streamlit as st
from ui.utils.session import get_recent_history

def render_results_tab():
    """Renderiza la pestaña de resultados e historial"""
    st.header("📊 Historial de Análisis")
    
    history = get_recent_history()
    
    if not history:
        st.info("No hay análisis previos. Sube un archivo para comenzar.")
    else:
        for analysis in history:
            with st.container():
                col_hist1, col_hist2, col_hist3 = st.columns([2, 1, 1])
                
                with col_hist1:
                    st.write(f"**Archivo:** {analysis['filename']}")
                    st.write(f"**Tipo:** {analysis['type'].upper()}")
                    st.write(f"**Fecha:** {analysis['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}")
                
                with col_hist2:
                    color = "red" if analysis['verdict'] == "FAKE" else "green"
                    st.markdown(f"<h3 style='color: {color};'>{analysis['verdict']}</h3>", 
                              unsafe_allow_html=True)
                
                with col_hist3:
                    st.metric("REAL", f"{analysis['real_prob']:.1f}%")
                    st.metric("FAKE", f"{analysis['fake_prob']:.1f}%")
                
                st.progress(analysis['fake_prob'] / 100)
                st.divider()