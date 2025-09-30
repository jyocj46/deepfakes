# deepguardian/deepguardian/ui/components/results.py
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

def display_image_results(prob, filename):
    """Muestra resultados para imágenes"""
    real_prob = (1 - prob) * 100
    fake_prob = prob * 100
    
    col_res1, col_res2 = st.columns(2)
    
    with col_res1:
        # Gráfico de donut
        fig = go.Figure(data=[go.Pie(
            labels=['REAL', 'FAKE'],
            values=[real_prob, fake_prob],
            hole=.6,
            marker_colors=['#00cc96', '#ef553b']
        )])
        fig.update_layout(
            title_text="Resultado del Análisis",
            showlegend=True,
            height=300
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col_res2:
        st.metric("Probabilidad REAL", f"{real_prob:.2f}%")
        st.metric("Probabilidad FAKE", f"{fake_prob:.2f}%")
        
        # Veredicto
        if fake_prob > 70:
            st.error("🚨 POSIBLE DEEPFAKE DETECTADO")
        elif fake_prob > 40:
            st.warning("⚠️ INDICIOS DE DEEPFAKE")
        else:
            st.success("✅ CONTENIDO PROBABLEMENTE REAL")
    
    # Datos para el historial
    return {
        "timestamp": datetime.now(),
        "filename": filename,
        "type": "image",
        "real_prob": real_prob,
        "fake_prob": fake_prob,
        "verdict": "FAKE" if fake_prob > 50 else "REAL"
    }

def display_video_results(probs, filename, frames_analyzed):
    """Muestra resultados para videos"""
    mean_p = float(sum(probs) / len(probs))
    real_prob = (1 - mean_p) * 100
    fake_prob = mean_p * 100
    
    col_vid1, col_vid2 = st.columns(2)
    
    with col_vid1:
        # Evolución temporal
        fig_line = px.line(
            y=probs, 
            title="Evolución de probabilidades FAKE por frame",
            labels={'y': 'Probabilidad FAKE', 'x': 'Frame'},
            color_discrete_sequence=['#ff4b4b']
        )
        fig_line.add_hline(y=0.5, line_dash="dash", line_color="green", 
                         annotation_text="Umbral 50%")
        st.plotly_chart(fig_line, use_container_width=True)
    
    with col_vid2:
        st.metric("Promedio REAL", f"{real_prob:.2f}%")
        st.metric("Promedio FAKE", f"{fake_prob:.2f}%")
        st.metric("Frames analizados", frames_analyzed)
        
        if fake_prob > 70:
            st.error("🚨 VIDEO POSIBLEMENTE MANIPULADO")
        elif fake_prob > 40:
            st.warning("⚠️ INDICIOS DE MANIPULACIÓN")
        else:
            st.success("✅ VIDEO PROBABLEMENTE AUTÉNTICO")
    
    # Datos para el historial
    return {
        "timestamp": datetime.now(),
        "filename": filename,
        "type": "video",
        "real_prob": real_prob,
        "fake_prob": fake_prob,
        "frames_analyzed": frames_analyzed,
        "verdict": "FAKE" if fake_prob > 50 else "REAL"
    }