# deepguardian/deepguardian/ui/app.py
import os, sys, tempfile
import numpy as np
import streamlit as st
import time
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

st.set_page_config(page_title="DeepGuardian", layout="wide", page_icon="")

# --- Ensamble ---
def predict_ensemble(x_batch):
    """
    Promedia la salida de todos los detectores cargados en st.session_state.detectors
    x_batch: np.array shape (N, H, W, 3)
    """
    if "detectors" not in st.session_state or not st.session_state.detectors:
        raise RuntimeError("No hay detectores cargados en st.session_state.detectors")
    
    ps = []
    for det in st.session_state.detectors:
        ps.append(det.predict_batch(x_batch))
    return float(np.mean(np.stack(ps, axis=0)))

# --- Rutas/paths ---
CUR_DIR = os.path.dirname(__file__)
BASE_DIR = os.path.abspath(os.path.join(CUR_DIR, ".."))
SRC_DIR  = os.path.join(BASE_DIR, "src")
MODELS_DIR = os.path.join(BASE_DIR, "models")

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from detectors.mesonet import DeepfakeModel
from utils.image import load_and_preprocess_image
from utils.frames import sample_video_frames

# --- Configuración inicial ---
def initialize_session_state():
    if "analysis_history" not in st.session_state:  
        st.session_state.analysis_history = []
    if "model_loaded" not in st.session_state:
        st.session_state.model_loaded = False
    if "current_file" not in st.session_state:
        st.session_state.current_file = None

initialize_session_state()

# --- Helper: listar modelos ---
def list_h5_models():
    if not os.path.isdir(MODELS_DIR):
        return []
    return [f for f in os.listdir(MODELS_DIR) if f.lower().endswith(".h5")]

# --- Sidebar (modelos y parámetros) ---
with st.sidebar:
    st.header("⚙️ Configuración")

    available_models = [f for f in os.listdir(MODELS_DIR) if f.lower().endswith(".h5")]
    if not available_models:
        st.error("No se encontraron modelos .h5 en la carpeta 'models'")
        st.stop()

    model_choices = st.multiselect(
        "Seleccionar modelo(s) (ensamble)",
        available_models,
        default=[available_models[0]],
        help="Elige 1 o varios; se promedia la probabilidad."
    )

    with st.expander("Configuración avanzada"):
        input_size = st.slider("Tamaño de entrada (px)", 64, 512, 256, 32)
        modo = st.selectbox("Modo de detección", ["auto", "face", "general"], index=0)
        conf_th = st.slider("Umbral de confianza de rostro", 0.5, 0.99, 0.85, 0.01)

# --- Cargar modelos seleccionados (lista) ---
        def load_model(model_path, input_size):
            try:
                with st.spinner(f"Cargando {os.path.basename(model_path)}..."):
                    return DeepfakeModel(model_path, input_size=(input_size, input_size))
            except Exception as e:
                st.error(f"❌ Error al cargar {os.path.basename(model_path)}: {e}")
                return None

        if ("detectors" not in st.session_state
            or st.session_state.get("loaded_models") != model_choices
            or st.session_state.get("loaded_input_size") != input_size):
            st.session_state.detectors = []
            for mc in model_choices:
                mp = os.path.join(MODELS_DIR, mc)
                det = load_model(mp, input_size)
                if det:
                    st.session_state.detectors.append(det)
            st.session_state.loaded_models = model_choices
            st.session_state.loaded_input_size = input_size

        st.session_state.model_loaded = bool(st.session_state.get("detectors"))
        if st.session_state.model_loaded:
            st.sidebar.success(f"✅ Modelos cargados: {len(st.session_state.detectors)}")
        else:
            st.sidebar.error("No se pudo cargar ningún modelo.")


    # --- Header principal ---
    st.markdown("""
    # DeepGuardian
    ### Detector de DeepFakes Avanzado
    """)

# --- Pestañas para diferentes funcionalidades ---
tab1, tab2, tab3 = st.tabs(["📷 Análisis de Archivos", "📊 Resultados", "ℹ️ Información"])

with tab1:
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Subir Archivo")
        mode = st.radio(
            "Tipo de archivo",
            ["Imagen", "Video"],
            horizontal=True,
            help="Selecciona el tipo de archivo a analizar"
        )
        
        if mode == "Imagen":
            uploaded_file = st.file_uploader(
                "Sube una imagen",
                type=["jpg", "jpeg", "png", "bmp", "tiff", "webp"],
                help="Formatos soportados: JPG, PNG, BMP, TIFF, WEBP"
            )
        else:
            uploaded_file = st.file_uploader(
                "Sube un video", 
                type=["mp4", "avi", "mov", "mkv", "webm"],
                help="Formatos soportados: MP4, AVI, MOV, MKV, WEBM"
            )
            if uploaded_file:
                fps = st.slider(
                    "Frames por segundo a analizar",
                    1, 10, 2,
                    help="Cantidad de frames por segundo que se analizarán del video"
                )
        
        # Botón de análisis
        analyze_btn = st.button(
            "🚀 Analizar Archivo", 
            type="primary", 
            disabled=not uploaded_file or not st.session_state.model_loaded,
            use_container_width=True
        )

    with col2:
        st.subheader(" Previsualización")
        if uploaded_file:
            # Mostrar previsualización
            if mode == "Imagen":
                with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                    tmp.write(uploaded_file.getbuffer())
                    tmp.flush()
                    try:
                        x = load_and_preprocess_image(tmp.name, target_size=(input_size, input_size), mode=modo, face_conf_th=conf_th)
                        st.image((x*255).astype("uint8"), caption="Imagen procesada", use_column_width=True)
                    except Exception as e:
                        st.error(f"Error al procesar imagen: {e}")
            else:
                st.video(uploaded_file)
                st.caption(f"Video cargado: {uploaded_file.name}")

    # --- Procesamiento y resultados ---
    if analyze_btn and uploaded_file and st.session_state.model_loaded:
        st.divider()
        st.subheader("📈 Resultados del Análisis")
        
        with st.spinner("Analizando..."):
            progress_bar = st.progress(0)
            
            if mode == "Imagen":
                progress_bar.progress(30)
                time.sleep(0.5)  # Simular progreso
                
                with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                    tmp.write(uploaded_file.getbuffer())
                    tmp.flush()
                    x = load_and_preprocess_image(tmp.name, target_size=(input_size, input_size), mode=modo, face_conf_th=conf_th)
                
                progress_bar.progress(70)
                time.sleep(0.3)
                
                # Predicción
                prob = predict_ensemble(np.expand_dims(x, 0))
                real_prob = (1 - prob) * 100
                fake_prob = prob * 100
                
                progress_bar.progress(100)
                
                # Mostrar resultados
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
                    # Métricas
                    st.metric("Probabilidad REAL", f"{real_prob:.2f}%")
                    st.metric("Probabilidad FAKE", f"{fake_prob:.2f}%")
                    
                    # Veredicto
                    if fake_prob > 70:
                        st.error("🚨 POSIBLE DEEPFAKE DETECTADO")
                    elif fake_prob > 40:
                        st.warning("⚠️ INDICIOS DE DEEPFAKE")
                    else:
                        st.success("✅ CONTENIDO PROBABLEMENTE REAL")
                
                # Guardar en historial
                st.session_state.analysis_history.append({
                    "timestamp": datetime.now(),
                    "filename": uploaded_file.name,
                    "type": "image",
                    "real_prob": real_prob,
                    "fake_prob": fake_prob,
                    "verdict": "FAKE" if fake_prob > 50 else "REAL"
                })
                
            else:  # Modo video
                progress_bar.progress(0.2)

                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmpv:
                    tmpv.write(uploaded_file.getbuffer())
                    tmpv.flush()

                    probs = []
                    frames_processed = 0

                    # En vez de calcular total exacto, hacemos conteo incremental
                    for frame_idx, frame in sample_video_frames(tmpv.name, fps=fps, target_size=(input_size, input_size)):
                        p = predict_ensemble(np.expand_dims(frame, 0))
                        probs.append(p)
                        frames_processed += 1

                        # Mostrar cada N frames en la UI
                        if frames_processed % 5 == 0:
                            st.caption(f"Procesados {frames_processed} frames...")

                        # Actualizar barra (0.2 → 0.9 en función de frames vistos hasta ahora)
                        progress = min(0.2 + (frames_processed / (frames_processed + 1)) * 0.7, 0.9)
                        progress_bar.progress(progress)

                if probs:
                    probs_arr = np.array(probs)
                    k = max(1, int(len(probs_arr) * 0.3))  # top 30%
                    topk_mean = float(np.mean(np.sort(probs_arr)[-k:]))
                    mean_p = topk_mean
                    real_prob = (1 - mean_p) * 100
                    fake_prob = mean_p * 100

                    progress_bar.progress(1.0)

                    # Mostrar resultados
                    col_vid1, col_vid2 = st.columns(2)

                    with col_vid1:
                        fig_line = px.line(
                            y=probs,
                            title="Evolución de probabilidades FAKE por frame",
                            labels={'y': 'Probabilidad FAKE', 'x': 'Frame'},
                            color_discrete_sequence=['#ff4b4b']
                        )
                        fig_line.add_hline(y=0.5, line_dash="dash", line_color="green", annotation_text="Umbral 50%")
                        st.plotly_chart(fig_line, use_container_width=True)

                    with col_vid2:
                        st.metric("Promedio REAL", f"{real_prob:.2f}%")
                        st.metric("Promedio FAKE", f"{fake_prob:.2f}%")
                        st.metric("Frames analizados", len(probs))

                        if fake_prob > 70:
                            st.error("🚨 VIDEO POSIBLEMENTE MANIPULADO")
                        elif fake_prob > 40:
                            st.warning("⚠️ INDICIOS DE MANIPULACIÓN")
                        else:
                            st.success("✅ VIDEO PROBABLEMENTE AUTÉNTICO")

                    # Guardar en historial
                    st.session_state.analysis_history.append({
                        "timestamp": datetime.now(),
                        "filename": uploaded_file.name,
                        "type": "video",
                        "real_prob": real_prob,
                        "fake_prob": fake_prob,
                        "frames_analyzed": len(probs),
                        "verdict": "FAKE" if fake_prob > 50 else "REAL"
                    })
                else:
                    st.error("No se pudieron procesar frames del video")

with tab2:
    st.subheader("📊 Historial de Análisis")
    
    if not st.session_state.analysis_history:
        st.info("No hay análisis previos. Sube un archivo para comenzar.")
    else:
        # Mostrar historial en orden inverso (más reciente primero)
        for i, analysis in enumerate(reversed(st.session_state.analysis_history[-5:])):  # Últimos 5 análisis
            with st.container():
                col_hist1, col_hist2, col_hist3 = st.columns([2, 1, 1])
                
                with col_hist1:
                    st.write(f"**Archivo:** {analysis['filename']}")
                    st.write(f"**Tipo:** {analysis['type'].upper()}")
                    st.write(f"**Fecha:** {analysis['timestamp'].strftime('%Y-%m-%d %H:%M:%S')}")
                
                with col_hist2:
                    color = "red" if analysis['verdict'] == "FAKE" else "green"
                    st.markdown(f"<h3 style='color: {color};'>{analysis['verdict']}</h3>", unsafe_allow_html=True)
                
                with col_hist3:
                    st.metric("REAL", f"{analysis['real_prob']:.1f}%")
                    st.metric("FAKE", f"{analysis['fake_prob']:.1f}%")
                
                st.progress(analysis['fake_prob'] / 100)
                st.divider()

with tab3:
    col_info1, col_info2 = st.columns(2)
    
    with col_info1:
        st.subheader("ℹ️ Cómo funciona")
        st.markdown("""
        **DeepGuardian** utiliza redes neuronales profundas para detectar contenido manipulado:
        
        - **Modelo MesoNet**: Especializado en detectar artefactos de deepfakes
        - **Análisis multi-frame**: Para videos, analiza múltiples frames
        - **Detección facial**: Enfocado en rostros humanos
        - **Probabilidades**: Resultados cuantitativos y visualizaciones
        
        **Modos de análisis:**
        - `auto`: Detección automática de rostros
        - `face`: Enfocado únicamente en rostros
        - `general`: Análisis de imagen completa
        """)
    
    with col_info2:
        st.subheader("📝 Instrucciones")
        st.markdown("""
        1. **Selecciona modelo**: Elige el modelo .h5 en el sidebar
        2. **Configura parámetros**: Ajusta tamaño y modo de análisis
        3. **Sube archivo**: Imagen o video para analizar
        4. **Visualiza**: Revisa la previsualización
        5. **Analiza**: Obtén resultados detallados
        
        **Recomendaciones:**
        - Usa imágenes/videos de buena calidad
        - Para videos, ajusta los FPS según necesidad
        - Umbral de confianza recomendado: 0.85
        """)
        
        st.subheader("Cargar Modelo Personalizado")
        with st.expander("Subir archivo .h5 manualmente"):
            weights_file = st.file_uploader("Subir archivo .h5", type=["h5"], key="h5_uploader")
            if weights_file:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".h5") as tmpw:
                    tmpw.write(weights_file.getbuffer())
                    tmpw.flush()
                    try:
                        st.session_state.detector = DeepfakeModel(tmpw.name, input_size=(input_size, input_size))
                        st.session_state.loaded_model_path = tmpw.name
                        st.success("✅ Modelo personalizado cargado exitosamente!")
                    except Exception as e:
                        st.error(f"❌ Error al cargar modelo: {e}")

# --- Footer ---
st.divider()
st.caption("DeepGuardian - Sistema de detección de deepfakes | Desarrollado con Streamlit")