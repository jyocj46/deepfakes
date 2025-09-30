# deepguardian/deepguardian/ui/tabs/info_tab.py
import streamlit as st
import tempfile

def render_info_tab():
    """Renderiza la pestaña de información y configuración avanzada"""
    st.header("ℹ️ Información y Configuración")
    
    col_info1, col_info2 = st.columns(2)
    
    with col_info1:
        st.subheader("ℹ️ Cómo funciona")
        st.markdown("""
        **DeepGuardian** utiliza redes neuronales profundas para detectar contenido manipulado:
        
        - 🧠 **Modelo MesoNet**: Especializado en detectar artefactos de deepfakes
        - 🔍 **Análisis multi-frame**: Para videos, analiza múltiples frames
        - 👁 **Detección facial**: Enfocado en rostros humanos
        - 📊 **Probabilidades**: Resultados cuantitativos y visualizaciones
        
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
    
    # Carga manual de modelos
    st.subheader("🛠️ Cargar Modelo Personalizado")
    with st.expander("Subir archivo .h5 manualmente"):
        weights_file = st.file_uploader("Subir archivo .h5", type=["h5"], key="h5_uploader")
        if weights_file:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".h5") as tmpw:
                tmpw.write(weights_file.getbuffer())
                tmpw.flush()
                try:
                    from ui.utils.model_loader import load_model
                    # Usar el input_size actual del session state o un valor por defecto
                    input_size = st.session_state.get("loaded_input_size", 256)
                    detector, success = load_model(tmpw.name, input_size)
                    if success:
                        st.session_state.detector = detector
                        st.session_state.loaded_model_path = tmpw.name
                        st.success("✅ Modelo personalizado cargado exitosamente!")
                except Exception as e:
                    st.error(f"❌ Error al cargar modelo: {e}")