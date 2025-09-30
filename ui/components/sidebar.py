# deepguardian/deepguardian/ui/components/sidebar.py
import streamlit as st

def render_sidebar():
    """Renderiza la barra lateral de configuración"""
    
    # Importar aquí para evitar dependencias circulares
    from ui.utils.model_loader import list_available_models, get_model_path
    
    with st.sidebar:
        st.header("⚙️ Configuración")
        
        # Selector de modelo
        available_models = list_available_models()
        if not available_models:
            st.error("No se encontraron modelos .h5 en la carpeta 'models'")
            return None
        
        model_choice = st.selectbox(
            "Seleccionar modelo", 
            available_models, 
            help="Elige el modelo de detección de deepfakes"
        )
        model_path = get_model_path(model_choice)
        
        # Configuración avanzada
        with st.expander("Configuración avanzada"):
            input_size = st.slider(
                "Tamaño de entrada (px)", 
                min_value=64, 
                max_value=512, 
                value=256, 
                step=32,
                help="Tamaño al que se redimensionarán las imágenes para el análisis"
            )
            
            modo = st.selectbox(
                "Modo de detección", 
                ["auto", "face", "general"], 
                index=0,
                help="auto: detección automática, face: solo rostros, general: imagen completa"
            )
            
            conf_th = st.slider(
                "Umbral de confianza de rostro", 
                0.5, 0.99, 0.85, 0.01,
                help="Confianza mínima para detectar rostros en modo auto/face"
            )
        
        return model_path, input_size, modo, conf_th