# deepguardian/deepguardian/ui/utils/model_loader.py
import os
import sys
import streamlit as st

def setup_paths():
    """Configura las rutas del proyecto"""
    # Navegar desde ui/utils a deepguardian/deepguardian
    current_dir = os.path.dirname(__file__)  # ui/utils
    ui_dir = os.path.dirname(current_dir)    # ui
    base_dir = os.path.dirname(ui_dir)       # deepguardian/deepguardian
    parent_dir = os.path.dirname(base_dir)   # deepguardian
    
    SRC_DIR = os.path.join(parent_dir, "src")
    MODELS_DIR = os.path.join(parent_dir, "models")
    
    # Añadir a sys.path si no está
    if SRC_DIR not in sys.path:
        sys.path.insert(0, SRC_DIR)
    
    return parent_dir, SRC_DIR, MODELS_DIR

# Configurar paths al importar el módulo
BASE_DIR, SRC_DIR, MODELS_DIR = setup_paths()

def list_available_models():
    """Lista todos los modelos .h5 disponibles"""
    if not os.path.isdir(MODELS_DIR):
        st.warning(f"📁 Directorio de modelos no encontrado: {MODELS_DIR}")
        return []
    models = [f for f in os.listdir(MODELS_DIR) if f.lower().endswith(".h5")]
    if not models:
        st.warning("🔍 No se encontraron archivos .h5 en la carpeta 'models'")
    return models

def load_model(model_path, input_size):
    """Carga un modelo con manejo de errores"""
    try:
        from detectors.mesonet import DeepfakeModel
        with st.spinner("Cargando modelo..."):
            detector = DeepfakeModel(model_path, input_size=(input_size, input_size))
            return detector, True
    except Exception as e:
        st.error(f"❌ Error al cargar el modelo: {e}")
        return None, False

def get_model_path(model_choice):
    """Obtiene la ruta completa del modelo"""
    return os.path.join(MODELS_DIR, model_choice)