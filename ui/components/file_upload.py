# deepguardian/deepguardian/ui/components/file_upload.py
import streamlit as st
import tempfile

def render_file_upload(mode, input_size, modo, conf_th):
    """Renderiza el componente de subida de archivos"""
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📤 Subir Archivo")
        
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
        
        fps = None
        if mode == "Video" and uploaded_file:
            fps = st.slider(
                "Frames por segundo a analizar",
                1, 10, 2,
                help="Cantidad de frames por segundo que se analizarán del video"
            )
        
        analyze_btn = st.button(
            "🚀 Analizar Archivo", 
            type="primary", 
            disabled=not uploaded_file,
            use_container_width=True
        )

    with col2:
        st.subheader("👁️ Previsualización")
        preview_data = None
        
        if uploaded_file:
            if mode == "Imagen":
                # Importar aquí para evitar problemas de importación circular
                try:
                    from utils.image import load_and_preprocess_image
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                        tmp.write(uploaded_file.getbuffer())
                        tmp.flush()
                        try:
                            preview_data = load_and_preprocess_image(
                                tmp.name, 
                                target_size=(input_size, input_size), 
                                mode=modo, 
                                face_conf_th=conf_th
                            )
                            st.image((preview_data*255).astype("uint8"), 
                                   caption="Imagen procesada", 
                                   use_column_width=True)
                        except Exception as e:
                            st.error(f"Error al procesar imagen: {e}")
                except ImportError as e:
                    st.error(f"Error importando módulos: {e}")
            else:
                st.video(uploaded_file)
                st.caption(f"Video cargado: {uploaded_file.name}")
    
    return uploaded_file, fps, analyze_btn, preview_data