# deepguardian/deepguardian/ui/tabs/analysis_tab.py
import streamlit as st
import tempfile
import numpy as np
import time

def render_analysis_tab(detector, input_size, modo, conf_th):
    """Renderiza la pestaña de análisis principal"""
    
    # Importar aquí para evitar dependencias circulares
    from ui.components.file_upload import render_file_upload
    from ui.components.results import display_image_results, display_video_results
    from ui.utils.session import add_to_history
    
    st.header("📷 Análisis de Archivos")
    
    # Selección de modo
    mode = st.radio(
        "Tipo de archivo",
        ["Imagen", "Video"],
        horizontal=True,
        help="Selecciona el tipo de archivo a analizar"
    )
    
    # Componente de subida de archivos
    uploaded_file, fps, analyze_btn, preview_data = render_file_upload(
        mode, input_size, modo, conf_th
    )
    
    # Procesamiento cuando se presiona el botón
    if analyze_btn and uploaded_file and detector:
        st.divider()
        st.subheader("📈 Resultados del Análisis")
        
        with st.spinner("Analizando..."):
            progress_bar = st.progress(0)
            
            if mode == "Imagen":
                progress_bar.progress(30)
                time.sleep(0.5)
                
                # Predicción para imagen
                prob = float(detector.predict_batch(np.expand_dims(preview_data, 0))[0])
                progress_bar.progress(100)
                
                # Mostrar resultados
                history_data = display_image_results(prob, uploaded_file.name)
                add_to_history(history_data)
                
            else:  # Modo video
                progress_bar.progress(20)
                
                # Importar aquí para evitar problemas de importación circular
                try:
                    from utils.frames import sample_video_frames
                    
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmpv:
                        tmpv.write(uploaded_file.getbuffer())
                        tmpv.flush()
                        
                        probs = []
                        frames_processed = 0
                        frames = list(sample_video_frames(tmpv.name, fps=fps, 
                                                        target_size=(input_size, input_size)))
                        total_frames = len(frames)
                        
                        for frame_idx, frame in frames:
                            p = float(detector.predict_batch(np.expand_dims(frame, 0))[0])
                            probs.append(p)
                            frames_processed += 1
                            progress_bar.progress(20 + (frames_processed / total_frames) * 70)
                    
                    if probs:
                        progress_bar.progress(100)
                        history_data = display_video_results(probs, uploaded_file.name, len(probs))
                        add_to_history(history_data)
                    else:
                        st.error("No se pudieron procesar frames del video")
                except ImportError as e:
                    st.error(f"Error importando módulos: {e}")