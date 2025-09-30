# DeepGuardian — Detector de DeepFakes (imágenes y video)

Proyecto base listo para ejecutar en Windows (Python 3.10.x) o Google Colab.
Permite cargar **Meso4_DF.h5** (u otro `.h5`) y ejecutar detección por CLI o con una UI simple en Streamlit.

---

## 1) Estructura de carpetas

```
deepguardian/
├─ deepguardian/
│  ├─ requirements.txt
│  ├─ src/
│  │  ├─ detect.py              # CLI: imagen o video
│  │  ├─ detectors/
│  │  │  └─ mesonet.py          # Carga de modelo (.h5) y wrapper
│  │  └─ utils/
│  │     ├─ frames.py           # Manejo de frames de video
│  │     ├─ image.py            # Preprocesamiento de imágenes
│  │     └─ draw.py             # Utilitarios para anotar resultados
│  ├─ models/                   # Coloca aquí Meso4_DF.h5 u otros
│  │  └─ .gitkeep
│  ├─ data/
│  │  └─ samples/               # Puedes poner archivos de prueba
│  └─ ui/
│     └─ app.py                 # Streamlit UI (opcional)
└─ README.md
```

> **Importante:** si ya tienes `Meso4_DF.h5`, cópialo a `deepguardian/deepguardian/models/`.

---

## 2) Instalación (Windows 10/11)

### 2.1. Requisitos previos
- Python 3.10.x (recomendado 3.10.11)
- PowerShell/Terminal y Git (opcional)
- (Opcional) GPU con drivers actualizados. **No es obligatorio.**

### 2.2. Crear y activar entorno virtual

**PowerShell** (si tu política permite scripts):
```powershell
cd deepguardian/deepguardian
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Si ves un error de *“la ejecución de scripts está deshabilitada”*, ejecuta una sola vez:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```
Cierra y vuelve a abrir PowerShell, luego activa el entorno:
```powershell
.\.venv\Scripts\Activate.ps1
```

**Alternativa sin tocar políticas (CMD clásico):**
```bat
cd deepguardian\deepguardian
py -3.10 -m venv .venv
.\.venv\Scriptsctivate.bat
```

### 2.3. Instalar dependencias
```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

> Si `tensorflow==2.15.0` falla por CPU antigua, prueba instalar `tensorflow-cpu==2.15.0`.

---

## 3) Uso por línea de comandos (CLI)

### 3.1. Imagen
```powershell
python .\src\detect.py --input .\data\samples\mi_imagen.jpg --weights .\models\Meso4_DF.h5
```

### 3.2. Video
```powershell
python .\src\detect.py --input .\data\samples\mi_video.mp4 --weights .\models\Meso4_DF.h5 --fps 5
```
- `--fps` indica cuántos **frames por segundo** muestrear (por defecto: 2).  
- El resultado imprime la probabilidad de **FAKE** por frame y un promedio final.

**Nota:** en tu intento anterior pasaste `--fps` **sin valor**; en este CLI debes usar `--fps 5` (por ejemplo).

---

## 4) UI opcional (Streamlit)

```powershell
streamlit run .\ui\app.py
```
- Sube una imagen o video y verás la probabilidad **FAKE/REAL**.
- Debes haber colocado previamente tu `Meso4_DF.h5` en la carpeta `models/` o seleccionar otro `.h5`.

---

## 5) Google Colab (rápida demo)
1. Sube la carpeta `deepguardian/` a tu Drive o súbela como ZIP y descomprímela.
2. En Colab, asegura **Runtime → Change runtime type → GPU (opcional)**.
3. Ejecuta:
```python
%cd /content/deepguardian/deepguardian
!pip install -r requirements.txt
!python ./src/detect.py --input ./data/samples/mi_imagen.jpg --weights ./models/Meso4_DF.h5
```

---

## 6) Métricas y validación rápida
- Para imágenes: ejecuta el CLI sobre una carpeta y guarda CSV:
```powershell
python .\src\detect.py --input .\data\samples --weights .\models\Meso4_DF.h5 --save_csv resultados.csv
```
- Con un pequeño conjunto etiquetado (`real`/`fake` en el nombre), podrás calcular accuracy/precision/recall con una hoja de cálculo rápida.

---

## 7) Problemas comunes

- **PowerShell: scripts deshabilitados** → usa `Set-ExecutionPolicy RemoteSigned` o activa en **CMD** con `activate.bat`.
- **OpenCV no abre MP4** → instale/reinstale `opencv-python`, o pruebe con otro video/codec. En Windows suele funcionar con FFmpeg incluido por OpenCV.
- **TensorFlow muy lento** (solo CPU) → reduce `--fps`, baja resolución, o usa Colab/GPU.
- **Error al cargar `.h5`** → El archivo puede contener **solo pesos** o **modelo completo**. El loader intenta ambas rutas. Si falla, revisa que el `.h5` corresponda a la arquitectura esperada (Meso4).

---

## 8) Licencias y ética
Use solo materiales con permisos adecuados. No publique resultados con datos sensibles sin consentimiento.