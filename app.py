"""
Lif IA — Backend Flask
Carga agriscan_mobilenetv2.h5 (entrenado con PlantVillage, 38 clases)
Endpoint: POST /predict  →  imagen + nivel_danio (0-100)
"""

import os, io, json
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from PIL import Image
import tensorflow as tf

app = Flask(__name__)

# ─── Cargar modelo ────────────────────────────────────────────────────
MODEL_PATH   = os.path.join("model", "agriscan_mobilenetv2.h5")
CLASSES_PATH = os.path.join("model", "class_names.json")

print("Cargando modelo...")
model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASSES_PATH) as f:
    CLASS_NAMES = json.load(f)   # {"0": "Apple___Apple_scab", ...}

# ─── Base de conocimiento PlantVillage → soluciones ───────────────────
# Mapea cada clase del dataset a: nombre legible + tipo de problema + soluciones
KNOWLEDGE = {
    # ── MANZANO ───────────────────────────────────────────────────────
    "Apple___Apple_scab": {
        "nombre": "Manzano — Sarna del manzano",
        "tipo": "hongo",
        "soluciones": [
            {"tipo": "Biológico",  "accion": "Aplicar Bacillus subtilis en hojas jóvenes"},
            {"tipo": "Ecológico",  "accion": "Sulfato de cobre + cal (caldo bordelés) al 1%"},
            {"tipo": "Químico",    "accion": "Fungicida captan o mancozeb (respetar carencia)"},
            {"tipo": "Cultural",   "accion": "Retirar y destruir hojas caídas; podar para airear"},
        ],
    },
    "Apple___Black_rot": {
        "nombre": "Manzano — Podredumbre negra",
        "tipo": "hongo",
        "soluciones": [
            {"tipo": "Biológico",  "accion": "Trichoderma harzianum como agente de biocontrol"},
            {"tipo": "Ecológico",  "accion": "Caldo bordelés al brotón; eliminar frutos momificados"},
            {"tipo": "Químico",    "accion": "Fungicida thiram o iprodione preventivo"},
            {"tipo": "Cultural",   "accion": "Podar ramas enfermas a 15 cm de tejido sano"},
        ],
    },
    "Apple___Cedar_apple_rust": {
        "nombre": "Manzano — Roya del cedro",
        "tipo": "hongo",
        "soluciones": [
            {"tipo": "Biológico",  "accion": "Extracto de cola de caballo como fungicida natural"},
            {"tipo": "Ecológico",  "accion": "Aceite de neem al 2% en aplicaciones preventivas"},
            {"tipo": "Químico",    "accion": "Fungicida myclobutanil o propiconazol"},
            {"tipo": "Cultural",   "accion": "Eliminar cedros hospederos cercanos al huerto"},
        ],
    },
    "Apple___healthy": {
        "nombre": "Manzano — Hoja sana",
        "tipo": "sana",
        "soluciones": [],
    },
    # ── ARÁNDANO ──────────────────────────────────────────────────────
    "Blueberry___healthy": {
        "nombre": "Arándano — Hoja sana",
        "tipo": "sana",
        "soluciones": [],
    },
    # ── CEREZO ────────────────────────────────────────────────────────
    "Cherry_(including_sour)___Powdery_mildew": {
        "nombre": "Cerezo — Oídio (cenicilla)",
        "tipo": "hongo",
        "soluciones": [
            {"tipo": "Biológico",  "accion": "Bacillus subtilis o Ampelomyces quisqualis"},
            {"tipo": "Ecológico",  "accion": "Bicarbonato de potasio al 0.5% + jabón potásico"},
            {"tipo": "Químico",    "accion": "Azufre mojable o tebuconazol en rotación"},
            {"tipo": "Cultural",   "accion": "Podar para reducir humedad; evitar exceso de nitrógeno"},
        ],
    },
    "Cherry_(including_sour)___healthy": {
        "nombre": "Cerezo — Hoja sana",
        "tipo": "sana",
        "soluciones": [],
    },
    # ── MAÍZ ──────────────────────────────────────────────────────────
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "nombre": "Maíz — Mancha gris (Cercospora)",
        "tipo": "hongo",
        "soluciones": [
            {"tipo": "Biológico",  "accion": "Trichoderma viride aplicado al suelo"},
            {"tipo": "Ecológico",  "accion": "Extracto de ajo + cobre en hojas afectadas"},
            {"tipo": "Químico",    "accion": "Fungicida azoxistrobina + propiconazol"},
            {"tipo": "Cultural",   "accion": "Rotar cultivos; elegir híbridos resistentes"},
        ],
    },
    "Corn_(maize)___Common_rust_": {
        "nombre": "Maíz — Roya común",
        "tipo": "hongo",
        "soluciones": [
            {"tipo": "Biológico",  "accion": "Silicio foliar para reforzar paredes celulares"},
            {"tipo": "Ecológico",  "accion": "Caldo bordelés preventivo al inicio del cultivo"},
            {"tipo": "Químico",    "accion": "Trifloxistrobina o mancozeb al detectar primeras pústulas"},
            {"tipo": "Cultural",   "accion": "Sembrar variedades resistentes; densidad adecuada"},
        ],
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "nombre": "Maíz — Tizón norteño (Helminthosporium)",
        "tipo": "hongo",
        "soluciones": [
            {"tipo": "Biológico",  "accion": "Bacillus amyloliquefaciens como biocontrol foliar"},
            {"tipo": "Ecológico",  "accion": "Reducir densidad de siembra; evitar riego nocturno"},
            {"tipo": "Químico",    "accion": "Azoxistrobina o propiconazol en estadio V6-V8"},
            {"tipo": "Cultural",   "accion": "Incorporar rastrojos; rotar con leguminosas"},
        ],
    },
    "Corn_(maize)___healthy": {
        "nombre": "Maíz — Hoja sana",
        "tipo": "sana",
        "soluciones": [],
    },
    # ── UVA ───────────────────────────────────────────────────────────
    "Grape___Black_rot": {
        "nombre": "Vid — Podredumbre negra de la uva",
        "tipo": "hongo",
        "soluciones": [
            {"tipo": "Biológico",  "accion": "Trichoderma spp. aplicado en brotes"},
            {"tipo": "Ecológico",  "accion": "Caldo bordelés 1% preventivo en brotación"},
            {"tipo": "Químico",    "accion": "Mancozeb o myclobutanil cada 7-10 días"},
            {"tipo": "Cultural",   "accion": "Eliminar racimos y sarmientos infectados; airear viñedo"},
        ],
    },
    "Grape___Esca_(Black_Measles)": {
        "nombre": "Vid — Yesca (sarampión negro)",
        "tipo": "hongo",
        "soluciones": [
            {"tipo": "Biológico",  "accion": "Trichoderma atroviride en heridas de poda"},
            {"tipo": "Ecológico",  "accion": "Proteger cortes de poda con pasta cicatrizante"},
            {"tipo": "Químico",    "accion": "No hay tratamiento curativo; manejo preventivo"},
            {"tipo": "Cultural",   "accion": "Podar en seco; usar herramientas desinfectadas"},
        ],
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "nombre": "Vid — Mancha foliar (Isariopsis)",
        "tipo": "hongo",
        "soluciones": [
            {"tipo": "Biológico",  "accion": "Extracto de propóleo al 5% como antifúngico"},
            {"tipo": "Ecológico",  "accion": "Azufre coloidal + jabón potásico"},
            {"tipo": "Químico",    "accion": "Folpet o captan en aplicaciones alternas"},
            {"tipo": "Cultural",   "accion": "Deshoje basado para mejorar aireación"},
        ],
    },
    "Grape___healthy": {
        "nombre": "Vid — Hoja sana",
        "tipo": "sana",
        "soluciones": [],
    },
    # ── NARANJA ───────────────────────────────────────────────────────
    "Orange___Haunglongbing_(Citrus_greening)": {
        "nombre": "Naranja — HLB / Enverdecimiento de los cítricos",
        "tipo": "bacteria",
        "soluciones": [
            {"tipo": "Biológico",  "accion": "Control del vector (psílido): Tamarixia radiata"},
            {"tipo": "Ecológico",  "accion": "Trampas amarillas pegajosas para psílidos adultos"},
            {"tipo": "Químico",    "accion": "Imidacloprid sistémico para controlar psílido vector"},
            {"tipo": "Cultural",   "accion": "Erradicar árboles infectados; usar material certificado"},
        ],
    },
    # ── DURAZNO ───────────────────────────────────────────────────────
    "Peach___Bacterial_spot": {
        "nombre": "Durazno — Mancha bacteriana",
        "tipo": "bacteria",
        "soluciones": [
            {"tipo": "Biológico",  "accion": "Bacillus subtilis como antagonista bacteriano foliar"},
            {"tipo": "Ecológico",  "accion": "Cobre hidróxido al 0.3% en brotación temprana"},
            {"tipo": "Químico",    "accion": "Oxicloruro de cobre; evitar aplicar con calor"},
            {"tipo": "Cultural",   "accion": "Podar ramas afectadas; plantar variedades tolerantes"},
        ],
    },
    "Peach___healthy": {
        "nombre": "Durazno — Hoja sana",
        "tipo": "sana",
        "soluciones": [],
    },
    # ── PIMENTÓN ──────────────────────────────────────────────────────
    "Pepper,_bell___Bacterial_spot": {
        "nombre": "Pimentón — Mancha bacteriana",
        "tipo": "bacteria",
        "soluciones": [
            {"tipo": "Biológico",  "accion": "Bacillus subtilis spp. aplicado en hojas"},
            {"tipo": "Ecológico",  "accion": "Caldo bordelés + potasio foliar preventivo"},
            {"tipo": "Químico",    "accion": "Cobre hidróxido cada 7 días en época lluviosa"},
            {"tipo": "Cultural",   "accion": "Rotar cultivos; semilla certificada libre de bacteria"},
        ],
    },
    "Pepper,_bell___healthy": {
        "nombre": "Pimentón — Hoja sana",
        "tipo": "sana",
        "soluciones": [],
    },
    # ── PAPA ──────────────────────────────────────────────────────────
    "Potato___Early_blight": {
        "nombre": "Papa — Tizón temprano (Alternaria)",
        "tipo": "hongo",
        "soluciones": [
            {"tipo": "Biológico",  "accion": "Trichoderma harzianum + Bacillus subtilis foliar"},
            {"tipo": "Ecológico",  "accion": "Extracto de ajo al 5% en hojas inferiores"},
            {"tipo": "Químico",    "accion": "Clorotalonil o mancozeb cada 7 días preventivo"},
            {"tipo": "Cultural",   "accion": "Rotar con cereales; eliminar residuos de cosecha"},
        ],
    },
    "Potato___Late_blight": {
        "nombre": "Papa — Tizón tardío (Phytophthora)",
        "tipo": "hongo",
        "soluciones": [
            {"tipo": "Biológico",  "accion": "Bacillus subtilis + silicio foliar preventivo"},
            {"tipo": "Ecológico",  "accion": "Caldo bordelés 1% en condiciones de alta humedad"},
            {"tipo": "Químico",    "accion": "Metalaxil + mancozeb o cymoxanil urgente"},
            {"tipo": "Cultural",   "accion": "Aporcar bien; eliminar plantas voluntarias; airear"},
        ],
    },
    "Potato___healthy": {
        "nombre": "Papa — Hoja sana",
        "tipo": "sana",
        "soluciones": [],
    },
    # ── FRAMBUESA / SOYA / CALABAZA / FRESA ───────────────────────────
    "Raspberry___healthy":    {"nombre": "Frambuesa — Hoja sana",  "tipo": "sana", "soluciones": []},
    "Soybean___healthy":      {"nombre": "Soya — Hoja sana",       "tipo": "sana", "soluciones": []},
    "Squash___Powdery_mildew": {
        "nombre": "Calabaza — Oídio (cenicilla)",
        "tipo": "hongo",
        "soluciones": [
            {"tipo": "Biológico",  "accion": "Ampelomyces quisqualis como micoparasito"},
            {"tipo": "Ecológico",  "accion": "Bicarbonato de sodio 0.5% + jabón potásico"},
            {"tipo": "Químico",    "accion": "Azufre coloidal o trifloxistrobina"},
            {"tipo": "Cultural",   "accion": "No mojar follaje; aumentar separación entre plantas"},
        ],
    },
    "Strawberry___Leaf_scorch": {
        "nombre": "Fresa — Quemado de hoja (Diplocarpon)",
        "tipo": "hongo",
        "soluciones": [
            {"tipo": "Biológico",  "accion": "Trichoderma spp. en suelo al trasplantar"},
            {"tipo": "Ecológico",  "accion": "Caldo bordelés 0.5% al inicio del cultivo"},
            {"tipo": "Químico",    "accion": "Captan o thiram preventivo en época húmeda"},
            {"tipo": "Cultural",   "accion": "Eliminar hojas viejas; renovar plantación cada 2 años"},
        ],
    },
    "Strawberry___healthy": {"nombre": "Fresa — Hoja sana", "tipo": "sana", "soluciones": []},
    # ── TOMATE ────────────────────────────────────────────────────────
    "Tomato___Bacterial_spot": {
        "nombre": "Tomate — Mancha bacteriana",
        "tipo": "bacteria",
        "soluciones": [
            {"tipo": "Biológico",  "accion": "Bacillus subtilis QST713 en aplicaciones foliares"},
            {"tipo": "Ecológico",  "accion": "Cobre hidróxido preventivo; evitar riego aéreo"},
            {"tipo": "Químico",    "accion": "Oxicloruro de cobre + mancozeb en mezcla"},
            {"tipo": "Cultural",   "accion": "Semilla tratada; rotar cultivos; eliminar plantas enfermas"},
        ],
    },
    "Tomato___Early_blight": {
        "nombre": "Tomate — Tizón temprano (Alternaria)",
        "tipo": "hongo",
        "soluciones": [
            {"tipo": "Biológico",  "accion": "Trichoderma harzianum aplicado en suelo y follaje"},
            {"tipo": "Ecológico",  "accion": "Extracto de cola de caballo al 10% foliar"},
            {"tipo": "Químico",    "accion": "Clorotalonil o azoxistrobina cada 7-10 días"},
            {"tipo": "Cultural",   "accion": "Eliminar hojas bajas; mulch para evitar salpique"},
        ],
    },
    "Tomato___Late_blight": {
        "nombre": "Tomate — Tizón tardío (Phytophthora)",
        "tipo": "hongo",
        "soluciones": [
            {"tipo": "Biológico",  "accion": "Bacillus subtilis + fosfito de potasio preventivo"},
            {"tipo": "Ecológico",  "accion": "Caldo bordelés 1%; evitar alta humedad nocturna"},
            {"tipo": "Químico",    "accion": "Metalaxil + mancozeb; actuar antes de 48h de lluvia"},
            {"tipo": "Cultural",   "accion": "Tutorar plantas; mejorar drenaje del suelo"},
        ],
    },
    "Tomato___Leaf_Mold": {
        "nombre": "Tomate — Moho de la hoja (Cladosporium)",
        "tipo": "hongo",
        "soluciones": [
            {"tipo": "Biológico",  "accion": "Trichoderma asperellum en aplicaciones preventivas"},
            {"tipo": "Ecológico",  "accion": "Reducir humedad en invernadero; ventilar"},
            {"tipo": "Químico",    "accion": "Clorotalonil o difenoconazol al detectar síntomas"},
            {"tipo": "Cultural",   "accion": "Usar variedades resistentes; espaciar plantas"},
        ],
    },
    "Tomato___Septoria_leaf_spot": {
        "nombre": "Tomate — Mancha de Septoria",
        "tipo": "hongo",
        "soluciones": [
            {"tipo": "Biológico",  "accion": "Bacillus amyloliquefaciens en aplicaciones alternas"},
            {"tipo": "Ecológico",  "accion": "Caldo bordelés 0.5%; eliminar hojas inferiores"},
            {"tipo": "Químico",    "accion": "Mancozeb o clorotalonil preventivo en lluvia"},
            {"tipo": "Cultural",   "accion": "Mulch de paja; no trabajar plantas mojadas"},
        ],
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "nombre": "Tomate — Araña roja (Tetranychus urticae)",
        "tipo": "plaga",
        "soluciones": [
            {"tipo": "Biológico",  "accion": "Phytoseiulus persimilis · 20 ácaros/m²"},
            {"tipo": "Ecológico",  "accion": "Aceite de neem al 2%; aumentar humedad ambiental"},
            {"tipo": "Químico",    "accion": "Abamectina o bifenazato · rotar modo de acción"},
            {"tipo": "Cultural",   "accion": "Evitar estrés hídrico; eliminar plantas muy afectadas"},
        ],
    },
    "Tomato___Target_Spot": {
        "nombre": "Tomate — Mancha diana (Corynespora)",
        "tipo": "hongo",
        "soluciones": [
            {"tipo": "Biológico",  "accion": "Trichoderma spp. foliar preventivo"},
            {"tipo": "Ecológico",  "accion": "Reducir densidad de siembra; evitar riego nocturno"},
            {"tipo": "Químico",    "accion": "Azoxistrobina o difenoconazol cada 10 días"},
            {"tipo": "Cultural",   "accion": "Eliminar hojas enfermas; no compostar restos"},
        ],
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "nombre": "Tomate — Virus del enrollamiento amarillo (TYLCV)",
        "tipo": "virus",
        "soluciones": [
            {"tipo": "Biológico",  "accion": "Control de mosca blanca: Encarsia formosa 2/m²"},
            {"tipo": "Ecológico",  "accion": "Trampas cromotrópicas amarillas; acolchado plateado"},
            {"tipo": "Químico",    "accion": "Imidacloprid o spirotetramat para vector mosca blanca"},
            {"tipo": "Cultural",   "accion": "Usar variedades resistentes; eliminar plantas enfermas"},
        ],
    },
    "Tomato___Tomato_mosaic_virus": {
        "nombre": "Tomate — Virus del mosaico del tomate (ToMV)",
        "tipo": "virus",
        "soluciones": [
            {"tipo": "Biológico",  "accion": "No hay tratamiento; prevención es clave"},
            {"tipo": "Ecológico",  "accion": "Desinfectar herramientas con hipoclorito al 10%"},
            {"tipo": "Químico",    "accion": "No existe curación química; manejo preventivo"},
            {"tipo": "Cultural",   "accion": "Usar semilla certificada; eliminar plantas enfermas"},
        ],
    },
    "Tomato___healthy": {
        "nombre": "Tomate — Hoja sana",
        "tipo": "sana",
        "soluciones": [],
    },
}


def preprocess(img_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((224, 224))
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def get_recommendation(nivel: int) -> dict:
    if nivel < 10:
        return {"nivel": "bajo",  "color": "green",
                "texto": "Monitoreo — solo control biológico preventivo"}
    elif nivel <= 30:
        return {"nivel": "medio", "color": "amber",
                "texto": "Actuar — aplicar método ecológico + cultural"}
    else:
        return {"nivel": "alto",  "color": "red",
                "texto": "Urgente — control integrado inmediato"}


@app.route("/")
def index():
    return send_from_directory('.', 'index.html')


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No se recibió imagen"}), 400

    try:
        tensor = preprocess(request.files["image"].read())
    except Exception as e:
        return jsonify({"error": f"Imagen inválida: {e}"}), 400

    preds      = model.predict(tensor)[0]
    top_idx    = int(np.argmax(preds))
    confidence = float(preds[top_idx])
    class_key  = CLASS_NAMES.get(str(top_idx), "unknown")
    nivel      = int(request.form.get("nivel_danio", 0))
    rec        = get_recommendation(nivel)

    info = KNOWLEDGE.get(class_key)
    if not info:
        return jsonify({"error": f"Clase no reconocida: {class_key}"}), 500

    if info["tipo"] == "sana" or confidence < 0.40:
        return jsonify({
            "plaga_detectada": False,
            "nombre":    info["nombre"],
            "confianza": round(confidence * 100, 1),
            "mensaje":   "No se detectaron enfermedades ni plagas significativas.",
        })

    return jsonify({
        "plaga_detectada": True,
        "nombre":          info["nombre"],
        "tipo_problema":   info["tipo"],
        "clase_raw":       class_key,
        "confianza":       round(confidence * 100, 1),
        "nivel_danio":     nivel,
        "recomendacion":   rec,
        "soluciones":      info["soluciones"],
    })


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
