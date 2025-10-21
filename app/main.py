from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from model import Detector
from utils import read_imagefile, draw_boxes, encode_image_to_base64
import io
import traceback

app = FastAPI(title='ECO Vida - Inference API')
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5500", "http://localhost:5500", "*"],  # * só para DEV
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Use o modelo base para teste. Depois trocamos para 'models/best.pt'
detector = Detector(model_path='yolov8n.pt', conf=0.25)

@app.get('/health')
async def health():
    return {'status': 'ok', 'model_loaded': detector.model is not None}

@app.post('/detect')
async def detect(file: UploadFile = File(...)):
    try:
        if not file.content_type or not file.content_type.startswith('image/'):
            raise HTTPException(status_code=400, detail='Envie um arquivo de imagem (jpg/png).')

        # lê bytes (assíncrono) e converte para PIL (síncrono)
        contents = await file.read()
        img = read_imagefile(contents)

        results = detector.predict(img)

        counts = {}
        for d in results:
            counts[d['label']] = counts.get(d['label'], 0) + 1

        annotated = draw_boxes(img, results, detector.names)
        annotated_b64 = encode_image_to_base64(annotated)

        return JSONResponse({
            'counts': counts,
            'detections': results,
            'annotated_image_base64': annotated_b64
        })

    except HTTPException:
        raise
    except Exception as e:
        print('======== ERRO NO /detect ========')
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f'Falha no /detect: {str(e)}')
