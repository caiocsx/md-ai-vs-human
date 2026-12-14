import io

from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from app.model import ImageClassifier

classifier: ImageClassifier | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global classifier
    classifier = ImageClassifier()
    yield


app = FastAPI(title="AI vs Human Image Classifier", lifespan=lifespan)


def get_classifier() -> ImageClassifier:
    if classifier is None:
        raise HTTPException(status_code=503, detail="Modelo não carregado.")
    return classifier


async def predict_upload(file: UploadFile) -> dict:
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail=f"Arquivo vazio: {file.filename}")

    try:
        with Image.open(io.BytesIO(content)) as img:
            image = img.copy()
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail=f"Imagem inválida: {file.filename}") from exc

    prediction = get_classifier().predict_image(image)
    return {"filename": file.filename, **prediction}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    return await predict_upload(file)


@app.post("/predict/batch")
async def predict_batch(files: list[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="Nenhum arquivo enviado.")

    results = []
    for file in files:
        results.append(await predict_upload(file))

    return {"count": len(results), "results": results}
