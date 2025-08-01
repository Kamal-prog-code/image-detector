from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel
from .models.mtcnn import MtcnnDetector
from .models.yolo import YoloDetector
from typing import Optional
from .models.custom import load_custom_detector
from .utils import read_image
import concurrent.futures, asyncio

app = FastAPI(title="Face-Detection API")

mtcnn_detector = MtcnnDetector(conf_th=0.9)
yolo_detector   = YoloDetector()
custom_detector = load_custom_detector()

executor = concurrent.futures.ThreadPoolExecutor(max_workers=3)

class DetectionOut(BaseModel):
    x1: Optional[float] = None
    y1: Optional[float] = None
    x2: Optional[float] = None
    y2: Optional[float] = None
    score: Optional[float] = None
    label: Optional[str] = None

async def _detect(detector, img):
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(executor, detector, img)

async def common_detect(detector, encoded_image: str, image_file: UploadFile):
    try:
        img = read_image(encoded_image, image_file)
        return await _detect(detector, img)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/detect/mtcnn", response_model=list[DetectionOut])
async def detect_mtcnn(encoded_image: str = File(None),
                       image_file: UploadFile = File(None),
                       use_trained: bool = False):

    base_res = await common_detect(mtcnn_detector, encoded_image, image_file)

    if not use_trained or not base_res or base_res[0].get("label") != "other":
        return base_res

    if image_file is not None:
        image_file.file.seek(0)

    return await common_detect(custom_detector, encoded_image, image_file)

@app.post("/detect/yolo", response_model=list[DetectionOut])
async def detect_yolo(encoded_image: str = File(None), image_file: UploadFile = File(None)):
    return await common_detect(yolo_detector, encoded_image, image_file)