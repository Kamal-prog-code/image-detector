import base64, cv2, numpy as np, re
from fastapi import HTTPException

_DURI = re.compile(r"^data:image/[^;]+;base64,")

def read_image(encoded_image: str | None = None,
               image_file=None):
    if encoded_image:
        encoded_image = _DURI.sub("", encoded_image)
        try:
            data = base64.b64decode(encoded_image, validate=True)
        except (ValueError, base64.binascii.Error):
            raise HTTPException(status_code=400, detail="encoded_image is not valid base64")
    elif image_file:
        data = image_file.file.read()
    else:
        raise HTTPException(status_code=400, detail="No image supplied (encoded_image or image_file)")

    if not data:
        raise HTTPException(status_code=400, detail="Uploaded image is empty")

    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Cannot decode image (unsupported or corrupt)")
    return img
