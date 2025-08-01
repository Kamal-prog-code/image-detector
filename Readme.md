# Face Detector API

A comprehensive face detection and object classification API built with FastAPI, featuring multiple detection models including MTCNN, YOLO and custom trained models.

## 🚀 Features

- **Multiple Detection Models**: Support for MTCNN, YOLO, and custom trained models
- **FastAPI Backend**: High-performance async API with automatic documentation
- **Face Detection**: Accurate face detection with confidence thresholds
- **Object Classification**: Custom model trained on CIFAR-10 dataset for multi-class object detection
- **RESTful API**: Easy-to-use endpoints for image processing
- **Async Processing**: Concurrent request handling for better performance

## 📋 Requirements

- Python 3.8+
- PyTorch 2.0+
- CUDA support (optional, for GPU acceleration)

## 🛠️ Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd face-detector
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Download model weights** (if using custom models):
   - Place trained model weights in the project root
   - Default custom model expects `pnet_best.pth`

## 🚀 Quick Start

1. **Start the API server**:
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
   ```

2. **Access the API documentation**:
   - Open your browser and go to `http://localhost:8000/docs`
   - Interactive API documentation with Swagger UI

## 📚 API Endpoints

### 1. MTCNN Face Detection
**POST** `/detect/mtcnn`

Detects human faces using MTCNN with configurable confidence threshold.

**Parameters**:
- `encoded_image` (optional): Base64 encoded image string
- `image_file` (optional): Uploaded image file
- `use_trained` (boolean): Whether to use custom trained model as fallback

**Response**:
```json
[
  {
    "x1": 100.0,
    "y1": 150.0,
    "x2": 200.0,
    "y2": 250.0,
    "score": 0.95,
    "label": "person"
  }
]
```

### 2. YOLO Object Detection
**POST** `/detect/yolo`

Detects objects using YOLOv8 with comprehensive object classification.

**Parameters**:
- `encoded_image` (optional): Base64 encoded image string
- `image_file` (optional): Uploaded image file

**Response**:
```json
[
  {
    "x1": 50.0,
    "y1": 100.0,
    "x2": 150.0,
    "y2": 200.0,
    "score": 0.85,
    "label": "person"
  }
]
```

## 🏗️ Project Structure

```
face-detector/
├── app/
│   ├── main.py              # FastAPI application and endpoints
│   ├── models/
│   │   ├── mtcnn.py        # MTCNN face detector
│   │   ├── yolo.py         # YOLO object detector
│   │   └── custom.py       # Custom trained model
│   ├── mtcnn_training.py   # MTCNN training utilities
│   └── utils.py            # Image processing utilities
├── cifar_mtcnn/            # CIFAR-10 dataset for training
├── cifar-10-batches-py/    # CIFAR-10 data files
├── mtcnn_multiclass_training.py  # Custom model training
├── requirements.txt         # Python dependencies
├── unload.py              # Utility scripts
└── Readme.md              # This file
```

## 🧠 Models

### MTCNN Detector
- **Purpose**: Face detection with high accuracy
- **Features**: 
  - Configurable confidence threshold (default: 0.9)
  - GPU acceleration support
  - Returns bounding boxes and confidence scores
- **Use Case**: Primary face detection in images

### YOLO Detector
- **Purpose**: General object detection
- **Features**:
  - YOLOv8 architecture
  - Multi-class object detection
  - Configurable confidence threshold
- **Use Case**: Comprehensive object detection and classification

### Custom Trained Model
- **Purpose**: Specialized object classification
- **Features**:
  - Trained on CIFAR-10 dataset
  - 10-class classification (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck)
  - P-Net architecture
- **Use Case**: Fallback when MTCNN doesn't detect faces

## 🔧 Configuration

### Model Parameters

**MTCNN Detector**:
```python
mtcnn_detector = MtcnnDetector(conf_th=0.9)  # Confidence threshold
```

**YOLO Detector**:
```python
yolo_detector = YoloDetector(weights="yolov8n.pt")  # Model weights
```

**Custom Detector**:
```python
custom_detector = load_custom_detector(weights="pnet_best.pth")
```

## 📊 Training Custom Models

The project includes training scripts for custom models:

1. **Data Preparation**: Use CIFAR-10 dataset in `cifar-10-batches-py/`
2. **Training**: Run `mtcnn_multiclass_training.py`
3. **Model Architecture**: P-Net, R-Net, and O-Net implementations available

### Training Command:
```bash
python3 mtcnn_multiclass_training.py \
  --stage pnet \
  --num_classes 10 \
  --data_dir cifar_mtcnn \
  --ann_file cifar_mtcnn/annotations.txt \
  --epochs 18 \
  --batch_size 512
```

## 🚀 Performance

- **Async Processing**: Concurrent request handling
- **GPU Support**: Automatic CUDA detection and utilization
- **Memory Efficient**: Optimized model loading and inference
- **Scalable**: Thread pool executor for parallel processing

## 🔍 Usage Examples

### Python Client Example
```python
import requests
import base64

# Load image
with open("image.jpg", "rb") as f:
    image_data = base64.b64encode(f.read()).decode()

# Detect faces with MTCNN
response = requests.post(
    "http://localhost:8000/detect/mtcnn",
    data={"encoded_image": image_data}
)
detections = response.json()
print(f"Found {len(detections)} faces")
```

### cURL Example
```bash
curl -X POST "http://localhost:8000/detect/mtcnn" \
     -H "Content-Type: multipart/form-data" \
     -F "image_file=@image.jpg"
```

## 🛡️ Error Handling

The API includes comprehensive error handling:
- Invalid image formats
- Missing image data
- Model loading errors
- GPU memory issues

## 📝 License

[Add your license information here]

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📞 Support

For issues and questions:
- Create an issue on GitHub
- Check the API documentation at `/docs`
- Review the project structure and examples

## 🔄 Version History

- **v1.0.0**: Initial release with MTCNN, YOLO, and custom models
- FastAPI backend with async processing
- Comprehensive API documentation
- Training utilities for custom models
