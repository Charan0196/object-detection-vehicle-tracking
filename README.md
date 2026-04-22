# 🎯 Object Detection & Vehicle Tracking System

A powerful object detection and vehicle tracking application built with Python, OpenCV, and Streamlit. This application uses the MobileNet SSD deep learning model to detect objects and vehicles in images and videos.

## ✨ Features

- **📷 Image Detection**: Upload images to detect various objects
- **🎥 Video Detection**: Process videos to detect objects frame-by-frame
- **🚗 Vehicle Detection**: Specialized vehicle detection and counting system
  - Detects cars, buses, motorbikes, bicycles, trains, boats, and aeroplanes
  - Real-time vehicle counting
  - Comprehensive statistics and analytics
  - Visual progress tracking
  - Vehicle type breakdown with percentages

## 🚀 Technologies Used

- **Python 3.9+**
- **Streamlit**: Web application framework
- **OpenCV**: Computer vision and image processing
- **MobileNet SSD**: Pre-trained deep learning model
- **NumPy**: Numerical computing
- **Pillow**: Image processing
- **imutils**: Convenience functions for OpenCV

## 📋 Requirements

```
streamlit
opencv-python
numpy
pillow
imutils
```

## 🛠️ Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd obb
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Make sure you have the model files:
   - `MobileNetSSD_deploy.prototxt.txt`
   - `MobileNetSSD_deploy.caffemodel`

## 🎮 Usage

Run the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`

### Using the Application

1. **Image Upload Tab**: 
   - Upload an image (JPG, JPEG, PNG)
   - Adjust confidence threshold
   - View detected objects with bounding boxes

2. **Video Upload Tab**:
   - Upload a video (MP4, AVI, MOV)
   - Process video to detect all objects
   - View real-time detection results

3. **Vehicle Detection Tab**:
   - Upload a video for vehicle-specific detection
   - Adjust vehicle detection confidence
   - Set frame skip rate for faster processing
   - View comprehensive vehicle statistics
   - Get vehicle type breakdown and counts

## 🎯 Detected Object Classes

The model can detect 20 different object classes:
- Vehicles: aeroplane, bicycle, boat, bus, car, motorbike, train
- Animals: bird, cat, cow, dog, horse, sheep
- Indoor: bottle, chair, diningtable, pottedplant, sofa, tvmonitor
- People: person

## 📊 Vehicle Detection Features

- **Real-time Counting**: Track vehicles as they appear in the video
- **Multiple Vehicle Types**: Detect 7 different vehicle categories
- **Statistics Dashboard**: 
  - Total vehicles detected
  - Most common vehicle type
  - Frames processed
  - Vehicle type breakdown with percentages
- **Performance Optimization**: Adjustable frame skip for faster processing
- **Visual Feedback**: Progress bars and real-time updates

## 🔧 Configuration

You can adjust the following parameters in the application:

- **Confidence Threshold**: Minimum confidence level for detections (0.0 - 1.0)
- **Frame Skip**: Process every N frames for better performance (1 - 10)

## 📝 Model Information

This application uses the **MobileNet SSD (Single Shot MultiBox Detector)** model:
- Pre-trained on the COCO dataset
- Optimized for real-time object detection
- Lightweight and efficient for deployment

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- MobileNet SSD model by Google
- OpenCV community
- Streamlit team

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

---

Built with ❤️ using Python, OpenCV, and Streamlit
