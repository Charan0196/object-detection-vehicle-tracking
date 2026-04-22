import streamlit as st
import cv2
import numpy as np
import imutils
from PIL import Image
import tempfile
import os

# Get the directory where this script is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Page configuration
st.set_page_config(page_title="Object Detection", page_icon="🎯", layout="wide")

# Load pre-trained MobileNet SSD model
@st.cache(allow_output_mutation=True)
def load_model():
    prototxt_path = os.path.join(SCRIPT_DIR, "MobileNetSSD_deploy.prototxt.txt")
    model_path = os.path.join(SCRIPT_DIR, "MobileNetSSD_deploy.caffemodel")
    
    if not os.path.exists(prototxt_path):
        raise FileNotFoundError(f"Prototxt file not found at: {prototxt_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at: {model_path}")
    
    net = cv2.dnn.readNetFromCaffe(prototxt_path, model_path)
    return net

# Object categories
CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
    "dog", "horse", "motorbike", "person", "pottedplant", "sheep",
    "sofa", "train", "tvmonitor"]
COLORS = np.random.uniform(0, 255, size=(len(CLASSES), 3))

# Vehicle categories
VEHICLE_CLASSES = ["bicycle", "car", "motorbike", "aeroplane", "bus", "train", "boat"]

def detect_objects(frame, net, confidence_threshold=0.5, vehicle_only=False):
    """Run object detection on the given frame."""
    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 0.007843, (300, 300), 127.5)
    net.setInput(blob)
    detections = net.forward()
    
    detected_objects = []
    
    for i in np.arange(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > confidence_threshold:
            idx = int(detections[0, 0, i, 1])
            class_name = CLASSES[idx]
            
            # Skip non-vehicles if vehicle_only mode is enabled
            if vehicle_only and class_name not in VEHICLE_CLASSES:
                continue
            
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")
            
            label = "{}: {:.2f}%".format(class_name, confidence * 100)
            
            # Use different color for vehicles
            color = COLORS[idx]
            if class_name in VEHICLE_CLASSES:
                color = (0, 255, 0)  # Green for vehicles
            
            cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)
            y = startY - 15 if startY - 15 > 15 else startY + 15
            cv2.putText(frame, label, (startX, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            detected_objects.append({
                'class': class_name,
                'confidence': confidence * 100,
                'box': (startX, startY, endX, endY)
            })
    
    return frame, detected_objects

# Title
st.title("🎯 Object Detection Using Python")
st.markdown("---")

# Sidebar
st.sidebar.header("Settings")
confidence_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.5, 0.05)

# Main content
tab1, tab2, tab3 = st.tabs(["📷 Image Upload", "🎥 Video Upload", "🚗 Vehicle Detection"])

# Tab 1: Image Upload
with tab1:
    st.header("Upload an Image")
    uploaded_image = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
    
    if uploaded_image is not None:
        try:
            net = load_model()
            
            # Read image
            image = Image.open(uploaded_image)
            image_np = np.array(image)
            
            # Convert RGB to BGR for OpenCV
            if len(image_np.shape) == 3 and image_np.shape[2] == 3:
                image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
            else:
                image_bgr = image_np
            
            # Detect objects
            with st.spinner("Detecting objects..."):
                result_frame, detected_objects = detect_objects(image_bgr, net, confidence_threshold)
            
            # Convert back to RGB for display
            result_rgb = cv2.cvtColor(result_frame, cv2.COLOR_BGR2RGB)
            
            # Display results
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Original Image")
                st.image(image, use_column_width=True)
            with col2:
                st.subheader("Detected Objects")
                st.image(result_rgb, use_column_width=True)
            
            # Show detected objects
            if detected_objects:
                st.success(f"Found {len(detected_objects)} object(s)")
                for i, obj in enumerate(detected_objects, 1):
                    st.write(f"{i}. {obj['class']}: {obj['confidence']:.2f}%")
            else:
                st.warning("No objects detected")
        except Exception as e:
            st.error(f"Error loading model or processing image: {str(e)}")
            st.info("Make sure the model files are in the obb directory")

# Tab 2: Video Upload
with tab2:
    st.header("Upload a Video")
    uploaded_video = st.file_uploader("Choose a video...", type=["mp4", "avi", "mov"])
    
    if uploaded_video is not None:
        try:
            net = load_model()
            
            # Save uploaded video to temp file
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
            tfile.write(uploaded_video.read())
            
            # Process video
            cap = cv2.VideoCapture(tfile.name)
            
            stframe = st.empty()
            detection_log = st.empty()
            
            frame_count = 0
            all_detections = []
            
            process_video = st.button("Process Video")
            
            if process_video:
                with st.spinner("Processing video..."):
                    while cap.isOpened():
                        ret, frame = cap.read()
                        if not ret:
                            break
                        
                        frame_count += 1
                        # Process every 5th frame for performance
                        if frame_count % 5 == 0:
                            frame = imutils.resize(frame, width=600)
                            result_frame, detected_objects = detect_objects(frame, net, confidence_threshold)
                            
                            # Convert to RGB for display
                            result_rgb = cv2.cvtColor(result_frame, cv2.COLOR_BGR2RGB)
                            stframe.image(result_rgb, channels="RGB", use_column_width=True)
                            
                            if detected_objects:
                                all_detections.extend(detected_objects)
                                detection_log.write(f"Frame {frame_count}: {len(detected_objects)} object(s) detected")
                
                cap.release()
                st.success(f"Video processing complete! Total detections: {len(all_detections)}")
        except Exception as e:
            st.error(f"Error processing video: {str(e)}")

# Tab 3: Vehicle Detection on Video
with tab3:
    st.header("🚗 Vehicle Detection on Video")
    st.info("Upload a video to detect and count vehicles (cars, buses, motorbikes, bicycles, etc.)")
    
    uploaded_vehicle_video = st.file_uploader("Choose a video for vehicle detection...", type=["mp4", "avi", "mov"], key="vehicle_video")
    
    col1, col2 = st.columns(2)
    with col1:
        vehicle_confidence = st.slider("Vehicle Detection Confidence", 0.0, 1.0, 0.4, 0.05, key="vehicle_conf")
    with col2:
        frame_skip = st.slider("Process Every N Frames", 1, 10, 3, 1, key="frame_skip")
    
    if uploaded_vehicle_video is not None:
        try:
            net = load_model()
            
            # Save uploaded video to temp file
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
            tfile.write(uploaded_vehicle_video.read())
            
            # Process video
            cap = cv2.VideoCapture(tfile.name)
            
            # Get video properties
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            
            st.write(f"📊 Video Info: {total_frames} frames, {fps} FPS")
            
            stframe = st.empty()
            stats_placeholder = st.empty()
            progress_bar = st.progress(0)
            
            frame_count = 0
            vehicle_counts = {vehicle: 0 for vehicle in VEHICLE_CLASSES}
            all_vehicle_detections = []
            
            process_vehicle_video = st.button("🚀 Start Vehicle Detection", key="process_vehicle")
            
            if process_vehicle_video:
                with st.spinner("Processing video for vehicles..."):
                    while cap.isOpened():
                        ret, frame = cap.read()
                        if not ret:
                            break
                        
                        frame_count += 1
                        
                        # Update progress
                        progress = frame_count / total_frames
                        progress_bar.progress(progress)
                        
                        # Process every Nth frame for performance
                        if frame_count % frame_skip == 0:
                            frame_resized = imutils.resize(frame, width=700)
                            result_frame, detected_objects = detect_objects(frame_resized, net, vehicle_confidence, vehicle_only=True)
                            
                            # Count vehicles
                            for obj in detected_objects:
                                if obj['class'] in VEHICLE_CLASSES:
                                    vehicle_counts[obj['class']] += 1
                                    all_vehicle_detections.append({
                                        'frame': frame_count,
                                        'class': obj['class'],
                                        'confidence': obj['confidence']
                                    })
                            
                            # Add vehicle count overlay
                            total_vehicles = sum(vehicle_counts.values())
                            cv2.putText(result_frame, f"Total Vehicles: {total_vehicles}", (10, 30),
                                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                            
                            # Convert to RGB for display
                            result_rgb = cv2.cvtColor(result_frame, cv2.COLOR_BGR2RGB)
                            stframe.image(result_rgb, channels="RGB", use_column_width=True)
                            
                            # Update stats
                            stats_text = f"**Frame {frame_count}/{total_frames}** | "
                            stats_text += " | ".join([f"{v}: {vehicle_counts[v]}" for v in VEHICLE_CLASSES if vehicle_counts[v] > 0])
                            stats_placeholder.markdown(stats_text)
                
                cap.release()
                progress_bar.progress(1.0)
                
                # Display final statistics
                st.success("✅ Video processing complete!")
                
                st.subheader("📊 Vehicle Detection Summary")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Total Vehicles Detected", sum(vehicle_counts.values()))
                
                with col2:
                    most_common = max(vehicle_counts, key=vehicle_counts.get) if sum(vehicle_counts.values()) > 0 else "None"
                    st.metric("Most Common Vehicle", most_common)
                
                with col3:
                    st.metric("Frames Processed", frame_count)
                
                # Vehicle breakdown
                st.subheader("🚗 Vehicle Type Breakdown")
                for vehicle_type in VEHICLE_CLASSES:
                    if vehicle_counts[vehicle_type] > 0:
                        percentage = (vehicle_counts[vehicle_type] / sum(vehicle_counts.values())) * 100
                        st.write(f"**{vehicle_type.capitalize()}**: {vehicle_counts[vehicle_type]} ({percentage:.1f}%)")
                        st.progress(percentage / 100)
                
        except Exception as e:
            st.error(f"Error processing video: {str(e)}")
            import traceback
            st.code(traceback.format_exc())

# Footer
st.markdown("---")
st.markdown("Built with Streamlit and OpenCV | MobileNet SSD Object Detection")
