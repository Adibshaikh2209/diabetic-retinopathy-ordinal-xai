import os
import cv2
import torch
import numpy as np
import gradio as gr
from gradio import FileData  # Essential for inline images
from PIL import Image
import timm
from torchvision import transforms
import requests 
import json 

from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

import pickle
import io
import warnings
import tempfile

warnings.filterwarnings("ignore")

# ==========================================
# CONFIGURATION & INITIALIZATION
# ==========================================
MODEL_PATH = "dr_model.pkl"
NUM_CLASSES = 5
GRADE_LABELS = {
    0: "Grade 0: No DR",
    1: "Grade 1: Mild NPDR",
    2: "Grade 2: Moderate NPDR",
    3: "Grade 3: Severe NPDR",
    4: "Grade 4: Proliferative DR"
}

# Configure Gemini API Key
API_KEY = os.environ.get("GEMINI_API_KEY")

# ==========================================
# MODEL LOADING (CPU Safe)
# ==========================================
class CustomCPUUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'torch.storage' and name == '_load_from_bytes':
            return lambda b: torch.load(io.BytesIO(b), map_location='cpu')
        else:
            return super().find_class(module, name)

def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file '{MODEL_PATH}' not found. Please place it in the same directory.")
    print("Bypassing CUDA-Pickle bug with Custom CPU Unpickler...")
    with open(MODEL_PATH, 'rb') as f:
        checkpoint = CustomCPUUnpickler(f).load()
    model_arch = "swin_base_patch4_window12_384"
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        model = timm.create_model(model_arch, pretrained=False, num_classes=NUM_CLASSES-1)
        model.load_state_dict(checkpoint["state_dict"], strict=False)
    else:
        model = checkpoint
    model = model.to('cpu')
    model.eval()
    return model

try:
    dr_model = load_model()
    print("SUCCESS: Model loaded perfectly on CPU!")
except Exception as e:
    print(f"Error loading model: {e}")
    dr_model = None

# ==========================================
# PREPROCESSING & INFERENCE
# ==========================================
def preprocess_image(pil_img):
    transform = transforms.Compose([
        transforms.Resize((384, 384)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return transform(pil_img).unsqueeze(0)

def extract_coral_prediction(logits):
    probs = torch.sigmoid(logits)
    predict_class = (probs > 0.5).sum(dim=1).item()
    probs_array = probs[0].detach().numpy()
    
    # Confidence calibration for ordinal regression
    if predict_class == 0: 
        confidence = (1 - probs_array[0]) * 100
    elif predict_class == 4: 
        confidence = probs_array[3] * 100
    else:
        confidence = (probs_array[predict_class-1] - probs_array[predict_class]) * 100
        if confidence < 50: confidence = probs_array[predict_class-1] * 100
    return predict_class, min(max(confidence, 0), 100)

# ==========================================
# GRAD-CAM++ & REGION DETECTION
# ==========================================
def reshape_transform(tensor):
    return tensor.permute(0, 3, 1, 2)

def detect_activated_regions(cam_mask):
    h, w = cam_mask.shape
    regions, threshold = [], 0.5
    if np.max(cam_mask[h//3:2*h//3, w//3:2*w//3]) > threshold: regions.append("Central Macula / Optic Disc")
    if np.max(cam_mask[0:h//2, 0:w//2]) > threshold: regions.append("Superior Nasal Quadrant")
    if np.max(cam_mask[0:h//2, w//2:w]) > threshold: regions.append("Superior Temporal Quadrant")
    if np.max(cam_mask[h//2:h, 0:w//2]) > threshold: regions.append("Inferior Nasal Quadrant")
    if np.max(cam_mask[h//2:h, w//2:w]) > threshold: regions.append("Inferior Temporal Quadrant")
    return ", ".join(regions) if regions else "Diffuse scattered activation"

def generate_heatmap_and_regions(input_tensor, original_img, predict_class):
    target_layers = [dr_model.layers[-1].blocks[-1]]
    cam = GradCAMPlusPlus(model=dr_model, target_layers=target_layers, reshape_transform=reshape_transform)
    target_node = max(0, predict_class - 1)
    targets = [ClassifierOutputTarget(target_node)]
    
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0, :]
    activated_regions = detect_activated_regions(grayscale_cam)
    
    rgb_img = np.array(original_img.resize((384, 384))) / 255.0
    visualization_array = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
    heatmap_pil = Image.fromarray(visualization_array)
    
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmpfile:
        heatmap_pil.save(tmpfile.name)
        heatmap_filepath = tmpfile.name
        
    return heatmap_filepath, activated_regions

# ==========================================
# GEMINI REPORT & OFFLINE FALLBACK LOGIC
# ==========================================
def call_gemini_api(prompt, model_name="gemini-2.0-flash"): 
    if not API_KEY: return None 

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
    headers = {'Content-Type': 'application/json'}
    data = {"contents": [{"parts": [{"text": prompt}]}]}
    params = {'key': API_KEY}

    try:
        response = requests.post(url, headers=headers, params=params, json=data, timeout=10)
        response.raise_for_status() 
        response_json = response.json()
        content = response_json.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
        return content if content else None
    except Exception as e:
        print(f"\n[API BLOCKED] Triggering local offline fallback. Reason: {e}")
        return None 

def generate_initial_report(grade_name, confidence, activated_regions):
    prompt = f"Analyze AI screening data: Grade '{grade_name}' ({confidence:.1f}% confidence), activated regions '{activated_regions}'. Format as a clinical report with sections: Predicted Grade, Key Findings, AI Explainability, Recommended Action, and a disclaimer."
    
    report_text = call_gemini_api(prompt)
    
    # Offline Fallback Template
    if not report_text:
        report_text = f"""**DIABETIC RETINOPATHY SCREENING REPORT**
**Predicted Grade:** {grade_name}
**AI Confidence:** {confidence:.1f}%

**KEY FINDINGS:**
The deep learning Swin Transformer model has identified structural features consistent with {grade_name}. 

**AI EXPLAINABILITY:**
The Grad-CAM++ algorithm highlights that the AI's attention was primarily focused on: **{activated_regions}**. Activation in these specific focal areas typically correlates with the presence of microaneurysms, hemorrhages, or hard exudates indicative of diabetic retinopathy.

**RECOMMENDED ACTION:**
Please refer the patient to a retinal specialist for a comprehensive dilated fundus examination to confirm these automated findings.

*Disclaimer: This tool provides an AI-assisted screening analysis based on Deep Learning and Explainable AI. It is NOT a definitive medical diagnosis. All findings must be verified by a certified ophthalmologist.*
*(Note: Report generated via local offline logic due to API restrictions.)*"""

    return report_text, prompt

# ==========================================
# CHATBOT PIPELINE (UI logic)
# ==========================================
def process_image_and_start_chat(image_path, current_history):
    if dr_model is None: 
        current_history.append({"role": "assistant", "content": "Error: Model not loaded."})
        return current_history, ""
    
    if image_path is None: 
        current_history.append({"role": "assistant", "content": "Please upload an image."})
        return current_history, ""

    original_img = Image.open(image_path).convert("RGB")
    input_tensor = preprocess_image(original_img)
    with torch.no_grad(): logits = dr_model(input_tensor)
    predict_class, confidence = extract_coral_prediction(logits)
    grade_name = GRADE_LABELS[predict_class]
    
    heatmap_filepath, activated_regions = generate_heatmap_and_regions(input_tensor, original_img, predict_class)
    report_text, system_prompt = generate_initial_report(grade_name, confidence, activated_regions)
    
    # Render Media inline using FileData
    current_history.append({"role": "user", "content": FileData(path=image_path)})
    current_history.append({"role": "assistant", "content": FileData(path=heatmap_filepath)})
    current_history.append({"role": "assistant", "content": report_text})
    
    context = (f"The user saw this report: {system_prompt}. Answer their follow-up questions.")
    return current_history, context

def chat_responder(message, history, context):
    user_input = message.get("text", "")
    uploaded_files = message.get("files", [])

    if uploaded_files: 
        return process_image_and_start_chat(uploaded_files[0], history)
    
    if not user_input: 
        return history, context

    full_prompt = context + f"\n\nUser question: {user_input}"
    bot_message = call_gemini_api(full_prompt)
    
    if not bot_message:
        bot_message = "I am currently running in offline mode due to API limitations. I cannot answer custom questions, but my visual screening and automated reporting are fully operational!"
    
    history.append({"role": "user", "content": user_input})
    history.append({"role": "assistant", "content": bot_message})
    
    return history, context

# ==========================================
# GRADIO UI 
# ==========================================
with gr.Blocks(theme=gr.themes.Soft(), css="""#chatbot { min-height: 500px; }""") as app:
    gr.Markdown("# 👁️ Explainable Diabetic Retinopathy Screening Chatbot")
    gr.Markdown("Upload a retinal fundus image or ask a question to the clinical AI assistant.")
    chat_context = gr.State(value="")
    
    chatbot = gr.Chatbot(elem_id="chatbot", avatar_images=(None, "https://i.ibb.co/q55dJbS/gemini-icon.png"))
    
    chat_input = gr.MultimodalTextbox(file_types=["image"], placeholder="Upload an image or ask a follow-up...", interactive=True, file_count="single")
    
    chat_input.submit(fn=chat_responder, inputs=[chat_input, chatbot, chat_context], outputs=[chatbot, chat_context])

if __name__ == "__main__":
    print("Starting Gradio server...")
    # Add share=True inside launch() if you want a public link!
    app.launch(inbrowser=True, share=True)