import streamlit as st
import torch
import torch.nn as nn
import timm
import torchvision.models as models
from torchvision import transforms
from PIL import Image

# Định nghĩa các class (Glioma, Meningioma, No Tumor, Pituitary)
CLASS_NAMES = ['Glioma Tumor', 'Meningioma Tumor', 'No Tumor', 'Pituitary Tumor']

# Khởi tạo hai cấu trúc mô hình
class VisionTransformerBrainTumor(nn.Module):
    def __init__(self, num_classes=4):
        # your code here
        super(VisionTransformerBrainTumor, self).__init__()
        self.vit = timm.create_model('vit_base_patch16_224', pretrained=False, num_classes=num_classes)
    def forward(self, x):
        return self.vit(x)

class ResNetBrainTumor(nn.Module):
    def __init__(self, num_classes=4):
        # your code here
        super(ResNetBrainTumor, self).__init__()
        self.resnet = models.resnet50(pretrained=False)
        self.resnet.fc = nn.Linear(self.resnet.fc.in_features, num_classes)
    def forward(self, x):
        return self.resnet(x)

@st.cache_resource
def load_models():
    # your code here
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    resnet = ResNetBrainTumor(num_classes=4)
    # Thay đường dẫn thực tế của file best_resnet.pth
    resnet.load_state_dict(torch.load('best_resnet.pth', map_location=device))
    resnet.to(device)
    resnet.eval()
    
    vit = VisionTransformerBrainTumor(num_classes=4)
    # Tải file trọng số ViT đã được huấn luyện lại
    vit.load_state_dict(torch.load('best_vit_retrained.pth', map_location=device))
    vit.to(device)
    vit.eval()
    
    return resnet, vit, device

def preprocess_image(image):
    # your code here
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])
    
    # Đảm bảo ảnh ở hệ màu RGB
    image = image.convert('RGB')
    image_tensor = transform(image).unsqueeze(0) # Thêm batch dimension (1, 3, 224, 224)
    return image_tensor

def predict_ensemble(image_tensor, resnet, vit, device):
    # your code here
    image_tensor = image_tensor.to(device)
    
    with torch.no_grad():
        out_res = resnet(image_tensor)
        out_vit = vit(image_tensor)
        
        prob_res = torch.softmax(out_res, dim=1)
        prob_vit = torch.softmax(out_vit, dim=1)
        
        # Soft Voting Ensemble
        prob_ensemble = (prob_res + prob_vit) / 2
        confidence, predicted_class = torch.max(prob_ensemble, 1)
        
    return predicted_class.item(), confidence.item(), prob_ensemble.cpu().numpy()[0]

def main():
    # your code here
    st.set_page_config(page_title="Chuẩn đoán Khối U Não", page_icon="🧠", layout="centered")
    
    st.title("🧠 Hệ thống Dự đoán Phân loại Khối U Não")
    st.markdown("Tải lên hình ảnh MRI não để mô hình AI (Ensemble ResNet50 & ViT) tự động phân tích và chẩn đoán.")
    
    # Load Models
    resnet, vit, device = load_models()
    
    uploaded_file = st.file_uploader("Chọn ảnh MRI (Định dạng: JPG, PNG, JPEG)", type=["jpg", "png", "jpeg"])
    
    if uploaded_file is not None:
        # Hiển thị ảnh
        image = Image.open(uploaded_file)
        st.image(image, caption="Ảnh MRI đã tải lên", use_container_width=True)
        
        if st.button("Tiến hành Dự đoán"):
            with st.spinner("Đang xử lý hình ảnh và dự đoán..."):
                # Tiền xử lý
                image_tensor = preprocess_image(image)
                
                # Chạy Ensemble
                pred_idx, confidence, probs = predict_ensemble(image_tensor, resnet, vit, device)
                
                # Hiển thị kết quả
                st.success(f"**Kết quả chẩn đoán:** {CLASS_NAMES[pred_idx]}")
                st.info(f"**Độ tin cậy:** {confidence * 100:.2f}%")
                
                # Hiển thị chi tiết xác suất của từng loại
                st.write("### Chi tiết xác suất:")
                for i, class_name in enumerate(CLASS_NAMES):
                    st.progress(float(probs[i]), text=f"{class_name}: {probs[i]*100:.2f}%")

if __name__ == "__main__":
    main()