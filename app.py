import os
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification

app = FastAPI(title="API Đo lường sắc thái tiếng Việt")

device = "cuda" if torch.cuda.is_available() else "cpu"
model_path = "./visobert_finetuned" if os.path.exists("./visobert_finetuned") else "./pretrained"
print("=========================================")
print(f"⏳ Đang nạp mô hình từ: {model_path}")
print("=========================================")
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=3).to(device)
model.eval()

id2label = {0: "NEG", 1: "POS", 2: "NEU"}

class AnalyzeRequest(BaseModel):
    text: str

def is_valid_text(text: str) -> bool:
    text = text.strip()
    if len(text) < 2:
        return False, "Nội dung nhập vào quá ngắn!"
    
    words = text.split()
    for w in words:
        if len(w) > 15 and not w.startswith('http'):
            return False, "Chuỗi ký tự có đoạn không hợp lệ quá dài!"
            
    try:
        from langdetect import detect
        lang = detect(text)
        if lang not in ['vi', 'en']:
            return False, f"Có vẻ không phải tiếng Việt (hệ thống nhận diện: {lang}). Hãy nhập câu có nghĩa!"
    except:
        return False, "Không xác định được ngôn ngữ của đoạn nhập liệu!"
        
    return True, "Chấp nhận được"

@app.post("/predict")
def predict_sentiment(req: AnalyzeRequest):
    is_valid, err_msg = is_valid_text(req.text)
    if not is_valid:
        return {"error": err_msg}
    
    inputs = tokenizer(req.text, return_tensors="pt", max_length=256, truncation=True, padding=True)
    input_ids = inputs['input_ids'].to(device)
    mask = inputs['attention_mask'].to(device)

    with torch.no_grad():
        outputs = model(input_ids, attention_mask=mask)
        scores = torch.softmax(outputs.logits, dim=-1).cpu().numpy()[0]
    
    results = {id2label[i]: float(scores[i]) for i in range(len(scores))}
    top_label = id2label[np.argmax(scores)]
    
    return {
        "text": req.text,
        "top_label": top_label,
        "scores": results
    }

@app.get("/", response_class=HTMLResponse)
def read_root():
    with open("templates/index.html", "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(content=html_content, status_code=200)

if __name__ == "__main__":
    import uvicorn
    print(">>> Máy chủ đang chạy tại http://localhost:9087")
    uvicorn.run(app, host="0.0.0.0", port=9087)
