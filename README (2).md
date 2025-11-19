# 🧠 Brain Tumor Classification using MRI Images (Deep Learning + Flask + TailwindCSS)

This project performs **brain tumor classification** using **MRI images** and a **Deep Learning model (DenseNet121)**.  
The model predicts one of four tumor classes:

- **Glioma**
- **Meningioma**
- **Pituitary**
- **No Tumor**

The project includes:

✔ Deep Learning Model (TensorFlow/Keras)  
✔ Flask Web Application  
✔ Modern UI using TailwindCSS  
✔ Probability bars with color-coding  
✔ Image preview + loading animation  
✔ Clean frontend with drag-and-drop upload area  

---

## 📁 Project Folder Structure

```
Brain-Tumor-Detection/
│
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
│
├── Testing/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
│
├── brain_tumor_model.h5        # Trained model
├── app.py                      # Flask backend
├── templates/
│     └── index.html            # TailwindCSS UI
└── static/
      └── uploads/              # Uploaded images
```

---

## 🚀 Model Overview

Model: **DenseNet121 (Transfer Learning)**

- Resized images to **224×224**
- Preprocessed with **preprocess_input**
- Applied augmentation (rotation, zoom, flips)
- Auto-validation split (20%)
- Fine-tuned last 60 layers

Saved model: `brain_tumor_model.h5`

---

## 💻 Flask Application

The backend:

- Loads the trained DL model  
- Accepts MRI image uploads  
- Preprocesses image  
- Generates predictions  
- Displays:
  - Tumor Type  
  - Confidence  
  - Probability bars  

---

## 🎨 Frontend (TailwindCSS)

Features:

- Drag-and-drop styled upload box  
- Preview of uploaded MRI image  
- Loader animation  
- Smooth fade-in animations  
- TailwindCSS progress bars  

---

## ▶️ How to Run

### 1. Install dependencies
```
pip install tensorflow flask numpy pillow werkzeug
```

### 2. Put your trained model here:
```
brain_tumor_model.h5
```

### 3. Start Flask server
```
python app.py
```

### 4. Open browser:
```
http://127.0.0.1:5000/
```

---

## 🔍 Output Example

- Predicted Tumor: **Pituitary**
- Confidence: **82%**
- Probabilities shown as Tailwind bars  
- MRI image preview  

---

## 🛠 Technologies Used

- TensorFlow  
- Keras  
- DenseNet121  
- Flask  
- Jinja2  
- TailwindCSS  
- JavaScript  

---

## 🎯 Future Enhancements

- Grad-CAM explainability  
- Deploy on Render / AWS  
- FastAPI REST version  
- Patient history + auth  

---

## 👤 Author
**Bhanu Prasad Ulichi**

