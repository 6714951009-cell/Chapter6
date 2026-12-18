Chapter 6: การพัฒนาโปรแกรมฝั่งลูกข่ายร่วมกับ AI Model

## 👤 ผู้จัดทำ

| | |
|---|---|
| **ชื่อ-นามสกุล** | _(ใส่ชื่อ-นามสกุล)_ |
| **รหัสนักศึกษา** | 6714951009 |

---

# 📝 Homework: DepthLens – Depth Estimation บนเว็บเบราว์เซอร์ (`depth.html`)

งานนี้ต่อยอดจาก**แบบฝึกหัดที่ 2 (TensorFlow.js / MobileNet)** โดยเปลี่ยนงานจาก *จำแนกประเภทภาพ* (Image Classification) เป็น *ประมาณความลึกของภาพ* (Monocular Depth Estimation) ด้วยโมเดล Depth Anything V2 โมเดลรันบนเว็บเบราว์เซอร์ทั้งหมดผ่าน Transformers.js จึงไม่ต้องเรียก API และไม่ต้องติดตั้ง Python เพิ่ม

## 🤖 ชื่อโมเดล AI ที่ใช้

| รายการ | รายละเอียด |
|---|---|
| **โมเดล** | Depth Anything V2 – Small (ประมาณ 25M parameters) |
| **ที่มา (Hugging Face)** | https://huggingface.co/onnx-community/depth-anything-v2-small |
| **โมเดลต้นฉบับ** | https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf |
| **ไลบรารีที่ใช้รันบนเบราว์เซอร์** | Transformers.js v3 – https://huggingface.co/docs/transformers.js |
| **ประเภทงาน** | Monocular Depth Estimation (ประมาณระยะความลึกจากรูปภาพเดียว) |

## ⚙️ รายละเอียดการทำงานของแอปพลิเคชัน

แอปรับรูปภาพ 1 รูป แล้วสร้าง **Depth Map** ที่แสดงว่าส่วนไหนของภาพอยู่**ใกล้**หรือ**ไกล**จากกล้อง เมื่อใช้โทนสี Turbo สีแดงคือส่วนที่อยู่ใกล้ และสีน้ำเงินคือส่วนที่อยู่ไกล ผู้ใช้เปรียบเทียบ Depth Map กับรูปต้นฉบับได้

### ขั้นตอนการทำงาน
1. **โหลดโมเดล:** `pipeline('depth-estimation', ...)` ดาวน์โหลดโมเดล ONNX จาก Hugging Face ในการใช้งานครั้งแรก หลังจากนั้นเบราว์เซอร์จะเก็บโมเดลไว้ในแคช ถ้าเบราว์เซอร์รองรับ **WebGPU** โมเดลจะรันบน GPU ถ้าไม่รองรับจะรันด้วย **WASM** บน CPU ระหว่างดาวน์โหลดจะมีแถบแสดงความคืบหน้า
2. **รับรูปภาพ:** ผู้ใช้คลิกเลือกรูปหรือลากรูปมาวาง (Drag & Drop) ก็ได้ ถ้าด้านยาวของรูปเกิน 1024 px แอปจะย่อรูปด้วย Canvas ก่อน เพื่อให้ประมวลผลเร็วขึ้น
3. **ประมวลผล:** โมเดลทำนายค่าความลึกของทุกพิกเซล แล้วปรับสเกลเป็น 0–255 (0 = ไกลสุด, 255 = ใกล้สุด)
4. **แสดงผล:** แอปแปลงค่าความลึกเป็นสีด้วย Lookup Table แล้ววาดลง Canvas
   - **โทนสี 3 แบบ:** Turbo (สีรุ้ง), Magma (โทนร้อน) และ Grayscale (ขาว-ดำ)
   - **ชี้เมาส์**บน Depth Map เพื่อดูพิกัดและค่าความใกล้ (%) ของจุดนั้น
   - **เปรียบเทียบก่อน/หลัง:** ลากแถบเลื่อนหรือลากบนภาพ เพื่อเทียบรูปต้นฉบับกับ Depth Map ในภาพเดียวกัน
   - **การ์ดสถิติ:** แสดงเวลาประมวลผล ความละเอียด ความใกล้เฉลี่ย และสัดส่วนพื้นที่ระยะใกล้ พร้อมแถบระดับ
5. **ดาวน์โหลด:** บันทึก Depth Map เป็นไฟล์ PNG ได้

### สิ่งที่ต่อยอดจากแบบฝึกหัดที่ 2

| แบบฝึกหัดที่ 2 | Homework |
|---|---|
| MobileNet บอกชื่อสิ่งของในภาพ | Depth Anything V2 บอกระยะความลึกของทุกพิกเซล |
| ผลลัพธ์เป็นข้อความ | ผลลัพธ์เป็นภาพ Depth Map (Canvas + Colormap) |
| ใช้ TensorFlow.js | ใช้ Transformers.js (ONNX Runtime Web) ที่รองรับ WebGPU |
| อัปโหลดรูปได้ทางปุ่มเท่านั้น | ลากวางรูปได้ เลือกโทนสีได้ ชี้ดูค่าได้ มีแถบเปรียบเทียบก่อน/หลัง และดาวน์โหลด PNG ได้ |
| ไม่มีการจัดการข้อผิดพลาด | แสดงสถานะและข้อผิดพลาดบนหน้าเว็บ และสลับจาก WebGPU ไปใช้ WASM อัตโนมัติ |
| หน้าเว็บเรียบ ๆ | UI ธีมมืด รองรับหน้าจอมือถือ (Responsive) |

## 🚀 วิธีติดตั้งและการรันโปรแกรม (Setup Instructions)

**สิ่งที่ต้องมี:**
- Python 3 (ใช้เปิด local server เท่านั้น)
- เบราว์เซอร์ Chrome หรือ Edge รุ่นล่าสุด
- อินเทอร์เน็ต (สำหรับโหลดโมเดลครั้งแรก)

```bash
# 1. Clone โปรเจกต์
git clone https://github.com/6714951009-cell/Chapter6.git
cd Chapter6

# 2. เปิด local server (หน้าเว็บที่ใช้ JavaScript module ต้องเปิดผ่าน http:// ไม่ใช่ file://)
python -m http.server 8080
```

3. เปิดเบราว์เซอร์ไปที่ **http://localhost:8080/depth.html**
4. รอจนสถานะมุมขวาบนขึ้นว่า **"พร้อมใช้งาน"** ครั้งแรกใช้เวลาประมาณ 10–60 วินาที ขึ้นกับความเร็วอินเทอร์เน็ต
5. คลิกเลือกรูปหรือลากรูปมาวาง แล้วรอผลประมาณ 1–5 วินาที

> **หมายเหตุ:** Homework ไม่ต้องสร้าง venv และไม่ต้องติดตั้ง `requirements.txt` เพราะทุกอย่างรันบนเบราว์เซอร์
> ถ้าใช้ port 8080 ไม่ได้ (`WinError 10013`) ให้เปลี่ยนไปใช้ `python -m http.server 5500`

## 🖼️ รูปภาพผลการทำงาน (Screenshots / Demo)

<img width="1919" height="954" alt="Screenshot 2026-12-18 131650" src="https://github.com/user-attachments/assets/55604234-3c8b-49b2-9509-0a2e3a3a9c2f" />

---

# 📚 แบบฝึกหัดในบทเรียน

| แบบฝึกหัด | ไฟล์ | โมเดล | วิธีรัน |
|---|---|---|---|
| 1. เว็บขายรถยนต์ | `cars.html`, `cars.json` | ไม่ใช้โมเดล (ดึงข้อมูล JSON ด้วย `fetch`) | http://localhost:8080/cars.html |
| 2. จำแนกภาพ | `mobilenet.html` | [MobileNet v2](https://github.com/tensorflow/tfjs-models/tree/master/mobilenet) (TensorFlow.js) | http://localhost:8080/mobilenet.html |
| 3. ตรวจจับเสื้อผ้าจากรูป | `fashion.py` | [yolos-fashionpedia](https://huggingface.co/valentinafeve/yolos-fashionpedia) | `python fashion.py test.jpg` |

### แบบฝึกหัดที่ 1: เว็บไซต์ขายรถยนต์
หน้าเว็บใช้ `fetch('cars.json')` ดึงข้อมูลรถยนต์ แล้วสร้างการ์ดแสดงรูป ชื่อ คำอธิบาย และราคาของรถแต่ละคัน การ์ดจัดเรียงด้วย CSS Flexbox

### แบบฝึกหัดที่ 2: จำแนกประเภทภาพด้วย TensorFlow.js
หน้าเว็บโหลดโมเดล MobileNet v2 ซึ่งฝึกด้วย ImageNet (1,000 คลาส) เมื่อผู้ใช้อัปโหลดรูป โมเดลจะย่อรูปเป็น 224×224 แล้วแสดงคำทาย 3 อันดับแรกพร้อมเปอร์เซ็นต์ความมั่นใจ

### แบบฝึกหัดที่ 3: ตรวจจับเสื้อผ้าด้วย YOLOS (ใช้รูปภาพแทนกล้อง)
โปรแกรมอ่านไฟล์รูปด้วย Pillow ส่งเข้าโมเดล YOLOS แล้วคัดเฉพาะผลที่มีความมั่นใจ ≥ 0.7 จากนั้นวาดกรอบสีเขียวพร้อมชื่อวัตถุ (46 ประเภท เช่น shirt, pants, shoe, bag) บันทึกผลที่ `screenshots/ex3-fashion.jpg` และเปิดหน้าต่างแสดงภาพ

**วิธีรันแบบฝึกหัดที่ 3**

```powershell
# Windows
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python fashion.py test.jpg
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python fashion.py test.jpg
```

> แนะนำให้ใช้ Python 3.12 · ครั้งแรกโปรแกรมจะดาวน์โหลดโมเดลจาก Hugging Face ประมาณ 120 MB

### ภาพผลการทำงานของแบบฝึกหัด

| แบบฝึกหัดที่ 1 | แบบฝึกหัดที่ 2 | แบบฝึกหัดที่ 3 |
|---|---|---|
| <img width="1919" height="1079" alt="Screenshot 2026-12-18 115028" src="https://github.com/user-attachments/assets/428c57ad-c5f6-4b2e-b828-df2c748f22b7" />
<img width="1919" height="1079" alt="Screenshot 2026-12-18 115018" src="https://github.com/user-attachments/assets/cc4084a4-06b1-45d7-84ef-8bb35c612fa1" />
<img width="959" height="952" alt="Screenshot 2026-12-18 120021" src="https://github.com/user-attachments/assets/fc57e467-a964-4beb-a630-f84560c9feab" />|<img width="1919" height="1032" alt="Screenshot 2026-12-18 130843" src="https://github.com/user-attachments/assets/dd45000a-c78a-4078-b69d-5f2bde9e9663" />
<img width="1919" height="1032" alt="Screenshot 2026-12-18 130843" src="https://github.com/user-attachments/assets/d6e65673-3a3c-466a-9fc8-03d7bb459839" />

 |

---

## 📁 โครงสร้างโฟลเดอร์

```
Chapter6/
├── depth.html           # ⭐ Homework – DepthLens (ไฟล์หลัก)
├── cars.html            # แบบฝึกหัดที่ 1
├── cars.json            # แบบฝึกหัดที่ 1 – ข้อมูลรถยนต์
├── mobilenet.html       # แบบฝึกหัดที่ 2
├── fashion.py           # แบบฝึกหัดที่ 3
├── test.jpg             # แบบฝึกหัดที่ 3 – รูปทดสอบ
├── requirements.txt     # แพ็กเกจ Python สำหรับแบบฝึกหัดที่ 3
├── screenshots/         # ภาพผลการทำงาน
├── .gitignore
└── README.md
```
