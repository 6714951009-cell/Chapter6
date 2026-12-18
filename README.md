# Chapter 6: การพัฒนาโปรแกรมฝั่งลูกข่ายร่วมกับ AI Model

## 👤 ผู้จัดทำ

| | |
|---|---|
| **ชื่อ-นามสกุล** | _(ใส่ชื่อ-นามสกุล)_ |
| **รหัสนักศึกษา** | 6714951009 |

---

# 📝 Homework: Depth Estimation บนเว็บเบราว์เซอร์ (`depth.html`)

พัฒนาต่อยอดจาก **แบบฝึกหัดที่ 2 (TensorFlow.js / MobileNet)** โดยเปลี่ยนจากการ *จำแนกประเภทภาพ* (Image Classification) มาเป็นการ *ประมาณความลึกของภาพ* (Monocular Depth Estimation) ด้วยโมเดล Depth Anything V2 และรันบนเว็บเบราว์เซอร์ทั้งหมดผ่าน Transformers.js โดยไม่ต้องเรียก API และไม่ต้องติดตั้ง Python

## 🤖 ชื่อโมเดล AI ที่ใช้

| รายการ | รายละเอียด |
|---|---|
| **โมเดล** | Depth Anything V2 – Small (ประมาณ 25M parameters) |
| **ที่มา (Hugging Face)** | https://huggingface.co/onnx-community/depth-anything-v2-small |
| **โมเดลต้นฉบับ** | https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf |
| **ไลบรารีที่ใช้รันบนเบราว์เซอร์** | Transformers.js v3 – https://huggingface.co/docs/transformers.js |
| **ประเภทงาน** | Monocular Depth Estimation (ประมาณระยะความลึกจากรูปภาพเดียว) |

## ⚙️ รายละเอียดการทำงานของแอปพลิเคชัน

แอปรับรูปภาพ 1 รูป แล้วสร้าง **Depth Map** ที่บอกว่าส่วนไหนของภาพอยู่ **ใกล้** หรือ **ไกล** จากกล้อง แสดงผลด้วยสี (Turbo: แดง = ใกล้, น้ำเงิน = ไกล) เทียบกับรูปต้นฉบับ

**ขั้นตอนการทำงาน**
1. **โหลดโมเดล:** `pipeline('depth-estimation', ...)` ดาวน์โหลดโมเดล ONNX จาก Hugging Face (ครั้งแรกเท่านั้น หลังจากนั้นเบราว์เซอร์จะ cache ไว้) ถ้าเบราว์เซอร์รองรับ **WebGPU** จะใช้ GPU ไม่งั้นจะใช้ **WASM (CPU)** และแสดงแถบความคืบหน้าระหว่างดาวน์โหลด
2. **รับรูปภาพ:** ผู้ใช้คลิกเลือกรูปหรือลากรูปมาวาง (Drag & Drop) รูปที่ด้านยาวเกิน 1024 px จะถูกย่อด้วย Canvas เพื่อให้ประมวลผลเร็วขึ้น
3. **ประมวลผล:** โมเดลทำนายค่าความลึกของทุกพิกเซล แล้วปรับสเกลเป็น 0–255 (0 = ไกลสุด, 255 = ใกล้สุด)
4. **แสดงผล:** แปลงค่าความลึกเป็นสีด้วย Lookup Table แล้ววาดลง Canvas
   - เลือกโทนสีได้ระหว่าง **Turbo** (สีรุ้ง) และ **Grayscale** (ขาว-ดำ)
   - **ชี้เมาส์** บน Depth Map เพื่อดูค่าความใกล้ (%) ของตำแหน่งนั้น
   - แสดง **สถิติ:** เวลาประมวลผล ขนาดภาพ ความใกล้เฉลี่ย และสัดส่วนพื้นที่ระยะใกล้
5. **ดาวน์โหลด:** บันทึก Depth Map เป็นไฟล์ PNG

**สิ่งที่ต่อยอดจากแบบฝึกหัดที่ 2**

| แบบฝึกหัดที่ 2 | Homework |
|---|---|
| MobileNet – บอกชื่อสิ่งของในภาพ | Depth Anything V2 – บอกระยะความลึกของทุกพิกเซล |
| ผลลัพธ์เป็นข้อความ | ผลลัพธ์เป็นภาพ Depth Map (Canvas + Colormap) |
| ใช้ TensorFlow.js | ใช้ Transformers.js (ONNX Runtime Web) รองรับ WebGPU |
| อัปโหลดผ่านปุ่มอย่างเดียว | ลากวางได้, เลือกโทนสี, ชี้ดูค่า, ดาวน์โหลด PNG, แสดงสถิติ |
| ไม่มีการจัดการข้อผิดพลาด | แจ้งสถานะ/ข้อผิดพลาดบนหน้าเว็บ และ fallback จาก WebGPU ไป WASM |

## 🚀 วิธีติดตั้งและการรันโปรแกรม (Setup Instructions)

**สิ่งที่ต้องมี:** Python 3 (ใช้เปิด local server เท่านั้น), เบราว์เซอร์ Chrome หรือ Edge รุ่นล่าสุด, อินเทอร์เน็ต (สำหรับโหลดโมเดลครั้งแรก)

```bash
# 1. Clone โปรเจกต์
git clone https://github.com/6714951009-cell/Chapter6.git
cd Chapter6

# 2. เปิด local server (หน้าเว็บที่ใช้ JavaScript module ต้องเปิดผ่าน http:// ไม่ใช่ file://)
python -m http.server 8080
```

3. เปิดเบราว์เซอร์ไปที่ **http://localhost:8080/depth.html**
4. รอข้อความ "โหลดโมเดลเสร็จ" (ครั้งแรกประมาณ 10–60 วินาที ขึ้นกับความเร็วอินเทอร์เน็ต)
5. คลิกเลือกรูปหรือลากรูปมาวาง แล้วรอผลลัพธ์ประมาณ 1–5 วินาที

> **หมายเหตุ:** Homework ไม่ต้องสร้าง venv และไม่ต้องติดตั้ง `requirements.txt` เพราะรันบนเบราว์เซอร์ทั้งหมด
> ถ้า port 8080 ใช้ไม่ได้ (`WinError 10013`) ให้เปลี่ยนเป็น `python -m http.server 5500`

## 🖼️ รูปภาพผลการทำงาน (Screenshots / Demo)

![Depth Estimation Demo](screenshots/homework-depth.png)

---

# 📚 แบบฝึกหัดในบทเรียน

| แบบฝึกหัด | ไฟล์ | โมเดล | วิธีรัน |
|---|---|---|---|
| 1. เว็บขายรถยนต์ | `cars.html`, `cars.json` | – (ดึงข้อมูล JSON ด้วย `fetch`) | http://localhost:8080/cars.html |
| 2. จำแนกภาพ | `mobilenet.html` | [MobileNet v2](https://github.com/tensorflow/tfjs-models/tree/master/mobilenet) (TensorFlow.js) | http://localhost:8080/mobilenet.html |
| 3. ตรวจจับเสื้อผ้าจากรูป | `fashion.py` | [yolos-fashionpedia](https://huggingface.co/valentinafeve/yolos-fashionpedia) | `python fashion.py test.jpg` |

### วิธีรันแบบฝึกหัดที่ 3 (Python)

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
ผลลัพธ์จะถูกบันทึกที่ `screenshots/ex3-fashion.jpg` (แนะนำ Python 3.12)

### ภาพผลการทำงานของแบบฝึกหัด

| แบบฝึกหัดที่ 1 | แบบฝึกหัดที่ 2 | แบบฝึกหัดที่ 3 |
|---|---|---|
| ![](screenshots/ex1-cars.png) | ![](screenshots/ex2-mobilenet.png) | ![](screenshots/ex3-fashion.jpg) |

---

## 📁 โครงสร้างโฟลเดอร์

```
Chapter6/
├── depth.html           # ⭐ Homework – Depth Estimation (ไฟล์หลัก)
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
