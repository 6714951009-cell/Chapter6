# Chapter 6: การพัฒนาโปรแกรมฝั่งลูกข่ายและประเด็นที่เกี่ยวข้อง

## ผู้จัดทำ

| | |
|---|---|
| **ชื่อ-นามสกุล** | _(ใส่ชื่อ-นามสกุล)_ |
| **รหัสนักศึกษา** | 6714951009 |

---

## โครงสร้างโฟลเดอร์

```
Chapter6/
├── cars.json            # แบบฝึกหัดที่ 1 – ข้อมูลรถยนต์
├── cars.html            # แบบฝึกหัดที่ 1 – หน้าเว็บขายรถยนต์
├── mobilenet.html       # แบบฝึกหัดที่ 2 – จำแนกภาพด้วย TensorFlow.js
├── fashion.py           # แบบฝึกหัดที่ 3 – ตรวจจับเสื้อผ้าด้วย YOLOS
├── requirements.txt     # แพ็กเกจ Python สำหรับแบบฝึกหัดที่ 3
├── screenshots/         # ภาพผลการทำงาน
└── README.md
```

---

## โมเดล AI ที่ใช้

| แบบฝึกหัด | โมเดล | แหล่งที่มา |
|---|---|---|
| 1 | ไม่ใช้โมเดล AI (ดึงข้อมูล JSON) | – |
| 2 | **MobileNet v2** (ImageNet, 1,000 คลาส) | [TensorFlow.js Models](https://www.tensorflow.org/js/models?hl=th) · [@tensorflow-models/mobilenet](https://github.com/tensorflow/tfjs-models/tree/master/mobilenet) |
| 3 | **YOLOS Fashionpedia** (`valentinafeve/yolos-fashionpedia`) | [Hugging Face](https://huggingface.co/valentinafeve/yolos-fashionpedia) |

---

## รายละเอียดการทำงานของแอปพลิเคชัน

### แบบฝึกหัดที่ 1: เว็บไซต์ขายรถยนต์ (`cars.html` + `cars.json`)
หน้าเว็บแสดงรายการรถยนต์เป็นการ์ด โดยดึงข้อมูลจากไฟล์ JSON

1. `fetch('cars.json')` ส่งคำขอไปยัง local server เพื่อขอไฟล์ข้อมูล
2. `response.json()` แปลงข้อความ JSON เป็น array ของ object
3. วนลูป `forEach` สร้าง `<div class="car-card">` ให้รถแต่ละคัน (รูป ชื่อ คำอธิบาย ราคา)
4. นำการ์ดไปแสดงใน `#car-container` ซึ่งจัดเรียงด้วย CSS Flexbox
5. ถ้าโหลดข้อมูลไม่ได้ จะแสดงข้อความ error ในหน้าเว็บ (จัดการข้อผิดพลาดด้วย `.catch`)

> ต้องเปิดผ่าน local server เพราะเบราว์เซอร์ไม่อนุญาตให้ `fetch()` อ่านไฟล์ผ่าน `file://`

### แบบฝึกหัดที่ 2: จำแนกประเภทภาพบนเว็บเบราว์เซอร์ (`mobilenet.html`)
รันโมเดล AI บนเว็บเบราว์เซอร์โดยตรงด้วย TensorFlow.js ไม่ต้องเรียก API ภายนอก

1. **โหลดโมเดล:** `mobilenet.load()` ดาวน์โหลดโมเดล MobileNet v2 ที่ฝึกด้วย ImageNet Dataset
2. **รับภาพ:** ผู้ใช้เลือกรูปผ่าน `<input type="file">` แล้ว `FileReader` แปลงเป็น Data URL เพื่อแสดงตัวอย่าง
3. **ประมวลผลภาพ:** ย่อภาพเป็น 224×224 พิกเซล (ขนาดที่ MobileNet รับ) แล้วส่งเข้าโมเดล
4. **แสดงผล:** แสดงชื่อคลาส 3 อันดับแรกพร้อมเปอร์เซ็นต์ความมั่นใจ

### แบบฝึกหัดที่ 3: ตรวจจับเสื้อผ้าแบบ Real-time (`fashion.py`)
เปิดเว็บแคมแล้วตรวจจับเสื้อผ้าและเครื่องแต่งกาย 46 ประเภท (เช่น shirt, pants, shoe, bag, glasses, sleeve, pocket)

1. **โหลดโมเดล:** `AutoImageProcessor` และ `AutoModelForObjectDetection` โหลดโมเดลจาก Hugging Face
2. **อ่านภาพจากกล้อง:** `cv2.VideoCapture(0)` อ่านภาพทีละเฟรม
3. **แปลงสี:** แปลงจาก BGR (รูปแบบของ OpenCV) เป็น RGB (รูปแบบที่โมเดลต้องการ)
4. **พยากรณ์:** ส่งภาพเข้าโมเดล แล้ว `post_process_object_detection` คัดเฉพาะผลที่มีความมั่นใจ ≥ 0.7
5. **วาดผลลัพธ์:** วาดกรอบสีเขียวพร้อมชื่อวัตถุและคะแนนด้วย `cv2.rectangle` / `cv2.putText`
6. กด `q` เพื่อปิดโปรแกรม

---

## วิธีติดตั้งและการรันโปรแกรม (Setup Instructions)

### สิ่งที่ต้องมี
- Python 3.12 (แนะนำ เพราะ `torch` อาจยังไม่รองรับ Python รุ่นใหม่กว่า)
- เว็บเบราว์เซอร์ (Chrome / Edge) และอินเทอร์เน็ต (สำหรับโหลดโมเดล)
- เว็บแคม (สำหรับแบบฝึกหัดที่ 3)

### 1. Clone โปรเจกต์
```bash
git clone <ลิงก์ GitHub Repository>
cd <ชื่อ repository>/Chapter6
```

### 2. แบบฝึกหัดที่ 1 และ 2 (หน้าเว็บ)
เปิด local server ในโฟลเดอร์ `Chapter6`
```bash
python -m http.server 8080
```
จากนั้นเปิดเบราว์เซอร์:
- แบบฝึกหัดที่ 1: http://localhost:8080/cars.html
- แบบฝึกหัดที่ 2: http://localhost:8080/mobilenet.html → รอโหลดโมเดล → กด **Choose File** เลือกรูป

> ถ้า port 8080 ถูกใช้อยู่ (`WinError 10013`) ให้เปลี่ยนเป็น port อื่น เช่น `python -m http.server 5500`

### 3. แบบฝึกหัดที่ 3 (Python)

**สร้างและเปิดใช้งาน Virtual Environment**

Windows (PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\activate
```

macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
```

> ถ้า Windows ขึ้น error ว่า *running scripts is disabled* ให้รัน `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` หนึ่งครั้ง

**ติดตั้งแพ็กเกจและรันโปรแกรม**
```bash
pip install -r requirements.txt
python fashion.py
```
ครั้งแรกจะดาวน์โหลดโมเดลจาก Hugging Face (ประมาณ 100 MB) · กด `q` ที่หน้าต่างวิดีโอเพื่อออก

---

## รูปภาพผลการทำงาน (Screenshots / Demo)

### แบบฝึกหัดที่ 1: Car Marketplace
<img width="1919" height="1079" alt="Screenshot 2026-12-18 115028" src="https://github.com/user-attachments/assets/6ffff32a-ea86-47ad-9203-39306cfadcc1" />
<img width="1919" height="1079" alt="Screenshot 2026-12-18 115018" src="https://github.com/user-attachments/assets/1229db04-36f9-4d63-a616-f540272cec54" />


### แบบฝึกหัดที่ 2: TensorFlow.js Image Classification
<img width="959" height="952" alt="Screenshot 2026-12-18 120021" src="https://github.com/user-attachments/assets/b48eaaf6-d1e1-4e96-9ecc-ce526566aed1" />


### แบบฝึกหัดที่ 3: YOLOS Fashion Object Detection
![YOLOS Fashion Detection](screenshots/ex3-fashion.png)
