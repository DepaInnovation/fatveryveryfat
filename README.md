# EvalFat AI — Vision-Only Body Composition & Clinical Body Fat Estimation

ระบบประเมินเปอร์เซ็นต์ไขมันในร่างกาย (`% Body Fat`) และองค์ประกอบร่างกายทางการแพทย์จากภาพถ่าย 2 มุม (หน้าตรง + ด้านข้าง) ด้วย MediaPipe Pose + Segmentation, Optional Depth Anything V2, และโมเดล Machine Learning (`BayesianRidge`)

## โครงสร้างโปรเจกต์

```text
code_evalfat/
├── train/
│   └── train.py          # เทรน + เทียบ 14 โมเดล (5×5 CV) + เมนูเลือก Export โมเดล
├── process/
│   ├── core.py           # แกนหลัก MediaPipe + Depth V2 + วาดรูป + สรุป result.txt
│   ├── stand.py          # โหมดยืนตรงแขนแนบลำตัว (MODE = 0)
│   └── head.py           # โหมดยกมือจับหัว (MODE = 1)
├── calculate/
│   └── calculate.py      # โหลดโมเดล + แปลงหน่วยแพทย์ (Fat Mass, FFM, FMI, FFMI) + เกณฑ์ Gallagher/Kelly + Borderline
├── detect.py             # รันวัดสัดส่วนจากรูปถ่าย 2 มุม -> results/test_N/
├── predict.py            # รันโมเดลทำนาย % Body Fat + ออกรายงานแพทย์ -> prediction.txt & clinical_report.json
├── test.py               # ชุดทดสอบอัตโนมัติ 4 เคสจำลอง (Healthy, Borderline, Obese, Out-of-Range)
├── benchmark_outputs/    # ผล Benchmark CSV, กราฟ PNG และโมเดลที่ Export พร้อมใช้งาน
├── student/Data/
│   └── final_data.csv    # ข้อมูลตารางสำหรับรัน train/train.py
└── requirements.txt
```

---

## การติดตั้งสำหรับเพื่อนในกลุ่ม (ทำครั้งเดียวหลัง `git clone`)

```bash
# 1. สร้าง Virtual Environment (แนะนำ Python 3.10–3.11)
python3 -m venv .venv

# 2. เปิดใช้งาน .venv
# macOS / Linux:
source .venv/bin/activate
# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

# 3. ติดตั้งไลบรารีทั้งหมด
python -m pip install -r requirements.txt
```

---

## วิธีใช้งาน (เรียงตามขั้นตอน)

### 1. ทดสอบว่าระบบพร้อมใช้งาน
```bash
python test.py
```

### 2. วัดสัดส่วนจากรูปถ่าย 2 มุม (`detect.py`)
1. นำรูปหน้าตรงและด้านข้างใส่ไว้ในโฟลเดอร์ `Front-Side/`
2. เปิดไฟล์ `detect.py` แล้วแก้ค่าด้านบนสุด:
   - `MODE = 0` (ยืนตรง) หรือ `MODE = 1` (ยกมือจับหัว)
   - `FRONT_IMAGE`, `SIDE_IMAGE`
   - `USER_AGE`, `USER_HEIGHT_CM`, `USER_WEIGHT_KG`
   - `USE_DEPTH_V2 = False` *(เปลี่ยนเป็น `True` หากต้องการแผนที่ความลึก 3 มิติ)*
3. รันคำสั่ง:
   ```bash
   python detect.py
   ```
   *(รอบแรกจะดาวน์โหลดไฟล์โมเดล MediaPipe `.task` เก็บไว้ใน `models/` อัตโนมัติ และเซฟผลลง `results/test_1/`, `test_2/`, ...)*

### 3. ทำนาย `% Body Fat` และออกรายงานทางการแพทย์ (`predict.py`)
```bash
python predict.py
```
- ดึงผลล่าสุดจาก `results/test_N/result.json` เข้าโมเดล `BayesianRidge (vision4_cleaned)` อัตโนมัติ
- บันทึกรายงานอ่านง่ายที่ `results/test_N/prediction.txt` และ JSON ที่ `results/test_N/clinical_report.json`

### 4. (ถ้าต้องการเทรนหรือ Export โมเดลใหม่)
```bash
python train/train.py
```
