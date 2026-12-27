# งานที่ต้องทำ: สแกนตรวจสอบโครงสร้างโปรเจกต์ ชื่อไฟล์ และฐานข้อมูล (อ่านอย่างเดียว ห้ามแก้ไขไฟล์)

เรากำลังพัฒนาระบบหลักของ **EvalFat AI** (ทำเฉพาะระบบ Python Core / ML / Computer Vision **ยังไม่ต้องสร้างเว็บ, หน้า UI, Frontend หรือเซิร์ฟเวอร์**)

## กฎเหล็กเรื่องไฟล์ (ต้องปฏิบัติตามอย่างเคร่งครัด)
- **ห้ามแก้ไข ห้ามลบ ห้ามย้ายโฟลเดอร์ และห้ามเปลี่ยนชื่อ (Rename) ไฟล์เดิมที่มีอยู่เด็ดขาด**
- **ห้ามเดาชื่อไฟล์หรือ Path เอง** ให้สแกนอ่านชื่อไฟล์จริงจากในเครื่องทุกตัว (เช็กตัวพิมพ์เล็ก–พิมพ์ใหญ่ให้ตรงเป๊ะ เช่น `.XPT` กับ `.xpt`)

ให้ตรวจสอบและรายงานผลกลับมาให้ครบทั้ง 4 ข้อดังนี้ แล้ว **หยุดรอฉันยืนยันก่อนลงมือเขียนโค้ดใดๆ**:

### 1. ตรวจสอบรายชื่อไฟล์และโค้ดเดิมทั้งหมด (Exact Filenames & Paths)
- แสดงรายการโฟลเดอร์และชื่อไฟล์จริงทั้งหมดในโปรเจกต์ (ข้ามไฟล์รูปดิบจำนวนมากและไส้ใน `.venv`)
- ตรวจสอบไฟล์โค้ด Python ที่เกี่ยวข้องกับระบบ `Vision-4` เดิมทั้งหมด พร้อมระบุ **ชื่อไฟล์จริงและ Path จริง** ของแต่ละไฟล์
- สรุปให้ชัดว่า:
  - โมเดล `Vision-4` ปัจจุบันชื่อไฟล์อะไร รับฟีเจอร์อะไรบ้าง และเซฟโครงสร้างไฟล์ `.pkl`/`.joblib` ไว้แบบไหน
  - โค้ดฝั่งกล้อง (MediaPipe / Segmentation) ปัจจุบันชื่อไฟล์อะไร และสกัดค่าสัดส่วนอะไรออกมาบ้าง

### 2. ตรวจสอบสภาพแวดล้อม Python และแพ็กเกจ
- เช็กเวอร์ชัน Python ที่ใช้งานอยู่ และเวอร์ชันของไลบรารี: `scikit-learn`, `numpy`, `pandas`, `scipy`, `mediapipe`, `opencv-python`, `torch`, `torchvision`, `timm`, `transformers`, `pyreadstat`, `catboost`
- แจ้งรายการไลบรารีที่ยังขาดสำหรับการอ่านไฟล์ `.XPT` ของ NHANES หรือการรันโมเดล `face-to-bmi-vit`

### 3. ตรวจสอบชื่อไฟล์และคอลัมน์จริงในชุดข้อมูล (เช็กเฉพาะชื่อไฟล์ หัวคอลัมน์ และจำนวนแถว)
- **ชุดข้อมูล NHANES Whole-Body DXA (รอบ Cycle J):** เช็กชื่อไฟล์และ Path จริงของไฟล์กลุ่ม `J` (เช่น `DXX_J.XPT`, `BMX_J.XPT`, `DEMO_J.XPT`) และตรวจดูว่าหลังเชื่อมด้วย `SEQN` มีข้อมูลครบไม่เป็นค่าว่างกี่แถว สำหรับคอลัมน์:
  - เป้าหมาย (Target): `DXDTOPF` (% ไขมันทั้งร่างกายจากเครื่อง DXA)
  - ตัวแปร (Features): `RIDAGEYR` (อายุ), `RIAGENDR` (เพศ), `BMXBMI` (BMI), `BMXWAIST` (รอบเอว ซม.), `BMXHT` (ส่วนสูง ซม.), `BMXWT` (น้ำหนัก กก.), `RIDRETH3` (เชื้อชาติ เช็กจำนวนกลุ่มเอเชีย `== 6`)
- **ชุดข้อมูลทำนาย BMI จากภาพ 2D:** เช็กชื่อไฟล์ CSV / ไฟล์ป้ายกำกับจริงทั้งหมดในโฟลเดอร์ `VisualBMI` และ `2DIm2BMI` (รายงานชื่อไฟล์เต็ม หัวคอลัมน์ จำนวนแถว และดูว่ามีภาพทั้งใบหน้าและเต็มตัวหรือไม่)
- **ข้ามโฟลเดอร์ `ThaiData` ไปก่อน** (ยังไม่ต้องแตะ เก็บไว้ทดสอบรอบสุดท้ายทีหลัง)

### 4. ตรวจสอบโมเดล `face-to-bmi-vit`
- เช็กว่าในเครื่องมีโฟลเดอร์โค้ดหรือไฟล์ Weight ของ `face-to-bmi-vit` (`https://github.com/liujie-zheng/face-to-bmi-vit`) โหลดไว้แล้วหรือยัง และอยู่ที่ Path ไหน

**สรุปผลสแกนพร้อมตารางชื่อไฟล์จริงที่มีอยู่ทั้งหมด + เสนอรายการชื่อไฟล์ใหม่ที่จะสร้างในขั้นตอนถัดไป (ถ้าจำเป็น) แล้วหยุดรอให้ฉันอนุมัติก่อนเริ่มทำ**# EvalFat AI — Vision-Only Body Composition & Clinical Body Fat Estimation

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
