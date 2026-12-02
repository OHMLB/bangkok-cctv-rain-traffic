# คู่มือแก้ป้ายรถ (Vehicle label correction) — สำหรับเพื่อนที่มารับงานต่อ

> เป้าหมาย: ให้มี**ป้ายที่คนตรวจแล้วจริง** เพื่อจะตอบอาจารย์ได้ว่า "โมเดลนับรถเราเทรนจากป้ายที่เราทำเอง" และตัวเลขที่วัดได้เชื่อถือได้
> **สถานะ (2 ธ.ค.): งานเสริม** ทีมตัดสินใจใช้ audit ของ Claude เป็น ground truth ไปก่อน ทำคู่มือนี้เฉพาะถ้ามีเวลาเหลือ
> เวลาที่ใช้: **val 200 ภาพ ประมาณ 2–3 ชม.** (สำคัญที่สุด) + train ถ้ามีเวลา ประมาณ 30–40 วินาทีต่อภาพ

## สถานะตอนนี้

| ชุด | ที่อยู่ | สถานะ |
|---|---|---|
| v1 (teacher YOLO11x ดิบ ๆ) | `labels/vehicles/` | ❌ ห้ามใช้ต่อ: "truck" ผิด 79% และมอเตอร์ไซค์หายไป 80% |
| v2 (teacher ที่ปรับปรุงแล้ว) | `labels/vehicles_v2/` | ✅ ใช้เทรน student v2 อยู่ตอนนี้ ยังเป็น pseudo-label |
| val ที่ Claude ตรวจแล้ว | `labels/vehicles_audited/labels/val/` + `labels/audit/val_audit.txt` | 🟡 แก้คลาสและลบกล่องผิดแล้ว **แต่รถที่ teacher มองไม่เห็นยังไม่มีกล่อง** (มีแค่จำนวน) |

## นิยามคลาส (สำคัญมาก ต้องใช้แบบเดียวกันทั้งทีม)

| id | คลาส | รวม | ไม่รวม |
|---|---|---|---|
| 0 | **car** | เก๋ง, SUV, **กระบะ**, **รถตู้**, แท็กซี่, ตุ๊กตุ๊ก, สองแถวเล็ก | |
| 1 | **motorcycle** | มอเตอร์ไซค์ทุกแบบ (**วาดกล่องคลุมทั้งคนขี่และรถ**) | จักรยาน, คนเดินเท้า |
| 2 | **bus** | รถเมล์, รถบัส, รถทัวร์, มินิบัสขนาดใหญ่ | รถตู้ (นับเป็น car) |
| 3 | **truck** | รถบรรทุก 6 ล้อขึ้นไป, รถตู้ทึบขนของ, รถโม่ปูน, รถดั๊มพ์, รถขยะ | **กระบะ (นับเป็น car)** |

กฎทั่วไป
- รถที่ถูกบังเกิน 70% หรือเล็กกว่าประมาณ 6 px → ไม่ต้องวาด
- รถที่จอดริมถนนให้วาดด้วย
- รถที่อยู่บนสะพานลอยหรือทางด่วนที่เห็นในภาพ ให้วาดด้วย
- ภาพเสีย (noise สีเทา, ภาพขาว) → ลบกล่องทั้งหมด แล้วจดชื่อไฟล์ไว้

## ขั้นตอน (Label Studio — ฟรี รันในเครื่อง)

```bash
.venv/bin/pip install label-studio
.venv/bin/python -m src.cctv.labeltool export --split val      # สร้าง labels/export/val_tasks.json (มีกล่อง v2 วาดไว้ให้แล้ว)
LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=$PWD .venv/bin/label-studio
```

1. สร้าง Project → Labeling Setup → เลือก "Object Detection with Bounding Boxes" แล้ววาง config จาก `labels/export/label_config.xml`
2. Import ไฟล์ `labels/export/val_tasks.json` (กล่องจาก teacher v2 จะขึ้นเป็น pre-annotation)
3. แก้ทีละภาพ: **ลบ**กล่องผิด, **เปลี่ยนคลาส**ที่ผิด, **วาดเพิ่ม**รถที่ขาด (ดูได้จาก `labels/audit/val_audit.txt` ว่าแต่ละภาพขาดอะไร)
4. Export → "JSON-MIN" หรือ "JSON" → บันทึกเป็น `labels/export/val_done.json`
5. แปลงกลับเป็น YOLO แล้วเทรนใหม่:

```bash
.venv/bin/python -m src.cctv.labeltool import --split val --file labels/export/val_done.json   # → labels/vehicles_human/
.venv/bin/python -m src.cctv.detect train_v2 evaluate_v2 infer_v2
.venv/bin/python run_pipeline.py --from aggregate
```

**ถ้าใช้ CVAT หรือ Roboflow แทน:** ทั้งสองตัวรับ format YOLO 1.1 ตรง ๆ ได้ ให้ zip โฟลเดอร์ `labels/vehicles_v2/{images,labels}/val` + `data.yaml` แล้ว import แก้เสร็จ export เป็น YOLO แล้ววางทับใน `labels/vehicles_human/labels/val/`

## แบ่งงาน (แนะนำ 3 คน)
- คนละประมาณ 67 ภาพ ตามลำดับชื่อไฟล์ (ภาพเรียงตามกล้องอยู่แล้ว)
- ภาพ #170–179 และ #190–199 รถแน่นหรืออยู่ไกลมาก ถ้าไม่มีเวลาข้ามได้ ใน `val_audit.txt` ติดป้ายไว้ว่า `D` อยู่แล้ว
- ทำ val ให้เสร็จก่อน train เพราะ **val คือสิ่งที่ใช้รายงานตัวเลข** ส่วน train ช่วยให้โมเดลดีขึ้นแต่ไม่บังคับ
