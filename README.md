# Bangkok CCTV: ฝน × รถติด

โปรเจกต์วิชา 2110531 Data Science and Data Engineering (ส่ง **อาทิตย์ 6 ธ.ค. 2026**)

ใช้ภาพจากกล้อง CCTV 100 ตัวในกรุงเทพ (25–31 ส.ค. 2026, ภาพทุก 10 นาที, 61,319 ภาพ) เป็น**ทั้งเครื่องวัดฝนและเครื่องวัดรถติด** แล้วตอบคำถามว่าฝนเปลี่ยนการจราจรอย่างไร

> รายละเอียดเต็ม (ตัวเลขทุกตัว วิธีทำ ข้อควรระวังเวลาพูดในวิดีโอ) อยู่ใน [HANDOFF.md](HANDOFF.md) อ่านไฟล์นั้นก่อนทำสไลด์หรือวิดีโอ

## ผลหลัก

**หัวข้อ 1 ฝน × รถติด** (FE regression: camera + hour + date fixed effects, SE clustered by camera)
- ฝนทำให้**ชั่วโมงเร่งด่วนแน่นขึ้น +5.3%** (p=0.03) โดยรถยนต์ในภาพเพิ่ม **+8.3%** (p=0.003)
- แต่**นอกเวลาเร่งด่วนโล่งลง −4.8%** (p=0.04) ผลนี้ยังเห็นเมื่อใช้ฝนจาก Open-Meteo แทน
- ผลชั่วโมงเร่งด่วนกระจุกที่ถนนกลุ่ม "all-day busy" (+8.4%)

**หัวข้อ 13 กล้องเป็นเครื่องวัดฝน**
- กล้องจัดอันดับวันที่ฝนหนักสุด (29 ส.ค.) ตรงกับ Open-Meteo
- วันที่กล้องเห็นถนนเปียก มีเรื่องร้องเรียนน้ำท่วมใน Traffy มากกว่าวันแห้งประมาณ 2.4 เท่า
- ถนนเปียกค้าง median 30 นาทีหลังฝนเริ่ม จุดที่แห้งช้าสุดคือแยกสุรศักดิ์ (105 นาที)

**ตรวจทานป้ายรถ (cross-check)**
- ตรวจภาพ val ทั้ง 200 ภาพทีละภาพ พบว่าป้าย "truck" ของ YOLO11x ผิด 79% และมอเตอร์ไซค์ถูกนับแค่ 20%
- แก้แล้วเทรนโมเดลใหม่ (v2) นับรถคลาดเคลื่อนเหลือ **1.94 คันต่อภาพ** (baseline 4.95, v1 2.88)
- ผลชุดเก่าที่ล้มแล้วและ**ห้ามใช้**: รถบัส +18%, รถบรรทุก −12%, มอเตอร์ไซค์ −52%, ความแน่นรวม −6.2%

## ทำอะไรไปแล้ว

| ส่วน | สถานะ | ไฟล์ |
|---|---|---|
| Data engineering: index ภาพ คัดภาพเสีย (blank 514, frozen 580) รวมเป็นตาราง 10 นาที โหลดเข้า DuckDB | เสร็จ | `src/cctv/ingest.py`, `aggregate.py` |
| Pipeline: รันทั้งหมดด้วยคำสั่งเดียว และมี Airflow DAG | เสร็จ | `run_pipeline.py`, `dags/cctv_pipeline.py` |
| Web scraping 5 แหล่ง: Open-Meteo, Traffy Fondue, OSM Overpass, Nominatim, Sunrise-Sunset | เสร็จ | `src/cctv/scrape.py` → `data/external/` |
| โมเดล B ถนนเปียก/แห้ง: ResNet50 embedding + logistic regression (AUC 0.87, กลางวัน 0.89) | เสร็จ | `src/cctv/wet.py` |
| โมเดล A นับรถ: YOLO11x teacher → fine-tune YOLO11n student + crop classifier แก้คลาส truck | เสร็จ (v2) | `detect.py`, `truck_reclass.py` |
| ตรวจทานป้ายรถ val 200 ภาพ แล้วประเมินทุกโมเดลกับป้ายที่ตรวจแล้ว | เสร็จ (ตรวจโดย Claude) | `audit.py`, `labels/audit/` |
| วิเคราะห์หัวข้อ 13 และหัวข้อ 1 + จัดกลุ่มกล้องด้วย k-means | เสร็จ | `analysis_rain.py`, `analysis_traffic.py` |
| BI dashboard: Streamlit 2 หน้า (สถานการณ์รายวัน · ฝนกับรถทั้งสัปดาห์) | เสร็จ | `dashboard/main.py` |

## ต้องทำอะไรต่อ

| # | งาน | เวลาโดยประมาณ |
|---|---|---|
| 1 | **เกลา dashboard**: ใส่ภาษาไทย จัดสีและ layout เพิ่มกราฟของกล้องที่คลิก และตัวกรองตามกลุ่มถนน | ครึ่งวัน |
| 2 | **สไลด์ + architecture diagram** (วาดจาก DAG) แล้ว export เป็น PDF ตัวเลขอยู่ใน HANDOFF ข้อ 6 กราฟอยู่ใน `reports/figures/` | ครึ่งวัน |
| 3 | **วิดีโอ 15 นาที** อัป YouTube: ข้อมูลและแหล่ง scrape → แต่ละ component → demo dashboard + อินไซท์ | 1 วัน |
| 4 | **ส่งงาน**: Google Drive แบบ "Anyone with the link" (code + สไลด์ + ลิงก์วิดีโอ) → ส่งใน MCV → โพสต์ Discord #project-showroom **เปิดลิงก์ในหน้าต่าง incognito เช็คก่อนส่ง** ถ้าเปิดไม่ได้ได้ 0 คะแนน | 30 นาที |
| เสริม | แก้ป้ายรถ val ด้วยมือตาม [labels/LABELING_GUIDE.md](labels/LABELING_GUIDE.md), สุ่มตรวจป้ายเปียก/แห้ง, กรองภาพเสียแบบ noise, scrape สถานีวัดฝน กทม. | ดู HANDOFF ข้อ 7 |

**ข้อจำกัดที่ต้องใส่ในสไลด์**
- Ground truth ของการนับรถมาจาก AI-assisted visual audit (Claude ตรวจภาพ val 200 ภาพ) ยังไม่ได้ให้คนตรวจ
- ตอนถนนเปียก โมเดลเห็นมอเตอร์ไซค์แค่ 9% (ตอนแห้ง 41%) จึงไม่สรุปเรื่องมอเตอร์ไซค์
- "จำนวนรถในภาพ" คือความหนาแน่น ไม่ใช่ปริมาณรถที่ผ่าน (flow)
- ระดับกล้อง×ชั่วโมง กล้องตรงกับ Open-Meteo น้อย (AUC 0.57) เพราะ Open-Meteo เป็นค่ากริดหยาบ

## วิธีรัน

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m src.cctv.config          # หลัง clone: แก้ path ของ symlink และ data.yaml ให้ตรงกับเครื่อง
.venv/bin/streamlit run dashboard/main.py     # เปิด dashboard ได้เลย ภาพจากกล้องในแผงขวาจะขึ้นเมื่อแตกภาพไว้ที่ data/images/ (หรือตั้ง CCTV_IMAGES)
```

ข้อมูลที่ผ่านการประมวลผลแล้ว (`data/processed/`, `data/interim/*.parquet`, `data/external/`) และโมเดลที่เราเทรน (`models/`) อยู่ใน repo แล้ว ทำให้เปิด dashboard และรันการวิเคราะห์ได้ทันที

ถ้าจะรัน pipeline เต็มหรือเทรนใหม่ ต้องมีภาพก่อน:
1. โหลด `cctv_images.zip` จากลิงก์ใน brief ของวิชา (`2110531_2026s1_Project_Grad.pdf`) มาไว้ที่ `data/raw/`
2. แตกไฟล์ไปที่ `data/images/` แล้วรัน

```bash
.venv/bin/python run_pipeline.py                      # ทั้งหมด
.venv/bin/python run_pipeline.py --from rain          # เฉพาะการวิเคราะห์ ไม่เทรนใหม่
.venv/bin/python run_pipeline.py --only traffic       # ขั้นเดียว
.venv/bin/python run_pipeline.py --only aggregate     # สร้าง data/processed/cctv.duckdb ใหม่ (ไม่ได้อยู่ใน git เพราะใหญ่)
```

ลำดับขั้น: `ingest → scrape → wet → detect_prelabel → detect_prelabel_v2 → truck_reclass → detect_train → detect_eval → detect_infer → rain → aggregate → traffic`

อย่ารัน `detect_prelabel` หรือ `detect_prelabel_v2` ซ้ำโดยไม่จำเป็น เพราะจะลบแล้วสร้างโฟลเดอร์ป้ายใหม่

## โครงสร้าง

```
run_pipeline.py          รัน pipeline ทั้งหมด
dags/                    Airflow DAG
src/cctv/                โค้ดทุกขั้น (ingest, scrape, wet, detect, truck_reclass, audit, labeltool, analysis_*, aggregate)
dashboard/main.py        Streamlit dashboard (page_day.py, page_week.py, common.py; ผลโมเดลของหน้าสัปดาห์สร้างด้วย build_rain_effect.py)
labels/                  ป้ายรถ (v1, v2, audited), ผล audit, ป้ายเปียก/แห้ง, คู่มือแก้ป้าย
models/                  โมเดลที่เทรนแล้ว (YOLO11n v1/v2, wet classifier)
reports/                 findings_*.json, metrics, figures/
data/                    external (scrape), interim, processed
```
