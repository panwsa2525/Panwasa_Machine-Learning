# ML03_Coastal_Tide_Advisor

**Coastal Tide Advisor** เป็นโปรเจกต์ Python ที่ใช้ **Decision Tree** เพื่อจำแนกความเหมาะสมในการทำกิจกรรมชายฝั่งจากข้อมูลระดับน้ำทะเลและสภาพอากาศรายชั่วโมงออกเป็น 3 ระดับ ได้แก่ **Safe-Stroll**, **Breeze-Watch** และ **Stay-Inland** โดยครอบคลุมตั้งแต่การดึงข้อมูลจริง การสำรวจข้อมูล การเตรียมข้อมูล การฝึกสอนโมเดล การปรับจูนพารามิเตอร์ ไปจนถึงการทดสอบและบันทึกผลเป็นไฟล์ `.csv` พร้อมกราฟ

## ผังการทำงาน (Pipeline Flowchart)

```mermaid
flowchart TD
    A["เริ่มต้น: init_shore_dirs.py"] --> B["fetch_open_meteo_shore.py<br/>ดึงข้อมูล Open-Meteo (Marine + Weather)"]
    B --> C["shore_ingest.py<br/>shore_data/tide_mood_records.csv"]
    C --> D["tide_prep.py<br/>ทำความสะอาด, แบ่ง Stratified 80/20, เติมค่าว่าง"]
    D --> E["coast_eda.py<br/>กราฟสัดส่วนคลาสและ Correlation"]
    D --> F["base_tide_tree.py<br/>โมเดล Decision Tree ตั้งต้น"]
    D --> G["tune_tide_tree.py<br/>Depth Curve และ GridSearchCV"]
    F --> H["eval_tide_models.py<br/>เปรียบเทียบผลและ Confusion Matrix"]
    G --> H
    H --> I["เติมผลลัพธ์ใน README.md และจบการทำงาน"]
```

## ชุดข้อมูลและการตั้งค่าการทดลอง

| หัวข้อ | รายละเอียด |
| :--- | :--- |
| ชุดข้อมูล | Open-Meteo Marine API & Weather API (เกาะสีชัง, เกาะแสมสาร, เกาะเสม็ด) |
| ข้อมูลดิบ | ข้อมูลทะเลและอากาศรายชั่วโมง (ย้อนหลัง 14 วัน + พยากรณ์ 7 วัน รวม 3 พิกัด) |
| ค่าที่หายไป | คัดแถวที่ขาดตัวแปรหลักออกหลังดึงข้อมูล และเติม median แยกหลังแบ่ง Train/Test |
| การเตรียมข้อมูล | รวมข้อมูล ลบแถวซ้ำ แปลงฟีเจอร์เป็นตัวเลข และแบ่งแบบ Stratified |
| ฟีเจอร์ | `tide_level_m`, `swell_period_s`, `wind_gust_kmh`, `foot_traffic_idx`, `hour_of_day`, `cloud_cover_pct` |
| ป้ายกำกับคลาส | `Safe-Stroll`, `Breeze-Watch`, `Stay-Inland` (อิงเกณฑ์ทดลองของรายวิชา) |
| แบ่ง Train / Test | 80 / 20 แบบ Stratified (`random_state=42`) |
| อัลกอริทึม | `DecisionTreeClassifier` (`random_state=42`) |
| โมเดล | Baseline (ค่าเริ่มต้น) เทียบกับ Tuned (`GridSearchCV`) |
| การปรับจูน | `GridSearchCV` แบบ 5-fold StratifiedKFold, `scoring="f1_macro"` |
| ตัวชี้วัด | Accuracy, Precision, Recall, F1 (macro), Depth, Leaves และ Confusion Matrix |

## โครงสร้างโปรเจกต์

```text
ML03_Coastal_Tide_Advisor/
├── launch_advisor.py
├── init_shore_dirs.py
├── fetch_open_meteo_shore.py
├── shore_ingest.py
├── tide_prep.py
├── coast_eda.py
├── base_tide_tree.py
├── tune_tide_tree.py
├── eval_tide_models.py
├── requirements.txt
├── shore_data/
├── metrics_csv/
├── tide_plots/
└── dt_artifacts/
```

## ประสิทธิภาพการจำแนกประเภท

| โมเดล | Accuracy | Precision | Recall | F1 | Depth | Leaves |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Decision Tree, baseline | TBD | TBD | TBD | TBD | TBD | TBD |
| Decision Tree, tuned | TBD | TBD | TBD | TBD | TBD | TBD |

### รายละเอียดรายคลาสของโมเดล Tuned

| คลาส | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: |
| Safe-Stroll | TBD | TBD | TBD |
| Breeze-Watch | TBD | TBD | TBD |
| Stay-Inland | TBD | TBD | TBD |

**สรุปผล:** เติมค่าจริงหลังรัน `python launch_advisor.py` จาก `metrics_csv/tide_06_model_compare.csv` และ `metrics_csv/tide_06_report_tuned.csv`

## การปรับจูนพารามิเตอร์

- **พารามิเตอร์ที่ดีที่สุด:** เติมจาก `metrics_csv/tide_05_grid_best.csv` หลังรันจริง
- **ข้อสรุป:** การจำกัดขนาดต้นไม้ด้วย `max_depth` และเงื่อนไขใบช่วยลดความซับซ้อนและเปรียบเทียบความเสถียรระหว่างชุด Train และ Test ได้ชัดเจนขึ้น

## เทคโนโลยีที่ใช้

- **Python** · **NumPy** · **Pandas** · **Scikit-learn** · **Matplotlib** · **Joblib**
## Model Evaluation & Results

- **Data Pipeline:** ดึงข้อมูลจาก Open-Meteo (`shore_data/tide_mood_records.csv`) และรันครบทุกขั้นตอนผ่าน `launch_advisor.py`
- **Best Hyperparameters:** `criterion='gini'`, `max_depth=4`, `min_samples_leaf=1`, `min_samples_split=2`, `class_weight=None`
- **Cross-Validation (`cv_f1_macro`):** `0.9766`
- **Tree Structure:** `depth=2`, `n_leaves=3`

### Baseline vs. Tuned Summary

| Model | Accuracy | Precision | Recall | F1 | Depth | Leaves |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 1.0 | 1.0 | 1.0 | 1.0 | 2 | 3 |
| tuned | 1.0 | 1.0 | 1.0 | 1.0 | 2 | 3 |

### Classification Report (Test Set, n = 34)

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| calm | 1.0 | 1.0 | 1.0 | 8 |
| moderate | 1.0 | 1.0 | 1.0 | 15 |
| rough | 1.0 | 1.0 | 1.0 | 11 |
| macro avg | 1.0 | 1.0 | 1.0 | 34 |
| weighted avg | 1.0 | 1.0 | 1.0 | 34 |

> Note: คะแนนบนชุดทดสอบอยู่ที่ `1.0` ทั้ง baseline และ tuned จึงอ้างอิง `cv_f1_macro = 0.9766` ประกอบเพื่อความโปร่งใสของผลลัพธ์
## Model Evaluation & Results

- **CV F1-Macro (`mean_test_score`):** `0.9766` (`± 0.0327`, rank `1` จากแถว `cv_results_` ที่ตรวจสอบ)
- **Selected Tree / Tuned Summary:** `depth=2`, `n_leaves=3`, `criterion='gini'`, `max_depth=4`, `min_samples_leaf=1`, `min_samples_split=2`, `class_weight=None`
- **Test Set (`n = 34`):** baseline และ tuned ได้ accuracy / precision / recall / f1 = `1.0` (`calm=8`, `moderate=15`, `rough=11`)

> Note: ผลทดสอบ `1.0` ควรอ่านควบคู่กับ `cv_f1_macro = 0.9766` และกติกาการสร้าง `mood_class` เพื่อกันความเข้าใจผิดเรื่อง overfitting