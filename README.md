# ML-02-Clustering

**ECG Clustering** เป็นโปรเจกต์ Python ที่ใช้อัลกอริทึม **K-Means** ในการจัดกลุ่มสัญญาณการเต้นของหัวใจ (ECG) จากชุดข้อมูล PTB-DB (`ptbdb_normal.csv` และ `ptbdb_abnormal.csv`) โดยครอบคลุมตั้งแต่การโหลดข้อมูล การเตรียมข้อมูล การปรับสเกลและลดมิติ การจัดกลุ่ม การประเมินผล และการปรับจูนพารามิเตอร์ พร้อมบันทึกผลลัพธ์เป็นไฟล์ `.csv` และแสดงผลด้วยกราฟ

## การตั้งค่าชุดข้อมูลและการทดลอง (Dataset and Experiment Setup)

| รายการตั้งค่า | รายละเอียด |
| :--- | :--- |
| ชุดข้อมูล (Dataset) | PTB Diagnostic ECG Database (Kaggle ECG Heartbeat Categorization Dataset) |
| ไฟล์ข้อมูล | `ptbdb_normal.csv` (`0` = ปกติ), `ptbdb_abnormal.csv` (`1` = ผิดปกติ) ในโฟลเดอร์ `ECG-Dataset/` |
| รูปแบบสัญญาณ | สัญญาณคลื่นไฟฟ้าหัวใจแต่ละรอบ (heartbeat) ประกอบด้วยคอลัมน์ฟีเจอร์และคอลัมน์ป้ายกำกับคลาส |
| การเตรียมข้อมูล (Preprocessing) | จัดการค่าที่ผิดปกติหรือไม่จำกัด (`NaN`, `inf`) และลดมิติข้อมูลด้วย PCA (กำหนดจำนวนคอมโพเนนต์ได้) |
| การปรับสเกล (Scaling) | `StandardScaler` (ค่าเฉลี่ย 0, ส่วนเบี่ยงเบนมาตรฐาน 1; สามารถเลือกปิดด้วย `--no-scale`) |
| อัลกอริทึม | K-Means (`k-means++`, `n_init=10`, `max_iter=300`, `random_state=42`) |
| โมเดล / ค่า `k` | `k = 2` (ปกติ เทียบกับ ผิดปกติ) และช่วงค่า `k` ที่ทดลอง (`2–6` หรือกำหนดผ่าน `--k-list`) |
| การเลือกค่า `k` | วิธี Elbow (`inertia`) ร่วมกับ Silhouette Score |
| การแสดงผลกราฟ | กราฟกระจายตัว PCA 2 มิติ (`PC1` + `PC2`) เทียบกับป้ายกำกับจริง กราฟปรับจูนค่า `k` กราฟตัวชี้วัด และกราฟรูปคลื่นเฉลี่ยแต่ละกลุ่ม |

## โครงสร้างโปรเจกต์ (Project Structure)

```text
ECG-Clustering/
├── k_cluster_run.py      # รันกระบวนการจัดกลุ่มทั้งหมดตั้งแต่ต้นจนจบ
├── load_data.py          # โหลดชุดข้อมูล ECG (ptbdb_normal.csv, ptbdb_abnormal.csv) และป้ายกำกับ
├── preprocess.py         # ทำความสะอาดข้อมูล ปรับสเกล และทำ PCA
├── k_mean.py             # รันการจัดกลุ่มด้วย K-Means บนข้อมูล ECG ที่เตรียมไว้
├── evaluation.py         # ประเมินผลการจัดกลุ่มด้วย Silhouette Score, Purity, ARI และ NMI
├── tune_kmean.py         # ปรับจูนพารามิเตอร์ (k, init, n_init) และบันทึกผลลัพธ์
├── plot_result.py        # สร้างและบันทึกกราฟผลลัพธ์ลงในโฟลเดอร์ figures/
├── requirements.txt      # รายการไลบรารี Python ที่ต้องใช้
├── ECG-Dataset/          # ไฟล์ชุดข้อมูลต้นฉบับ (ptbdb_normal.csv, ptbdb_abnormal.csv)
├── results/              # ไฟล์ .csv ที่บันทึกผลการจูน ค่าตัวชี้วัด และผลการจัดกลุ่ม
└── figures/              # ไฟล์กราฟ .png ที่สร้างขึ้นจากการประเมินและการแสดงผล
```

## ผลการประเมินการจัดกลุ่ม (Clustering Performance)

> อัปเดตค่าในตารางจากไฟล์ `results/evaluation_metrics.csv` และ `results/tuning_k_results.csv` หลังจากรัน `k_cluster_run.py`

| โมเดล | เปรียบเทียบกับ | Silhouette | Purity | ARI | NMI |
| :--- | :--- | :---: | :---: | :---: | :---: |
| K-Means, `k = 2` | ปกติ vs. ผิดปกติ | `[ค่าจาก CSV]` | `[ค่าจาก CSV]` | `[ค่าจาก CSV]` | `[ค่าจาก CSV]` |
| K-Means, `k = [ค่า k อื่น]` | ปกติ vs. ผิดปกติ | `[ค่าจาก CSV]` | `[ค่าจาก CSV]` | `[ค่าจาก CSV]` | `[ค่าจาก CSV]` |

**สรุปผลการจัดกลุ่ม:** `[สรุปผลลัพธ์หลังรันจริง เช่น ค่า k ที่เหมาะสมที่สุด การเปรียบเทียบค่า Silhouette, Purity, ARI และ NMI และการแยกกลุ่มสัญญาณ ECG ปกติกับผิดปกติ]`

## การปรับจูนพารามิเตอร์ของ K-Means (Fine-Tuning K-Means Parameters)

| พารามิเตอร์ | ค่าที่ทดลอง | ผลกระทบต่อผลลัพธ์ |
| :--- | :--- | :--- |
| `scaler` | ใช้ `StandardScaler` เทียบกับ `--no-scale` | ปรับช่วงสเกลของฟีเจอร์ให้อยู่ในระดับใกล้เคียงกันก่อนคำนวณระยะห่างใน K-Means |
| `n_clusters` (`k`) | `2, 3, 4, 5, 6` (ปรับผ่าน `--k-list`) | กำหนดจำนวนกลุ่มที่ต้องการแบ่ง เปรียบเทียบด้วยค่า Inertia (Elbow) และ Silhouette Score |
| `n_init` | `5, 10, 20` | ค่าที่สูงขึ้นช่วยเพิ่มความเสถียรของผลลัพธ์และลดโอกาสติดจุดต่ำสุดเฉพาะที่ (local optima) |
| `init` | `k-means++`, `random` | `k-means++` ช่วยกระจายจุดศูนย์กลางเริ่มต้นได้ดีกว่า ทำให้ลู่เข้าสู่ผลลัพธ์ได้เสถียรและรวดเร็วขึ้น |
| `max_iter` | `300` (ปรับผ่าน `--max-iter`) | กำหนดจำนวนรอบสูงสุดของการอัปเดตจุดศูนย์กลางในแต่ละครั้งที่รัน |

**ข้อสรุปจากการปรับจูน:** `[สรุปผลลัพธ์หลังดูไฟล์ results/tuning_k_results.csv และ results/tuning_init_results.csv]`

## เทคโนโลยีที่ใช้ (Tech Stack)

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)

## การติดตั้งและใช้งานบน Windows (Installation on Windows)

รันคำสั่ง PowerShell ต่อไปนี้จากโฟลเดอร์หลักของโปรเจกต์ (`ECG-Clustering/`)

### 1. ตั้งค่าสภาพแวดล้อม (Set Up)

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### 2. ติดตั้งไลบรารี (Install)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. เตรียมชุดข้อมูล (Dataset)

ดาวน์โหลดชุดข้อมูล ECG Heartbeat Categorization Dataset (PTB-DB) จาก Kaggle และนำไฟล์มาวางไว้ที่:

```text
ECG-Dataset/ptbdb_normal.csv, ECG-Dataset/ptbdb_abnormal.csv
```

### 4. รันโปรแกรม (Run)

```powershell
.\.venv\Scripts\python.exe k_cluster_run.py
```
## ผลการทดลอง (Experimental Results)

- **ชุดข้อมูลและขนาดข้อมูล:** ข้อมูลสัญญาณ ECG (PTB-DB) เริ่มต้น `14,552` ตัวอย่าง และ `187` คุณลักษณะ (`(14552, 187)`, `y` ขนาด `(14552,)`)
- **การเตรียมข้อมูลและลดมิติ:** หลังผ่านขั้นตอน Preprocessing และลดมิติด้วย PCA เหลือ `20` คอมโพเนนต์ (`(14552, 20)`)
- **การตั้งค่าโมเดล:** ใช้ขั้นตอนวิธี K-Means Clustering โดยเลือกจำนวนกลุ่มสุดท้ายที่ `k = 2`

| ตัวชี้วัด (Metric) | ค่าที่วัดได้ | การแปลผลเบื้องต้น |
| :--- | :---: | :--- |
| **Silhouette Score** | `0.3443` | การแยกตัวของกลุ่มอยู่ในระดับปานกลางค่อนไปทางอ่อน |
| **Purity** | `0.7220` | ความบริสุทธิ์ของกลุ่มเทียบกับป้ายกำกับเดิมอยู่ที่ 72.20% |
| **ARI** | `-0.0326` | ความสอดคล้องกับป้ายกำกับเดิมใกล้เคียงการสุ่ม |
| **NMI** | `0.0247` | ข้อมูลร่วมระหว่างคลัสเตอร์และป้ายกำกับเดิมยังมีค่าน้อย |
| **Inertia** | `1638546.66` | ผลรวมระยะทางกำลังสองของข้อมูลไปยังจุดศูนย์กลางกลุ่ม |

*(ดูตารางและกราฟเพิ่มเติมได้ในโฟลเดอร์ `results/` และ `figures/`)*
## สรุป (Summary)
จากการทดลองใช้ K-Means Clustering จัดกลุ่มสัญญาณ ECG บนชุดข้อมูล PTB-DB (`14,552` ตัวอย่าง) หลังทำ Preprocessing และลดมิติด้วย PCA เหลือ `20` มิติที่ `k = 2` ได้ค่า **Purity เท่ากับ `0.7220`** และ **Silhouette Score เท่ากับ `0.3443`** ซึ่งชี้ว่าสามารถแยกโครงสร้างบางส่วนได้แต่ยังมีกลุ่มที่คาบเกี่ยวกัน ขณะที่ **ARI (`-0.0326`)** และ **NMI (`0.0247`)** มีค่าต่ำ แสดงว่าคลัสเตอร์ที่ได้ยังไม่ตรงกับป้ายกำกับเดิมทั้งหมด

- **จุดแข็ง:** มีไปป์ไลน์ครบตั้งแต่โหลดข้อมูล ปรับจูนค่า `k` ประเมินผล ไปจนถึงสร้างไฟล์ผลลัพธ์และกราฟอัตโนมัติ
- **ข้อจำกัด:** K-Means เหมาะกับกลุ่มที่กระจายตัวใกล้เคียงทรงกลมและอิงระยะทาง Euclidean ซึ่งอาจจับความซับซ้อนของรูปคลื่น ECG ได้ไม่ครบหลังลดมิติเหลือ `20` คอมโพเนนต์
- **แนวทางพัฒนาต่อ:** ทดลองอัลกอริทึมอื่น (เช่น GMM หรือ Agglomerative Clustering) ปรับจำนวนคอมโพเนนต์ PCA หรือวิธีสกัดคุณลักษณะ และตรวจสอบผลแยกตามแต่ละคลัสเตอร์ใน `results/` เพิ่มเติม

## เอกสารอ้างอิง (References)

- Kaggle ECG Heartbeat Categorization Dataset (PTB Diagnostic ECG Database): `ptbdb_normal.csv` และ `ptbdb_abnormal.csv`
- Kachuee, M., Fazeli, S., & Sarrafzadeh, M. (2018). ECG Heartbeat Classification: A Deep Transferable Representation. *arXiv preprint arXiv:1805.00794*
- Bousseljot, R., Kreiseler, D., & Schnabel, A. (1995). Nutzung der EKG-Signaldatenbank CARDIODAT der PTB über das Internet. *Biomedizinische Technik*, Band 40, Ergänzungsband 1, S. 317