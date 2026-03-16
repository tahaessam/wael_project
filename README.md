# wael_project

## 🧩 نظرة عامة
هذا المشروع يحتوي على ملف بيانات (CSV) وتحليل بسيط في Jupyter Notebook (`Untitled-1.ipynb`).

العمل الموجود في المشروع:
- قراءة الملف `customer_service_interactions.csv`
- فحص القيم الناقصة وأنواع الأعمدة
- رسم Boxplots للأعمدة الرقمية
- إزالة القيم الشاذة (outliers) باستخدام طريقة IQR
- رسم خريطة الارتباط (correlation heatmap)
- اختيار أفضل الميزات (feature selection) باستخدام `SelectKBest` من Scikit-learn

---

## 🚀 كيف تشغّل المشروع
### 1) إعداد بيئة Python
يفضل إنشاء بيئة افتراضية (virtual environment) لتثبيت المتطلبات دون التأثير على النظام:

```powershell
cd d:\wael_project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2) تثبيت المتطلبات

```powershell
pip install -r requirements.txt
```

### 3) تشغيل Jupyter Notebook

```powershell
python -m notebook
```

ثم افتح الملف:
- `Untitled-1.ipynb`

### 4) تشغيل الخلايا
قم بتشغيل الخلايا واحدة واحدًا أو (Run All) من قائمة Jupyter Notebook.

---

## 📌 ملاحظات
- اگر حبيت تحدد عمود الهدف (target) يدويًا، افتح الخلية التي تحتوي على "SelectKBest" وغير قيمة `preferred_targets` أو اضبط عمود الـ target صراحة.
- الملف `customer_service_interactions.csv` هو مصدر البيانات الوحيد الموجود حالياً.

---

## ✅ الملفات المهمة في المشروع
- `customer_service_interactions.csv` — ملف البيانات
- `Untitled-1.ipynb` — الـ notebook الذي يحتوي على الكود والتحليل
- `requirements.txt` — مكونات المشروع
