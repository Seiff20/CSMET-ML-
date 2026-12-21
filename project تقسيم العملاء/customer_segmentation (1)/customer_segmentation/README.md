# Customer Segmentation – K-Means (Machine Learning Project)

تقسيم العملاء إلى شرائح حسب الدخل السنوي ونقاط الإنفاق باستخدام **K-Means Clustering**،
مع واجهة ويب (Flask) لتجربة النموذج.

## خطوات التشغيل
```bash
pip install -r requirements.txt
python generate_data.py      # (اختياري) ينشئ بيانات تجريبية في data/Mall_Customers.csv
python train_model.py        # تدريب النموذج + حفظ الرسومات
python app_tkinter.py        # واجهة سطح مكتب بايثون خالص (Tkinter) - مش محتاجة متصفح
# أو واجهة الويب:
python app.py                # ثم افتح http://127.0.0.1:5000
```

## استخدام بيانات حقيقية (Kaggle: Mall Customers)
ضع الملف `Mall_Customers.csv` داخل مجلد `data/` (نفس الأعمدة) ثم شغّل `python train_model.py` مرة أخرى.

## مراحل المشروع
1. تحميل البيانات واختيار الأعمدة (Annual Income, Spending Score)
2. توحيد المقاييس StandardScaler
3. اختيار K بطريقة Elbow + Silhouette
4. تدريب K-Means (K=5)
5. تقييم النموذج بـ Silhouette Score
6. واجهة Flask: إدخال بيانات عميل جديد ومعرفة شريحته

## هيكل الملفات
- `generate_data.py` – إنشاء بيانات تجريبية
- `train_model.py` – التدريب والتقييم والرسومات
- `app_tkinter.py` – واجهة سطح مكتب (Tkinter)
- `app.py` + `templates/index.html` – واجهة ويب (Flask)
- `model/` – النموذج المحفوظ ونتائجه
- `static/` – الرسومات
