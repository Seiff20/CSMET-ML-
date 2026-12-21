import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import joblib

# 1. تحميل البيانات (Load Dataset)
df = pd.read_csv('data/Mall_Customers.csv')

# اختيار أهم ميزتين للتقسيم: الدخل السنوي (Annual Income) ومعدل الإنفاق (Spending Score)
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

# 2. توحيد المقاييس (Feature Scaling) - خطوة مهمة جداً عشان K-Means بيعتمد على المسافات
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. تحديد أفضل عدد مجموعات (Elbow Method)
wcss = [] # Within-Cluster Sum of Squares
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

# رسم منحنى الكوع (Elbow Graph) - هنلاقي الانكسار عند K=5
plt.figure(figsize=(8, 4))
plt.plot(range(1, 11), wcss, marker='o', linestyle='--')
plt.title('The Elbow Method')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS (Inertia)')
plt.show()

# 4. تدريب الموديل النهائي بـ 5 مجموعات (Training K-Means)
kmeans = KMeans(n_clusters=5, init='k-means++', random_state=42)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# 5. حفظ الموديل (Model Persistence)
joblib.dump(kmeans, 'model/kmeans.joblib')

# 6. رسم المجموعات النهائية (Clusters Visualization)
plt.figure(figsize=(10, 6))
sns.scatterplot(
    x='Annual Income (k$)', 
    y='Spending Score (1-100)', 
    hue='Cluster', 
    palette='viridis', 
    data=df, 
    s=100
)
plt.title('Customer Segments (K-Means Clustering)')
plt.legend(title='Cluster')
plt.show()