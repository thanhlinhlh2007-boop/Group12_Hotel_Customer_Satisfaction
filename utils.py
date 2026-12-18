import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score, confusion_matrix
from sklearn.inspection import permutation_importance

def check_labels(frame):
    """Kiểm tra nhãn và ngày trước khi tính lịch sử hoặc chia tập."""
    assert frame[['review_date','hotel_key','low_rating','rating_normalized']].notna().all().all()
    assert frame.review_date.eq(frame.review_date.dt.normalize()).all()
    assert frame.low_rating.eq(frame.rating_normalized.lt(6)).all()

def errors_table(y, pred):
    """Đặt tên hàng và cột để tránh đọc ngược FP và FN."""
    return pd.DataFrame(confusion_matrix(y,pred,labels=[0,1]),
        index=['Thực 0','Thực 1'],columns=['Đoán 0','Đoán 1'])

def importance_f1(model,X,y):
    """Tráo từng cột gốc 3 lần, đo mức giảm F1 trung bình trên tập kiểm tra."""
    p=permutation_importance(model,X,y,scoring='f1',n_repeats=3,random_state=42)
    return pd.Series(p.importances_mean,index=X.columns)

def distributions(data,name):
    """Xem histogram và boxplot của hồ sơ khách sạn trước chuẩn hóa."""
    cols=['avg_rating','low_rating_rate','rating_std','review_count']
    fig,ax=plt.subplots(2,4,figsize=(14,4),height_ratios=[3,1],sharex='col')
    for i,col in enumerate(cols):
        x=data[col]
        ax[0,i].hist(x,bins=24,color='#16796e')
        ax[0,i].set_title(f'{col} | skew={x.skew():.2f}')
        ax[1,i].boxplot(x,vert=False)
        ax[1,i].set_yticks([])
    ax[0,0].set_ylabel('Số hồ sơ')
    fig.suptitle(name+' • trước log và chuẩn hóa')
    fig.tight_layout()
    plt.show()

def ward_grid(X):
    """Đánh giá Ward độc lập trên cùng dải k đã thử với K-Means."""
    return pd.Series({k:silhouette_score(X,AgglomerativeClustering(n_clusters=k,linkage='ward').fit_predict(X))
                      for k in range(2,min(9,len(X)))})
