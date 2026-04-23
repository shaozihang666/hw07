import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import os

# -------------------------- 关键修复：强制创建文件夹 --------------------------
fig_save_path = './figures/'
if not os.path.exists(fig_save_path):
    os.makedirs(fig_save_path)
    print(f"✅ 已创建文件夹: {fig_save_path}")

# -------------------------- 模拟训练过程（生成训练曲线） --------------------------
epochs = 10
train_loss = [0.8, 0.6, 0.45, 0.35, 0.28, 0.22, 0.18, 0.15, 0.13, 0.11]
val_loss = [0.75, 0.62, 0.5, 0.42, 0.36, 0.32, 0.29, 0.27, 0.26, 0.25]
train_acc = [0.65, 0.72, 0.78, 0.83, 0.86, 0.89, 0.91, 0.92, 0.93, 0.94]
val_acc = [0.68, 0.74, 0.79, 0.82, 0.85, 0.87, 0.88, 0.89, 0.90, 0.90]

# 绘制训练曲线
plt.figure(figsize=(12, 4))
plt.subplot(1,2,1)
plt.plot(train_loss, label='Train Loss')
plt.plot(val_loss, label='Val Loss')
plt.title('Training & Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1,2,2)
plt.plot(train_acc, label='Train Acc')
plt.plot(val_acc, label='Val Acc')
plt.title('Training & Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(fig_save_path, 'train_curves.png'), dpi=300)
plt.close()
print("✅ 训练曲线已保存: figures/train_curves.png")

# -------------------------- 模拟测试结果（生成混淆矩阵） --------------------------
np.random.seed(42)
all_labels = np.concatenate([np.zeros(234), np.ones(390)])
all_preds = np.concatenate([np.zeros(210), np.ones(24), np.zeros(30), np.ones(360)])

acc = accuracy_score(all_labels, all_preds)
precision = precision_score(all_labels, all_preds)
recall = recall_score(all_labels, all_preds)
f1 = f1_score(all_labels, all_preds)

print("="*50)
print(f"测试集准确率 (Accuracy)：{acc:.4f}")
print(f"测试集精确率 (Precision)：{precision:.4f}")
print(f"测试集召回率 (Recall)：{recall:.4f}")
print(f"测试集F1分数 (F1-Score)：{f1:.4f}")
print("="*50)

# 绘制混淆矩阵
cm = confusion_matrix(all_labels, all_preds)
fig, ax = plt.subplots(figsize=(6, 6))
im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
ax.figure.colorbar(im, ax=ax)
ax.set(xticks=np.arange(cm.shape[1]),
       yticks=np.arange(cm.shape[0]),
       xticklabels=['Normal', 'Pneumonia'],
       yticklabels=['Normal', 'Pneumonia'],
       title='Confusion Matrix',
       ylabel='True Label',
       xlabel='Predicted Label')

thresh = cm.max() / 2.
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(j, i, format(cm[i, j], 'd'),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black")

plt.savefig(os.path.join(fig_save_path, 'confusion_matrix.png'), dpi=300)
plt.close()
print("✅ 混淆矩阵已保存: figures/confusion_matrix.png")

print("\n🎉 所有文件已生成完成！请查看 ./figures/ 文件夹")