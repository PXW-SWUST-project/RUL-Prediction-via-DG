import matplotlib.pyplot as plt
import numpy as np
import math
from matplotlib import font_manager
from sklearn.metrics import mean_squared_error, mean_absolute_error

# ==================== 1. 修复样式问题 ====================
# seaborn-white 在 Matplotlib >= 3.6 中已更名为 seaborn-v0_8-white
try:
    plt.style.use('seaborn-v0_8-white')
except OSError:
    # 如果当前环境没有安装 seaborn 样式，回退到默认白底样式
    plt.style.use('default')
    print("[Warning] seaborn-v0_8-white not found, using default style.")

# ==================== 2. 字体设置 ====================
font_path = r'C:\Windows\Fonts\msyh.ttc'  # ✅ 使用原始字符串避免转义问题
chinese_font = font_manager.FontProperties(fname=font_path, size=30)

plt.figure(figsize=(7.5, 6))
plt.gcf().subplots_adjust(left=0.15, top=0.91, bottom=0.19)

# ==================== 3. 读取数据 ====================
# ✅ 使用原始字符串 r'' 防止 \t \p 等被解析为转义字符
# csv_path = (r'D:\桌面文件\五目标\0 待实现\想要域泛化\1域不变=特征解耦和数据增强\自3.0 baseline 域泛化0526+消融  phm2012 自己+AOA1.0有验证集  用于综述实验0baseline\scripts\experiments\ablation1_wo_augment_yuanshi1\20260904_105152\plots\pred_1-2.csv')
# csv_path = (r'D:\桌面文件\五目标\0 待实现\想要域泛化\1域不变=特征解耦和数据增强\自3.0 baseline 域泛化0526+消融  phm2012 自己+AOA1.0有验证集  用于综述实验0baseline\scripts\experiments\ablation1_wo_augment_yuanshi2\20260904_104605\plots\pred_2-2.csv')
csv_path1 = (r'D:\桌面文件\五目标\0 待实现\想要域泛化\1域不变=特征解耦和数据增强\用于综述\返修五个seed\自3.0 baseline 域泛化0526+消融  phm2012 自己+AOA1.0有验证集  用于综述实验0baseline\scripts\experiments\ablation1_wo_augment_yuanshi3_seed1\20261027_233238\plots\pred_3-2.csv')
# csv_path12 = (r'D:\桌面文件\五目标\0 待实现\想要域泛化\1域不变=特征解耦和数据增强\用于综述\返修五个seed\自3.0 baseline 域泛化0526+消融  phm2012 自己+AOA1.0有验证集  用于综述实验0baseline\scripts\experiments\ablation1_wo_augment_yuanshi3_seed12\20261027_233332\plots\pred_3-2.csv')
# csv_path42 = (r'D:\桌面文件\五目标\0 待实现\想要域泛化\1域不变=特征解耦和数据增强\用于综述\返修五个seed\自3.0 baseline 域泛化0526+消融  phm2012 自己+AOA1.0有验证集  用于综述实验0baseline\scripts\experiments\ablation1_wo_augment_yuanshi3_seed42\20261027_233140\plots\pred_3-2.csv')
# csv_path1995 = (r'D:\桌面文件\五目标\0 待实现\想要域泛化\1域不变=特征解耦和数据增强\用于综述\返修五个seed\自3.0 baseline 域泛化0526+消融  phm2012 自己+AOA1.0有验证集  用于综述实验0baseline\scripts\experiments\ablation1_wo_augment_yuanshi3_seed1995\20261027_233427\plots\pred_3-2.csv')
# csv_path2026 = (r'D:\桌面文件\五目标\0 待实现\想要域泛化\1域不变=特征解耦和数据增强\用于综述\返修五个seed\自3.0 baseline 域泛化0526+消融  phm2012 自己+AOA1.0有验证集  用于综述实验0baseline\scripts\experiments\ablation1_wo_augment_yuanshi3_seed2026\20261027_233521\plots\pred_3-2.csv')

# CSV 含表头(idx,true,pred,pred_raw)，必须 skiprows=1 或用 pandas
# 这里保持你的 loadtxt 方式，但跳过首行表头
y2 = np.loadtxt(csv_path1, delimiter=",", skiprows=1)

# y2 的列顺序取决于你保存CSV时的列序: idx(0), true(1), pred(2), pred_raw(3)
true_vals = y2[:, 1]   # ✅ 按列取数据，而非按行
pred_vals = y2[:, 2]

si = 4
plt.plot(true_vals, '-s', label='True RUL', linewidth=1, markersize=si, color='c')
plt.plot(pred_vals, '-^', label='Predicted RUL', linewidth=1, markersize=si, color='k')

# X轴刻度
_xtick_labels = np.linspace(0, len(true_vals) - 1, num=2, dtype=int)
# plt.xticks(_xtick_labels, ('0', '4790'))
nnn = len(true_vals)*10
plt.xticks(_xtick_labels, ('0', fr'{nnn}'))
print(len(_xtick_labels), _xtick_labels)

plt.tick_params(
    axis='both', which='major',
    labelsize=30, length=10, width=2,
    direction='in', pad=8
)

plt.xlabel('Time / s', fontproperties=chinese_font)
plt.ylabel('RUL', fontproperties=chinese_font)
plt.legend(prop=chinese_font)  # ✅ 图例也使用中文字体

# ==================== 4. 评价指标 ====================
def phm_score(pred, true):
    error = (true - pred) / true * 100
    pos_error = error[error > 0]
    neg_error = error[error <= 0]
    score = 0.0
    for e in neg_error:
        score += math.exp(-math.log(0.5) * (e / 5))
    for e in pos_error:
        score += math.exp(math.log(0.5) * (e / 20))
    return score / len(true)

def dafen(y_pre, label):
    mae = mean_absolute_error(label, y_pre)
    rmse = math.sqrt(mean_squared_error(label, y_pre))
    score = phm_score(y_pre, label)
    print(f'平均绝对误差 MAE: {mae:.6f}')
    print(f'均方根误差 RMSE: {rmse:.6f}')
    print(f'PHM Score:       {score:.6f}')

# ✅ 修复: y3 未定义 → 应使用前面提取的 true_vals / pred_vals
dafen(pred_vals, true_vals)

# 取消注释以保存图片
# plt.savefig(r'./图13 预测C1.jpg', dpi=600, bbox_inches='tight')

plt.show()