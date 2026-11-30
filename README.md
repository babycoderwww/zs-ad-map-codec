# 工业异常图阈值保真压缩实验

本程序压缩已经计算好的二维异常评分图，不执行 CLIP、WinCLIP 或 AnomalyCLIP 推理。本包中的所有图像、掩膜、评分图均为可再生模拟数据；报告中的文件大小、误差和判定翻转次数为本程序实际运行结果。没有真实工业检测精度结论。

## 运行

需要 Python 3.10 或更新版本、NumPy 和 Pillow；不需要 GPU、联网下载模型或数据集。在本目录打开终端：

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run.py experiment
```

每次生成独立的 `runs/年月日_时分秒_微秒` 目录，包含数据、编码结果、参数、环境、逐样本指标、汇总、JSONL日志和灰度对比图。指定的输出目录已存在时程序会停止，避免覆盖旧记录。

本包已运行结果见 `../04_实验记录/run_20261119`。复核相同配置可运行：

```powershell
python run.py experiment --config configs/demo.json --output runs/recheck_01
```

随机种子为17、29、43，每种子48张96×96图，共144张；3个阈值组、2个位宽、有无修补共1728条指标。除耗时、环境和日期外，相同代码及NumPy版本应再现数值与原始评分文件哈希。ZIP字节大小可能随Python、NumPy、zlib版本改变。

## 对已有评分图编码和解码

```powershell
python run.py encode your_float32_score.npy score_codec.npz --bits 4 --thresholds 0.37 0.5 0.73
python run.py decode score_codec.npz restored.npy
```

输入必须为非空二维 `float32`，所有值有限且在[0,1]。程序拒绝其他类型，避免隐式转换改变阈值判定。外部模型应在其原有归一化完成后导出这一类型；若原输出不是这一类型，必须先独立评估转换误差。阈值显式转换为float32，判定规则为 `scores >= np.float32(t)`。不做每张图的最小最大归一化。

只有编码时登记的阈值得到保真保证。新阈值、排序、AUROC、图像级top-k分数、连通域前的插值或平滑均不保证保留。使用新的阈值应从原始图重新编码；不能把解码图再次编码当作原图。

## 方法与范围

对b位均匀量化结果执行同一解码，逐阈值比较原始与量化图的二值判定，取发生翻转的像素并集，存其行优先索引与原float32值。4位量化低半字节在前，两像素共一个uint8；8位直接存uint8。修补像素在解码后用原值覆盖。若量化字节数加索引及修补值字节数不小于4N，回退至原始float32载荷；该回退依据载荷大小，不承诺含ZIP头的文件小于float32压缩基线。

源文件结构：`codec.py`为核心编码，`data.py`为模拟生成器，`experiment.py`为实验与日志，`run.py`为命令入口，`configs/`为参数，`tests/`验证阈值边界、奇数尺寸、索引位宽、密集修补回退和非法输入。指标以总字节比计算压缩倍数，报告同时列出相对裸float32与相对float32+DEFLATE结果，均包含编码容器实际文件开销。

掩膜为单通道8位PNG，正常为0、模拟缺陷为255；mask只是生成的几何区域，未用于拟合参数或评价真实模型检测性能。`boundary`、`dense_crossing`是评分图压力测试，其mask不被解释为评分真值。

## 开源准备

本目录是可独立发布的本地源码包。用户选择暂不发布，因此本作业代码尚无线上地址。不要将他人仓库或GitHub个人主页标成本作业发布地址。许可正文见 `LICENSE`；仅覆盖本目录自编代码和自行生成的数据，不覆盖课程原材料、学校标识和报告封面。
