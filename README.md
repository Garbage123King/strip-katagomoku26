# strip-katagomoku26

将 KataGo freestyle20x 五子棋网络按 KataGomo 原程序实际用法精简（输入 22→5、39→7，输出 policy 4→1，删除 ownership 等无用头）。

## 精简内容

- 空间输入保留：`0 onBoard, 1 己方, 2 对方, 5 VCF/唯一胜点, 6 上一步位置`
  - 删除 `3,4`（renju 禁手，FREESTYLE 恒 0）和 `7..21`（V101 特征生成从未写入，恒 0）
- 全局输入保留：`1 hasHistory, 7..12 VCF 标志`
  - 删除 `0,2,3..6,13,14,15..38`（FREESTYLE 原 cfg 下恒 0）
- 输出保留：policy ch0 `[401]`、value `[3]`、misc 原 index3 `[1]`、moremisc 原 index0 `[1]`
  - 删除 policy ch1..3、其余 misc/moremisc 维度、ownership 整层

## 导出权重与验证

先导出（需要 torch / onnx / onnxruntime）：
```
python export_weights_20x.py
```
生成 `weights_20x/`、`test_data_20x/` 以及 `weights_20x_packed.bin`。

Python 结果验证：
```
python model_20x.py
```
结果无误

C 结果验证（gcc 或 MSVC 均可）：
```
gcc -O2 freestyle20x.c -o freestyle20x
./freestyle20x.exe
```
结果无误

## pbrain 引擎（Gomocup / Piskvork 协议）

编译并嵌入权重（Windows + MSVC，生成单文件 exe）：
```
build_pbrain.bat
```
产物：`pbrain-katagomoku-freestyle20.exe`（权重已追加在 exe 尾部，无需 onnxruntime.dll 或外部模型文件）。

在 Piskvork 中作为引擎使用（执行文件以 `pbrain-` 开头即可识别）。支持命令：
`START / RECTSTART / TURN / BEGIN / BOARD / INFO / END / ABOUT / RESTART / TAKEBACK / PLAY`。
默认支持 20x20；小于 20 的棋盘会居中映射到 20x20 网络网格。
