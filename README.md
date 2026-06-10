# strip-katagomoku26

先导出：
```
python export_weights_20x.py
```


然后：
```
python.exe model_20x.py
```
结果无误

```
gcc -O2 freestyle20x.c -o freestyle20x
 ./freestyle20x.exe
```

结果无误