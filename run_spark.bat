@echo off
chcp 65001
set PYTHONUTF8=1
set PYSPARK_PYTHON=C:\Users\nguye\AppData\Local\Programs\Python\Python311\python.exe
set PYSPARK_DRIVER_PYTHON=C:\Users\nguye\AppData\Local\Programs\Python\Python311\python.exe
spark-submit %*