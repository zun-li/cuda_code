#  ncu-guide

## 使用 nsight compute 进行分析

1. 编译程序

```shell
mkdir -p build/ncu

nvcc -O3 -lineinfo -arch=sm_89 \
  softmax/softmax1.cu \
  -o build/ncu/softmax1
```

- `-O3` 开启优化
- `-lineinfo` 让报告关联到源码行
- `-arch=sm_89` 匹配 RTX 4060 的计算能力

2. 生成报告

```shell
ncu --set basic \
  --kernel-name softmax_forward_kernel1 \
  --launch-count 1 \
  -o build/ncu/softmax1-basic \
  ./build/ncu/softmax1
```

- `--set basic` 决定收集哪些指标
- `--kernal-name` 决定分析哪个 kernel
- `--launch-count 1` 分析多少次符合条件的调用
- `-o` 决定报告保存的位置

3. 打开报告

```shell
ncu-ui build/ncu/softmax1-basic.ncu-rep
```

4. 详细数据

当基础报告让你怀疑访存效率时，再执行：

```shell
ncu --set detailed \
  --kernel-name softmax_forward_kernel1 \
  --launch-count 1 \
  --import-source yes \
  -o build/ncu/softmax1-detailed \
  ./build/ncu/softmax1

ncu-ui build/ncu/softmax1-detailed.ncu-rep
```

这次重点查看：
- Memory Workload Analysis：缓存、内存吞吐等信息。
- Source Counters：是否存在非合并访存等提示。
- Source 页面：把指标对应到 CUDA 源码和 SASS 指令。