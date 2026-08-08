#! /usr/bin/bash

# 激活环境，设定环境变量
conda activate openmm-torch
export TORCH_DIR=$CONDA_PREFIX/lib/python3.10/site-packages/torch
export LD_LIBRARY_PATH=$TORCH_DIR/lib:$LD_LIBRARY_PATH
export OPENMM_PLUGIN_DIR=$CONDA_PREFIX/lib/plugins

echo "Current workdir: $(pwd)"
echo "Python path: $(which python)"
echo "CUDA_VISIBLE_DEVICES：${CUDA_VISIBLE_DEVICES}"

SFILE=./connect
# model-prefix即为模型所在目录，里面模型需一一对应氨基酸的名字
../main-protein --md --input input.ini --plat CPU > log 2>&1& sleep 5; ../client-hotpp-batch --socket $SFILE --input input.ini --model-prefix ./models/ --precision fp32 --device CUDA > log.client 2>&1

rm $SFILE
