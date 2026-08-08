#! /usr/bin/bash

printf "CONDA_PREFIX: $CONDA_PREFIX\n"

#export CUDA_DIR=/public/software/compiler/cuda-12.1
#export CUDA_DIR=/home/jinfeng/soft/cuda-12.1
#export TORCH_DIR=$CONDA_PREFIX/lib/python3.10/site-packages/torch
export CUDA_DIR=/home/public/cuda-12.1
export TORCH_DIR=/home/public/soft/libtorch-cxx11-2.4.1-cu121/
export LD_LIBRARY_PATH=$TORCH_DIR/lib:$LD_LIBRARY_PATH

export CUDA_HOME=$CUDA_DIR
export TORCH_HOME=$TORCH_DIR

export CC=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc
export CXX=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++
export NVCC=$CUDA_DIR/bin/nvcc

export CUDA_ARCH="70;80;86"
export TORCH_CUDA_ARCH_LIST="7.0 8.0 8.6"

TARGET_DIR=$(cd $(dirname $0); pwd)

# clean build dir
BUILD_DIR="build"
if [ ! -d "$BUILD_DIR" ]; then
    mkdir "$BUILD_DIR"
fi

RELEASE_DIR="release"
if [ -d $RELEASE_DIR ]; then
 	rm -r $RELEASE_DIR/*
else
 	mkdir $RELEASE_DIR
fi


cd $BUILD_DIR
cmake ../ \
    -D CMAKE_INSTALL_PREFIX=$TARGET_DIR \
    -D CMAKE_PREFIX_PATH="$CUDA_HOME;$TORCH_HOME;$CONDA_PREFIX" \
    -D CMAKE_C_COMPILER=$CC \
    -D CMAKE_CXX_COMPILER=$CXX \
    -D CUDATOOLKIT_ROOT=$CUDA_HOME \
    -D CMAKE_CUDA_HOST_COMPILER=$CC \
    -D CMAKE_CUDA_COMPILER=$NVCC \
    -D CMAKE_BUILD_TYPE=Release \
    -D CMAKE_CXX_FLAGS_RELEASE="-O2 -march=native -fopenmp" \
    -D CMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    -D TORCH_CUDA_ARCH_LIST="$TORCH_CUDA_ARCH_LIST"

make -j
make install
cd ../

export OPENMM_PLUGIN_DIR=$CONDA_PREFIX/lib/plugins
