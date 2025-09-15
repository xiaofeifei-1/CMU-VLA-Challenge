# 一、IROS挑战赛

## 1、运行ai_module包

#### a. 拉取CMU-VLA-Challenge仓库
```bash
cd /home/$USER

git clone https://github.com/xiaofeifei-1/CMU-VLA-Challenge.git
```

#### b. 切换tqf_dev分支
```bash
cd CMU-VLA-Challenge

git checkout tqf_dev
```

## 2. 创建docker环境
#### a. 拉取自定义的 ai_module 环境镜像 
```bash
docker pull xiaofeifei1/ubuntu20_ros:cmu_vla_challenge_simulation
```

#### b. 宿主机运行，可以调用本地显示器
```bash
xhost +
```

#### c. 启动该镜像(带GPU)，进入容器
```bash
docker run --gpus all -it --privileged -e DISPLAY -e QT_X11_NO_MITSHM=1 \
    -e XAUTHORITY=/tmp/.docker.xauth -v /tmp/.X11-unix:/tmp/.X11-unix:rw -v /etc/localtime:/etc/localtime:ro \
    -v /dev/input:/dev/input -v /dev/bus/usb:/dev/bus/usb:rw -v /home/$USER:/home/$USER:rw \
    --network=host --ipc=host \
    --name ubuntu20_ros xiaofeifei1/ubuntu20_ros:cmu_vla_challenge_simulation bash  
```

#### d. 在宿主机，如果另起终端进入同一个容器(可选)
```bash
docker exec -it ubuntu20_ros bash
```

#### e. 激活 dummy_vlm 的 conda 环境
```bash
source ~/.bashrc

conda env list
conda activate dummy_vlm
```

#### f. 编译ai_module
```bash
source ~/.bashrc
cd /home/$USER/CMU-VLA-Challenge/ai_module/

catkin_make
source devel/setup.bash
```


## 3、测试三种任务

#### a. 默认unity已经启动
```bash
./launch_system.sh
```

#### b. ubuntu20_ros 容器中启动 ai_module
```bash
./launch_module.sh
```

#### c. 在宿主机，浏览器窗口访问前端交互界面
```python
http://localhost:16552
```

#### d. 在前端交互界面，发送question
![alt text](config/image.png)


# 二、创建docker过程
## 1、ubuntu20_ros_system容器

#### a. 进入容器
```bash
docker exec -it ubuntu20_ros_system bash

```

#### b. 编译安装
```bash
sudo apt update
sudo apt upgrade

cd /path/CMU-VLA-Challenge/system/unity/
rosdep update
rosdep install --from-paths src --ignore-src -y

catkin_make
```

#### c、rviz 启动报错，安装如下(可选)
```bash
sudo apt-get install ros-noetic-rviz-plugin-tutorials
sudo apt-get install ros-noetic-image-transport-plugins

sudo apt-get install ros-noetic-diagnostic-aggregator
```


## 3、ubuntu20_ros 容器
#### a. 进入容器
```python
docker exec -it ubuntu20_ros bash 

./Miniforge3-Linux-x86_64.sh

conda create --name dummy_vlm python=3.11 cmake=3.24
conda activate dummy_vlm

```


#### b. 创建 dummy_vlm 环境

```bash
# this adds the conda-forge channel to the new created environment configuration 
conda config --env --add channels conda-forge
# and the robostack channel
conda config --env --add channels robostack-noetic
# remove the defaults channel just in case, this might return an error if it is not in the list which is ok
conda config --env --remove channels defaults
# Install ros-noetic into the environment (ROS1)
mamba install ros-noetic-desktop

pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124

cd /path/CMU-VLA-Challenge/ai_module/src/dummy_vlm/src/dummy_vlm/semantic_map/external
pip install Grounded-SAM-2/grounding_dino/
pip install Grounded-SAM-2/
# install customized external libraries
pip install byte_track cython_bbox

cd /path/CMU-VLA-Challenge/ai_module/src/dummy_vlm/
pip install -r requirements.txt

pip install torch-geometric==2.5.0 -f https://data.pyg.org/whl/torch-2.5.1+cu124.html
python -m spacy download en_core_web_sm

# download setuptools version
pip install setuptools==69

pip uninstall triton  # uninstall
pip install git+https://github.com/huggingface/transformers 'accelerate>=0.26.0'
pip install qwen-vl-utils[decord]
pip install numpy gekko pandas zstandard datasets  # install other dependencies manually for AutoAWQ
pip install git+https://github.com/casper-hansen/AutoAWQ.git --no-deps  # only install AutoAWQ, not its dependencies

```


# 三、参考工程：

My codebase is a synthesis of the following three projects. I am grateful for their open-source contributions.

- [semantic_mapping_with_360_camera_and_3d_lidar](https://github.com/gfchen01/semantic_mapping_with_360_camera_and_3d_lidar/tree/ros1
)

- [AnandSingh-0619/CMU-VLA-Challenge](https://github.com/AnandSingh-0619/CMU-VLA-Challenge/tree/anand_dev)

- [HaochenZ11/CMU-VLA-Challenge](https://github.com/HaochenZ11/CMU-VLA-Challenge)
