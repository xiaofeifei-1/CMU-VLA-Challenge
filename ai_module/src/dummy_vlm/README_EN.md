# I. IROS Challenge

## 1. Running the ai_module Package

#### a. Clone the CMU-VLA-Challenge Repository
```bash
cd /home/$USER

git clone https://github.com/xiaofeifei-1/CMU-VLA-Challenge.git
```

#### b. Switch to the tqf_dev Branch
```bash
cd CMU-VLA-Challenge

git checkout tqf_dev
```

## 2. Create the Docker Environment
#### a. Pull the Custom ai_module Environment Image
```bash
docker pull xiaofeifei1/ubuntu20_ros:cmu_vla_challenge_simulation
```

#### b. On the Host Machine, Enable Local Display Access
```bash
xhost +
```

#### c. Start the Image (with GPU Support) and Enter the Container
```bash
docker run --gpus all -it --privileged -e DISPLAY -e QT_X11_NO_MITSHM=1 \
    -e XAUTHORITY=/tmp/.docker.xauth -v /tmp/.X11-unix:/tmp/.X11-unix:rw -v /etc/localtime:/etc/localtime:ro \
    -v /dev/input:/dev/input -v /dev/bus/usb:/dev/bus/usb:rw -v /home/$USER:/home/$USER:rw \
    --network=host --ipc=host \
    --name ubuntu20_ros xiaofeifei1/ubuntu20_ros:cmu_vla_challenge_simulation bash  
```

#### d.  From the Host, Attach to the Same Container in a New Terminal (Optional)
```bash
docker exec -it ubuntu20_ros bash
```

#### e. Activate the dummy_vlm Conda Environment
```bash
source ~/.bashrc

conda env list
conda activate dummy_vlm
```

#### f. Build the ai_module
```bash
source ~/.bashrc
cd /home/$USER/CMU-VLA-Challenge/ai_module/

catkin_make
source devel/setup.bash
```


## 3. Test the Three Tasks

#### a. Assuming Unity is Already Running
```bash
./launch_system.sh
```

#### b. Start the ai_module Inside the ubuntu20_ros Container
```bash
./launch_module.sh
```

#### c. On the Host Machine, Access the Web Interface via Browser
```python
http://localhost:16552
```

#### d. Send Questions via the Web Interface
![alt text](config/image.png)



# II. Docker Creation Process
## 1. ubuntu20_ros_system Container

#### a. Enter the Container
```bash
docker exec -it ubuntu20_ros_system bash

```

#### b. Build and Install
```bash
sudo apt update
sudo apt upgrade

cd /path/CMU-VLA-Challenge/system/unity/
rosdep update
rosdep install --from-paths src --ignore-src -y

catkin_make
```

#### c. If Rviz Fails to Start, Install the Following (Optional)
```bash
sudo apt-get install ros-noetic-rviz-plugin-tutorials
sudo apt-get install ros-noetic-image-transport-plugins

sudo apt-get install ros-noetic-diagnostic-aggregator
```


## 3. ubuntu20_ros Container
#### a. Enter the Container
```python
docker exec -it ubuntu20_ros bash 

./Miniforge3-Linux-x86_64.sh

conda create --name dummy_vlm python=3.11 cmake=3.24
conda activate dummy_vlm

```


#### b. Create the dummy_vlm Environment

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


# III. Reference Projects:

My codebase is a synthesis of the following three projects. I am grateful for their open-source contributions.

- [semantic_mapping_with_360_camera_and_3d_lidar](https://github.com/gfchen01/semantic_mapping_with_360_camera_and_3d_lidar/tree/ros1
)

- [AnandSingh-0619/CMU-VLA-Challenge](https://github.com/AnandSingh-0619/CMU-VLA-Challenge/tree/anand_dev)

- [HaochenZ11/CMU-VLA-Challenge](https://github.com/HaochenZ11/CMU-VLA-Challenge)
