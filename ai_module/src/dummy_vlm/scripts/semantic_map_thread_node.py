#!/usr/bin/env python
# coding: utf-8

import os
# -------DEBUG------
print("curr_work_path:", os.getcwd())
script_path = os.path.abspath(__file__)
parent_dir = os.path.dirname(os.path.dirname(script_path))
os.chdir(parent_dir)
print("curr_work_path:", os.getcwd())
# -------DEBUG------

import json
# if using Apple MPS, fall back to CPU for unsupported ops
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["TORCH_CUDA_ARCH_LIST"] = "8.9"

import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image as PILImage
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import supervision as sv
from supervision.draw.color import ColorPalette

from sam2.sam2_image_predictor import SAM2ImagePredictor
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from torchvision.ops import box_convert
from bytetrack.byte_tracker import BYTETracker
from types import SimpleNamespace

import cv2
import threading

os.environ["TORCH_CUDA_ARCH_LIST"] = "8.9"

import rospy
from rospy import Time
from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from sensor_msgs.msg import PointCloud2
from sensor_msgs import point_cloud2 
from nav_msgs.msg import Odometry
from visualization_msgs.msg import Marker
from visualization_msgs.msg import MarkerArray
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage
from geometry_msgs.msg import TransformStamped

from scipy.spatial.transform import Slerp
from scipy.spatial.transform import Rotation

import yaml
import sys
import time
import requests
from flask import Flask
from flask_socketio import SocketIO, emit


import open3d as o3d
from pathlib import Path
from line_profiler import profile

from dummy_vlm.semantic_map import point_cloud2 as pc2
from dummy_vlm.semantic_map.semantic_map import ObjMapper
from dummy_vlm.semantic_map.utils import find_closest_stamp, find_neighbouring_stamps
from dummy_vlm.semantic_map.cloud_image_fusion import CloudImageFusion
from dummy_vlm.semantic_map.tools import ros1_bag_utils

from dummy_vlm.vla.logger import log_map_info, log_map_warn

captioner_not_found = False
try:
    captioner_src_path = Path(__file__).resolve().parents[2] / "ai_module" / "src" / "captioner" / "src"  
    sys.path.append(str(captioner_src_path))
    from dummy_vlm.captioner.captioning_backend import Captioner 
    print(f"Captioner available.")
    # captioner_not_found = True  # 测试使用: 决定是否开启 captioner
except ModuleNotFoundError:
    captioner_not_found = True
    print(f"Captioner not found. Fall back to no captioning version.")


class SemanticMapNode:
    def __init__(self):
        rospy.init_node('semantic_mapping_node')

        config = rospy.get_param('~config', "config/mapping_wheelchair.yaml")
        captioner_batch_size = rospy.get_param('~captioner_batch_size', 8)

        try:
            with open(config, "r") as file:
                config = yaml.safe_load(file)
        except FileNotFoundError:
            print(f"Config file {config} not found.")
            exit(1)

        self.running = True

        # select the device for computation
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
        print(f"using device: {device}")

        if device.type == "cuda":
            # use bfloat16 for the entire notebook
            torch.autocast("cuda", dtype=torch.float16).__enter__()
            # turn on tfloat32 for Ampere GPUs (https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices)
            if torch.cuda.get_device_properties(0).major >= 8:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
        elif device.type == "mps":
            print(
                "\nSupport for MPS devices is preliminary. SAM 2 is trained with CUDA and might "
                "give numerically different outputs and sometimes degraded performance on MPS. "
                "See e.g. https://github.com/pytorch/pytorch/issues/84936 for a discussion."
            )
        
        # args for BYTETracker
        tracker_args = SimpleNamespace(
            **{
                "track_thresh": 0.2,   # +0.1 = thresh for adding new tracklet
                "track_buffer": 5,     # number of seconds to delete a tracklet
                "match_thresh": 0.85,  
                "mot20": False,
                "min_box_area": 100,
            }
        )

        tracker = BYTETracker(tracker_args)

        self.log_info = log_map_info
        self.log_warn = log_map_warn

        # stacks for time synchronization
        self.cloud_stack = []
        self.cloud_stamps = []
        self.odom_stack = []
        self.odom_stamps = []
        self.detections_stack = []
        self.detection_stamps = []
        self.rgb_stack = []
        self.lidar_odom_stack = []
        self.lidar_odom_stamps = []
        self.global_cloud = np.empty([0, 3])
        self.cur_pos = np.array([0., 0., 0.])
        self.cur_orient = np.array([1., 0., 0., 0.])

        # class global last states
        self.new_detection = False
        self.new_rgb = False
        self.last_camera_odom = None
        self.last_vis_stamp = 0.0

        self.odom_cbk_lock = threading.Lock()            # 传感器回调锁，多线程专用
        self.lidar_odom_cbk_lock = threading.Lock()
        self.cloud_cbk_lock = threading.Lock()
        self.rgb_cbk_lock = threading.Lock()
        self.mapping_processing_lock = threading.Lock()  # 建图锁

        # parameters
        self.platform = config.get('platform', 'wheelchair')
        self.use_lidar_odom = config.get('use_lidar_odom', False)
        # time compensation parameters
        self.detection_linear_state_time_bias = config.get('detection_linear_state_time_bias', 0.0)
        self.detection_angular_state_time_bias = config.get('detection_angular_state_time_bias', 0.0)
        # image processing interval
        self.image_processing_interval = config.get('image_processing_interval', 0.5) # seconds
        # visualization settings
        self.vis_interval = config.get('vis_interval', 1.0)   # seconds
        self.ANNOTATE = config['annotate_image']

        print(
            f'Platform: {self.platform}\n,\
            Use lidar odometry: {self.use_lidar_odom}\n,\
            Detection linear state time bias: {self.detection_linear_state_time_bias}\n,\
            Detection angular state time bias: {self.detection_angular_state_time_bias}\n,\
            Image processing interval: {self.image_processing_interval}\n,\
            Visualization interval: {self.vis_interval}\n,\
            Annotate image: {self.ANNOTATE}'
        )

        mask_predictor, grounding_processor, grounding_model = self.load_models(device=device)   # 这里为什么不传入device
        self.mask_predictor = mask_predictor
        self.grounding_processor = grounding_processor
        self.grounding_model = grounding_model

        self.label_template = config['prompts']  
        self.text_prompt = []
        for value in self.label_template.values():
            self.text_prompt += value['prompts']
        self.text_prompt = " . ".join(self.text_prompt) + " ."
        print(f"Text prompt: {self.text_prompt}")

        self.queried_captions = None
        self.freespace_pcl = None
        self.cur_pos_for_freespace = None
        self.pos_change_threshold = 0.05

        self.device = device  # cuda
        self.do_visualize_with_rerun = False   # rerun可视化:True

        if captioner_not_found:
            self.captioner = None
        else:
            self.captioner = Captioner(
                semantic_dict={},
                log_info=self.log_info,   # tqf_add
                load_captioner=True,
                crop_update_source="semantic_mapping",
                batch_size=captioner_batch_size  # 8
            )

        self.cloud_img_fusion = CloudImageFusion(platform=self.platform)

        self.obj_mapper = ObjMapper(tracker=tracker, 
                                    cloud_image_fusion=self.cloud_img_fusion, 
                                    label_template=self.label_template, 
                                    captioner=self.captioner, 
                                    visualize=self.do_visualize_with_rerun,
                                    log_info=self.log_info  # log_info()函数
                                )

        if self.ANNOTATE:
            self.box_annotator = sv.BoxAnnotator(color=ColorPalette.DEFAULT)
            self.label_annotator = sv.LabelAnnotator(
                color=ColorPalette.DEFAULT,
                text_padding=4,
                text_scale=0.3,
                text_position=sv.Position.TOP_LEFT,
                color_lookup=sv.ColorLookup.INDEX,
                smart_position=True,
            )
            self.mask_annotator = sv.MaskAnnotator(color=ColorPalette.DEFAULT)
            self.ANNOTATE_OUT_DIR = os.path.join('debug_mapper', 'annotated_3d_in_loop')
            if os.path.exists(self.ANNOTATE_OUT_DIR):
                os.system(f"rm -r {self.ANNOTATE_OUT_DIR}")
            os.makedirs(self.ANNOTATE_OUT_DIR, exist_ok=True)

            self.VERBOSE_ANNOTATE_OUT_DIR = os.path.join('debug_mapper', 'verbose_3d_in_loop')
            if os.path.exists(self.VERBOSE_ANNOTATE_OUT_DIR):
                os.system(f"rm -r {self.VERBOSE_ANNOTATE_OUT_DIR}")
            os.makedirs(self.VERBOSE_ANNOTATE_OUT_DIR, exist_ok=True)

        # image processing interval
        # odom move dist thresh for new processing
        self.odom_move_dist_thresh = 0.05
        self.last_cam_odom = None

        self.bridge = CvBridge()

        self.rgb_sub = rospy.Subscriber(
            '/camera/image',
            Image,
            self.image_callback,
            queue_size=1,
        )

        self.cloud_sub = rospy.Subscriber(
            '/registered_scan',
            PointCloud2,
            self.cloud_callback,
            queue_size=20,
        )

        if self.use_lidar_odom:
            self.lidar_odom_sub = rospy.Subscriber(
                '/aft_mapped_to_init_incremental',
                Odometry,
                self.lidar_odom_callback,
                queue_size=20,
            )

        self.odom_sub = rospy.Subscriber(
            '/state_estimation',
            Odometry,
            self.odom_callback,
            queue_size=100,
        )

        self.overall_map_sub = rospy.Subscriber(
            '/explored_areas',
            PointCloud2,
            self.overall_map_callback,
            queue_size=20,
        )


        self.freespace_sub = rospy.Subscriber(
            '/terrain_map_ext',
            PointCloud2,
            self.generate_freespace,
            queue_size=10,
        )

        self.query_sub = rospy.Subscriber(
            '/object_query',
            String,
            self.handle_object_query,
            queue_size=1
        )

        self.caption_pub = rospy.Publisher('/queried_captions', String, queue_size=1)
        self.semantic_cloud_pub = rospy.Publisher('/semantic_cloud', PointCloud2, queue_size=1)
        self.bbox3d_pub = rospy.Publisher('/bbox3d', MarkerArray, queue_size=1)
        self.tf_pub = rospy.Publisher('/tf', TFMessage, queue_size=1)
        self.global_cloud_pub = rospy.Publisher('/global_cloud', PointCloud2, queue_size=1)

        self.obj_cloud_pub = rospy.Publisher('/obj_points', PointCloud2, queue_size=10)
        self.obj_box_pub = rospy.Publisher('/obj_boxes', MarkerArray, queue_size=10)
        self.obj_text_pub = rospy.Publisher('/obj_labels', MarkerArray, queue_size=10)

        self.freespace_pub = rospy.Publisher('/traversable_area_ex', PointCloud2, queue_size=5)   # 暂时未用
        self.annotated_image_pub = rospy.Publisher('/annotated_image', Image, queue_size=10)   # 暂时未用
        self.map_ready_pub = rospy.Publisher('/map_ready', String, queue_size=5)

        # ============timer============
        self.mapping_timer = rospy.Timer(rospy.Duration(0.5), self.mapping_callback)
        self.caption_pub_timer = rospy.Timer(rospy.Duration(0.1), self.publish_queried_captions)
    
        # ---------Map ready!---------
        ready_msg = String()
        ready_msg.data = "READY" 
        self.map_ready_pub.publish(ready_msg)
        for i in range(10):  # repeat 3 counts
            self.map_ready_pub.publish(ready_msg)
            self.log_info(f"Published READY signal ({i+1}/3)")
            rospy.sleep(0.1)  # internel 0.1s

        self.log_info('Semantic mapping node has been started!')

    # def log_info(self, msg):
    #     self.log_online(f"[{rospy.get_name()}]: {str(msg)}")
    #     rospy.loginfo(f"[{rospy.get_name()}]: {str(msg)}")  

    # def log_warn(self, msg):
    #     self.log_online(f"[{rospy.get_name()}]: {str(msg)}")
    #     rospy.logwarn(f"[{rospy.get_name()}]: {str(msg)}") 

    # def log_online(self, msg):
    #     try:
    #         response = requests.post(
    #             'http://localhost:16552/api/log',
    #             json={'msg': msg},
    #             timeout=2  # timeout
    #         )
    #         # print(f"日志发送状态: {response.status_code}")
    #     except Exception as e:
    #         # print(f"发送失败: {e}")
    #         pass

    def load_models(
        self, dino_id="IDEA-Research/grounding-dino-base", sam2_id="facebook/sam2-hiera-large", device="cpu"
    ):
        mask_predictor = SAM2ImagePredictor.from_pretrained(sam2_id, device=device)  # 这里需要修改
        grounding_processor = AutoProcessor.from_pretrained(dino_id)
        grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(dino_id).to(
            device
        )

        return mask_predictor, grounding_processor, grounding_model

    # =================callback====================
    def image_callback(self, msg):
        # sub：'/camera/image'
        with self.rgb_cbk_lock:
            # Convert ROS Image message to OpenCV image
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            det_stamp = msg.header.stamp.secs + msg.header.stamp.nsecs / 1e9

            self.rgb_stack.append(cv_image)
            self.detection_stamps.append(det_stamp)

            while len(self.rgb_stack) > 10:
                self.detection_stamps.pop(0)  # 每帧图像的时间戳（对齐用）
                # self.detections_stack.pop(0)
                self.rgb_stack.pop(0)   # 图像帧队列（最多保留10张）
                
            self.new_detection = True   # 标志位，表示有新图像来了
              
    def cloud_callback(self, msg):
        # sub：'/registered_scan'
        with self.cloud_cbk_lock:
            points_numpy = pc2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True)
            self.cloud_stack.append(points_numpy)
            stamp_seconds = msg.header.stamp.secs + msg.header.stamp.nsecs / 1e9
            self.cloud_stamps.append(stamp_seconds)

    def overall_map_callback(self, msg):
        self.global_cloud = pc2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True)

    def lidar_odom_callback(self, msg) -> None:
        # sub: '/aft_mapped_to_init_incremental'
        with self.lidar_odom_cbk_lock:  # 保护写入
            odom = {}
            odom['position'] = [msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z]
            odom['orientation'] = [msg.pose.pose.orientation.x, msg.pose.pose.orientation.y, msg.pose.pose.orientation.z, msg.pose.pose.orientation.w]
            odom['linear_velocity'] = [msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.linear.z]
            odom['angular_velocity'] = [msg.twist.twist.angular.x, msg.twist.twist.angular.y, msg.twist.twist.angular.z]

            self.cur_pos[0] = msg.pose.pose.position.x
            self.cur_pos[1] = msg.pose.pose.position.y
            self.cur_pos[2] = msg.pose.pose.position.z

            self.cur_orient[0] = msg.pose.pose.orientation.w
            self.cur_orient[1] = msg.pose.pose.orientation.x
            self.cur_orient[2] = msg.pose.pose.orientation.y
            self.cur_orient[3] = msg.pose.pose.orientation.z
            
            self.lidar_odom_stack.append(odom)
            self.lidar_odom_stamps.append(msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9)

    def odom_callback(self, msg):
        # sub: '/state_estimation'
        with self.odom_cbk_lock:  # 保护写入
            odom = {}
            odom['position'] = [msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z]
            odom['orientation'] = [msg.pose.pose.orientation.x, msg.pose.pose.orientation.y, msg.pose.pose.orientation.z, msg.pose.pose.orientation.w]
            odom['linear_velocity'] = [msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.linear.z]
            odom['angular_velocity'] = [msg.twist.twist.angular.x, msg.twist.twist.angular.y, msg.twist.twist.angular.z]

            self.odom_stack.append(odom)
            self.odom_stamps.append(msg.header.stamp.secs + msg.header.stamp.nsecs / 1e9)

    def handle_object_query(self, query_str: String):
        # sub: '/object_query'
        query_list = json.loads(query_str.data)
        self.queried_captions = None     # To stop publishing the captions in the other thread (TODO: improve the way concurrency in handled in the entire system)
        # =========核心代码：Qwen2.5 模型进行过滤===========
        self.queried_captions = self.captioner.query_clip_features(query_list, self.cur_pos, self.cur_orient)
        # self.log_info(self.queried_captions) 
        self.log_info("Be required self.queried_captions!")

    # --------------sub freespace------------
    def generate_freespace(self, msg: PointCloud2):
        # sub：'/terrain_map_ext'
        if self.cur_pos_for_freespace is None or np.linalg.norm(self.cur_pos[:2] - self.cur_pos_for_freespace[:2]) > self.pos_change_threshold:  # 位置是否发生变换
            # 1.从PointCloud2消息中读取点云数据
            pcd = point_cloud2.read_points_list(msg, field_names=("x", "y", "z", "intensity"), skip_nans=True)
            # 2.转换为NumPy数组并过滤
            points_numpy = np.array(pcd).astype(np.float32)  # 转换为float32数组
            points_numpy = points_numpy[points_numpy[:, 3] < 0.05, :3]  # 提取强度<0.05的点，只保留xyz
            # 3.累积点云（合并新旧点云）
            if self.freespace_pcl is None:
                self.freespace_pcl = points_numpy  # 第一次初始化
            else:
                self.freespace_pcl = np.vstack([self.freespace_pcl, points_numpy])  # 将新点云与历史点云合并：np.vstack 垂直堆叠数组（增加行数）
            
            # 4.创建Open3D点云对象
            merged_pcd = o3d.geometry.PointCloud()
            merged_pcd.points = o3d.utility.Vector3dVector(
                self.freespace_pcl
            )

            # 5.降采样处理（减少点云密度）
            voxel_size = 0.05  # 体素大小（5厘米）
            merged_pcd = merged_pcd.voxel_down_sample(voxel_size)  # 执行降采样

            # 6.更新自由空间点云
            self.freespace_pcl = np.asarray(merged_pcd.points)   # 转换回NumPy数组

            # 7.记录当前位置（用于下次位置比较）
            self.cur_pos_for_freespace = self.cur_pos.copy()
            
        # 8. 发布处理后的自由空间点云
        self.publish_freespace(self.freespace_pcl)   # 发布话题：'/traversable_area'
    
    
    def publish_freespace(self, freespace: np.ndarray):
        stamp = rospy.Time.now()  # 获取当前 ROS1 时间戳
        msg = ros1_bag_utils.create_point_cloud(freespace[:, :3], stamp, frame_id="map")
        self.freespace_pub.publish(msg)   # 发布话题：'/traversable_area_ex'  暂时不要发布，因为会和原本的模块产生冲突
    # =================callback====================

    def inference(self, cv_image):
        """
        Perform open-vocabulary semantic inference on the input image.

        cv_image: np.ndarray, shape (H, W, 3), BGR format
        """
        image = cv_image[:, :, ::-1]  # BGR to RGB
        image = image.copy()

        # 前处理器生成模型输入
        inputs = self.grounding_processor(
            images=image,   # RGB 图像
            text=self.text_prompt,   # config文件中的提示词
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = self.grounding_model(**inputs)

        results = self.grounding_processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=0.35,   # tqf_add: 版本更新后关键字不对，修改box_threshold
            text_threshold=0.35,
            target_sizes=[image.shape[:2]],
        )

        class_names = np.array(results[0]["labels"])
        bboxes = results[0]["boxes"].cpu().numpy()        # (n_boxes, 4)
        confidences = results[0]["scores"].cpu().numpy()  # (n_boxes,)

        det_result = {
            "bboxes": bboxes,
            "labels": class_names,
            "confidences": confidences,
        }

        return det_result
    

    @profile  
    def mapping_processing(self, image, camera_odom, detections, detection_stamp, neighboring_cloud):
        with self.mapping_processing_lock:
            time_start = time.time()

            # ================== Process detection and tracking ==================
            if detections is None:
                inference_start = time.time()
                detections = self.inference(image)   # ===核心代码：只调用了函数一次
                inference_time = time.time() - inference_start

            det_labels = detections['labels']    # 图像物体检测的信息
            det_bboxes = detections['bboxes']
            det_confidences = detections['confidences']
            
            # ------====追踪物体:调用4次-------camera_odom就是机器人本体的位姿
            detections_tracked, _, _ = self.obj_mapper.track_objects(det_bboxes, det_labels, det_confidences, camera_odom)

            # ================== Infer Masks ==================
            mask_start = time.time()  # sam2
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                self.mask_predictor.set_image(image)   # 预处理图像：image=[640,1920,3]

                if len(detections_tracked['bboxes']) > 0:
                    masks, _, _ = self.mask_predictor.predict(
                        point_coords=None,
                        point_labels=None,
                        box=np.array(detections_tracked['bboxes']),  # 利用之前追踪的bboxes
                        multimask_output=False,
                    )   # ===基于'bboxes'预测掩码:[n, 1, 640, 1920]

                    if masks.ndim == 4:
                        masks = masks.squeeze(1)
                    
                    detections_tracked['masks'] = masks
                else: # no information need to add to map
                    # detections_tracked['masks'] = []
                    return
                
            mask_time = time.time() - mask_start

            # ===========图像上标注===========
            if self.ANNOTATE:
                image_anno = image.copy()
                image_verbose = image_anno.copy()

                bboxes = detections_tracked['bboxes']
                masks = detections_tracked['masks']
                labels = detections_tracked['labels']
                obj_ids = detections_tracked['ids']
                confidences = detections_tracked['confidences']

                if len(bboxes) > 0:
                    image_anno = cv2.cvtColor(image_anno, cv2.COLOR_BGR2RGB)
                    class_ids = np.array(list(range(len(labels))))
                    annotation_labels = [
                        f"{class_name} {id} {confidence:.2f}"
                        for class_name, id, confidence in zip(
                            labels, obj_ids, confidences
                        )
                    ]
                    detections = sv.Detections(
                        xyxy=np.array(bboxes),
                        mask=np.array(masks).astype(bool),
                        class_id=class_ids,
                    )
                    image_anno = self.box_annotator.annotate(scene=image_anno, detections=detections)
                    image_anno = self.label_annotator.annotate(scene=image_anno, detections=detections, labels=annotation_labels)
                    image_anno = self.mask_annotator.annotate(scene=image_anno, detections=detections)
                    image_anno = cv2.cvtColor(image_anno, cv2.COLOR_RGB2BGR)

                if len(det_bboxes) > 0:
                    image_verbose = cv2.cvtColor(image_verbose, cv2.COLOR_BGR2RGB)
                    class_ids = np.array(list(range(len(det_labels))))
                    annotation_labels = [
                        f"{class_name} {confidence:.2f}"
                        for class_name, confidence in zip(
                            det_labels, det_confidences
                        )
                    ]
                    detections = sv.Detections(
                        xyxy=np.array(det_bboxes),
                        class_id=class_ids,
                    )
                    image_verbose = self.box_annotator.annotate(scene=image_verbose, detections=detections)
                    image_verbose = self.label_annotator.annotate(scene=image_verbose, detections=detections, labels=annotation_labels)
                    image_verbose = cv2.cvtColor(image_verbose, cv2.COLOR_RGB2BGR)
                    image_verbose = np.vstack((image_verbose, image_anno))

                # draw pcd
                R_b2w = Rotation.from_quat(camera_odom['orientation']).as_matrix()
                t_b2w = np.array(camera_odom['position'])
                R_w2b = R_b2w.T
                t_w2b = -R_w2b @ t_b2w
                cloud_body = neighboring_cloud @ R_w2b.T + t_w2b
                
                # ---------====调用类：返回一个列表，每个元素是一个物体的3D点云，已转换到世界坐标系----------- image_anno是可变对象
                self.cloud_img_fusion.generate_seg_cloud(cloud_body, masks, labels, confidences, R_b2w, t_b2w, image_src=image_anno)

                # ---------保存图像--------
                cv2.imwrite(os.path.join(self.ANNOTATE_OUT_DIR, f"{detection_stamp}.png"), image_anno)
                cv2.imwrite(os.path.join(self.VERBOSE_ANNOTATE_OUT_DIR, f"{detection_stamp}.png"), image_verbose)

                # ros_image = self.bridge.cv2_to_imgmsg(image, encoding='bgr8')
                # seconds = int(detection_stamp)
                # nanoseconds = int((detection_stamp - seconds) * 1e9)
                # ros_image.header.stamp = Time(seconds=seconds, nanoseconds=nanoseconds).to_msg()
                # self.annotated_image_pub.publish(ros_image)

                # cv2.imshow("image", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                # cv2.waitKey(1)

            # ================== Update the map ==================
            # ---------核心代码-------
            mapping_start = time.time()
            self.obj_mapper.update_map(detections_tracked, detection_stamp, camera_odom, neighboring_cloud, image)  # tqf_add
            mapping_time = time.time() - mapping_start

            # ================== Publish the map to ros ==============
            self.publish_map(detection_stamp)   # 修改后的

            # --------使用rerun工具进行可视化-------
            if self.do_visualize_with_rerun:
                if detection_stamp - self.last_vis_stamp > self.vis_interval:
                    self.last_vis_stamp = detection_stamp
                    self.obj_mapper.rerun_vis(camera_odom, regularized=True, show_bbox=True, debug=False)  # 调用函数：可视化
                    self.obj_mapper.rerun_visualizer.visualize_global_pcd(self.global_cloud) 
                    # self.obj_mapper.rerun_visualizer.visualize_local_pcd_with_mesh(np.concatenate(self.cloud_stack, axis=0))
            
            self.log_info(f"Time taken for mapping cbk: {time.time() - time_start:.4f} seconds, inference: {inference_time:.4f} seconds, mask: {mask_time:.4f} seconds, mapping: {mapping_time:.4f} seconds")


    def mapping_callback(self, timer_event):
        # ------定时器：0.5s-------
        if self.new_detection:
            start = time.time()

            self.new_detection = False  # 复位
            
            with self.rgb_cbk_lock:
                if len(self.detection_stamps) < 2:
                    self.log_warn("No detection found. Waiting for detection...")
                    return
                
                detections = None
                detection_stamp = self.detection_stamps[-2]
                image = self.rgb_stack[-2].copy()  # 倒数第二帧图像:[640,1920,3]

            # ================== Time synchronization ==================
            with self.odom_cbk_lock:  # 保护读取
                with self.lidar_odom_cbk_lock:
                    if len(self.odom_stamps) == 0:
                        return
                    
                    det_linear_state_stamp = detection_stamp + self.detection_linear_state_time_bias
                    det_angular_state_stamp = detection_stamp + self.detection_angular_state_time_bias

                    linear_state_stamps = self.lidar_odom_stamps if self.use_lidar_odom else self.odom_stamps
                    angular_state_stamps = self.odom_stamps
                    linear_states = self.lidar_odom_stack if self.use_lidar_odom else self.odom_stack
                    angular_states = self.odom_stack
                    if len(linear_state_stamps) == 0 or len(angular_state_stamps) == 0:
                        print("No odometry found. Waiting for odometry...")
                        return

                    target_left_odom_stamp, target_right_odom_stamp = find_neighbouring_stamps(linear_state_stamps, det_linear_state_stamp)
                    if target_left_odom_stamp > det_linear_state_stamp:  # wait for next detection
                        print("Detection older than oldest odom. Waiting for next detection...")
                        return
                    
                    if target_right_odom_stamp < det_linear_state_stamp: # wait for odometry
                        print(f"Odom older than detection. Right odom: {target_right_odom_stamp}, det linear: {det_linear_state_stamp}. Waiting for odometry...")
                        return

                    target_angular_odom_stamp = find_closest_stamp(angular_state_stamps, det_angular_state_stamp)
                    if abs(target_angular_odom_stamp - det_angular_state_stamp) > 0.1:
                        return

                    # clean up the odom stacks
                    if self.use_lidar_odom: # two stamp reference point to different containers
                        while angular_state_stamps[0] < target_angular_odom_stamp:
                            angular_states.pop(0)
                            angular_state_stamps.pop(0)

                    while linear_state_stamps[0] < min(target_left_odom_stamp, target_angular_odom_stamp):
                        linear_states.pop(0)
                        linear_state_stamps.pop(0)

                    # 从 linear_states 中提取对应的状态值
                    left_linear_odom = self.odom_stack[linear_state_stamps.index(target_left_odom_stamp)]
                    right_linear_odom = self.odom_stack[linear_state_stamps.index(target_right_odom_stamp)]
                    angular_odom = self.odom_stack[angular_state_stamps.index(target_angular_odom_stamp)]

                    linear_left_ratio = (det_linear_state_stamp - target_left_odom_stamp) / (target_right_odom_stamp - target_left_odom_stamp) if target_right_odom_stamp != target_left_odom_stamp else 0.5
                    assert linear_left_ratio <= 1.0 and linear_left_ratio >= 0.0 
                    # DEBUG：
                    # print(f"linear_left_ratio: {linear_left_ratio}, target_left_odom_stamp: {target_left_odom_stamp}, target_right_odom_stamp: {target_right_odom_stamp}, det_linear_state_stamp: {det_linear_state_stamp}")

                    # interpolate for the camera odometry
                    camera_odom = {}
                    camera_odom['position'] = np.array(right_linear_odom['position']) * linear_left_ratio + np.array(left_linear_odom['position']) * (1 - linear_left_ratio)
                    camera_odom['linear_velocity'] = np.array(right_linear_odom['linear_velocity']) * linear_left_ratio + np.array(left_linear_odom['linear_velocity']) * (1 - linear_left_ratio)
                    # SLERP
                    rotations = Rotation.from_quat([left_linear_odom['orientation'], right_linear_odom['orientation']])
                    slerp = Slerp([0, 1], rotations)
                    camera_odom['orientation'] = slerp(linear_left_ratio).as_quat()
                    camera_odom['angular_velocity'] = angular_odom['angular_velocity']

            # ================== Find the cloud collected around rgb timestamp ==================
            with self.cloud_cbk_lock:
                # ============lidar：'/registered_scan'===========
                if len(self.cloud_stamps) == 0:
                    return
                
                while (len(self.cloud_stamps) > 0 and self.cloud_stamps[0] < (detection_stamp - 1.0)):
                    self.cloud_stack.pop(0)   # 删除所有早于 detection_stamp - 1.0 秒的点云数据（即保留最近 1.0 秒内的数据）
                    self.cloud_stamps.pop(0)
                    if len(self.cloud_stack) == 0:
                        return

                neighboring_cloud = []
                for i in range(len(self.cloud_stamps)):
                    if self.cloud_stamps[i] >= (detection_stamp - 0.3) and self.cloud_stamps[i] <= (detection_stamp + 0.3):
                        neighboring_cloud.append(self.cloud_stack[i])

                if len(neighboring_cloud) == 0:
                    return
                else:
                    neighboring_cloud = np.concatenate(neighboring_cloud, axis=0)   # 合并点云[30617,3]：将所有点云沿 axis=0（行方向）拼接为单个数组

                if self.last_cam_odom is not None:
                    if np.linalg.norm(self.last_cam_odom['position'] - camera_odom['position']) < self.odom_move_dist_thresh:
                        return
                
            self.last_cam_odom = camera_odom
            if not self.mapping_processing_lock.locked():
                # =============这里调用map建图模块：新线程程序入口===============
                # 只调用了这一次
                # 在后台新建一个线程来执行建图相关的处理任务，处理内容包括输入图像、相机位姿、检测结果和点云等数据，从而实现异步建图或语义融合，不会阻塞主程序流程
                threading.Thread(target=self.mapping_processing, args=(image, camera_odom, detections, detection_stamp, neighboring_cloud)).start()


    # ---------定时器--------
    def publish_queried_captions(self, timer_event):
        if self.queried_captions is None:
            return
        queried_caption_str = json.dumps(self.queried_captions)
        self.caption_pub.publish(String(data=queried_caption_str))   # 发布话题：'/queried_captions'

    # ---------sub map-------
    def publish_map(self, stamp):
        seconds = int(stamp)
        nanoseconds = int((stamp - seconds) * 1e9)

        bbox_marker_array_msg = MarkerArray()
        text_marker_array_msg = MarkerArray()
        bbox_marker_array_list = []
        text_marker_array_list = []

        clear_marker = Marker()
        clear_marker.header.frame_id = 'map'
        clear_marker.header.stamp = Time(seconds, nanoseconds-1e4)   # ros1的写法
        clear_marker.action = Marker.DELETEALL
        bbox_marker_array_list.append(clear_marker)
        text_marker_array_list.append(clear_marker)

        bbox_msg_list, text_msg_list, ros_pcd = self.obj_mapper.to_ros1_msgs(stamp)   # ===self.obj_mapper
        if ros_pcd is not None:
            self.obj_cloud_pub.publish(ros_pcd)   # 发布话题：'/obj_points'
            
        for msg in bbox_msg_list:
            bbox_marker_array_list.append(msg)
        for msg in text_msg_list:
            text_marker_array_list.append(msg)

        if len(bbox_marker_array_list) > 1:
            bbox_marker_array_msg.markers = bbox_marker_array_list
            self.obj_box_pub.publish(bbox_marker_array_msg)  # 发布话题：‘/obj_box_pub’
        if len(text_marker_array_list) > 1:
            text_marker_array_msg.markers = text_marker_array_list
            self.obj_text_pub.publish(text_marker_array_msg)   # 发布话题：'/obj_labels'
            
    # ---------发布话题-------

    def cleanup(self):
        self.log_info("Cleaning up resources...")
        self.running = False
        rospy.signal_shutdown("Shutting down state machine")
        self.log_info("Resources freed and ROS shutdown completed.")

    def run_once(self):
        if not self.running:
            return

    def run(self):
        try:
            self.log_info("Semantic_mapping_node started!")

            # replace rospy.spin()
            while not rospy.is_shutdown() and self.running:
                self.run_once()
                rospy.sleep(0.05)
            
        except rospy.ROSInterruptException:
            self.log_warn("ROS interrupt received")
        finally:
            self.cleanup()


if __name__ == '__main__':
    sm = SemanticMapNode()
    
    sm.log_info("ROS node initialized")
    
    sm.run()

