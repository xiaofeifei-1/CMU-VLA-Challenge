#!/usr/bin/env python

# Author: Anand Mohan Singh
# This script creates a state machine that interacts with ROS for Semantic mapping and answering spatial queries.
# It also launches a Flask web server for a GUI to interact with the state machine.
# Default link to access the web interface for GUI: http://localhost:16552

import os

# ----DEBUG----
# new_path = "/home/vln20/Documents/Tommy/iros_ws/irosvla_ros1/ai_module"
# os.chdir(new_path)
# new_cwd = os.getcwd()
# print(f"新工作目录: {new_cwd}")
# ----DEBUG----

# -------DEBUG------
# print("curr_work_path:", os.getcwd())
# script_path = os.path.abspath(__file__)
# parent_dir = os.path.dirname(os.path.dirname(script_path))
# os.chdir(parent_dir)
# print("curr_work_path:", os.getcwd())
# -------DEBUG------

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import json
import threading
import time
import rospy
import rospkg
import signal
import sys
import pickle
import numpy as np
from enum import Enum

import webbrowser  # 网页浏览器控制
from flask import Flask, render_template, request  # Flask web框架
from flask_socketio import SocketIO  # Flask-SocketIO实时通信

from std_msgs.msg import String
from nav_msgs.msg import Odometry
from visualization_msgs.msg import MarkerArray
from sensor_msgs.msg import PointCloud2
from rosgraph_msgs.msg import Log

from dummy_vlm.active_map.planner import Planner
from dummy_vlm.active_map.wpNav import WaypointController
from dummy_vlm.vla.publisher import publish_waypoints
from dummy_vlm.vla.handleQuestions import QuestionHandler

from dummy_vlm.vla.logger import init_logger, log_llm_info, log_llm_warn

rospack = rospkg.RosPack()
pkg_path = rospack.get_path('dummy_vlm')
app = Flask(__name__, template_folder=os.path.join(pkg_path, 'templates'))
socketio = SocketIO(app, async_mode='threading', cors_allowed_origins="*")

init_logger(socketio)

class State(Enum):
    INITIALIZE = 1
    MAPPING = 2
    ASK_QUESTION = 3
    ANSWERING = 4

class LLMPlannerNode:
    def __init__(self):
        rospy.init_node('llm_planner_node')

        self.state = State.INITIALIZE  # 1
        self.semantic_map = None
        self.nav_complete = False
        self.question = ""
        self.ques_handler = QuestionHandler(model_name="doubao")   # doubao  

        self.logs = []
        self.answer = ""
        self.running = True

        # semnatic map
        self.semantic_map_path = os.path.abspath('./semantic_map.pkl')
        self.map_flag = True if os.path.exists(self.semantic_map_path) else False  # 是否存在 semantic_map.pkl
        # -----DEBUG-----
        # self.map_flag = False   
        # -----DEBUG-----

        self.map_ready = False
        self.object_dict = None
        self.obj_query_response_echo = None
        self.cur_pos = np.array([0., 0., 0.])

        # pub and sub
        self.freespace_sub = rospy.Subscriber('/traversable_area', PointCloud2, self.ques_handler.grid_map_handler.pointcloud_callback)
        self.caption_sub = rospy.Subscriber('/queried_captions', String, self.handle_captions, queue_size=1)
        self.query_sub = rospy.Subscriber('/challenge_question', String, self.query_callback)    # 订阅问题输入话题
        self.gohome_sub = rospy.Subscriber('/go_home', String, self.go_home_callback)           # 订阅返回原点命令话题
        self.pose_sub = rospy.Subscriber('/state_estimation', Odometry, self.handle_pose, queue_size=1)
        self.map_ready_sub = rospy.Subscriber('/map_ready', String, self.map_ready_callback)

        self.answer_pub = rospy.Publisher('/llm_planner_answer', String, queue_size=10)
        self.object_query_pub = rospy.Publisher('/object_query', String, queue_size=5)

        self.log_pub = rospy.Publisher('/llm_planner_log', String, queue_size=10)

        # init_logger(socketio, self.log_pub)
        self.log_info = log_llm_info
        self.log_warn = log_llm_warn

    # =======callback========
    def map_ready_callback(self, msg):
        if msg.data == "READY":  # 检查特定字符串
            self.map_ready = True
            self.log_info(f"Received map ready signal: {msg.data}")

    def handle_captions(self, msg: String):
        response_dict = json.loads(msg.data)
        self.object_dict = response_dict["response"]
        self.obj_query_response_echo = response_dict["query"]

    def go_home_callback(self, ):
        """rewalk start point"""
        self.log_info("Returning to home position...")
        waypoints = [(0.0, 0.0)]  
        publish_waypoints(waypoints)  # pub_topic：/way_point_with_heading
        self.log_info("Navigating to home position (0,0).")

    def query_callback(self, msg):
        """/challenge_question"""
        question = msg.data
        if question:
            self.ask_question(question)

    def handle_pose(self, pose: Odometry):
        self.cur_pos[0] = pose.pose.pose.position.x
        self.cur_pos[1] = pose.pose.pose.position.y
        self.cur_pos[2] = pose.pose.pose.position.z

    def run(self):
        try:
            self.log_info("LLMPlannerNode started!")
            self.log_info(f"Web interface: http://localhost:16552")
            while not rospy.is_shutdown() and self.running:
                if self.state == State.INITIALIZE:
                    self.initialize()
                elif self.state == State.MAPPING:
                    self.mapping()
                elif self.state == State.ASK_QUESTION:
                    rospy.sleep(1)
                elif self.state == State.ANSWERING:
                    self.answering()
        except rospy.ROSInterruptException:
            rospy.logwarn("ROS interrupt received")
        finally:
            self.cleanup()

    def initialize(self):
        try:
            self.log_info("Initializing ROS environment...")
            while not self.ques_handler.grid_map_handler.is_map_ready() and self.running:
                rospy.sleep(1)
            self.state = State.MAPPING     # 2
        except Exception as e:
            self.log_warn(f"Error initializing ROS environment: {e}")
            self.state = State.INITIALIZE  # 1

    def query_objects(self, object_nouns):
        object_json = json.dumps(object_nouns)
        object_msg = String(data=object_json)
        self.object_query_pub.publish(object_msg)

    def require_object_dict(self, ):
        self.query_objects(["GET_ALL"])
        self.log_info("Queried objects")
        while self.obj_query_response_echo != ["GET_ALL"]:
            pass
        
    def mapping(self):
        try:      
            self.log_info("Waiting for the agent to navigate and map the environment...")

            if self.map_flag:
                self.load_semantic_map()
            else:
                self.log_info(f"Please waiting for map to be ready........")
                while not rospy.is_shutdown() and not self.map_ready:
                    time.sleep(0.05)
                if rospy.is_shutdown():
                    raise rospy.ROSInterruptException("ROS shutdown triggered")
                
                self.create_semantic_map()

            self.state = State.ASK_QUESTION  # 3
            self.log_info("Ready to process questions via /challenge_question topic")

        except Exception as e:
            self.log_warn(f"Error during mapping: {e}")
            self.state = State.INITIALIZE  # 1

    def load_semantic_map(self):
        try:
            self.log_info("Loading the stored map and waypoints...")
            with open(self.semantic_map_path, 'rb') as file:
                self.object_dict = pickle.load(file)
            self.log_info("semantic map loaded from file.")
        except (FileNotFoundError, pickle.PickleError) as e:
            self.log_warn(f"Error loading stored map: {e}")
            self.create_semantic_map()  # remap

    def save_semantic_map(self):
        with open(self.semantic_map_path, 'wb') as file:
            pickle.dump(self.object_dict, file)    # save map
        self.log_info("Semantic map saved!")

    def create_semantic_map(self):
        try:
            self.log_info("Starting semantic map creation...")

            planner = Planner(self.ques_handler.grid_map_handler)
            waypoint_list = planner.plan_full_coverage_path()

            controller = WaypointController()
            navigation_successful = controller.run(waypoint_list)

            if navigation_successful:
                self.require_object_dict()
                self.save_semantic_map()  # save map
            else:
                self.log_warn("Navigation unsuccessful, retrying...")
                self.state = State.MAPPING  # 2
        except Exception as e:
            self.log_warn(f"Error creating semantic map: {e}")
            self.state = State.INITIALIZE  # 1

    def ask_question(self, question):
        self.question = question
        self.state = State.ANSWERING  # 4

    def answering(self):
        try:
            self.ques_handler.process_response.publisher_manager.clear_object_marker()  # clear selected markers

            if not self.object_dict:
                self.log_info("Semantic map is not set. Cannot process the question.")
                self.state = State.ASK_QUESTION   # 3
                return "Semantic map is not set. Cannot process the question."

            class_list = [obj['name'] for obj in self.object_dict.values()]
            self.log_info(f"Acquire semantic class: {class_list}")

            self.log_info(f"Processing question: {self.question}")
            self.answer = self.ques_handler.process_question(self.question, self.object_dict, self.cur_pos)  
            self.log_info(f"Answer: {self.answer}")

            socketio.emit('answer', {'answer':self.answer}, namespace='/')  # 通过SocketIO发送答案到界面
            self.answer_pub.publish(String(self.answer))
            
            self.state = State.ASK_QUESTION     # 3
            self.log_info("Ready for next question via /challenge_question topic")

            if not self.map_flag:
                self.require_object_dict()  # dynamicly acquire
            else:
                pass
        
            return self.answer
        
        except Exception as e:
            self.log_warn(f"Error answering question: {e}")
            self.state = State.ASK_QUESTION    # 3 
            self.log_info("Ready for next question via /challenge_question topic")

    def get_current_state(self):
        return self.state

    def get_last_answer(self):
        return self.answer

    def cleanup(self):
        self.log_info("Cleaning up resources...")
        self.running = False
        rospy.signal_shutdown("Shutting down state machine")
        self.log_info("Resources freed and ROS shutdown completed.")
        

llmp = LLMPlannerNode()

llmp.log_info("llm_planner_node initialized!")
def run_llm_planner():
    llmp.run()

llm_planner_thread = threading.Thread(target=run_llm_planner)
llm_planner_thread.start()


@socketio.on('connect')
def handle_connect():
    for log in llmp.logs:
        socketio.emit('log_update', {'log': log})
    llmp.logs=[]

@app.route('/')
def index():
    return render_template('index.html')  # 加载​实时日志查看和问答系统​​的网页界面

# HTTP API 接收日志并转发到 Socket.IO
@app.route('/api/log', methods=['POST'])
def handle_log():
    msg = request.json.get('msg', '')
    socketio.emit('map_update', {'message': msg}, namespace='/')
    # print(f"转发日志: {msg}")  # DEBUG
    return {'status': 'success'}


@socketio.on('submit_question')
def handle_question(data):
    question = data.get('question', "")
    # socketio.emit('log_update', {'log': llmp.logs}, namespace='/')
    # llmp.logs = []
    if question:
        llmp.ask_question(question)  
        while llmp.get_current_state() != State.ASK_QUESTION:
            # for log in llmp.logs:
            #     socketio.emit('log_update', {'log': log})
            # llmp.logs = []

            time.sleep(0.01)
        # socketio.emit('answer', {'answer': llmp.get_last_answer()})
    else:
        socketio.emit('answer', {'answer': "No question provided."})

@socketio.on('go_home')
def handle_go_home():
    llmp.log_info("Go to Home button pressed.")
    # Append home waypoint and publish it to the robot
    waypoints = [(0, 0)]  
    publish_waypoints(waypoints)  # pub：/way_point_with_heading
    
    socketio.emit('log_update', {'log': "Navigating to home position (0,0)."})


@socketio.on('shutdown_system')
def handle_shutdown():
    llmp.save_semantic_map()   # save map
    llmp.cleanup()
    os._exit(0)   # Exit the entire program


def signal_handler(sig, frame):
    llmp.cleanup()
    llm_planner_thread.join()  # Ensure state machine thread is joined before exit
    os._exit(0)


signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)


if __name__ == '__main__':
    def start_server():
        socketio.run(app, host='0.0.0.0', port=16552, debug=False)
    
    server_thread = threading.Thread(target=start_server)
    server_thread.start()

    # Add a small delay to ensure the server has started
    time.sleep(0.5)

    # Open the web browser automatically 
    webbrowser.open_new_tab("http://localhost:16552")



# command：rosrun dummy_vlm llm_planner_node.py

# ====qurey====
# Numerical:
# How many pillows are on a sofa?

# Instruction Following:
# First, go near the fireplace, then go to the window closest to the bookcase, and stop at the chair farthest from the mirror.

# Object Reference:
# Find the fossil decoration closest to the phone.

