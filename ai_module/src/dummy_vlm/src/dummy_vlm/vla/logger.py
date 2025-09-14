import rospy
import requests
from std_msgs.msg import String
from flask_socketio import SocketIO

# 全局变量（会在主入口初始化）
_socketio = None
_log_pub = None

def init_logger(socketio_instance, log_publisher=None):
    """初始化日志系统（必须在主入口调用）"""
    global _socketio, _log_pub
    _socketio = socketio_instance
    _log_pub = log_publisher

def log_llm(msg):
    """发送日志到Web界面"""
    if _socketio:
        _socketio.emit('log_update', {'log': msg}, namespace='/')

def log_llm_info(msg):
    """信息级别日志"""
    if rospy.core.is_initialized():
        full_msg = f"[{rospy.get_name()}]: {msg}"
        rospy.loginfo(full_msg)
        log_llm(full_msg)
        
        if _log_pub:
            _log_pub.publish(String(full_msg))
    else:
        print(f"[INFO]: {msg}")  # ROS未初始化时的回退

def log_llm_warn(msg):
    """警告级别日志"""
    if rospy.core.is_initialized():
        full_msg = f"[{rospy.get_name()}]: {msg}"
        rospy.logwarn(full_msg)
        log_llm(full_msg)
        
        if _log_pub:
            _log_pub.publish(String(full_msg))
    else:
        print(f"[WARN]: {msg}")


def log_map_1(msg):
    if _socketio:
        _socketio.emit('map_update', {'message': msg}, namespace='/')

def log_map(msg):
    try:
        response = requests.post(
            'http://localhost:16552/api/log',
            json={'msg': msg},
            timeout=2  # timeout
        )
        # print(f"日志发送状态: {response.status_code}")
    except Exception as e:
        # print(f"发送失败: {e}")
        pass

def log_map_info(msg):
    if rospy.core.is_initialized():
        full_msg = f"[{rospy.get_name()}]: {msg}"
        rospy.loginfo(full_msg)
        log_map(full_msg)
        
        if _log_pub:
            _log_pub.publish(String(full_msg))
    else:
        print(f"[INFO]: {msg}")  # ROS未初始化时的回退

def log_map_warn(msg):
    if rospy.core.is_initialized():
        full_msg = f"[{rospy.get_name()}]: {msg}"
        rospy.logwarn(full_msg)
        log_map(full_msg)
        
        if _log_pub:
            _log_pub.publish(String(full_msg))
    else:
        print(f"[WARN]: {msg}")