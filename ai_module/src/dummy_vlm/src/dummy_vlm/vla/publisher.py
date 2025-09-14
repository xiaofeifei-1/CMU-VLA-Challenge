import rospy
import time
from visualization_msgs.msg import Marker    
from geometry_msgs.msg import Pose2D
from std_msgs.msg import Int32
from time import sleep
from scipy.spatial.transform import Rotation as R

from dummy_vlm.active_map.wpNav import WaypointController

numerical_pub = rospy.Publisher('/numerical_response', Int32, queue_size=10)
controller = WaypointController(threshold = 0.8)


class publisherManager:
    def __init__(self):
        self.selected_marker_pub = rospy.Publisher('/selected_object_marker', Marker, queue_size=10)

        self.object = None

    def initial_object(self, object):
        self.object = object

    def publish_object_marker(self, recolor_flag = False):   
        # Create a Marker message
        marker = Marker()
        marker.header.frame_id = "map"  # Reference frame
        marker.header.stamp = rospy.Time.now()
        marker.ns = self.object['name']
        marker.id = 0
        marker.type = Marker.CUBE     # Assuming a cube for bounding box
        marker.action = 0

        # Set the position of the marker
        marker.pose.position.x = self.object['point'][0]
        marker.pose.position.y = self.object['point'][1]
        marker.pose.position.z = self.object['point'][2]
        marker.pose.orientation.x = 0.0
        marker.pose.orientation.y = 0.0
        marker.pose.orientation.z = 0.0
        marker.pose.orientation.w = 1.0

        # Set the scale (bounding box size)
        marker.scale.x = self.object['scale'][0]
        marker.scale.y = self.object['scale'][1]
        marker.scale.z = self.object['scale'][2]

        # Set the color of the marker
        if recolor_flag:
            marker.color.r = 1.0
            marker.color.g = 1.0
            marker.color.b = 0.0
            marker.color.a = 0.6   # Alpha (transparency)
        else:
            marker.color.r = 0.0
            marker.color.g = 0.0
            marker.color.b = 1.0
            marker.color.a = 1.0  

        # Publish the marker
        start_time = rospy.Time.now()

        # Publish the marker for 5 seconds
        while not rospy.is_shutdown():
            current_time = rospy.Time.now()
            if (current_time - start_time).to_sec() > 3:
                break
            self.selected_marker_pub.publish(marker)
            rospy.sleep(0.1)  # Sleep for 0.1 seconds to avoid excessive publishing

    def clear_object_marker(self,):
        marker = Marker()
        marker.header.frame_id = "map"
        marker.header.stamp = rospy.Time.now()
        marker.id = 0
        marker.ns = self.object['name'] if self.object else "Nothing"
        marker.type = Marker.CUBE
        marker.action = Marker.DELETE
        
        self.selected_marker_pub.publish(marker)

    def publish_reference_waypoint(self):
        waypoint = [[self.object['point'][0], self.object['point'][1], self.object['point'][2]]]

        navigation_successful = controller.run(waypoint)
        
        if navigation_successful:
            self.publish_object_marker(navigation_successful)

        return navigation_successful


def publish_waypoints(waypoints):
    
    navigation_successful = controller.run(waypoints)
    
    return navigation_successful

def publish_numerical(answer):
    answer = int(answer)
    msg = Int32()
    msg.data = answer

    repeats = 5  # repub 5 counts
    for k in range(repeats):
        numerical_pub.publish(msg)
        sleep(0.05)

