import time
import rospy
import numpy as np

from dummy_vlm.vla.queryVLM import QueryVLM
from dummy_vlm.vla.queryGenerator import generate_query, get_question_prompt, get_obj_retrieval_prompt, get_objects_of_interest_prompt
from dummy_vlm.vla.postProcess import processResponse
from dummy_vlm.active_map.wpNav import WaypointController
from dummy_vlm.semantic_map.gridMap import GridMapHandler

from dummy_vlm.vla.logger import log_llm_info, log_llm_warn

class QuestionHandler:
    def __init__(self, model_name):
        self.grid_map_handler = GridMapHandler()
        self.vlm = QueryVLM(model_name)    
        self.pose = WaypointController()
        self.process_response = processResponse()

        self.localize_objects = None
        self.semantic_map = None
        self.semantic_map_channels = {}
        self.grid_map =None
        self.grid_map_boundary =None
        self.origin =None

        self.log_info = log_llm_info
        self.log_warn = log_llm_warn

    def format_filtered_objects(self, object_dict, cur_pos):
        """item = [obj['name'],
                    absolute_id,
                    obj["centroid"][0],
                    obj["centroid"][1],
                    obj["centroid"][2],
                    obj['caption'],
                    obj['largest_face']
                    grid_coord[0],
                    grid_coord[1],
                    grid_coord[2],
                ]
        """
        # get xyz coords
        filtered_coords = [[float(obj["centroid"][0]), float(obj["centroid"][1]), float(obj["centroid"][2])] for obj in object_dict.values()]
        # convert object/robot coords to gridmap coords
        grid_coords = self.grid_map_handler.convert_global_to_grid(filtered_coords)
        robot_coords = self.grid_map_handler.convert_global_to_grid([cur_pos])

        formatted_str = ""
        for absolute_id, obj, grid_coord in zip(object_dict.keys(), object_dict.values(), grid_coords):
            obj_name = obj['name']
            x, y, z = float(obj["centroid"][0]), float(obj["centroid"][1]), float(obj["centroid"][2])
            formatted_str += f"Object: {obj_name}, absolute_id is: {absolute_id}, the Global location in environment is at: ({x}, {y}, {z}).\n"

            formatted_str += (
                f"Under 2D grid map coordinates, the robot starts at {tuple(robot_coords[0].tolist())}, and the {obj_name} is at: ({grid_coord.tolist()}).\n"
            )

            formatted_str += f"The attribute text description of {obj_name} is: {obj['caption']}.\n"
            
            formatted_str += "\n"
        return formatted_str
    
    def extract_objects_of_interest(self, instruction):
        prompt = get_objects_of_interest_prompt(instruction)
        response = self.vlm.query(prompt)
        return response.split(',') if response else []
    
    def get_retrieved_objects(self, query_list, semantic_dict):
        """Retrieve relevant objects from object list given noun list"""
        prompt = get_obj_retrieval_prompt()
        filtered_objects = self.vlm.filter_objects(query_list, semantic_dict, prompt)
        return filtered_objects
    
    def handle_numerical(self, question, info):
        self.log_info(f"Handling numerical question: {question}")
        
        query = generate_query(info, self.grid_map_boundary, question, self.grid_map, query_type="numerical")  # 获得提示词
        
        # self.log_info(query)
        response = self.vlm.query(query)
        self.log_info(f"API Response: {response}")
        return self.apply_postprocess('numerical', response, self.localize_objects)
        
    def handle_object_reference(self, question, info):
        self.log_info(f"Handling object_reference question: {question}")
        query = generate_query(info, self.grid_map_boundary, question,self.grid_map, query_type="object_reference")
        # self.log_info(query)
        response = self.vlm.query(query)
        self.log_info(f"API Response: {response}")

        # ---------tqf_add----------
        localize_objects = self.localize_objects   
        filtered_coords = [
            [float(obj["centroid"][0]), float(obj["centroid"][1]), float(obj["centroid"][2])]
            for obj in localize_objects.values()
        ]
        # convert object/robot coords to gridmap coords
        grid_coords = self.grid_map_handler.convert_global_to_grid(filtered_coords)
        for i, (obj_id, obj_data) in enumerate(localize_objects.items()):
            obj_data["grid_point"] = grid_coords[i]
            localize_objects[obj_id] = obj_data
        # ---------tqf_add----------

        return self.apply_postprocess('object_reference', response, localize_objects)

    def handle_instruction_following(self, question, info):
        self.log_info(f"Handling instruction_following question: {question}")
        query = generate_query(info, self.grid_map_boundary, question, self.grid_map, query_type="instruction_following")
        # self.log_info(query)
        response = self.vlm.query(query)
        self.log_info(f"API Response: {response}") 

        grid_x = int(np.floor((self.pose.current_pose.x - self.origin[0]) / 0.25))
        grid_y = int(np.floor((-1* self.pose.current_pose.y - self.origin[1])/ 0.25))    
        return self.apply_postprocess('instruction_following', response,  self.localize_objects, self.grid_map, self.origin, (grid_x, grid_y))

    def process_question(
            self, 
            question: str,
            object_dict: dict,
            cur_pos: np.ndarray,
        ):
        self.grid_map, self.origin = self.grid_map_handler.get_grid_map()

        self.grid_map_boundary = {
            'x_min': 0,
            'y_min': 0,
            'x_max': self.grid_map.shape[0],
            'y_max': self.grid_map.shape[1],
        }   # 提取栅格地图的边界
        
        prompt = get_question_prompt(question)   # acquire prompt
        response = self.vlm.query(prompt).replace('*', '').strip().lower()   # classi
        self.log_info(f"response: {response}")
        valid_responses = {'numerical', 'object reference', 'instruction following'}

        if response in valid_responses:
            objects_of_interest = self.extract_objects_of_interest(question)  # 提取查询中的物体
            filtered_obj_ids = self.get_retrieved_objects(objects_of_interest, object_dict)   # 基于llm的过滤
            if '-1' in object_dict:
                filtered_obj_ids.append('-1') 
            self.log_info(f"filtered_obj_ids: {filtered_obj_ids}")
            self.localize_objects = {int(obj_id):object_dict[obj_id] for obj_id in filtered_obj_ids} 

            info = self.format_filtered_objects(self.localize_objects, cur_pos)  # 形式化数据，构造提示词

            # --------core code：three tasks-----------
            if response == 'numerical':
                return self.handle_numerical(question, info)
            elif response == 'object reference':
                return self.handle_object_reference(question, info)
            elif response == 'instruction following':
                return self.handle_instruction_following(question, info)
        else:
            self.log_warn(f"Invalid response: {response}")


    def apply_postprocess(self, query_type, response, localize_objects, grid_map=None, origin=None, current_location=None):
        """
        Applies the appropriate post-processing based on the query type.

        Args:
            query_type (str): The type of query ('numerical', 'object_reference', 'instruction_following').
            response (str): The raw response from the VLM.
            localized_points (list): List of localized objects and their grid coordinates.
            find_global_and_scale_func (function, optional): A function to find global coordinates and scale. Required for object reference and instruction following queries.

        Returns:
            dict: The processed response.
        """
        if query_type == 'numerical':
            return self.process_response.process_numerical_response(response, localize_objects)
        
        elif query_type == 'object_reference':
            return self.process_response.process_object_reference_response(response, localize_objects)
        
        elif query_type == 'instruction_following':
            return self.process_response.process_instruction_following_response(response, localize_objects, grid_map, origin, current_location)