# queryGenerator.py
def generate_query(info, grid_map_boundary, instruction, grid_map, query_type="numerical"):
    if query_type == "numerical":
        query = (
            f"""You are an intelligent assistive robot with access to localized points of objects of interest within an environment.
            Example: How many pillows are on the sofa.
        	Reasoning: The sofa is centered at (27, 36) and covers grid coordinates from (21, 34) to (33, 38). The pillows are centered at (30, 36), (23, 36), (25, 36), and (28, 36), with each pillow covering specific grid coordinates. The grid coordinates of all four pillows overlap with the grid coordinates of the sofa.
            Answer:4

            Environment Context:
            - The environment contains various objects, each with a specific type, location, and size.
            - Environment boundary: 
                X range: {grid_map_boundary['x_min']} to {grid_map_boundary['x_max']} 
                Y range: {grid_map_boundary['y_min']} to {grid_map_boundary['y_max']}
            - You have localized points for these objects.
                   
            Based on the grid map and the localized objects, please analyze the provided information to understand the geometrical and spatial arrangement of the objects within the environment 
            and answer the question.  
            Localized Points of Objects of Interest:
            While mapping, you saw the layout of the house; you saw the following objects with their Global location in environment and as grid coordinates of the map.
            {info}          
            Question: {instruction}            
            Use chain of thought reasoning as in above example to support your answer.
            Response Format:
            Provide the answer as a single integer.
            Please ONLY respond in the format: 
            Reasoning: reason about the given answer and
            Answer: your answer
            """
        )
    elif query_type == "object_reference":
        query = (
            f"""You are an intelligent assistive robot with access to localized points of objects of interest within an environment.                      
            Example: Find the potted plant near the book on the cabinet
        	Reasoning:
        	The question asks for the potted plant near the book on the cabinet. The localized points of objects of interest show that there are 6 potted plants and 6 books in the environment.
        	The cabinet is at grid coordinates (33, 26) and there are six possible locations for the potted plant [(9,51),(9,51),(19,26),(48,27),(36,26),(23,51)] and six possible locations for the book [(26,51),(26,51),(26,51),(26,51),(35,26),(25,51)].
            Therefore, there are 36 possible combinations of potted plant and book near the cabinet.
        	We need to find the combination where the potted plant is geometrically near the book on the cabinet in terms of grid coordinates.
        	Answer: Potted plant at grid coordinates (36, 26)  


            Environment Context:
            - The environment contains various objects, each with a specific type, location, and size.
            - Environment boundary: 
                X range: {grid_map_boundary['x_min']} to {grid_map_boundary['x_max']} 
                Y range: {grid_map_boundary['y_min']} to {grid_map_boundary['y_max']}
            - You have localized points for these objects.
                   
            Based on the grid map and the localized objects, please analyze the provided information to understand the geometrical and spatial arrangement of the objects within the environment 
            and answer the question.            
            Localized Points of Objects of Interest:
            While mapping, you saw the layout of the house; you saw the following objects with their Global location in environment and as grid coordinates of the map.
            {info}
 
            Question: {instruction}  
            Use chain of thought reasoning as in above example

            Your answer should be the UNIQUE coordinates of only the target object from the list of localized points provided.
            Please ONLY respond in the format: 
            Answer: (x,y)
            """
        )

    elif query_type == "instruction_following":
       
        query = (f"""You are an intelligent assistive robot with access to localized points of objects of interest within an environment.


            Environment Context:
            - The environment contains various objects, each with a specific type, location, and size.
            - Environment boundary: 
                X range: {grid_map_boundary['x_min']} to {grid_map_boundary['x_max']} 
                Y range: {grid_map_boundary['y_min']} to {grid_map_boundary['y_max']}
            - You have localized points for these objects.

            
            Based on the grid map and the localized objects, please analyze the provided information to understand the geometrical and spatial arrangement of the objects within the environment 
            and answer the question.            
            Localized Points of Objects of Interest:
            While mapping, you saw the layout of the house; you saw the following objects with their Global location in environment and as grid coordinates of the map.
            {info}
 
            Question: {instruction}  
            Use chain of thought reasoning, as demonstrated in the example above.
            Break down the task into a series of task and then classify them in below possible placeholders
            action_list[Goto(x,y), Between((x1,y1),(x2,y2)), Avoidbetween((x1,y1),(x2,y2), StopAt(x,y)]
            Please ONLY respond in the format: RESPONSE FORMAT: 
            -Reasoning: Explain the reasoning behind the answer, including how the target objects and path were determined.
            -Answer: output should be a list of these placeholders in  order of instruction followiing
            This sould follow the order of naviagtion as in instruction
                    
            
            Example Output Format:
            - Reasoning: [explain your reasoning here]
            - Answer: 
                Goto(2,2)
                Between((24,15),(32,15))
                Goto(21,28)
                StopAt(2,47)
               
            """)
    else:
        query = "Unsupported query type."

    return query


def get_question_prompt(question):
    prompt = (f'''You are tasked with classifying questions into one of three types based on their content. Below are descriptions of the three types of questions you need to classify:

    """Numerical Questions:
            These questions ask about the quantity of objects that fit certain attributes or spatial relations.
            The response is expected to be an integer number.
            Examples:
                How many blue chairs are between the table and the wall?
                How many black trash cans are near the window?
                Count the number of chairs with pillows on them.
                How many computer monitors are on the table closest to the map wall decal?


        Object Reference Questions:
            These questions ask the system to find a specific object located in the scene based on spatial relations and/or attributes.
            The response is expected to be a bounding box around the object, with the center point used as a waypoint to navigate the robot system.
            Examples:
                Find the potted plant on the kitchen island that is closest to the fridge.
                Find the orange chair between the table and sink that is closest to the window.
                The lantern between the vase and the stone decoration that is closest to the vase.
                The blue chair that is closest to the cup of coffee.


        Instruction-Following Questions:
            These questions instruct the system to take a certain path or trajectory using objects as references.
            The response is expected to be a sequence of waypoints.
            Examples:
                Take the path near the window to the fridge.
                Avoid the path between the two tables and go near the blue trash can near the window.
                Go near the stool under the picture and stop at the small table farthest from the columns.
                First, go to the potted plant furthest from the hookah, then take the path between the two columns, and stop at the tray on the table.
    """
              
        valid_responses = {'numerical', 'object reference', 'instruction following'}
        Your task: Classify the following question into one of the three types listed above. Provide your classification in **only one** of the following formats:: 
        - numerical 
        - object reference 
        - instruction following

        Question: {question}  
        '''
    )
    return prompt


def get_objects_of_interest_prompt(instruction):
    prompt = (f"Extract the objects of interest from the following instruction and return them as a list of strings. "
                f"The objects of interest are any items or entities mentioned in the instruction. "
                f"Ensure that each item is in its singular form. Do not change the way it is spelled in the instruction. Response should be strings separated by commas.\n\n"
                f"Instruction: \"{instruction}\"")
    return prompt


def get_obj_retrieval_prompt():
    prompt = '''You are an AI assistant that retrieves relevant objects of the same type from a scene given a target list. You will be given a list of target objects and a dictionary of scene objects. Please return the ids of all the objects from the scene that are mentioned in the target objects or of the same type. ONLY return a list of integer object IDs in your response. Do not return ANYTHING ELSE. Make sure you get the mentioned object. Here are some examples of the input and outputs:

Examples:
"""
Targets=["black chair", "window"], 
Scene objects={"0":"chair", "1":"couch", "2":"chair", "3":chair", "4":"table", "5":"microwave", "6":"pillow", "7":"window"}
Output: 
["0", "2", "3", "7"]

Targets=["coffee cup", "sofa"], 
Scene objects={"0":"chair", "1":"couch", "2":"chair", "3":cup", "4":"table", "5":"microwave", "6":"pillow", "7":"window", "8":"couch"}
Output: 
["1", "3", "8"]
"""

'''
    return prompt