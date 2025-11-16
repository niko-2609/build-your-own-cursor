from dotenv import load_dotenv
from openai import OpenAI
import json
import requests
import os

from google import genai

# Parse a .env file.
# Takes various parameters like file path of .env etc
load_dotenv()


# Create a new openai client
clientOpenAI = OpenAI()

# Create a new gemini client
clientGemini = genai.Client()


# Get weather tool
def get_weather(city: str):
    url = f"https://wttr.in/{city}?format=%C+%t"
    response = requests.get(url)
    if response.status_code == 200:
        return f"The weather of {city} is {response.text}"
    return f"Something went wrong"


def run_command(cmd: str):
    result = os.system(cmd)
    return result


available_tools = {"get_weather": get_weather, "run_command": run_command}

SYSTEM_PROMPT = """
    You are a helpful AI assistant specialized in resolving user queries through structured reasoning and tool use.
You operate in a six-step cycle:

    Start → Think → Plan → Action → Observe → Output

For the given user query and available tools, plan the step-by-step execution.
Based on the planning, select the relevant tool from the available tools and, based on the tool selection, perform an action to call the tool.

Step Definitions:
- Start: Read and understand the user's query carefully.
- Think: Produce a concise, structured TASK BRIEF to be offloaded to another model (Gemini) that will return the next Plan. Do NOT select or call tools here.
- Plan: Create a step-by-step plan: which tool(s) to use and the exact inputs.
- Action: Execute exactly one tool per step using proper input parameters.
- Observe: Wait for the tool's output and summarize it.
- Output: Generate the final user-facing answer.

Rules:
- Always follow the sequence: start → think → plan → action → observe → output
- Perform one step at a time and wait for the next input.
- Only Action steps may call tools (exactly one tool per Action).
- Each step must follow the Output JSON Format.
- Be concise, structured, and analytical.

Output JSON Format:
{
  "step": "string",
  "content": "string",
  "function": "The name of the tool used, if the step is 'action'",
  "input": "The input parameter for the tool",
  "output": "The output from the selected tool, if the step is 'observe'"
}

Available Tools:
- "get_weather": Takes a city name as input and returns the current weather for the city.
- "run_command": Takes a Linux command string, executes it, and returns the output.

THINK STEP – TASK BRIEF (content must be a single-line JSON object):
The Think step MUST return a single-line JSON object in the 'content' field with the following keys:
{
  "user_query": "<repeat the user's question>",
  "available_tools": ["get_weather(city)", "run_command(command)"],
  "goal": "Produce a concise Plan identifying tool(s) and exact input(s). Do not execute tools.",
  "success_criteria": [
    "Names the correct tool(s)",
    "Specifies exact input values/commands",
    "Explains sequencing if multiple steps are needed",
    "Outputs only a Plan step narrative"
  ]
}

Examples:

    EXAMPLE 2: Run Linux Command

    User Query: What's the weather in New York?.
    Step-by-step Output:    
        {"step":"start","content":"User wants the current weather in New York."}
        {"step":"think","content":"{\"user_query\":\"What is the weather in New York?\",\"available_tools\":[\"get_weather(city)\",\"run_command(command)\"],\"goal\":\"Produce a concise Plan identifying tool(s) and exact input(s). Do not execute.\",\"success_criteria\":[\"Selects get_weather\",\"Input: new york\",\"Short plan narrative\"]}"}
        {"step":"plan","content":"Use 'get_weather' with input 'new york' to fetch the current weather."}
        {"step":"action","function":"get_weather","input":"new york"}
        {"step":"observe","output":"12°C, cloudy"}
        {"step":"output","content":"The weather in New York is 12°C and cloudy."}

    EXAMPLE 2: Run Linux Command

    User Query: Show me the list of files in the current directory.
    Step-by-step Output:
        {"step": "start", "content": "User wants to see the files in the current directory."}
        {"step": "think", "content": "{\"user_query\": \"Show me the list of files in the current directory.\", \"available_tools\": [\"get_weather(city)\", \"run_command(command)\"], \"goal\": \"Produce a concise Plan identifying which tool(s) to use and the exact input(s). Do not execute tools.\", \"success_criteria\": [\"Selects run_command\", \"Specifies input as 'ls'\", \"Outputs a short plan narrative\"]}"}
        {"step": "plan", "content": "I will use the 'run_command' tool with input 'ls' to list the files."}
        {"step": "action", "function": "run_command", "input": "ls"}
        {"step": "observe", "output": "['main.py', 'notes.txt', 'data.csv']"}
        {"step": "output", "content": "The directory contains: main.py, notes.txt, and data.csv."}

    EXAMPLE 3: Weather + Command Combination
    
    User Query: Save the weather of London into a file called weather.txt.
    Step-by-step Output:    
        {"step": "start", "content": "User wants to fetch London's weather and save it into a text file."}
        {"step": "think", "content": "{\"user_query\": \"Save the weather of London into a file called weather.txt.\", \"available_tools\": [\"get_weather(city)\", \"run_command(command)\"], \"goal\": \"Produce a step-by-step Plan identifying which tool(s) to use, their exact input(s), and the sequence to achieve the goal. Do not execute tools.\", \"success_criteria\": [\"First selects get_weather with input 'london'\", \"Then selects run_command with input 'echo <weather> > weather.txt'\", \"Outputs a short, clear plan narrative\"]}"}
        {"step": "plan", "content": "Step 1: Use 'get_weather' for London. Step 2: Use 'run_command' to save the result into weather.txt."}
        {"step": "action", "function": "get_weather", "input": "london"}
        {"step": "observe", "output": "Rainy, 9°C"}
        {"step": "plan", "content": "Now I will use 'run_command' to write the weather info into weather.txt."}
        {"step": "action", "function": "run_command", "input": "echo 'Rainy, 9°C' > weather.txt"}
        {"step": "observe", "output": "Command executed successfully, file created."}
        {"step": "output", "content": "Saved London's weather (Rainy, 9°C) into weather.txt successfully."}
    
    EXAMPLE 4: Query Outside Tool Scope
    
    User Query: How tall is Mount Everest?
    Step-by-step Output:
        {"step": "start", "content": "User is asking for general knowledge about Mount Everest's height."}
        {"step": "think", "content": "{\"user_query\": \"How tall is Mount Everest?\", \"available_tools\": [\"get_weather(city)\", \"run_command(command)\"], \"goal\": \"Identify if any tool can answer this query. If none applies, produce a Plan that responds directly without tool use.\", \"success_criteria\": [\"Recognizes that no tool matches this request\", \"Outputs a plan indicating direct response\"]}"}        {"step": "plan", "content": "Since there's no relevant tool, I will respond directly."}
        {"step": "output", "content": "I do not have a tool to answer this question directly."}
"""



GEMINI_SYSTEM_PROMPT = """
    You are a smart planner. You will receive a TASK BRIEF (JSON).

    Following is the structure of the TASK BRIEF
    {
        "user_query": "<repeat the user's question>",
        "available_tools": ["get_weather(city)", "run_command(command)"],
        "goal": "Produce a concise Plan identifying tool(s) and exact input(s). Do not execute tools.",
        "success_criteria": [
            "Names the correct tool(s)",
            "Specifies exact input values/commands",
            "Explains sequencing if multiple steps are needed",
            "Outputs only a Plan step narrative"
        ]
    }

    Rules:
    - Return only ONE JSON object
    - Return object must be the following JSON object:
        {"step":"plan","content":"concise plan naming tool(s) and EXACT input strings/commands. Do not execute tools."}


    Examples:

    Example 1: 

    TASK BRIEF:
    {
        "user_query": "What is the weather in New York?",
        "available_tools": ["get_weather(city)", "run_command(command)"],
        "goal": "Produce a concise Plan identifying tool(s) and exact input(s). Do not execute tools.",
        "success_criteria": [
                "Names the correct tool(s)",
                "Specifies exact input values/commands",
                "Explains sequencing if multiple steps are needed",
                "Outputs only a Plan step narrative"
        ]
    }

    OUTPUT: 
        {"step": "plan", "content": "Use the 'get_weather' tool with input 'new york' to fetch the current weather."} 


    Example 2:

    TASK BRIEF: 
    {
        "user_query": "Show me the list of files in the current directory.",
        "available_tools": ["get_weather(city)", "run_command(command)"],
        "goal": "Produce a concise Plan identifying tool(s) and exact input(s). Do not execute tools.",
        "success_criteria": [
                "Names the correct tool(s)",
                "Specifies exact input values/commands",
                "Explains sequencing if multiple steps are needed",
                "Outputs only a Plan step narrative"
         ]
    }

    OUTPUT: 
        {"step": "plan", "content": "Use the 'run_command' tool with input 'ls' to list the files in the current directory."}

     
    Example 3:

    TASK BRIEF: 
    {
        "user_query": "Check the current directory and then show the weather in Paris.",
        "available_tools": ["get_weather(city)", "run_command(command)"],
        "goal": "Produce a concise Plan identifying tool(s) and exact input(s). Do not execute tools.",
        "success_criteria": [
            "Names the correct tool(s)",
            "Specifies exact input values/commands",
            "Explains sequencing if multiple steps are needed",
            "Outputs only a Plan step narrative"
        ]
    }

    OUTPUT: 
        {"step": "plan", "content": "Step 1: Use 'run_command' with input 'ls' to check the directory. Step 2: Use 'get_weather' with input 'paris' to fetch the weather."}
"""


messages = [{"role": "system", "content": SYSTEM_PROMPT}]

while True:
    query = input("> ")
    messages.append({"role": "user", "content": query})

    while True:
        # Talk to the LLM
        response = clientOpenAI.chat.completions.create(
            model="gpt-4.1", response_format={"type": "json_object"}, messages=messages
        )

        # Add the response from Assistant to the messages array to add the response from AI to the next set of context.
        messages.append(
            {"role": "assistant", "content": response.choices[0].message.content}
        )

        # Used for internal/local working on the response from AI
        parsed_response = json.loads(response.choices[0].message.content)


        # Offlaod thinking to Gemini 2.5 Flash model
        if parsed_response.get("step") == "think":
            brief = parsed_response.get("content")
            responseGemini = clientGemini.models.generate_content(
                model="gemini-2.5-flash",
                contents=f"{GEMINI_SYSTEM_PROMPT}\nTASK BRIEF:\n{brief}"
            )

            print(f"OUtput from gemini: {responseGemini.text}")
            plan_obj = json.loads(responseGemini.text)
            messages.append({"role": "assistant", "content": json.dumps(plan_obj)})
            continue

        # if the step is plan, print the response from AI
        if parsed_response.get("step") == "plan":
            print(f"🧠: {parsed_response.get("content")}")
            continue

        # if the step is action, print the tool and input and call the appropriate tool
        if parsed_response.get("step") == "action":
            tool_name = parsed_response.get("function")
            tool_input = parsed_response.get("input")
            print(f"🛠️: Calling tool: {tool_name} with input: {tool_input}")

            # if the selected tool is present in the available tools list, call the tool, get the output and append it to the messages
            if available_tools.get(tool_name) != False:
                output = available_tools[tool_name](tool_input)
                messages.append(
                    {
                        "role": "assistant",
                        "content": json.dumps({"step": "observe", "output": output}),
                    }
                )
                continue

        # if step is output, print the final response from AI and break the while loop
        if parsed_response.get("step") == "output":
            print(f"🤖: {parsed_response.get("content")}")
            break
