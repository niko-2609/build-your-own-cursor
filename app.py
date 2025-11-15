from dotenv import load_dotenv
from openai import OpenAI
import json
import requests
import os

# Parse a .env file.
# Takes various parameters like file path of .env etc
load_dotenv()


# Create a new openai client
client = OpenAI()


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


available_tools = {
    "get_weather": get_weather,
    "run_command": run_command
}

SYSTEM_PROMPT = """
    You are a helpful AI assistant who is specialized in resolving user query.
    You work on start, plan, action , observe mode

    For the given user query and available tools, plan the step by step execution.
    Based on the planning, select the relevant tool from the available tools and based on the tool selection, perform an action to call the tool.


    Wait for the observation and based on the observation from the tool call, resolve the user query.


    Rules:
    - Follow the Output JSON Format.
    - Always perform one step at a time and wait for the next input.
    - Carefully analyse the user query.


    Output JSON Format:
    {{
        "step": "string",
        "content": "string",
        "function": "The name of the tool used, if the step is `action`",
        "input: "The input parameter for the tool"
    }}


    Available Tools:
    - "get_weather": Takes a city name as an input and returns the current weather for the city.
    - "run_command": Takes linux command as a string and executes the command and returns the output after executing it.

    Example:
    User Query: What is the weather of new your?
    Output: {{"step":"plan", "content:"The user is interested in weather data of new york"}}
    Output: {{"step":"plan", "content:"From the available tools, I should call the `get_weather` tool"}}
    Output: {{"step":"action", "function": "get_weather", "input": "new york"}}
    Output: {{"step":"observe", "output:"12 Degree Cel"}}
    Output: {{"step":"output", "content:"The weather for new york seems to be 12 degrees."}}
"""


messages = [
   {"role": "system", "content": SYSTEM_PROMPT}
]

while True:
    query = input("> ")
    messages.append({"role": "user", "content": query})

    while True:
        # Talk to the LLM
        response = client.chat.completions.create(
            model="gpt-4.1",
            response_format={"type": "json_object"},
            messages=messages
        )

        # Add the response from Assistant to the messages array to add the response from AI to the next set of context.
        messages.append({"role": "assistant", "content": response.choices[0].message.content})

        # Used for internal/local working on the response from AI
        parsed_response = json.loads(response.choices[0].message.content)

        # if parsed_response.get("step") == "think":
        #     # TODO: Make an API call to another LLM to make multi agent setup
        #     messages.append({"role": "assistant", "content": "<>"})
        #     continue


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
                messages.append({"role": "assistant", "content": json.dumps({"step":"observe", "output": output})})
                continue
    
        # if step is output, print the final response from AI and break the while loop
        if parsed_response.get("step") == "output":
            print(f"🤖: {parsed_response.get("content")}")
            break
