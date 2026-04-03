from fastapi import FastAPI
from graph import run_graph

app=FastAPI()

@app.get("/")
def read_root():
    return {"message": "Hello World"}

@app.post("/v1/execute")
def exceute(user_query:str):
    response=run_graph(user_query)
    
    return {
        "final_response": response["messages"][-1].content,
        "user_query": response["user_query"],
        "input_tokens": response["messages"][-1].usage_metadata['input_tokens'],
        "output_tokens": response["messages"][-1].usage_metadata['output_tokens'],
        "tool_used":response['tool_used'],
        "supervisor_reasoning":response["messages"][1].additional_kwargs['reasoning_content']
    }
        