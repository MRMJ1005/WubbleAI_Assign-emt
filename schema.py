from pydantic import BaseModel,Field
from typing import Literal

class Supervisor_Output(BaseModel):
    next_agent:Literal["arxiv_agent","weather_agent","tavily_agent","self_sufficient"]