from typing import TypedDict, List, Annotated
import operator

class GraphState(TypedDict):
    user_input: str
    deal_info: dict
    message_history: Annotated[List[str], operator.add]
    missing_info: str
    ai_response: str
    task_type: str