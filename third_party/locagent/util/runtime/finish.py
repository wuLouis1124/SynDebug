from litellm import (
    ChatCompletionToolParam,
    ChatCompletionToolParamFunctionChunk,
)


_FINISH_DESCRIPTION = """Finish the interaction when the task is complete OR if the assistant cannot proceed further with the task."""

FinishTool = ChatCompletionToolParam(
    type='function',
    function=ChatCompletionToolParamFunctionChunk(
        name='finish',
        description=_FINISH_DESCRIPTION + " Always put the full final localization answer in the `final_output` argument.",
        parameters={
            'type': 'object',
            'properties': {
                'final_output': {
                    'type': 'string',
                    'description': 'The full final localization answer to return to the user.',
                }
            },
            'required': ['final_output'],
        },
    ),
)
