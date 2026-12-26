"""Versioned context-usefulness definition; legacy prompts remain reproducible."""


NAME='partial-reference-v1'
ACTIVE_POLICY=NAME
INSTRUCTION='''For a multipart question or reference answer, a context is useful if it supports at least ONE substantive requested fact, condition, or step for the correct subject and namespace. It does not need to support every part of the answer by itself. This metric measures contribution, not whole-answer completeness or chunk purity.
Do not mark a context useful merely because it mentions a related topic, repeats a name/number, describes another field or version, or supplies an example with the wrong source role. A tool-call response is not a tool definition. A condition scoped to one table row/platform cannot support a different row/platform. A context with no matching substantive support gets 0; a context with matching support for any required part gets 1.'''


def resolve(policy=None):
    value=ACTIVE_POLICY if policy is None else policy
    if value not in ('legacy',NAME):raise ValueError('unknown context precision policy')
    return value


def configure(metric,policy):
    if policy=='legacy':return metric
    prompt=metric.context_precision_prompt
    prompt.instruction+='\n'+INSTRUCTION
    positive=prompt.input_model(question='Which protocol does Service Alpha use, and what format does Service Beta log?',
        context='Service Alpha accepts HTTPS requests.',answer='Service Alpha uses HTTPS; Service Beta logs JSON.')
    negative=prompt.input_model(question='Which protocol does Service Alpha use, and what format does Service Beta log?',
        context='Service Gamma accepts HTTPS requests.',answer='Service Alpha uses HTTPS; Service Beta logs JSON.')
    prompt.examples=[*prompt.examples,
        (positive,prompt.output_model(reason='Supports the Alpha protocol part; the Beta logging part need not be in this context.',verdict=1)),
        (negative,prompt.output_model(reason='Wrong subject: Gamma supplies neither requested Alpha protocol nor Beta logging information.',verdict=0))]
    return metric
