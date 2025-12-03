import atexit
import asyncio

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

# optional instrumentation - guard import so script still runs if package absent
try:
    from opentelemetry.instrumentation.openai import OpenAIInstrumentor
except Exception:
    OpenAIInstrumentor = None

from otel_file_exporter import FileSpanExporter

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.experimental.task_centric_memory import MemoryController
from autogen_ext.experimental.task_centric_memory.utils import Teachability


def setup_tracing(output_base: str = "traces.jsonl", add_timestamp: bool = True, service_name: str = "teachable-agent"):
    """
    Configure OpenTelemetry tracer provider with a FileSpanExporter that creates
    a unique file per run (timestamp + pid by default). Returns the exporter instance
    so callers can read exporter.path.
    """
    resource = Resource({"service.name": service_name})
    tracer_provider = TracerProvider(resource=resource)
    file_exporter = FileSpanExporter(output_base, add_timestamp=add_timestamp, include_pid=True)
    span_processor = BatchSpanProcessor(file_exporter)
    tracer_provider.add_span_processor(span_processor)
    trace.set_tracer_provider(tracer_provider)

    # Instrument OpenAI library if available
    if OpenAIInstrumentor is not None:
        try:
            OpenAIInstrumentor().instrument()
        except Exception:
            # don't fail if instrumentation errors
            pass

    # Ensure tracer provider shutdown on process exit to flush spans
    def _shutdown():
        try:
            tp = trace.get_tracer_provider()
            if hasattr(tp, "shutdown"):
                tp.shutdown()
        except Exception:
            pass

    atexit.register(_shutdown)
    return tracer_provider, span_processor, file_exporter


async def main():
    # Set up tracing before creating the client / agents; exporter will create a unique file
    tp, sp, exporter = setup_tracing(output_base="traces", add_timestamp=True, service_name="teachable_agent")
    print(f"OpenTelemetry traces will be written to: {exporter.path}")

    # Create a client
    client = OpenAIChatCompletionClient(model="gpt-4o-2024-08-06")

    # Create an instance of Task-Centric Memory
    memory_controller = MemoryController(reset=False, client=client)
    teachability = Teachability(memory_controller=memory_controller)

    assistant_agent = AssistantAgent(
        name="teachable_agent",
        system_message="You are a helpful AI assistant, with the special ability to remember user teachings from prior conversations.",
        model_client=client,
        memory=[teachability],
    )

    print("Now chatting with a teachable agent. Type 'exit' or 'quit' to quit.")
    try:
        while True:
            user_input = input("\nYou: ")
            if user_input.lower() in ["exit", "quit"]:
                break
            await Console(assistant_agent.run_stream(task=user_input))
    finally:
        # Close client and shutdown provider to flush spans
        await client.close()
        tp = trace.get_tracer_provider()
        if hasattr(tp, "shutdown"):
            tp.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
