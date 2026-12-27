from evalrag_ai.providers.llm import LLMDone


class ScriptedChat:
    provider = "scripted"
    model = "scripted-v1"

    def __init__(self, *items, on_item=None):
        self.items = items
        self.on_item = on_item
        self.requests = []
        self.closed = 0

    def stream(self, request):
        self.requests.append(request)

        try:
            for item in self.items:
                if self.on_item is not None:
                    self.on_item(item)

                if isinstance(item, Exception):
                    raise item

                yield item
        finally:
            self.closed += 1

    @classmethod
    def answer(cls, *parts):
        return cls(*parts, LLMDone(100, 20, "stop"))
