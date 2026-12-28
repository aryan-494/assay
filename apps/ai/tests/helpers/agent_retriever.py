from evalrag_ai.agent.retrievers import HybridContextRetriever
from evalrag_ai.retrieval.hybrid import HybridRetriever
from helpers.hybrid_corpus import MODEL
from helpers.semantic import ConceptEmbeddings


class RecordingRetriever:
    """Real hybrid retrieval that records every query it receives."""

    def __init__(self, conn, *, mode="hybrid"):
        self.inner = HybridContextRetriever(
            HybridRetriever(conn, ConceptEmbeddings(MODEL)),
            mode=mode,
        )
        self.queries = []
        self.workspaces = []

    @property
    def configuration(self):
        return self.inner.configuration

    def retrieve(self, workspace_id, question, *, top_k, index_config_id):
        self.queries.append(question)
        self.workspaces.append(workspace_id)

        return self.inner.retrieve(
            workspace_id,
            question,
            top_k=top_k,
            index_config_id=index_config_id,
        )
